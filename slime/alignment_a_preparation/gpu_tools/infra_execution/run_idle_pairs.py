"""Run two independent C/O, O/C pairs of the frozen abort-idle polling policy."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

FOLDER = Path(__file__).resolve().parent
sys.path[:0] = [str(FOLDER), str(FOLDER.parent)]
import residual_rms_performance as guard
from analyze_baseline import analyze
from compare_idle_pairs import (ACCEPTANCE, DATASET_SHA256, HOST, ORDER, check_run,
                                compare_idle_pairs, digest, read, run_summary,
                                source_candidate, validate_protocol)
from run_holdout import stop_monitor, stop_owned_child

STOP = False


def interrupted(signum, frame):
    global STOP
    STOP = True


def prepare_protocol(prepared_dir, selection_series):
    """Freeze an already selected optimizer and the previously used E05 inputs."""
    prepared_dir, selection_series = Path(prepared_dir), Path(selection_series)
    prepared_path = prepared_dir / "prepared-input.json"
    prepared = read(prepared_path)
    dataset = (prepared_dir / "reserved-prompts.jsonl").resolve()
    expected = dict(passed=True, heldout_prompts=64, semantic_prompt_overlap_with_selection=0,
                    selection_reconstruction_matches_all_10_recorded_batches=True,
                    dataset_sha256=DATASET_SHA256, sampling_seed=4321, workload="w1-eos",
                    reward="diagnostic", apply_chat_template_kwargs={"enable_thinking": False},
                    iterations=10, warmup=5, gate_versions=3, formal=5)
    if any(prepared.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Prepared E05 input does not match the fixed idle experiment")
    if digest(dataset) != DATASET_SHA256 or len(dataset.read_text().splitlines()) != 64:
        raise RuntimeError("Prepared E05 dataset changed")
    selection = read(selection_series / "comparison.json")
    state = read(selection_series / "state.json")
    if (state.get("status") != "complete" or state.get("accepted") is not True
            or selection.get("accepted") is not True or len(selection.get("pairs", [])) != 3):
        raise RuntimeError("Idle experiment requires the accepted completed optimizer selection")
    selected_hashes = {source_candidate(read(Path(pair["candidate"]) / "manifest.json"))
                       for pair in selection["pairs"]}
    selected_hash = digest(FOLDER / "optimizer_inplace.py")
    if selected_hashes != {selected_hash}:
        raise RuntimeError("Accepted optimizer changed after selection")
    protocol = dict(
        host=HOST, pid=os.getpid(), created_time=time.time(), order=[list(x) for x in ORDER],
        iterations=10, warmup=5, gate_versions=3, uninstrumented_warmups=2, formal=5,
        optimizer_variant="inplace-mul", workload="w1-eos", reward="diagnostic", rollout_seed=4321,
        chat_template_kwargs={"enable_thinking": False}, prompt_data=str(dataset),
        prompt_data_sha256=DATASET_SHA256, prepared_input=str(prepared_path.resolve()),
        prepared_input_sha256=digest(prepared_path), selection_series=str(selection_series.resolve()),
        selection_comparison_sha256=digest(selection_series / "comparison.json"),
        selected_optimizer_sha256=selected_hash, acceptance=ACCEPTANCE.copy(),
        source_sha256={str(path): digest(path) for path in sorted(FOLDER.glob("*.py"))},
        restore_keepalive=False,
        scope="Two new independent C/O, O/C startup pairs on ai_hgx_03; identical accepted inplace-mul optimizer on both sides, only idle policy differs. Reuses the 64 E05 prompts (40 used/80 responses per run); natural EOS, thinking disabled, max response128/context512. This is an engineering confirmation on a previously used proxy, not an unseen holdout or learning-quality evaluation")
    validate_protocol(protocol)
    return protocol


def command_for(run_id, policy, protocol):
    return [sys.executable, "-u", str(FOLDER / "run_baseline.py"), "--run-id", run_id,
            "--expected-host", HOST, "--optimizer-variant", "inplace-mul", "--idle-policy", policy,
            "--gate-versions", "3", "--iterations", "10", "--warmup", "5",
            "--workload", "w1-eos", "--reward", "diagnostic",
            "--prompt-data", protocol["prompt_data"], "--rollout-seed", "4321",
            "--chat-template-kwargs", json.dumps({"enable_thinking": False}, separators=(",", ":"))]


def assert_inputs_unchanged(protocol):
    inputs = {protocol["prompt_data"]: protocol["prompt_data_sha256"],
              protocol["prepared_input"]: protocol["prepared_input_sha256"],
              str(Path(protocol["selection_series"]) / "comparison.json"): protocol["selection_comparison_sha256"],
              **protocol["source_sha256"]}
    if (set(protocol["source_sha256"]) != {str(path) for path in FOLDER.glob("*.py")}
            or any(digest(path) != frozen for path, frozen in inputs.items())):
        raise RuntimeError("Frozen idle input or experiment source changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True)
    parser.add_argument("--expected-host", default=HOST, choices=(HOST,))
    parser.add_argument("--prepared-input-dir", type=Path,
                        default=guard.PREP / "gpu_runs/infra-e05-holdout-hgx05-20261021-01")
    parser.add_argument("--selection-series", type=Path,
                        default=guard.PREP / "gpu_runs/infra-e03-pairs-hgx05-20261021-01")
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != args.expected_host:
        raise RuntimeError("Use authorized host " + HOST)
    if not args.series.startswith("infra-") or not args.series.replace("-", "").isalnum():
        raise ValueError("Invalid series")
    lock = open(guard.PROJECT / ".a-tmp/infra-optimizer-series.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = prepare_protocol(args.prepared_input_dir, args.selection_series)
    series = guard.PREP / "gpu_runs" / args.series
    series.mkdir(exist_ok=False)
    guard.save(series / "protocol.json", protocol)
    protocol_digest = digest(series / "protocol.json")
    (series / "protocol.sha256").write_text(protocol_digest + "\n")
    guard.save(series / "prepared-input-snapshot.json", read(protocol["prepared_input"]))
    guard.save(series / "selection-comparison-snapshot.json", read(args.selection_series / "comparison.json"))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    runs, child, monitor = [], None, None
    current_run = None
    try:
        for pair, policy in ORDER:
            if STOP:
                raise RuntimeError("Idle supervisor stop requested")
            assert_inputs_unchanged(protocol)
            if guard.gpu_pids():
                raise RuntimeError("GPU task active; refusing idle-policy startup")
            run_id = f"{args.series}-p{pair}-{'ref' if policy == 'reference' else 'opt'}"
            current_run = series.parent / run_id
            command = command_for(run_id, policy, protocol)
            with (series / (run_id + ".log")).open("w") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                guard.save(series / "state.json", dict(status="running", pid=os.getpid(), child_pid=child.pid,
                           child_pgid=child.pid, run=str(current_run), pair=pair, idle_policy=policy,
                           completed=runs, command=command, restore_keepalive=False, time=time.time()))
                started, inspected = time.monotonic(), False
                monitor = None
                while child.poll() is None:
                    if STOP or time.monotonic()-started > 12300:
                        raise RuntimeError("Idle stop/time guard; stopping only the owned child")
                    if not inspected and (current_run / "manifest.json").is_file():
                        audit = [sys.executable, str(FOLDER / "inspect_environment.py"), "--run", str(current_run)]
                        subprocess.run(audit, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=60)
                        inspected = True
                    if monitor is None and (current_run / "state.json").is_file():
                        monitor = subprocess.Popen(
                            [sys.executable, str(FOLDER / "monitor_gpu.py"), "--run", str(current_run),
                             "--expected-host", HOST], stdout=log, stderr=subprocess.STDOUT)
                    if monitor is not None and monitor.poll() not in (None, 0):
                        raise RuntimeError("External GPU monitor failed")
                    time.sleep(5)
                stop_monitor(monitor)
                if monitor is None or monitor.returncode != 0:
                    raise RuntimeError("Missing successful external GPU monitor")
                monitor = None
                if child.returncode:
                    raise RuntimeError(f"{run_id} failed with code {child.returncode}; series stopped")
                if not inspected:
                    raise RuntimeError("Missing static runtime/input environment audit")
                deadline = time.monotonic() + 60
                while guard.gpu_pids():
                    if time.monotonic() > deadline:
                        raise RuntimeError("GPU not released; refusing the next startup")
                    time.sleep(2)
                report, rows = analyze(current_run)
                guard.save(current_run / "baseline-analysis.json", report)
                with (current_run / "host-span-breakdown.csv").open("w") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["rank", "rollout_id", "name", "host_wall_s"])
                    writer.writeheader()
                    writer.writerows(rows)
                checked = check_run(current_run, policy, protocol)
                guard.save(current_run / "idle-analysis.json", run_summary(current_run, checked))
                runs.append(dict(pair=pair, idle_policy=policy, run=str(current_run)))
                guard.save(series / "runs.json", runs)
                child = None
                if not checked["idle_summary"]["target_met"]:
                    raise RuntimeError(f"{policy} idle target not met; no further startups")
        assert_inputs_unchanged(protocol)
        if digest(series / "protocol.json") != protocol_digest:
            raise RuntimeError("Frozen idle protocol changed during execution")
        result = compare_idle_pairs(series)
        guard.save(series / "comparison.json", result)
        guard.save(series / "state.json", dict(status="complete", pid=os.getpid(), completed=runs,
                   accepted=result["accepted"], restore_keepalive=False, remaining_gpu_pids=guard.gpu_pids(), time=time.time()))
        print(json.dumps(dict(accepted=result["accepted"], median_paired_wall_reduction=result["median_paired_wall_reduction"],
                              comparison=str(series / "comparison.json"))), flush=True)
    except BaseException as exc:
        stop_owned_child(child)
        child = None
        stop_monitor(monitor)
        monitor = None
        guard.save(series / "state.json", dict(status="failed", pid=os.getpid(), error=str(exc),
                   completed=runs, run=str(current_run) if current_run else None,
                   restore_keepalive=False, remaining_gpu_pids=guard.gpu_pids(), time=time.time()))
        raise
    finally:
        stop_owned_child(child)
        stop_monitor(monitor)


if __name__ == "__main__":
    main()
