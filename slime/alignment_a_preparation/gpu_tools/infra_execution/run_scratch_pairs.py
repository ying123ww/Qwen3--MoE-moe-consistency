"""Run gated denominator-scratch C/O, O/C pairs after accepted E06 and a real CPU pilot."""
import argparse
import csv
import fcntl
import json
import math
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
from compare_scratch_pairs import (ACCEPTANCE, DATASET_SHA256, HOST, MAX_BYTES, ORDER, check_run,
                                   compare_scratch_pairs, digest, read, run_summary,
                                   source_candidate, source_scratch, validate_pool_snapshot, validate_protocol, validate_cpu_pilot,
                                   layout_summary, jsonl)
from run_holdout import stop_monitor, stop_owned_child

STOP = False


def interrupted(signum, frame):
    global STOP
    STOP = True


def prepare_protocol(prepared_dir, idle_series, cpu_pilot):
    """Keep the accepted adaptive-idle/in-place stack byte-identical while adding E07 tools."""
    prepared_dir, idle_series, cpu_pilot = Path(prepared_dir), Path(idle_series), Path(cpu_pilot)
    prepared_path = prepared_dir / "prepared-input.json"
    prepared = read(prepared_path)
    dataset = (prepared_dir / "reserved-prompts.jsonl").resolve()
    expected = dict(passed=True, heldout_prompts=64, semantic_prompt_overlap_with_selection=0,
                    selection_reconstruction_matches_all_10_recorded_batches=True,
                    dataset_sha256=DATASET_SHA256, sampling_seed=4321, workload="w1-eos",
                    reward="diagnostic", apply_chat_template_kwargs={"enable_thinking": False},
                    iterations=10, warmup=5, gate_versions=3, formal=5)
    if any(prepared.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Prepared E05 input does not match the fixed scratch experiment")
    if digest(dataset) != DATASET_SHA256 or len(dataset.read_text().splitlines()) != 64:
        raise RuntimeError("Prepared E05 dataset changed")
    idle = read(idle_series / "comparison.json")
    state = read(idle_series / "state.json")
    if (state.get("status") != "complete" or state.get("accepted") is not True
            or idle.get("accepted") is not True or len(idle.get("pairs", [])) != 2
            or idle.get("all_numerical_gates_passed") is not True
            or idle.get("all_idle_targets_met") is not True):
        raise RuntimeError("E07 requires the completed accepted E06 two-pair idle experiment")
    from compare_idle_pairs import compare_idle_pairs
    recomputed_idle = compare_idle_pairs(idle_series)
    if recomputed_idle != idle:
        raise RuntimeError("Accepted E06 summary differs from its independent raw comparison")
    accepted_idle_runs = [str(Path(pair[member]["run"]).resolve()) for pair in idle["pairs"]
                          for member in ("reference", "candidate")]
    idle_run = Path(idle["pairs"][0]["candidate"]["run"])
    idle_manifest = read(idle_run / "manifest.json")
    selected_optimizer = source_candidate(idle_manifest)
    if (idle_manifest.get("idle_policy") != "adaptive"
            or idle_manifest.get("optimizer_variant") != "inplace-mul"
            or selected_optimizer != read(idle_series / "protocol.json")["selected_optimizer_sha256"]):
        raise RuntimeError("Accepted E06 stack identity is inconsistent")
    if any(digest(path) != sha for path, sha in idle_manifest["source_sha256"].items()):
        raise RuntimeError("Accepted E06 source bytes changed before the scratch experiment")
    cpu_result, cpu_protocol, scratch_sha = validate_cpu_pilot(cpu_pilot, selected_optimizer, accepted_idle_runs)
    if digest(FOLDER / "optimizer_scratch.py") != scratch_sha:
        raise RuntimeError("Installed scratch code differs from the CPU-selected candidate")
    cpu_shape_run = Path(cpu_result["shape_source_run"])
    cpu_layouts = [layout_summary(jsonl(cpu_shape_run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl")[0])
                   for rank in range(8)]
    idle_evidence = {}
    for run in map(Path, accepted_idle_runs):
        files = [run / name for name in ("manifest.json", "state.json", "results.json", "argv.json",
                 "runtime_env.json", "handover.json", "environment-and-source-audit.json", "iterations.jsonl")]
        files.extend(run.glob("metrics/*.jsonl"))
        idle_evidence.update({str(path.resolve()): digest(path) for path in files})
    frozen_inputs = {**idle_evidence,str(prepared_path.resolve()): digest(prepared_path), str(dataset): DATASET_SHA256,
                     **{str((idle_series / name).resolve()): digest(idle_series / name)
                        for name in ("comparison.json", "protocol.json", "state.json")},
                     **{str((cpu_pilot / name).resolve()): digest(cpu_pilot / name)
                        for name in ("result.json", "protocol.json", "state.json")},
                     **cpu_protocol["source_sha256"], **cpu_protocol["identity_sha256"],
                     **{row["report"]: row["report_sha256"] for row in cpu_result["per_rank"]}}
    protocol = dict(
        host=HOST, pid=os.getpid(), created_time=time.time(), order=[list(x) for x in ORDER],
        iterations=10, warmup=5, gate_versions=3, uninstrumented_warmups=2, formal=5,
        idle_policy="adaptive", workload="w1-eos", reward="diagnostic", rollout_seed=4321,
        chat_template_kwargs={"enable_thinking": False}, prompt_data=str(dataset),
        prompt_data_sha256=DATASET_SHA256, prepared_input=str(prepared_path.resolve()),
        idle_series=str(idle_series.resolve()), cpu_pilot=str(cpu_pilot.resolve()),
        accepted_idle_runs=accepted_idle_runs, cpu_shape_source_run=str(cpu_shape_run),
        cpu_shape_source_sha256=cpu_result["shape_source_sha256"], cpu_master_layouts=cpu_layouts,
        selected_optimizer_sha256=selected_optimizer, selected_scratch_sha256=scratch_sha,
        acceptance=ACCEPTANCE.copy(), frozen_inputs_sha256=frozen_inputs,
        accepted_idle_source_sha256=idle_manifest["source_sha256"],
        source_sha256={str(path): digest(path) for path in sorted(FOLDER.glob("*.py"))},
        restore_keepalive=False,
        scope="Two independent C/O, O/C startups on ai_hgx_03; accepted adaptive idle on both sides, optimizer inplace-mul versus a CPU-screened denominator scratch pool capped at 2GiB retained bytes/rank. Reuses E05 64 prompts (40 used/80 responses per run), natural EOS, thinking disabled, response128/context512. Diagnostic reward/reset states; this is an engineering screen, not an unseen holdout or learning-quality evaluation")
    validate_protocol(protocol)
    return protocol


def command_for(run_id, variant, protocol):
    return [sys.executable, "-u", str(FOLDER / "run_baseline.py"), "--run-id", run_id,
            "--expected-host", HOST, "--optimizer-variant", variant, "--idle-policy", "adaptive",
            "--gate-versions", "3", "--iterations", "10", "--warmup", "5",
            "--workload", "w1-eos", "--reward", "diagnostic",
            "--prompt-data", protocol["prompt_data"], "--rollout-seed", "4321",
            "--chat-template-kwargs", json.dumps({"enable_thinking": False}, separators=(",", ":"))]


def assert_inputs_unchanged(protocol):
    inputs = {**protocol["frozen_inputs_sha256"], **protocol["accepted_idle_source_sha256"],
              **protocol["source_sha256"]}
    if (set(protocol["source_sha256"]) != {str(path) for path in FOLDER.glob("*.py")}
            or any(digest(path) != frozen for path, frozen in inputs.items())):
        raise RuntimeError("Frozen E06 stack, CPU prerequisite, input or scratch experiment source changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True)
    parser.add_argument("--expected-host", default=HOST, choices=(HOST,))
    parser.add_argument("--prepared-input-dir", type=Path,
                        default=guard.PREP / "gpu_runs/infra-e05-holdout-hgx05-20261021-01")
    parser.add_argument("--idle-series", type=Path, required=True)
    parser.add_argument("--cpu-pilot", type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != args.expected_host:
        raise RuntimeError("Use authorized host " + HOST)
    if not args.series.startswith("infra-") or not args.series.replace("-", "").isalnum():
        raise ValueError("Invalid series")
    lock = open(guard.PROJECT / ".a-tmp/infra-optimizer-series.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = prepare_protocol(args.prepared_input_dir, args.idle_series, args.cpu_pilot)
    series = guard.PREP / "gpu_runs" / args.series
    series.mkdir(exist_ok=False)
    guard.save(series / "protocol.json", protocol)
    protocol_digest = digest(series / "protocol.json")
    (series / "protocol.sha256").write_text(protocol_digest + "\n")
    guard.save(series / "prepared-input-snapshot.json", read(protocol["prepared_input"]))
    guard.save(series / "idle-comparison-snapshot.json", read(args.idle_series / "comparison.json"))
    guard.save(series / "cpu-pilot-snapshot.json", read(args.cpu_pilot / "result.json"))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    runs, child, monitor = [], None, None
    current_run = None
    try:
        for pair, variant in ORDER:
            if STOP:
                raise RuntimeError("Scratch supervisor stop requested")
            assert_inputs_unchanged(protocol)
            if guard.gpu_pids():
                raise RuntimeError("GPU task active; refusing scratch startup")
            run_id = f"{args.series}-p{pair}-{'ref' if variant == 'inplace-mul' else 'opt'}"
            current_run = series.parent / run_id
            command = command_for(run_id, variant, protocol)
            with (series / (run_id + ".log")).open("w") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                guard.save(series / "state.json", dict(status="running", pid=os.getpid(), child_pid=child.pid,
                           child_pgid=child.pid, run=str(current_run), pair=pair, variant=variant, idle_policy="adaptive",
                           completed=runs, command=command, restore_keepalive=False, time=time.time()))
                started, inspected = time.monotonic(), False
                monitor = None
                while child.poll() is None:
                    if STOP or time.monotonic()-started > 12300:
                        raise RuntimeError("Scratch stop/time guard; stopping only the owned child")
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
                checked = check_run(current_run, variant, protocol)
                guard.save(current_run / "scratch-analysis.json", run_summary(current_run, checked))
                runs.append(dict(pair=pair, variant=variant, idle_policy="adaptive", run=str(current_run)))
                guard.save(series / "runs.json", runs)
                child = None
                if not checked["idle_summary"]["target_met"]:
                    raise RuntimeError("Adaptive idle target not met; no further scratch startups")
        assert_inputs_unchanged(protocol)
        if digest(series / "protocol.json") != protocol_digest:
            raise RuntimeError("Frozen scratch protocol changed during execution")
        result = compare_scratch_pairs(series)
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
