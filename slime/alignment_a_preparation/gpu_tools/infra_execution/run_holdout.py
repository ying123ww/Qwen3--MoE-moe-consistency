"""Run the frozen E05 reference/candidate holdout on the authorized ai_hgx_03 node."""
import argparse
import csv
import fcntl
import hashlib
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
from compare_holdout import DATASET_SHA256, HOST, ORDER, compare_holdout, digest, read, source_candidate, validate_protocol

STOP = False


def interrupted(signum, frame):
    global STOP
    STOP = True


def prepare_protocol(prepared_dir, selection_series):
    """Check holdout provenance and pin the candidate selected before this experiment."""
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
        raise RuntimeError("Holdout preparation does not match the reserved experiment")
    if digest(dataset) != DATASET_SHA256 or len(dataset.read_text().splitlines()) != 64:
        raise RuntimeError("Reserved holdout dataset changed")
    selection = read(selection_series / "comparison.json")
    state = read(selection_series / "state.json")
    if (state.get("status") != "complete" or state.get("accepted") is not True
            or selection.get("accepted") is not True or len(selection.get("pairs", [])) != 3):
        raise RuntimeError("Holdout requires the accepted completed three-pair selection series")
    selected_hashes = {source_candidate(read(Path(pair["candidate"]) / "manifest.json"))
                       for pair in selection["pairs"]}
    selected_hash = digest(FOLDER / "optimizer_inplace.py")
    if selected_hashes != {selected_hash}:
        raise RuntimeError("Candidate was retuned after selection")
    protocol = dict(
        host=HOST, pid=os.getpid(), created_time=time.time(), order=ORDER,
        iterations=10, warmup=5, gate_versions=3, uninstrumented_warmups=2, formal=5,
        workload="w1-eos", reward="diagnostic", rollout_seed=4321,
        chat_template_kwargs={"enable_thinking": False}, prompt_data=str(dataset),
        prompt_data_sha256=DATASET_SHA256, prepared_input=str(prepared_path.resolve()),
        prepared_input_sha256=digest(prepared_path), selection_series=str(selection_series.resolve()),
        selection_comparison_sha256=digest(selection_series / "comparison.json"),
        selected_optimizer_sha256=selected_hash,
        acceptance=dict(all_numerical_gates=True, identical_source_hashes=True,
                        identical_all_iteration_trajectories=True,
                        maximum_candidate_to_reference_median_ratio=1.0),
        source_sha256={str(path): digest(path) for path in (Path(__file__), FOLDER / "compare_holdout.py")},
        restore_keepalive=False,
        scope="Reserved 64 disjoint DAPO prompts (32 short/32 medium); 40 used over 10 rollouts, two seeded responses each; natural EOS with thinking disabled, max response128/context512; no retuning or learning-quality claim")
    validate_protocol(protocol)
    return protocol


def command_for(run_id, variant, protocol):
    return [sys.executable, "-u", str(FOLDER / "run_baseline.py"), "--run-id", run_id,
            "--expected-host", HOST, "--optimizer-variant", variant,
            "--gate-versions", "3", "--iterations", "10", "--warmup", "5",
            "--workload", "w1-eos", "--reward", "diagnostic",
            "--prompt-data", protocol["prompt_data"], "--rollout-seed", "4321",
            "--chat-template-kwargs", json.dumps({"enable_thinking": False}, separators=(",", ":"))]


def stop_owned_child(child):
    """Give baseline its own cleanup path; fallback only touches its verified descendants."""
    if child is None or child.poll() is not None:
        return
    child.terminate()
    deadline = time.monotonic() + 180
    while child.poll() is None and time.monotonic() < deadline:
        time.sleep(1)
    if child.poll() is not None:
        return
    import psutil
    try:
        root = psutil.Process(child.pid)
        descendants = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for proc in reversed(descendants):
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(descendants, timeout=30)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    child.kill()
    child.wait(timeout=30)


def stop_monitor(monitor):
    if monitor is None:
        return
    try:
        monitor.wait(timeout=25)
    except subprocess.TimeoutExpired:
        monitor.terminate()
        try:
            monitor.wait(timeout=20)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait(timeout=10)


def assert_inputs_unchanged(protocol):
    inputs = {protocol["prompt_data"]: protocol["prompt_data_sha256"],
              protocol["prepared_input"]: protocol["prepared_input_sha256"],
              str(Path(protocol["selection_series"]) / "comparison.json"): protocol["selection_comparison_sha256"],
              str(FOLDER / "optimizer_inplace.py"): protocol["selected_optimizer_sha256"],
              **protocol["source_sha256"]}
    if any(digest(path) != frozen for path, frozen in inputs.items()):
        raise RuntimeError("Frozen holdout input, protocol code or selected candidate changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True)
    parser.add_argument("--expected-host", default=HOST, choices=(HOST,))
    parser.add_argument("--prepared-input-dir", type=Path, default=guard.PREP / "gpu_runs/infra-e05-holdout-hgx05-20261021-01")
    parser.add_argument("--selection-series", type=Path, default=guard.PREP / "gpu_runs/infra-e03-pairs-hgx05-20261021-01")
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
        for variant in ORDER:
            if STOP:
                raise RuntimeError("Holdout supervisor stop requested")
            assert_inputs_unchanged(protocol)
            if guard.gpu_pids():
                raise RuntimeError("GPU task active; refusing holdout startup")
            run_id = f"{args.series}-{'ref' if variant == 'reference' else 'opt'}"
            current_run = series.parent / run_id
            command = command_for(run_id, variant, protocol)
            with (series / (run_id + ".log")).open("w") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                guard.save(series / "state.json", dict(status="running", pid=os.getpid(), child_pid=child.pid,
                           child_pgid=child.pid, run=str(current_run), variant=variant,
                           completed=runs, command=command, restore_keepalive=False, time=time.time()))
                started, inspected = time.monotonic(), False
                monitor = None
                while child.poll() is None:
                    if STOP or time.monotonic()-started > 12300:
                        raise RuntimeError("Holdout stop/time guard; stopping only the owned child")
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
                    raise RuntimeError(f"{run_id} failed with code {child.returncode}; holdout stopped")
                if not inspected:
                    raise RuntimeError("Missing static runtime/input environment audit")
                audit = read(current_run / "environment-and-source-audit.json")
                if audit["input_identities"]["--prompt-data"]["sha256"] != DATASET_SHA256:
                    raise RuntimeError("Environment audit input differs from reserved holdout")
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
                runs.append(dict(variant=variant, run=str(current_run)))
                guard.save(series / "runs.json", runs)
                child = None
        assert_inputs_unchanged(protocol)
        if digest(series / "protocol.json") != protocol_digest:
            raise RuntimeError("Frozen protocol changed during holdout")
        result = compare_holdout(series)
        guard.save(series / "comparison.json", result)
        guard.save(series / "state.json", dict(status="complete", pid=os.getpid(), completed=runs,
                   accepted=result["accepted"], restore_keepalive=False, remaining_gpu_pids=guard.gpu_pids(), time=time.time()))
        print(json.dumps(result), flush=True)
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
