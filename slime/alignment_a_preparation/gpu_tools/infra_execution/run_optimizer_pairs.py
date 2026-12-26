"""Three independent paired startups, predeclared order/acceptance and safe cleanup."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

FOLDER = Path(__file__).resolve().parent
sys.path[:0] = [str(FOLDER), str(FOLDER.parent)]
import residual_rms_performance as guard
from analyze_baseline import analyze
from compare_optimizer_pairs import compare_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True)
    args = parser.parse_args()
    if socket.gethostname() != "ai_hgx_05":
        raise RuntimeError("Use authorized host ai_hgx_05")
    if not args.series.startswith("infra-") or not args.series.replace("-", "").isalnum():
        raise ValueError("Invalid series")
    lock = open(guard.PROJECT / ".a-tmp/infra-optimizer-series.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    series = guard.PREP / "gpu_runs" / args.series
    series.mkdir(exist_ok=False)
    order = [(1, "reference"), (1, "inplace-mul"), (2, "inplace-mul"),
             (2, "reference"), (3, "reference"), (3, "inplace-mul")]
    protocol = dict(host=socket.gethostname(), pid=os.getpid(), order=order,
                    iterations=10, gate_versions=3, uninstrumented_warmups=2, formal=5,
                    workload="w0-fixed", reward="diagnostic", seed=1234,
                    acceptance=dict(minimum_median_paired_wall_reduction=0.02,
                                    every_pair_must_improve=True, identical_all_iteration_trajectories=True),
                    scope="Short controlled proxy; independent startups; AB/BA/AB; no production-learning claim",
                    restore_keepalive=False)
    guard.save(series / "protocol.json", protocol)
    runs = []
    try:
        for pair, variant in order:
            run_id = f"{args.series}-p{pair}-{'ref' if variant == 'reference' else 'opt'}"
            run = series.parent / run_id
            command = [sys.executable, "-u", str(FOLDER / "run_baseline.py"), "--run-id", run_id,
                       "--optimizer-variant", variant, "--gate-versions", "3", "--iterations", "10",
                       "--warmup", "5", "--workload", "w0-fixed", "--reward", "diagnostic"]
            with (series / (run_id + ".log")).open("w") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                guard.save(series / "state.json", dict(status="running", pid=os.getpid(), child_pid=child.pid,
                                                       child_pgid=child.pid, run=str(run), pair=pair, variant=variant,
                                                       completed=runs, command=command, time=time.time()))
                monitor = None
                while child.poll() is None:
                    if monitor is None and (run / "state.json").is_file():
                        monitor = subprocess.Popen([sys.executable, str(FOLDER / "monitor_gpu.py"), "--run", str(run)],
                                                   stdout=log, stderr=subprocess.STDOUT)
                    time.sleep(5)
                if monitor is not None:
                    try:
                        monitor.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        monitor.terminate()
                        monitor.wait(timeout=20)
            if child.returncode:
                raise RuntimeError(f"{run_id} failed with code {child.returncode}; series stopped")
            if guard.gpu_pids():
                raise RuntimeError("Owned run failed GPU release; refusing next startup")
            report, rows = analyze(run)
            guard.save(run / "baseline-analysis.json", report)
            runs.append(dict(pair=pair, variant=variant, run=str(run)))
        guard.save(series / "runs.json", runs)
        result = compare_pairs(series)
        guard.save(series / "comparison.json", result)
        guard.save(series / "state.json", dict(status="complete", pid=os.getpid(), completed=runs,
                                               accepted=result["accepted"], restore_keepalive=False, time=time.time()))
        print(json.dumps(result), flush=True)
    except BaseException as exc:
        guard.save(series / "state.json", dict(status="failed", pid=os.getpid(), error=str(exc),
                                               completed=runs, restore_keepalive=False, time=time.time()))
        raise


if __name__ == "__main__":
    main()
