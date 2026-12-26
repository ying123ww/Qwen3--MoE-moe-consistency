"""Observe the owned run's GPU clocks/power without adding profiler instrumentation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--expected-host", default="ai_hgx_05")
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != args.expected_host:
        raise RuntimeError("Wrong execution host")
    if not (args.run / "state.json").is_file():
        raise RuntimeError("Run state not established")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    source = Path(__file__)
    command = ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu",
               "--format=csv,nounits"]
    (args.run / "gpu-monitor.json").write_text(json.dumps(dict(
        pid=os.getpid(), host=socket.gethostname(), interval_s=10,
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        command=command, scope="External NVML query, no CUDA profiler or synchronization"), indent=2)+"\n")
    started = time.monotonic()
    while not STOP and time.monotonic()-started < 10800:
        state = json.loads((args.run / "state.json").read_text())
        observation = dict(time=time.time(), monotonic_s=time.perf_counter(), status=state["status"])
        try:
            observation["gpu_csv"] = subprocess.check_output(command, text=True, timeout=15)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            observation["error"] = str(exc)
        with (args.run / "gpu-telemetry.jsonl").open("a") as handle:
            handle.write(json.dumps(observation)+"\n")
        if state["status"] in ("complete", "failed"):
            return
        for _ in range(10):
            if STOP:
                return
            time.sleep(1)


if __name__ == "__main__":
    main()
