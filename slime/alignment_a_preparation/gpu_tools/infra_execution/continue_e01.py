"""Wait for the owned E00 gate, independently audit it, then execute E01."""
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
sys.path[:0] = [str(FOLDER.parent / "p13_online"), str(FOLDER.parent)]
import residual_rms_performance as guard
from validate_lifecycle import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-run", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if socket.gethostname() != "ai_hgx_05":
        raise RuntimeError("Use the authorized ai_hgx_05")
    gate = args.gate_run.resolve()
    state_file = guard.PROJECT / ".a-tmp" / (args.run_id + "-sequence.json")
    started = time.monotonic()
    guard.save(state_file, dict(status="waiting-e00", gate=str(gate), pid=os.getpid(), time=time.time()))
    while True:
        state = json.loads((gate / "state.json").read_text())
        if state["status"] == "failed":
            raise RuntimeError("E00 failed; do not submit E01: " + state.get("error", ""))
        if state["status"] == "online-logprob-complete" and (gate / "handover.json").is_file():
            break
        if time.monotonic() - started > 10800:
            raise RuntimeError("E00 wait deadline exceeded")
        time.sleep(10)
    evidence = audit(gate)
    guard.save(gate / "independent-online-lifecycle-validation.json", evidence)
    with open(guard.PROJECT / ".a-tmp/router-tile-performance.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if guard.gpu_pids():
            raise RuntimeError("E00 GPU processes not released; refusing overlap")
    command = [str(guard.PYTHON), "-u", str(FOLDER / "run_baseline.py"),
               "--run-id", args.run_id, "--workload", "w1-eos", "--reward", "random",
               "--iterations", "7", "--warmup", "2"]
    guard.save(state_file, dict(status="e00-passed-e01-starting", gate=str(gate),
                               pid=os.getpid(), command=command, time=time.time()))
    process = subprocess.Popen(command, start_new_session=True)
    guard.save(state_file, dict(status="e01-running", gate=str(gate), pid=os.getpid(),
                               child_pid=process.pid, child_pgid=process.pid, command=command, time=time.time()))
    code = process.wait()
    guard.save(state_file, dict(status="e01-complete" if code == 0 else "e01-failed",
                               pid=os.getpid(), child_pid=process.pid, returncode=code, time=time.time()))
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
