"""Owned, bounded E01 online run using the P12 winner and P13 startup safeguards."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time


FOLDER = Path(__file__).resolve().parent
TOOLS = FOLDER.parent
P13 = TOOLS / "p13_online"
sys.path[:0] = [str(P13), str(TOOLS)]
import residual_rms_performance as guard
from prepare_online_config import options, prepare
from resource_preflight import GIB, snapshot, validate


def summarize(run, warmup):
    rows = [json.loads(x) for x in (run / "iterations.jsonl").read_text().splitlines()]
    work = {x["rollout_id"]: x for x in
            map(json.loads, (run / "metrics/workload.jsonl").read_text().splitlines())}
    if len(rows) <= warmup or len(work) != len(rows):
        raise RuntimeError("Iteration/workload evidence incomplete")
    formal = rows[warmup:]
    phase_names = set(formal[0]["phases_s"])
    if any(set(x["phases_s"]) != phase_names for x in formal):
        raise RuntimeError("Inconsistent timer phases")
    if any(abs(sum(x["phases_s"].values()) - x["total_s"]) > 1e-5 for x in rows):
        raise RuntimeError("Driver phases do not partition wall time")
    seconds = sum(x["total_s"] for x in formal)
    tokens = sum(work[x["rollout_id"]]["response_tokens"] for x in formal)
    output = dict(
        complete=True, iterations=len(rows), warmup_iterations=warmup,
        formal_iterations=len(formal), median_iteration_s=statistics.median(x["total_s"] for x in formal),
        formal_wall_s=seconds, allocated_gpu_seconds=8*seconds,
        output_tokens=tokens, output_tokens_per_allocated_gpu_second=tokens/(8*seconds),
        phases={name: dict(median_s=statistics.median(x["phases_s"][name] for x in formal),
                          fraction_of_formal_wall=sum(x["phases_s"][name] for x in formal)/seconds)
                for name in sorted(phase_names)},
        scope="Formal online actor-only window; lightweight host markers; no profiler, recapture probes, shadow optimizer or debug tensor dumps in formal window",
        limitations="One independent startup; sampled request order and natural trajectories retained; task learning not established")
    return output


def stop_owned_head(head):
    import psutil
    try:
        root = psutil.Process(head.pid)
    except psutil.NoSuchProcess:
        return
    children = root.children(recursive=True)
    for proc in reversed(children):
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    root.terminate()
    _, alive = psutil.wait_procs(children + [root], timeout=30)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--expected-host", default="ai_hgx_05")
    parser.add_argument("--workload", choices=("w0-fixed", "w1-eos"), default="w1-eos")
    parser.add_argument("--reward", choices=("random", "dapo", "diagnostic"), default="random")
    parser.add_argument("--optimizer-variant", choices=("reference", "inplace-mul", "scratch"), default="reference")
    parser.add_argument("--idle-policy", choices=("reference", "adaptive"), default="reference")
    parser.add_argument("--gate-versions", type=int, choices=(0, 3), default=0)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--profile-training", action="store_true")
    parser.add_argument("--prompt-data", type=Path)
    parser.add_argument("--rollout-seed", type=int, default=1234)
    parser.add_argument("--chat-template-kwargs", type=json.loads)
    args = parser.parse_args()
    if args.chat_template_kwargs is not None and not isinstance(args.chat_template_kwargs, dict):
        raise ValueError("Chat template kwargs must be a JSON object")
    if args.prompt_data is not None:
        args.prompt_data = args.prompt_data.resolve(strict=True)
        if not args.prompt_data.is_file():
            raise ValueError("Prompt data must be a file")
    if socket.gethostname().split(".")[0] != args.expected_host:
        raise RuntimeError("Wrong execution host")
    if not args.run_id.startswith("infra-") or not args.run_id.replace("-", "").isalnum():
        raise ValueError("Use an infra- prefixed alphanumeric run id")
    if not 0 < args.warmup < args.iterations:
        raise ValueError("Require warmup and formal iterations")
    if args.gate_versions and args.warmup < args.gate_versions + 2:
        raise ValueError("Require three gate versions plus two uninstrumented warmups")
    if args.optimizer_variant != "reference" and not args.gate_versions:
        raise ValueError("Candidate requires actual-update and target-logprob gates")
    run = guard.PREP / "gpu_runs" / args.run_id
    run.mkdir(exist_ok=False)
    lock = open(guard.PROJECT / ".a-tmp/router-tile-performance.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, guard.interrupted)
    signal.signal(signal.SIGINT, guard.interrupted)
    head = client = None
    submitted = False
    other_active = False
    hashes = {}
    try:
        if guard.gpu_pids():
            raise RuntimeError("Other GPU task active")
        resources = snapshot(str(guard.PROJECT / ".a-tmp"))
        validate(resources, 512, 20)
        groups = [Path(x["path"]) for x in resources["cgroups"]
                  if Path(x["path"]).name.startswith("job_") and "memory" in x["path"]]
        if len(groups) != 1:
            raise RuntimeError("Allocation memory cgroup missing")
        memory_file = groups[0] / "memory.usage_in_bytes"
        guard.p2p_preflight(run)
        env = guard.environment(run)
        short_tmp = tempfile.mkdtemp(prefix="infra_", dir="/tmp")
        env.update({key: short_tmp for key in ("TMPDIR", "TMP", "TEMP")})
        env["PYTHONPATH"] = ":".join([str(FOLDER), str(P13), str(TOOLS), env.get("PYTHONPATH", "")])
        env.update(
            SLIME_P13_SERIAL_CHECKPOINT_READ="1",
            SLIME_P13_CHECKPOINT_LOCK=str(Path(short_tmp) / "checkpoint-reader.lock"),
            SLIME_P13_FULL_BOOTSTRAP="1", SLIME_P13_RUN_DIR=str(run),
            SLIME_INFRA_RUN_DIR=str(run), SLIME_INFRA_WORKLOAD=args.workload,
            SLIME_INFRA_WARMUP=str(args.warmup), SLIME_INFRA_ITERATIONS=str(args.iterations),
            SLIME_INFRA_OPTIMIZER_VARIANT=args.optimizer_variant,
            SLIME_ABORT_IDLE_POLICY=args.idle_policy,
            SLIME_INFRA_REWARD=args.reward,
            SLIME_INFRA_GATE_VERSIONS=str(args.gate_versions),
            SLIME_RL_ITERATION_TIMING_FILE=str(run / "iterations.jsonl"),
            SGLANG_MEMORY_SAVER_CUDA_GRAPH="0",
            SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT="0",
            SLIME_QWEN3_RESIDUAL_RMS_MODE="candidate", SLIME_QWEN3_RESIDUAL_RMS_CUDA_GRAPH="1",
            SLIME_QWEN3_RESIDUAL_RMS_AUDIT="0", SLIME_QWEN3_ROUTER_TILE_MODE="off",
            SLIME_QWEN3_ROUTER_TILE_AUDIT="0", ENABLE_ROUTING_REPLAY="0",
            OPEN_TRAINING_INT4_FAKE_QAT_FLAG="0", OMP_NUM_THREADS="4",
            PYTHONUNBUFFERED="1", CUDA_DEVICE_MAX_CONNECTIONS="1",
            CUDA_LAUNCH_BLOCKING="0",
            CUBLAS_WORKSPACE_CONFIG=":4096:8", NVTE_ALLOW_NONDETERMINISTIC_ALGO="0",
            TE_DISABLE_FA3="TRUE", TORCH_COMPILE_DISABLE="1", LC_ALL="C", LANG="C")
        import yaml
        original = yaml.safe_load((guard.PREP / "source_snapshots/v89_runtime_env.yaml.txt").read_text())["env_vars"]
        for key, value in original.items():
            if key.startswith(("MEGATRON_", "SLIME_LAYERWISE_", "SGLANG_TENSOR_DUMP_")):
                env[key] = str(value)
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env[key] = ""
            os.environ[key] = ""
        env["NO_PROXY"] = env["no_proxy"] = "*"
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
        nccl = guard.ENVROOT / "lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
        env["SGLANG_NCCL_SO_PATH"] = str(nccl)
        env["LD_LIBRARY_PATH"] = str(nccl.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
        if args.profile_training:
            env.update(SLIME_P1_PROFILE_DIR=str(run / "profiles"),
                       SLIME_P1_PROFILE_ROLLOUT=str(args.warmup), SLIME_P1_PROFILE_STAGES="train")
        prepared = prepare(run, "dense-qk-router")
        opts = options(prepared["argv"])
        env["SLIME_ABORT_EXPECTED_DP_SIZE"] = str(int(opts["--sglang-dp-size"][0]))
        hooks = [x for x in prepared["requested_forward_hooks"] if x["name"] != "p13-lifecycle"]
        opts["--sglang-forward-hooks"] = [json.dumps(hooks)]
        opts.update({
            "--num-rollout": [str(args.iterations)], "--rm-type": ["random" if args.reward == "diagnostic" else args.reward],
            "--rollout-seed": [str(args.rollout_seed)],
            "--custom-megatron-before-train-step-hook-path": ["runtime_metrics.before_train_step"],
            "--custom-generate-function-path": ["runtime_metrics.generate"],
            "--custom-rollout-log-function-path": ["runtime_metrics.log_workload"],
        })
        if args.prompt_data is not None:
            opts["--prompt-data"] = [str(args.prompt_data)]
        if args.chat_template_kwargs is not None:
            opts["--apply-chat-template-kwargs"] = [json.dumps(args.chat_template_kwargs, sort_keys=True)]
        prompt_data = Path(opts["--prompt-data"][0]).resolve(strict=True)
        prompt_sha256 = hashlib.sha256(prompt_data.read_bytes()).hexdigest()
        template_kwargs = json.loads(opts.get("--apply-chat-template-kwargs", ["{}"])[0])
        for key in ("--custom-rm-path", "--save-debug-rollout-data", "--save-debug-train-data"):
            opts.pop(key, None)
        if args.reward == "diagnostic":
            opts["--custom-rm-path"] = ["reward_hooks.alternating_reward"]
        if args.gate_versions:
            opts["--save-debug-rollout-data"] = [str(run / "rollout/{rollout_id}.pt")]
            opts["--save-debug-train-data"] = [str(run / "train/{rollout_id}.pt")]
        argv = prepared["argv"][:2]
        for key, values in opts.items():
            argv.extend([key, *values])
        source_paths = list(FOLDER.glob("*.py")) + list(P13.glob("*.py")) + list(TOOLS.glob("*.py"))
        source_paths.extend(guard.PROJECT / x for x in (
            "slime/train.py", "slime/slime/utils/rl_iteration_timer.py",
            "slime/slime/backends/megatron_utils/actor.py", "slime/slime/backends/megatron_utils/model.py",
            "slime/slime/backends/megatron_utils/stateless_adam.py"))
        roots = [Path(x) for x in env["PYTHONPATH"].split(":") if x]
        for relative in (
            "sglang/srt/models/qwen3_moe.py", "sglang/srt/models/qwen3_router_tile.py",
            "sglang/srt/layers/sampler.py", "sglang/srt/batch_invariant_ops/batch_invariant_ops.py",
            "sglang/srt/batch_invariant_ops/fused_rmsnorm_candidate.py",
            "megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py",
            "megatron/core/optimizer/optimizer.py", "megatron/core/optimizer/distrib_optimizer.py",
            "slime/backends/megatron_utils/loss.py", "slime/backends/megatron_utils/alignment/qwen3.py",
            "slime/backends/sglang_utils/server_control.py", "slime/rollout/sglang_rollout.py",
            "slime/utils/http_utils.py", "sglang/srt/entrypoints/v1_loads.py",
            "sglang/srt/managers/load_snapshot.py", "sglang/srt/managers/tokenizer_control_mixin.py",
            "sglang/srt/managers/scheduler_components/load_inquirer.py", "sglang/srt/managers/scheduler.py",
        ):
            found = next((root / relative for root in roots if (root / relative).is_file()), None)
            if found is None:
                raise RuntimeError("Runtime numerical source missing: " + relative)
            source_paths.append(found)
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
        snapshots = run / "source-snapshots"
        snapshots.mkdir()
        archived_sources = {}
        for name, digest in hashes.items():
            content = Path(name).read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise RuntimeError("Source changed while archiving: " + name)
            destination = snapshots / (digest + "-" + Path(name).name)
            destination.write_bytes(content)
            archived_sources[name] = str(destination)
        safe_keys = {"PATH", "PYTHONPATH", "CUDA_HOME", "CUDACXX", "CPATH", "LD_LIBRARY_PATH", "CUDNN_HOME",
                     "TMPDIR", "TMP", "TEMP", "TVM_FFI_CACHE_DIR", "TRITON_CACHE_DIR",
                     "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME", "HF_HUB_OFFLINE",
                     "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS", "PYTHONUNBUFFERED", "PYTHONFAULTHANDLER", "CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_LAUNCH_BLOCKING",
                     "CUBLAS_WORKSPACE_CONFIG", "NVTE_ALLOW_NONDETERMINISTIC_ALGO", "TE_DISABLE_FA3",
                     "TORCH_COMPILE_DISABLE", "NO_PROXY", "no_proxy", "LC_ALL", "LANG",
                     "ENABLE_ROUTING_REPLAY", "OPEN_TRAINING_INT4_FAKE_QAT_FLAG"}
        runtime_env = {k: str(v) for k, v in env.items()
                       if k in safe_keys or k.startswith(("SLIME_", "SGLANG_", "MEGATRON_", "NCCL_"))}
        guard.save(run / "argv.json", argv)
        guard.save(run / "runtime_env.json", dict(env_vars=runtime_env))
        guard.save(run / "resources.json", resources)
        guard.save(run / "manifest.json", dict(
            host=socket.gethostname(), driver_pid=os.getpid(), driver_pgid=os.getpgrp(),
            workload=args.workload, reward=args.reward, warmup=args.warmup,
            optimizer_variant=args.optimizer_variant, gate_versions=args.gate_versions,
            idle_policy=args.idle_policy,
            prompt_data=str(prompt_data), prompt_data_sha256=prompt_sha256,
            rollout_seed=args.rollout_seed, chat_template_kwargs=template_kwargs,
            iterations=args.iterations, variant="dense-qk-router", source_sha256=hashes,
            source_snapshots=archived_sources,
            profiled=args.profile_training, restore_keepalive=False,
            scope="Recorded DAPO prompt dataset/template/seed, 4 prompts x 2 responses, max response128/context512; short-horizon proxy, not production learning",
            numerical_reference=("This run: full actual CPU-master updates, independent saved-sample replay and v0/v1/v2 target-logprob bit gates"
                                 if args.gate_versions else "Separate E00 real-update bit gate"),
            formal_instrumentation="Host markers; no shadow updates, debug tensor dumps or invasive P13 recapture probes"))
        ports = (6393, 8271)
        for port in ports:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        ray_dir = tempfile.mkdtemp(prefix="ray_infra_", dir="/tmp")
        command = [str(guard.ENVROOT / "bin/ray"), "start", "--head", "--block",
                   "--node-ip-address", "127.0.0.1", "--port", str(ports[0]),
                   "--dashboard-host", "127.0.0.1", "--dashboard-port", str(ports[1]),
                   "--num-gpus", "8", "--num-cpus", str(resources["ray_cpus"]),
                   "--object-store-memory", str(4*GIB), "--disable-usage-stats", "--temp-dir", ray_dir]
        with (run / "ray-head.log").open("w") as log:
            head = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        guard.save(run / "ray-head.json", dict(pid=head.pid, pgid=head.pid, command=command))
        from ray.job_submission import JobSubmissionClient

        class BoundedClient(JobSubmissionClient):
            def _do_request(self, method, endpoint, **kwargs):
                kwargs.setdefault("timeout", (5, 15))
                return super()._do_request(method, endpoint, **kwargs)

        deadline = time.monotonic()+180
        while True:
            if head.poll() is not None:
                raise RuntimeError("Owned Ray head exited")
            try:
                client = BoundedClient("http://127.0.0.1:"+str(ports[1]))
                client.list_jobs()
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise
                time.sleep(2)
        job_id = client.submit_job(entrypoint=shlex.join(argv), submission_id=run.name,
                                   runtime_env={"env_vars": runtime_env})
        submitted = True
        guard.save(run / "submission.json", dict(job_id=job_id, address="http://127.0.0.1:"+str(ports[1])))
        started = time.monotonic()
        last_logs = 0
        while True:
            status = str(client.get_job_status(job_id))
            usage = int(memory_file.read_text())
            state = dict(status=status, pid=os.getpid(), head_pid=head.pid,
                         elapsed_s=time.monotonic()-started, memory_usage_bytes=usage, time=time.time())
            guard.save(run / "state.json", state)
            with (run / "memory-observations.jsonl").open("a") as handle:
                handle.write(json.dumps(state)+"\n")
            if time.monotonic()-last_logs > 20:
                (run / "job.log").write_text(client.get_job_logs(job_id))
                last_logs = time.monotonic()
            if usage > 900*GIB or guard.STOP or time.monotonic()-started > 10800:
                client.stop_job(job_id)
                raise RuntimeError("Owned job stopped by memory/stop/time guard")
            if status.endswith("SUCCEEDED"):
                break
            if status.endswith(("FAILED", "STOPPED")):
                raise RuntimeError("Online baseline "+status)
            time.sleep(5)
        (run / "job.log").write_text(client.get_job_logs(job_id))
        result = summarize(run, args.warmup)
        runtime = [json.loads(x.read_text()) for x in (run / "graph-evidence").glob("runtime-formal-rank-*.json")]
        if {x["rank"] for x in runtime} != set(range(8)):
            raise RuntimeError("Missing eight-rank formal replay evidence")
        if any(x["counts"].get("eager_decode", 0) or not x["counts"].get("full_replays", 0) for x in runtime):
            raise RuntimeError("Formal pure decode graph replay/fallback gate failed")
        result["native_graph_evidence"] = runtime
        if len([x for x in (run / "metrics").glob("optimizer-identity-rank-*.jsonl")]) != 8:
            raise RuntimeError("Missing optimizer identities from eight ranks")
        if args.gate_versions:
            from validate_candidate import validate_candidate
            result["candidate_gates"] = validate_candidate(run)
        if not all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()):
            raise RuntimeError("Source changed during baseline")
        if hashlib.sha256(prompt_data.read_bytes()).hexdigest() != prompt_sha256:
            raise RuntimeError("Prompt data changed during baseline")
        guard.save(run / "results.json", result)
        guard.save(run / "state.json", dict(status="complete", pid=os.getpid(), time=time.time()))
        print(json.dumps(result), flush=True)
    except BaseException as exc:
        if client is not None and submitted:
            try:
                (run / "job.log").write_text(client.get_job_logs(run.name))
            except Exception:
                pass
        guard.save(run / "state.json", dict(status="failed", error=str(exc), pid=os.getpid(), time=time.time()))
        raise
    finally:
        if client is not None and submitted:
            try:
                active = [x for x in client.list_jobs() if str(x.status).endswith(("RUNNING", "PENDING"))]
                other_active = any(x.submission_id != run.name for x in active)
                if any(x.submission_id == run.name for x in active):
                    client.stop_job(run.name)
            except Exception:
                pass
        if head is not None and not other_active:
            stop_owned_head(head)
        guard.save(run / "handover.json", dict(remaining_gpu_pids=guard.gpu_pids(),
                                               other_active_jobs=other_active, restore_keepalive=False))


if __name__ == "__main__":
    main()
