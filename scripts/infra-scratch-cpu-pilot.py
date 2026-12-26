#!/usr/bin/env python3
"""Eight-rank CPU-only shape replay; synthetic operands, never an RL timing claim."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
FOLDER = PROJECT / "slime/alignment_a_preparation/gpu_tools/infra_execution"
REFERENCE = PROJECT / "slime/slime/backends/megatron_utils/stateless_adam.py"
GIB = 1024**3
STEPS, WARMUPS, ROUNDS = 5, 2, 3
ORDER = [("inplace-mul", "scratch"), ("scratch", "inplace-mul"), ("inplace-mul", "scratch")]
CONFIG = dict(lr=1e-6, betas=(.9, .98), eps=1e-8, weight_decay=0.,
              bias_correction=True, adam_w_mode=True, maximize=False, use_decoupled_grad=False)


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layouts_size(layouts):
    total = largest = 0
    for item in layouts:
        shape, stride = item["shape"], item["stride"]
        if (len(shape) != len(stride) or any(not isinstance(v, int) or v < 0 for v in shape + stride)
                or math.prod(shape) != item["numel"]):
            raise ValueError("Invalid recorded tensor layout")
        size = 0 if item["numel"] == 0 else (1 + sum((n - 1) * s for n, s in zip(shape, stride))) * 4
        total += size
        largest = max(largest, size)
    return total, largest


def cgroup_memory():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if "memory" in controllers.split(","):
            base = Path("/sys/fs/cgroup/memory") / relative.lstrip("/")
            return dict(path=str(base), usage=int((base / "memory.usage_in_bytes").read_text()),
                        limit=int((base / "memory.limit_in_bytes").read_text()))
        if not controllers:
            base = Path("/sys/fs/cgroup") / relative.lstrip("/")
            limit = (base / "memory.max").read_text().strip()
            return dict(path=str(base), usage=int((base / "memory.current").read_text()),
                        limit=None if limit == "max" else int(limit))
    return {}


def rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except FileNotFoundError:
        pass
    return 0


def peak_rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0


def worker(rank, layouts, barrier, directory, self_test, config_packet):
    # Both parent and workers configure thread pools before importing torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
    directory = Path(directory)
    try:
        if not self_test and socket.gethostname().split(".")[0] != "ai_hgx_03":
            raise RuntimeError("Wrong worker host")
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        assert not torch.cuda.is_initialized()
        sys.path.insert(0, str(FOLDER))
        import optimizer_inplace
        import optimizer_scratch
        spec = importlib.util.spec_from_file_location("pilot_original_stateless_adam", REFERENCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if config_packet is not None:
            packet = torch.load(config_packet, map_location="cpu", weights_only=False)
            if len(packet["samples"]) != len(layouts):
                raise RuntimeError("Update-gate config count does not match master count")
            for sample in packet["samples"]:
                config = dict(sample["config"])
                config["betas"] = tuple(config["betas"])
                if config != CONFIG:
                    raise RuntimeError("Pilot preset does not match actual homogeneous optimizer configs")
            del packet
        pool = optimizer_scratch.ScratchPool()
        candidates = {"inplace-mul": optimizer_inplace.make_candidate(module.StatelessAdam),
                      "scratch": optimizer_scratch.make_candidate(module.StatelessAdam, pool)}
        params, gradients = [], []
        for item in layouts:
            param = torch.nn.Parameter(torch.empty_strided(item["shape"], item["stride"], dtype=torch.float32))
            # Identity records master layouts. Gradient storage is an explicitly
            # synthetic, matching-layout CPU allocation; no pinned/CUDA allocator.
            grad = torch.empty_strided(item["shape"], item["stride"], dtype=torch.float32)
            if torch._debug_has_internal_overlap(param) != 0 or torch._debug_has_internal_overlap(grad) != 0:
                raise RuntimeError("Recorded layout needs unsupported overlapping storage")
            param.grad = grad
            params.append(param)
            gradients.append(grad)

        def reset():
            gen = torch.Generator().manual_seed(29071 + rank)
            with torch.no_grad():
                for param, grad in zip(params, gradients):
                    param.normal_(0., .5, generator=gen)
                    grad.normal_(0., .05, generator=gen)

        def state_hash():
            digest = hashlib.sha256()
            for index, param in enumerate(params):
                digest.update(index.to_bytes(8, "little"))
                array = param.detach().contiguous().numpy()
                digest.update(memoryview(array).cast("B"))
            return digest.hexdigest()

        rows = []
        for round_id, order in enumerate(ORDER):
            for variant in order:
                reset()
                opts = [candidates[variant]([param], **CONFIG) for param in params]
                # Children persist within this variant's seven sequential updates.
                for step in range(WARMUPS + STEPS):
                    barrier.wait(timeout=1200)
                    started = time.perf_counter()
                    for opt in opts:
                        opt.step()
                    ended = time.perf_counter()
                    barrier.wait(timeout=1200)
                    assert not torch.cuda.is_initialized()
                    row = dict(round=round_id, variant=variant, step=step,
                               warmup=step < WARMUPS, seconds=ended - started,
                               sha256=state_hash(), rss_bytes=rss(os.getpid()),
                               peak_rss_bytes=peak_rss(), pool=pool.snapshot())
                    rows.append(row)
                    with (directory / f"rank-{rank}-steps.jsonl").open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    barrier.wait(timeout=1200)
                del opts
        save(directory / f"rank-{rank}.json", dict(status="complete", pid=os.getpid(), rank=rank,
             num_parameters=len(params), elements=sum(p.numel() for p in params), rows=rows,
             pool=pool.snapshot(), peak_rss_bytes=peak_rss(), cpu_affinity=sorted(os.sched_getaffinity(0)),
             torch_num_threads=torch.get_num_threads(), torch=torch.__version__,
             deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
             fill_uninitialized_memory=torch.utils.deterministic.fill_uninitialized_memory,
             cuda_initialized=torch.cuda.is_initialized()))
    except BaseException as exc:
        save(directory / f"rank-{rank}.json", dict(status="failed", pid=os.getpid(), rank=rank,
             error=str(exc), traceback=traceback.format_exc()))
        barrier.abort()
        raise


def summarize(directory):
    ranks = [json.loads((directory / f"rank-{rank}.json").read_text()) for rank in range(8)]
    if any(row["status"] != "complete" or row["cuda_initialized"] for row in ranks):
        raise RuntimeError("A CPU worker did not complete without CUDA")
    paired = []
    for round_id in range(ROUNDS):
        timings = {variant: [] for variant in ORDER[0]}
        for variant in timings:
            for step in range(WARMUPS, WARMUPS + STEPS):
                rows = [next(x for x in rank["rows"] if x["round"] == round_id
                             and x["variant"] == variant and x["step"] == step) for rank in ranks]
                timings[variant].append(max(x["seconds"] for x in rows))
        for rank in ranks:
            for step in range(WARMUPS + STEPS):
                hashes = [next(x["sha256"] for x in rank["rows"] if x["round"] == round_id
                              and x["variant"] == variant and x["step"] == step) for variant in ORDER[0]]
                if hashes[0] != hashes[1]:
                    raise RuntimeError(f"FP32 bytes differ: rank={rank['rank']} round={round_id} step={step}")
        before, after = (statistics.median(timings[v]) for v in ORDER[0])
        paired.append(dict(round=round_id, max_rank_step_seconds=timings,
                           inplace_median_s=before, scratch_median_s=after, reduction=1 - after / before))
    pools = [rank["pool"] for rank in ranks]
    safe = all(not item["fallbacks"] and item["capacity_bytes"] <= item["max_bytes"] for item in pools)
    reduction = statistics.median(row["reduction"] for row in paired)
    return dict(status="complete", accepted_for_gpu_gate=safe and reduction >= .05,
                all_rank_all_step_fp32_sha256_equal=True, no_fallbacks_or_pool_over_limit=safe,
                median_paired_cpu_reduction=reduction, rounds=paired, pools=pools,
                max_worker_peak_rss_bytes=max(rank["peak_rss_bytes"] for rank in ranks),
                scope="Real identity shape/stride order, synthetic fixed operands; pageable CPU memory; actual training masters/gradients are pinned; NUMA placement, transfers and RL phases are not reproduced")


def cleanup(children):
    # Process objects are exclusively the eight workers created by this parent;
    # no PID discovery, process-group signalling, or unrelated process matching.
    for child in children:
        if child.is_alive():
            child.terminate()
    for child in children:
        child.join(timeout=10)
    for child in children:
        if child.is_alive():
            child.kill()
            child.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-run", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true", help="Tiny synthetic eight-worker orchestration check; permits local host")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Launch with CUDA_VISIBLE_DEVICES='' explicitly")
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
    if not args.self_test and socket.gethostname().split(".")[0] != "ai_hgx_03":
        raise RuntimeError("Full pilot is authorized only on ai_hgx_03")
    if args.self_test and args.identity_run:
        raise ValueError("Self-test accepts no real identity input")
    if not args.self_test and not args.identity_run:
        raise ValueError("--identity-run is required for a full pilot")
    sources = [Path(__file__).resolve(), FOLDER / "optimizer_inplace.py", FOLDER / "optimizer_scratch.py", REFERENCE]
    hashes = {str(path): sha(path) for path in sources}
    input_hashes, shape_hashes, config_hashes = {}, {}, {}
    layouts_by_rank, config_packets = [], []
    if args.self_test:
        for rank in range(8):
            layouts_by_rank.append([dict(shape=[n], stride=[1], numel=n) for n in [17, 1031 + rank, 3073]])
            config_packets.append(None)
    else:
        lock = (PROJECT / ".a-tmp/infra-scratch-cpu-pilot.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.loads((args.identity_run / "state.json").read_text())["status"] != "complete":
            raise RuntimeError("Identity source GPU run has not completed")
        active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        if active:
            raise RuntimeError("GPU compute jobs are still active; wait until the formal stage ends")
        for rank in range(8):
            path = args.identity_run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if len(records) != 1 or records[0]["rank"] != rank:
                raise RuntimeError("Expected exactly one optimizer identity per rank")
            row = records[0]
            layouts = row["cpu_master_layouts"]
            if (len(layouts) != row["cpu_master_tensors"] or sum(x["numel"] for x in layouts) != row["cpu_master_elements"]):
                raise RuntimeError("Identity tensor counts do not reconcile")
            children = sum(x["class_name"].endswith((".StatelessAdam", ".InplaceStatelessAdam")) for x in row["optimizer_objects"])
            if children != len(layouts):
                raise RuntimeError("One-master-per-child assumption does not hold")
            layouts_by_rank.append(layouts)
            input_hashes[str(path.resolve())] = sha(path)
            shape_hashes[str(path.resolve())] = input_hashes[str(path.resolve())]
            packet = args.identity_run / "optimizer-gate" / f"samples-rank-{rank}-rollout-0.pt"
            input_hashes[str(packet.resolve())] = sha(packet)
            config_hashes[str(packet.resolve())] = input_hashes[str(packet.resolve())]
            config_packets.append(str(packet.resolve()))
    sizes = [layouts_size(layouts) for layouts in layouts_by_rank]
    estimate = sum(2 * total + 2 * largest + GIB for total, largest in sizes)
    if estimate > 512 * GIB:
        raise RuntimeError("Estimated CPU allocations exceed the 512 GiB pilot limit")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    protocol = dict(host=socket.gethostname(), pid=os.getpid(), self_test=args.self_test,
                    identity_run=str(args.identity_run), source_sha256=hashes, identity_sha256=input_hashes,
                    shape_source_run=str(args.identity_run.resolve()) if args.identity_run else None,
                    shape_source_sha256=shape_hashes, optimizer_config_source_sha256=config_hashes,
                    order=ORDER, ranks=8, warmup_steps=WARMUPS, formal_steps=STEPS, optimizer_config=CONFIG,
                    omp_threads_per_rank=4, cuda_visible_devices="", estimated_allocation_bytes=estimate,
                    retained_scratch_cap_bytes_per_rank=2 * GIB, own_rss_limit_bytes=512 * GIB,
                    cgroup_usage_limit_bytes=900 * GIB, rank_tensor_counts=[len(x) for x in layouts_by_rank],
                    rank_elements=[sum(x["numel"] for x in layouts) for layouts in layouts_by_rank],
                    shape_order="Recorded cpu_master_layouts list order, one independent optimizer per parameter",
                    optimizer_config_evidence="Each actual gate sample must exactly match the homogeneous pilot preset; sample operands are not used",
                    operands="Synthetic normal FP32 parameters and fixed gradients; ordinary CPU allocations, no pinned/CUDA allocator",
                    memory_placement="Pageable CPU tensors; actual training masters/gradients are pinned. Pinned allocation and NUMA placement are not reproduced",
                    acceptance="All eight ranks / all seven steps / three rounds identical full FP32 SHA256; no scratch fallback or over-limit; median paired max-rank formal-step median reduction >= 5%",
                    scope="CPU-only prerequisite for a future GPU gate; no full RL performance claim", time=time.time())
    save(args.output_dir / "protocol.json", protocol)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(8)
    children = []
    peak_total = peak_cgroup = 0
    started = time.monotonic()
    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        for rank in range(8):
            child = ctx.Process(target=worker, args=(rank, layouts_by_rank[rank], barrier, str(args.output_dir), args.self_test, config_packets[rank]))
            child.start()
            children.append(child)
        save(args.output_dir / "state.json", dict(status="running", parent_pid=os.getpid(), worker_pids=[x.pid for x in children]))
        while any(child.is_alive() for child in children):
            if any(child.exitcode not in (None, 0) for child in children):
                raise RuntimeError("A worker failed; aborting all owned CPU workers")
            current = rss(os.getpid()) + sum(rss(child.pid) for child in children)
            peak_total = max(peak_total, current)
            memory = cgroup_memory()
            peak_cgroup = max(peak_cgroup, memory.get("usage", 0))
            if current > 512 * GIB or (not args.self_test and memory.get("usage", 0) > 900 * GIB):
                raise RuntimeError("CPU pilot memory guard exceeded")
            if time.monotonic() - started > 7200:
                raise RuntimeError("CPU pilot exceeded two-hour limit")
            with (args.output_dir / "memory.jsonl").open("a") as handle:
                handle.write(json.dumps(dict(time=time.time(), own_rss_bytes=current, cgroup=memory)) + "\n")
            time.sleep(1)
        for child in children:
            child.join()
        if any(child.exitcode != 0 for child in children):
            raise RuntimeError("Worker did not exit successfully")
        if any(sha(Path(path)) != value for path, value in {**hashes, **input_hashes}.items()):
            raise RuntimeError("Source or identity changed during CPU pilot")
        result = summarize(args.output_dir)
        result.update(peak_total_own_rss_bytes=peak_total, peak_cgroup_usage_bytes=peak_cgroup,
                      self_test=args.self_test, wall_seconds=time.monotonic() - started,
                      sources_and_identity_unchanged=True,
                      shape_source_run=protocol["shape_source_run"], shape_source_sha256=shape_hashes,
                      optimizer_config_source_sha256=config_hashes, source_sha256=hashes,
                      selected_candidate_sha256=hashes[str(FOLDER / "optimizer_scratch.py")],
                      paired_reductions=[row["reduction"] for row in result["rounds"]],
                      cuda_initialized=False, memory_placement=protocol["memory_placement"])
        result["per_rank"] = []
        for rank in range(8):
            path = args.output_dir / f"rank-{rank}.json"
            raw = json.loads(path.read_text())
            result["per_rank"].append(dict(rank=rank, cpu_master_tensors=raw["num_parameters"],
                cpu_master_elements=raw["elements"], pool=raw["pool"], cuda_initialized=raw["cuda_initialized"],
                torch_num_threads=raw["torch_num_threads"], report=str(path.resolve()), report_sha256=sha(path)))
        # A tiny local check can validate execution and hashes, never qualify a GPU experiment.
        if args.self_test:
            result["accepted_for_gpu_gate"] = False
            result["scope"] = "Tiny synthetic local self-test only; no real model shapes and no performance acceptance"
        result["accepted"] = result["accepted_for_gpu_gate"]
        save(args.output_dir / "result.json", result)
        save(args.output_dir / "state.json", dict(status="complete", accepted_for_gpu_gate=result["accepted_for_gpu_gate"], worker_pids=[x.pid for x in children]))
        print(json.dumps(result), flush=True)
    except BaseException as exc:
        barrier.abort()
        cleanup(children)
        save(args.output_dir / "state.json", dict(status="failed", error=str(exc), owned_workers_stopped=all(not x.is_alive() for x in children), worker_pids=[x.pid for x in children], peak_own_rss_bytes=peak_total))
        raise


if __name__ == "__main__":
    main()
