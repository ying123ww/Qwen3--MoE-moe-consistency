"""Low-overhead host intervals; deliberately adds no CUDA synchronization."""
from contextlib import contextmanager
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import struct
import time


_EVENTS = []
_REQUESTS = []
_ROLLOUT_ID = -1


def graph_control(action):
    from urllib.request import build_opener, ProxyHandler, Request
    from full_graph_ab_control import KEY, encode
    run = Path(os.environ["SLIME_INFRA_RUN_DIR"])
    endpoint = json.loads((run / "bootstrap/server-endpoint.json").read_text())
    host = endpoint["host"]
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = "["+host+"]"
    request = Request(f"http://{host}:{endpoint['port']}/set_internal_state",
                      data=json.dumps(dict(server_args={KEY: encode(action, "formal")})).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with build_opener(ProxyHandler({})).open(request, timeout=120) as response:
        values = json.loads(response.read())
    if not isinstance(values, list) or not values or not all(values):
        raise RuntimeError("Graph audit broadcast not acknowledged by all workers")


def install_iteration_timer(module):
    cls = module.RLIterationTimer
    original_start, original_finish = cls.start, cls.finish

    def start(self, rollout_id):
        if int(rollout_id) == int(os.environ["SLIME_INFRA_WARMUP"]):
            graph_control("reset")
        return original_start(self, rollout_id)

    def finish(self):
        result = original_finish(self)
        if self.rollout_id == int(os.environ["SLIME_INFRA_ITERATIONS"])-1:
            graph_control("flush")
        return result

    cls.start, cls.finish = start, finish


def emit(filename, value):
    directory = Path(os.environ["SLIME_INFRA_RUN_DIR"]) / "metrics"
    directory.mkdir(exist_ok=True)
    with (directory / filename).open("a") as handle:
        handle.write(json.dumps(value, allow_nan=False) + "\n")


def rank_id():
    import torch.distributed as dist
    return dist.get_rank() if dist.is_initialized() else -1


def install_spans(module):
    original = module.span

    @contextmanager
    def measured(name):
        started = time.perf_counter()
        try:
            with original(name):
                yield
        finally:
            ended = time.perf_counter()
            _EVENTS.append(dict(name=name, start_s=started, end_s=ended,
                                wall_s=ended - started, rollout_id=_ROLLOUT_ID))

    module.span = measured


def install_actor(module):
    cls = module.MegatronTrainRayActor

    def wrap(name, original):
        @functools.wraps(original)
        def measured(self, *args, **kwargs):
            global _ROLLOUT_ID
            if name == "train":
                _ROLLOUT_ID = int(kwargs.get("rollout_id", args[0] if args else -1))
                gate_versions = int(os.environ.get("SLIME_INFRA_GATE_VERSIONS", "0"))
                if gate_versions:
                    self.args.save_debug_train_data = (
                        str(Path(os.environ["SLIME_INFRA_RUN_DIR"]) / "train/{rollout_id}.pt")
                        if _ROLLOUT_ID < gate_versions else None)
            started = time.perf_counter()
            succeeded = False
            try:
                result = original(self, *args, **kwargs)
                succeeded = True
                return result
            finally:
                ended = time.perf_counter()
                rank = int(getattr(getattr(self, "args", None), "rank", rank_id()))
                emit(f"actor-rank-{rank}.jsonl", dict(
                    method=name, rank=rank, rollout_id=_ROLLOUT_ID,
                    start_s=started, end_s=ended, wall_s=ended-started,
                    succeeded=succeeded, spans=list(_EVENTS),
                    scope="Host wall intervals; no extra CUDA sync; nested spans are not additive"))
                _EVENTS.clear()
                if name == "train" and os.environ.get("SLIME_INFRA_OPTIMIZER_VARIANT") == "scratch":
                    from optimizer_scratch import SHARED_POOL
                    emit(f"scratch-rank-{rank}.jsonl", dict(
                        rank=rank, rollout_id=_ROLLOUT_ID, **SHARED_POOL.snapshot()))
        return measured

    for name in ("init", "train", "update_weights", "clear_memory"):
        original = getattr(cls, name)
        setattr(cls, name, wrap(name, original))


def optimizer_identities(optimizer):
    pending, seen, identities = [optimizer], set(), []
    while pending:
        obj = pending.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            source = inspect.getsourcefile(type(obj))
        except TypeError:
            source = None
        identities.append(dict(
            class_name=type(obj).__module__ + "." + type(obj).__name__, source=source,
            source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest()
            if source and Path(source).is_file() else None))
        # ChainedOptimizer.optimizer is an asserting convenience property when
        # it contains multiple children; traverse its actual children instead.
        chained = getattr(obj, "chained_optimizers", None)
        keys = ("gpu_optimizer",) if chained is not None else ("optimizer", "gpu_optimizer")
        for key in keys:
            pending.append(getattr(obj, key, None))
        for key in ("chained_optimizers", "sub_optimizers", "cpu_optimizers"):
            pending.extend(getattr(obj, key, []) or [])
    return identities


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    from slime.backends.megatron_utils.alignment.qwen3 import enable_qwen3_moe_alignment_before_train_step
    enable_qwen3_moe_alignment_before_train_step(
        args, rollout_id, step_id, model, optimizer, opt_param_scheduler)
    from optimizer_gate import configure
    configure(optimizer, rollout_id, rank_id(), emit)
    if getattr(optimizer, "_infra_identity_saved", False):
        return
    from training_update_hooks import cpu_master_tensors
    import torch
    masters = cpu_master_tensors(optimizer)
    identities = optimizer_identities(optimizer)
    emit(f"optimizer-identity-rank-{rank_id()}.jsonl", dict(
        rank=rank_id(), rollout_id=rollout_id, optimizer_objects=identities,
        pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_num_threads=torch.get_num_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        fill_uninitialized_memory=torch.utils.deterministic.fill_uninitialized_memory,
        cpu_master_tensors=len(masters), cpu_master_elements=sum(x.numel() for x in masters),
        cpu_master_layouts=[dict(shape=list(x.shape), stride=list(x.stride()), numel=x.numel()) for x in masters],
        pinned_cpu_master_tensors=sum(int(x.is_pinned()) for x in masters),
        stateless_adam=bool(getattr(args, "use_stateless_adam", False)),
        reset_optimizer_states=bool(getattr(args, "reset_optimizer_states", False))))
    optimizer._infra_identity_saved = True


async def generate(args, sample, sampling_params):
    from slime.rollout.sglang_rollout import generate as original
    started = time.perf_counter()
    params = dict(sampling_params)
    if os.environ.get("SLIME_INFRA_WORKLOAD") == "w0-fixed":
        params["ignore_eos"] = True
    result = await original(args, sample, params)
    ended = time.perf_counter()
    _REQUESTS.append(dict(sample_index=sample.index, start_s=started, end_s=ended,
                          wall_s=ended-started, response_length=result.response_length,
                          sampling_seed=sampling_params.get("sampling_seed"),
                          status=getattr(result.status, "name", str(result.status))))
    return result


def log_workload(rollout_id, args, samples, extra_metrics, rollout_time):
    flat = [x for group in samples for x in group] if samples and isinstance(samples[0], list) else samples
    if len(flat) != args.rollout_batch_size * args.n_samples_per_prompt:
        raise RuntimeError("Incomplete rollout workload")
    for sample in flat:
        if len(sample.rollout_log_probs) != sample.response_length:
            raise RuntimeError("Incomplete rollout logprobs")
        if not all(math.isfinite(float(x)) for x in sample.rollout_log_probs):
            raise RuntimeError("Nonfinite rollout logprobs")
    prompts = [list(map(int, x.tokens[:-x.response_length])) if x.response_length else list(map(int, x.tokens)) for x in flat]
    row = dict(
        rollout_id=rollout_id, samples=len(flat),
        response_tokens=sum(x.response_length for x in flat),
        training_input_tokens=sum(len(x.tokens) for x in flat),
        response_lengths=[x.response_length for x in flat],
        rewards=[x.reward for x in flat],
        trajectory=[dict(index=int(x.index),
                         token_sha256=hashlib.sha256(json.dumps(list(map(int, x.tokens))).encode()).hexdigest(),
                         logprob_fp32_sha256=hashlib.sha256(
                             struct.pack("<" + "f" * len(x.rollout_log_probs), *x.rollout_log_probs)).hexdigest(),
                         reward=x.reward)
                    for x in sorted(flat, key=lambda item: int(item.index))],
        prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        rollout_actor_reported_s=rollout_time, requests=list(_REQUESTS),
        reward_kind=os.environ.get("SLIME_INFRA_REWARD", args.rm_type),
        rm_type=args.rm_type, workload=os.environ["SLIME_INFRA_WORKLOAD"])
    emit("workload.jsonl", row)
    _REQUESTS.clear()
    # RolloutManager saves the current dump before invoking this callback.
    # Disable the next dump immediately after the last gate version.
    versions = int(os.environ.get("SLIME_INFRA_GATE_VERSIONS", "0"))
    if versions and rollout_id + 1 >= versions:
        args.save_debug_rollout_data = None
    return False
