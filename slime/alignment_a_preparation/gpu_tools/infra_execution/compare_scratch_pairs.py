"""Compare bounded denominator-scratch against accepted in-place Adam, both with adaptive idle."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from compare_holdout import DATASET_SHA256, actual_median, digest, read, source_candidate, workload_rows
from compare_idle_pairs import (finite_seconds, idle_rows, jsonl, run_summary as idle_run_summary,
                                trajectory_identity)
from validate_candidate import validate_identity

HOST = "ai_hgx_03"
ORDER = [(1, "inplace-mul"), (1, "scratch"), (2, "scratch"), (2, "inplace-mul")]
MAX_BYTES = 2 * 1024**3
ACCEPTANCE = dict(all_numerical_gates=True, identical_source_hashes=True,
                  identical_all_iteration_trajectories=True,
                  actual_optimizer_classes_and_sources=True,
                  every_abort_call_must_confirm_fresh_two_dp_idle=True,
                  maximum_adaptive_formal_idle_median_s=0.5,
                  scratch_capacity_limit_bytes_per_rank=MAX_BYTES,
                  all_eight_rank_pool_reuses_must_increase_each_iteration=True,
                  no_scratch_fallbacks=True, every_pair_must_improve=True,
                  minimum_median_paired_wall_reduction=0.02)


def validate_protocol(protocol):
    fixed = dict(host=HOST, order=[list(x) for x in ORDER], iterations=10, warmup=5,
                 gate_versions=3, uninstrumented_warmups=2, formal=5,
                 idle_policy="adaptive", workload="w1-eos", reward="diagnostic",
                 rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                 prompt_data_sha256=DATASET_SHA256, restore_keepalive=False)
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise RuntimeError("Scratch protocol differs from the predeclared experiment")
    if protocol.get("acceptance") != ACCEPTANCE:
        raise RuntimeError("Scratch acceptance rule changed")
    if not protocol.get("selected_optimizer_sha256") or not protocol.get("selected_scratch_sha256"):
        raise RuntimeError("Missing accepted in-place or CPU-selected scratch identity")
    if (len(protocol.get("accepted_idle_runs", [])) != 4
            or len(set(protocol["accepted_idle_runs"])) != 4
            or len(protocol.get("cpu_master_layouts", [])) != 8
            or not protocol.get("cpu_pilot") or not protocol.get("cpu_shape_source_run")
            or len(protocol.get("cpu_shape_source_sha256", {})) != 8
            or not protocol.get("accepted_idle_source_sha256") or not protocol.get("source_sha256")
            or not protocol.get("frozen_inputs_sha256")):
        raise RuntimeError("Scratch protocol lacks frozen E06 inheritance and actual CPU pilot shapes")


def source_scratch(manifest):
    matches = [value for name, value in manifest["source_sha256"].items()
               if Path(name).name == "optimizer_scratch.py"]
    if len(matches) != 1:
        raise RuntimeError("Scratch source identity is ambiguous")
    return matches[0]


def layout_summary(identity):
    layouts = identity.get("cpu_master_layouts")
    if not isinstance(layouts, list) or len(layouts) != identity["cpu_master_tensors"]:
        raise RuntimeError("Missing actual CPU master layouts")
    total = 0
    maximum = 0
    for layout in layouts:
        shape, stride, numel = layout.get("shape"), layout.get("stride"), layout.get("numel")
        if (not isinstance(shape, list) or not isinstance(stride, list) or len(shape) != len(stride)
                or any(type(n) is not int or n < 0 for n in shape + stride)
                or type(numel) is not int or numel <= 0 or math.prod(shape) != numel):
            raise RuntimeError("Invalid actual CPU master shape/stride/numel")
        expected_stride = 1
        for length, observed_stride in reversed(list(zip(shape, stride))):
            if length > 1 and observed_stride != expected_stride:
                raise RuntimeError("Actual CPU master layout is not contiguous")
            expected_stride *= length
        total += numel
        maximum = max(maximum, numel)
    if total != identity["cpu_master_elements"]:
        raise RuntimeError("Actual CPU master layout elements disagree with identity")
    return dict(tensors=len(layouts), elements=total, largest_tensor_bytes=4*maximum,
                layouts_sha256=hashlib.sha256(json.dumps(layouts, sort_keys=True, separators=(",", ":")).encode()).hexdigest())


def actual_identities(run, manifest):
    reports, layouts = [], []
    for rank in range(8):
        rows = jsonl(run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl")
        if len(rows) != 1:
            raise RuntimeError("Missing or duplicate actual optimizer identity")
        identity = rows[0]
        reports.append(validate_identity(identity, manifest, rank))
        layouts.append(layout_summary(identity))
    return reports, layouts


def nonnegative_integer(value, name):
    if type(value) is not int or value < 0:
        raise RuntimeError("Invalid scratch counter: " + name)
    return value


def validate_pool_snapshot(row, largest_tensor_bytes):
    for field in ("max_bytes", "capacity_bytes", "allocations", "reuses"):
        nonnegative_integer(row.get(field), field)
    if (row["max_bytes"] != MAX_BYTES or not 0 < row["capacity_bytes"] <= MAX_BYTES
            or row["capacity_bytes"] != largest_tensor_bytes or row["allocations"] <= 0 or row["reuses"] <= 0):
        raise RuntimeError("Scratch pool unused or capacity exceeds its fixed/tensor limit")
    fallbacks = row.get("fallbacks")
    if not isinstance(fallbacks, dict):
        raise RuntimeError("Missing scratch fallback counters")
    for reason, count in fallbacks.items():
        if not isinstance(reason, str) or nonnegative_integer(count, "fallback " + str(reason)) != 0:
            raise RuntimeError("Unexpected scratch fallback")


def pool_rows(run, variant, layouts, protocol):
    paths = list((run / "metrics").glob("scratch-rank-*.jsonl"))
    if variant == "inplace-mul":
        if paths:
            raise RuntimeError("Reference run unexpectedly used scratch instrumentation")
        return None
    if len(paths) != 8 or {path.name for path in paths} != {f"scratch-rank-{rank}.jsonl" for rank in range(8)}:
        raise RuntimeError("Missing actual eight-rank scratch telemetry")
    output = []
    for rank in range(8):
        rows = jsonl(run / "metrics" / f"scratch-rank-{rank}.jsonl")
        if len(rows) != 10 or [row.get("rollout_id") for row in rows] != list(range(10)):
            raise RuntimeError("Missing, duplicate or reordered scratch training iterations")
        previous = None
        for row in rows:
            if type(row.get("rank")) is not int or row["rank"] != rank:
                raise RuntimeError("Scratch pool telemetry has wrong rank")
            validate_pool_snapshot(row, layouts[rank]["largest_tensor_bytes"])
            if previous is not None and (
                row["reuses"] <= previous["reuses"] or row["allocations"] < previous["allocations"]
                or row["capacity_bytes"] < previous["capacity_bytes"]):
                raise RuntimeError("Scratch pool reuse did not grow or cumulative state regressed")
            calls = row["allocations"] + row["reuses"]
            if calls != (row["rollout_id"] + 1) * layouts[rank]["tensors"]:
                raise RuntimeError("Scratch telemetry does not cover every actual master at every update")
            if previous is not None and row["allocations"] != previous["allocations"]:
                raise RuntimeError("Warmed scratch pool unexpectedly allocated again")
            previous = row
        output.append(dict(rank=rank, actual_master_layout=layouts[rank], iterations=rows))
    return output


def validate_cpu_pilot(directory, selected_optimizer_sha256, allowed_source_runs=None):
    """Recompute the CPU screen from all raw workers, with actual E06 shape/config inputs."""
    directory = Path(directory).resolve()
    result, protocol = read(directory / "result.json"), read(directory / "protocol.json")
    if (read(directory / "state.json").get("status") != "complete"
            or result.get("status") != "complete" or result.get("accepted") is not True
            or result.get("accepted_for_gpu_gate") is not True or result.get("self_test") is not False
            or protocol.get("self_test") is not False or result.get("cuda_initialized") is not False
            or protocol.get("host", "").split(".")[0] != HOST
            or result.get("sources_and_identity_unchanged") is not True
            or result.get("all_rank_all_step_fp32_sha256_equal") is not True
            or result.get("no_fallbacks_or_pool_over_limit") is not True):
        raise RuntimeError("A complete accepted real CPU pilot is required before E07")
    cpu_order = [["inplace-mul", "scratch"], ["scratch", "inplace-mul"], ["inplace-mul", "scratch"]]
    required = dict(order=cpu_order, ranks=8, warmup_steps=2, formal_steps=5,
                    omp_threads_per_rank=4, cuda_visible_devices="",
                    retained_scratch_cap_bytes_per_rank=MAX_BYTES)
    if any(protocol.get(key) != value for key, value in required.items()):
        raise RuntimeError("CPU pilot differs from its predeclared eight-rank AB/BA/AB screen")
    for payload in (protocol, result):
        memory = payload.get("memory_placement", "").lower()
        if "pageable" not in memory or "pinned" not in memory:
            raise RuntimeError("CPU pilot must state its pageable-versus-pinned memory limitation")
    source_hashes = protocol.get("source_sha256", {})
    if result.get("source_sha256") != source_hashes:
        raise RuntimeError("CPU pilot source provenance differs between result and protocol")
    names = [Path(name).name for name in source_hashes]
    if (len(names) != 4 or set(names) != {"optimizer_inplace.py", "optimizer_scratch.py",
                                       "stateless_adam.py", "infra-scratch-cpu-pilot.py"}):
        raise RuntimeError("CPU pilot lacks unambiguous numerical and pilot source identities")
    source_manifest = dict(source_sha256=source_hashes)
    candidate_sha256 = source_scratch(source_manifest)
    if (source_candidate(source_manifest) != selected_optimizer_sha256
            or result.get("selected_candidate_sha256") != candidate_sha256):
        raise RuntimeError("CPU pilot did not compare the accepted in-place and selected scratch code")
    try:
        source_run = Path(result["shape_source_run"]).resolve()
    except (KeyError, TypeError):
        raise RuntimeError("CPU pilot lacks an actual E06 shape source run") from None
    if (protocol.get("shape_source_run") != str(source_run)
            or Path(protocol.get("identity_run", "")).resolve() != source_run
            or (allowed_source_runs is not None
                and str(source_run) not in {str(Path(path).resolve()) for path in allowed_source_runs})):
        raise RuntimeError("CPU pilot shape source is not one of the accepted E06 startups")
    source_run_manifest = read(source_run / "manifest.json")
    if (read(source_run / "state.json").get("status") != "complete"
            or source_run_manifest.get("host", "").split(".")[0] != HOST
            or source_run_manifest.get("optimizer_variant") != "inplace-mul"
            or source_candidate(source_run_manifest) != selected_optimizer_sha256):
        raise RuntimeError("CPU pilot source run does not identify the accepted in-place stack")
    for source, expected_sha in source_hashes.items():
        if Path(source).name != "infra-scratch-cpu-pilot.py" and source_run_manifest["source_sha256"].get(source) != expected_sha:
            raise RuntimeError("CPU pilot numerical sources do not inherit its E06 source run")
    shapes = {str(source_run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl"): None for rank in range(8)}
    configs = {str(source_run / "optimizer-gate" / f"samples-rank-{rank}-rollout-0.pt"): None for rank in range(8)}
    identities = protocol.get("identity_sha256", {})
    if (set(result.get("shape_source_sha256", {})) != set(shapes)
            or set(result.get("optimizer_config_source_sha256", {})) != set(configs)
            or result["shape_source_sha256"] != protocol.get("shape_source_sha256")
            or result["optimizer_config_source_sha256"] != protocol.get("optimizer_config_source_sha256")
            or {**result["shape_source_sha256"], **result["optimizer_config_source_sha256"]} != identities):
        raise RuntimeError("CPU pilot input provenance is not the complete actual eight-rank source run")
    if any(digest(path) != sha for path, sha in {**source_hashes, **identities}.items()):
        raise RuntimeError("CPU pilot frozen sources or actual identity/config inputs changed")
    ranks, pools = result.get("per_rank", []), result.get("pools", [])
    if (len(ranks) != 8 or {row.get("rank") for row in ranks} != set(range(8)) or len(pools) != 8):
        raise RuntimeError("CPU pilot lacks all eight rank pool reports")
    import torch
    cpu_config = protocol.get("optimizer_config")
    if not isinstance(cpu_config, dict):
        raise RuntimeError("CPU pilot lacks its actual optimizer configuration")
    records, layout_reports, counts, elements = {}, [], [], []
    expected_rows = [(rep, variant, step) for rep, order in enumerate(cpu_order)
                     for variant in order for step in range(7)]
    for rank in range(8):
        identity_rows = jsonl(source_run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl")
        if len(identity_rows) != 1 or identity_rows[0].get("rank") != rank:
            raise RuntimeError("CPU pilot shape source rank identity differs")
        identity = identity_rows[0]
        layout = layout_summary(identity)
        if layout["largest_tensor_bytes"] > MAX_BYTES:
            raise RuntimeError("CPU pilot actual shape cannot fit the selected scratch cap")
        actual_children = [obj for obj in identity.get("optimizer_objects", [])
                           if obj.get("class_name") == "optimizer_inplace.InplaceStatelessAdam"]
        if (len(actual_children) != layout["tensors"]
                or any(obj.get("source_sha256") != selected_optimizer_sha256 for obj in actual_children)):
            raise RuntimeError("CPU pilot shape identity does not have one accepted child per master")
        packet = torch.load(source_run / "optimizer-gate" / f"samples-rank-{rank}-rollout-0.pt",
                            map_location="cpu", weights_only=False)
        samples = packet.get("samples", [])
        if (packet.get("rank") != rank or packet.get("rollout_id") != 0 or len(samples) != layout["tensors"]
                or any(json.loads(json.dumps(sample.get("config"))) != cpu_config for sample in samples)):
            raise RuntimeError("CPU pilot actual optimizer configs do not match its homogeneous preset")
        del packet, samples
        row = next(item for item in ranks if item["rank"] == rank)
        report_path = directory / f"rank-{rank}.json"
        if (Path(row.get("report", "")).resolve() != report_path
                or digest(report_path) != row.get("report_sha256")):
            raise RuntimeError("CPU pilot rank report is not its frozen raw worker output")
        raw = read(report_path)
        if (raw.get("status") != "complete" or raw.get("rank") != rank
                or raw.get("cuda_initialized") is not False or raw.get("torch_num_threads") != 4
                or raw.get("deterministic_algorithms") is not True
                or raw.get("fill_uninitialized_memory") is not True
                or row.get("cuda_initialized") is not False or row.get("torch_num_threads") != 4
                or raw.get("num_parameters") != layout["tensors"] or raw.get("elements") != layout["elements"]
                or row.get("cpu_master_tensors") != layout["tensors"]
                or row.get("cpu_master_elements") != layout["elements"]):
            raise RuntimeError("CPU pilot rank shape, thread, CUDA or determinism evidence differs")
        steps = raw.get("rows", [])
        if (any(type(item.get("round")) is not int or type(item.get("step")) is not int for item in steps)
                or [(item.get("round"), item.get("variant"), item.get("step")) for item in steps] != expected_rows):
            raise RuntimeError("CPU pilot raw worker is missing, duplicating or reordering steps")
        scratch_calls, previous = 0, None
        for item in steps:
            if item.get("warmup") is not (item["step"] < 2):
                raise RuntimeError("CPU pilot raw warmup window differs")
            finite_seconds(item.get("seconds"), "CPU pilot step seconds", positive=True)
            hashed = item.get("sha256")
            if not isinstance(hashed, str) or len(hashed) != 64 or any(c not in "0123456789abcdef" for c in hashed):
                raise RuntimeError("CPU pilot lacks a full FP32 worker hash")
            snapshot = item.get("pool", {})
            if item["variant"] == "scratch":
                scratch_calls += layout["tensors"]
            for field in ("max_bytes", "capacity_bytes", "allocations", "reuses"):
                nonnegative_integer(snapshot.get(field), "CPU " + field)
            if scratch_calls == 0:
                if snapshot != dict(max_bytes=MAX_BYTES, capacity_bytes=0, allocations=0, reuses=0, fallbacks={}):
                    raise RuntimeError("CPU reference mutated the unused scratch pool")
            else:
                validate_pool_snapshot(snapshot, layout["largest_tensor_bytes"])
                if snapshot["allocations"] + snapshot["reuses"] != scratch_calls:
                    raise RuntimeError("CPU scratch pool calls do not cover every actual-shaped parameter")
                if previous is not None and previous["capacity_bytes"] and (
                    snapshot["allocations"] != previous["allocations"]
                    or snapshot["capacity_bytes"] != previous["capacity_bytes"]):
                    raise RuntimeError("CPU warmed scratch allocation/capacity changed")
            if item["variant"] == "inplace-mul" and previous is not None and snapshot != previous:
                raise RuntimeError("CPU reference changed scratch pool state")
            previous = snapshot
        if raw.get("pool") != previous or row.get("pool") != previous or pools[rank] != previous:
            raise RuntimeError("CPU pilot final pool summary differs from raw worker steps")
        records[rank] = {(item["round"], item["variant"], item["step"]): item for item in steps}
        layout_reports.append(layout)
        counts.append(layout["tensors"])
        elements.append(layout["elements"])
    if protocol.get("rank_tensor_counts") != counts or protocol.get("rank_elements") != elements:
        raise RuntimeError("CPU pilot declared shapes differ from actual eight-rank identity inputs")
    recomputed = []
    for rep in range(3):
        times = {}
        for variant in cpu_order[0]:
            times[variant] = [max(records[rank][rep, variant, step]["seconds"] for rank in range(8)) for step in range(2, 7)]
        for rank in range(8):
            if any(records[rank][rep, "inplace-mul", step]["sha256"]
                   != records[rank][rep, "scratch", step]["sha256"] for step in range(7)):
                raise RuntimeError("CPU pilot actual full FP32 update hashes differ")
        before, after = (statistics.median(times[variant]) for variant in cpu_order[0])
        recomputed.append(dict(round=rep, max_rank_step_seconds=times,
                               inplace_median_s=before, scratch_median_s=after, reduction=1-after/before))
    if result.get("rounds") != recomputed or result.get("paired_reductions") != [row["reduction"] for row in recomputed]:
        raise RuntimeError("CPU pilot reported pair timing differs from raw max-rank step medians")
    reduction = statistics.median(row["reduction"] for row in recomputed)
    if (not math.isfinite(reduction) or reduction < .05
            or result.get("median_paired_cpu_reduction") != reduction):
        raise RuntimeError("CPU pilot raw timing did not meet the predeclared 5% threshold")
    return result, protocol, candidate_sha256


def normalized_environment(environment, run):
    """Allow only per-run path names and the intentional optimizer selector to vary."""
    result = dict(environment)
    result.pop("SLIME_INFRA_OPTIMIZER_VARIANT", None)
    temp = result.get("TMPDIR")
    if not isinstance(temp, str) or not temp.startswith("/tmp/"):
        raise RuntimeError("Missing owned temporary directory identity")
    replacements = [(str(run.resolve()), "<RUN>"), (temp, "<TMP>"),
                    ("/dev/shm/"+run.name, "<CACHE>")]
    for key, value in result.items():
        if not isinstance(value, str):
            raise RuntimeError("Runtime environment contains a non-string value")
        for before, after in replacements:
            value = value.replace(before, after)
        result[key] = value
    return result

def check_run(run, variant, protocol):
    policy = "adaptive"
    manifest, result = read(run / "manifest.json"), read(run / "results.json")
    if (read(run / "state.json").get("status") != "complete" or result.get("complete") is not True
            or result.get("candidate_gates", {}).get("passed") is not True):
        raise RuntimeError("Unaccepted independent scratch optimizer run")
    expected = dict(host=HOST, optimizer_variant=variant, idle_policy=policy,
                    iterations=10, warmup=5, gate_versions=3, workload="w1-eos", reward="diagnostic",
                    rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                    prompt_data=protocol["prompt_data"], prompt_data_sha256=DATASET_SHA256,
                    profiled=False, restore_keepalive=False)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Run manifest differs from scratch protocol")
    if (result.get("iterations") != 10 or result.get("warmup_iterations") != 5
            or result.get("formal_iterations") != 5):
        raise RuntimeError("Formal window differs from idle protocol")
    if source_candidate(manifest) != protocol["selected_optimizer_sha256"]:
        raise RuntimeError("Accepted optimizer implementation changed")
    if source_scratch(manifest) != protocol["selected_scratch_sha256"]:
        raise RuntimeError("CPU-selected scratch implementation changed")
    argv = read(run / "argv.json")
    for key, value in {"--prompt-data": protocol["prompt_data"], "--rollout-seed": "4321"}.items():
        if argv.count(key) != 1 or argv[argv.index(key)+1] != value:
            raise RuntimeError("Actual argv differs from idle protocol: " + key)
    key = "--apply-chat-template-kwargs"
    if argv.count(key) != 1 or json.loads(argv[argv.index(key)+1]) != {"enable_thinking": False}:
        raise RuntimeError("Actual chat template differs from idle protocol")
    environment = read(run / "runtime_env.json")["env_vars"]
    if environment.get("SLIME_ABORT_IDLE_POLICY") != policy:
        raise RuntimeError("Actual runtime idle policy differs from manifest")
    if environment.get("SLIME_ABORT_EXPECTED_DP_SIZE") != "2":
        raise RuntimeError("Actual runtime abort-idle DP size differs from topology")
    if environment.get("SLIME_INFRA_OPTIMIZER_VARIANT") != variant:
        raise RuntimeError("Actual runtime optimizer variant differs from manifest")
    for source, frozen_sha in {**protocol["accepted_idle_source_sha256"], **protocol["source_sha256"]}.items():
        if manifest["source_sha256"].get(source) != frozen_sha:
            raise RuntimeError("Run source does not inherit the frozen E06 and E07 stack")
    identities, layouts = actual_identities(run, manifest)
    if layouts != protocol["cpu_master_layouts"]:
        raise RuntimeError("GPU actual master layouts differ from CPU pilot source shapes")
    pool = pool_rows(run, variant, layouts, protocol)
    graph = result["native_graph_evidence"]
    if (len(graph) != 8 or {row["rank"] for row in graph} != set(range(8))
            or any(row["counts"].get("eager_decode", 0)
                   or row["counts"].get("full_replays", 0) <= 0 for row in graph)):
        raise RuntimeError("Formal graph replay gate failed")
    handover = read(run / "handover.json")
    if (handover.get("remaining_gpu_pids") or handover.get("other_active_jobs")
            or handover.get("restore_keepalive") is not False):
        raise RuntimeError("Run cleanup has not established GPU release")
    audit = read(run / "environment-and-source-audit.json")
    if (audit["host"].split(".")[0] != HOST
            or audit["input_identities"]["--prompt-data"]["sha256"] != DATASET_SHA256):
        raise RuntimeError("Runtime audit has wrong host or dataset")
    work = workload_rows(run, 10)
    for row in work.values():
        requests = row.get("requests", [])
        if (len(requests) != 8 or len({r["sample_index"] for r in requests}) != 8
                or {r["sample_index"] for r in requests} != {r["index"] for r in row["trajectory"]}):
            raise RuntimeError("Incomplete per-request telemetry")
        if any(not isinstance(r.get("status"), str) or not r["status"] for r in requests):
            raise RuntimeError("Missing per-request status")
        for request in requests:
            finite_seconds(request.get("wall_s"), "request wall time", positive=True)
            if (type(request.get("response_length")) is not int
                    or not 0 < request["response_length"] <= 128
                    or request.get("sampling_seed") not in (4321, 4322)):
                raise RuntimeError("Invalid request length or sampling seed")
        if sorted(r["response_length"] for r in requests) != sorted(row["response_lengths"]):
            raise RuntimeError("Request lengths disagree with workload")
    idle, idle_summary = idle_rows(run, policy, protocol)
    median = actual_median(run, protocol, result)
    timers = jsonl(run / "iterations.jsonl")
    for row in timers:
        finite_seconds(row["phases_s"].get("rollout_reward_data"), "rollout phase time", positive=True)
        if idle[row["rollout_id"]]["wall_s"] > row["phases_s"]["rollout_reward_data"] + 0.1:
            raise RuntimeError("Abort-idle wall time exceeds the containing rollout phase")
    formal = timers[5:]
    return dict(manifest=manifest, result=result, audit=audit, median=median, workloads=work,
                identities=identities, layouts=layouts, pool=pool, environment=environment,
                idle=idle, idle_summary=idle_summary, timers=timers,
                rollout_median_s=statistics.median(x["phases_s"]["rollout_reward_data"] for x in formal))



def run_summary(path, checked):
    result = idle_run_summary(path, checked)
    result.update(actual_optimizer_identities=checked["identities"],
                  actual_master_layouts=checked["layouts"], scratch_pool=checked["pool"])
    return result


def compare_scratch_pairs(series):
    series = Path(series)
    protocol = read(series / "protocol.json")
    if (series / "protocol.sha256").read_text().strip() != digest(series / "protocol.json"):
        raise RuntimeError("Frozen scratch protocol changed")
    validate_protocol(protocol)
    if any(digest(path) != sha for path, sha in protocol["frozen_inputs_sha256"].items()):
        raise RuntimeError("Frozen E06, CPU pilot or experiment prerequisite changed")
    cpu_result, _, scratch_sha = validate_cpu_pilot(protocol["cpu_pilot"], protocol["selected_optimizer_sha256"],
                                                   protocol["accepted_idle_runs"])
    if (scratch_sha != protocol["selected_scratch_sha256"]
            or cpu_result["shape_source_run"] != protocol["cpu_shape_source_run"]
            or cpu_result["shape_source_sha256"] != protocol["cpu_shape_source_sha256"]):
        raise RuntimeError("Scratch protocol differs from the independently rechecked CPU screen")
    cpu_source = Path(cpu_result["shape_source_run"])
    cpu_layouts = [layout_summary(jsonl(cpu_source / "metrics" / f"optimizer-identity-rank-{rank}.jsonl")[0])
                   for rank in range(8)]
    if protocol["cpu_master_layouts"] != cpu_layouts:
        raise RuntimeError("Protocol master layouts differ from independently verified CPU source shapes")
    entries = read(series / "runs.json")
    if [(entry["pair"], entry["variant"]) for entry in entries] != ORDER:
        raise RuntimeError("Require exactly the predeclared C/O, O/C startup order")
    paths = [Path(entry["run"]) for entry in entries]
    if len({str(path.resolve()) for path in paths}) != 4:
        raise RuntimeError("Scratch pairs reused run directories")
    checks = [check_run(path, entry["variant"], protocol) for path, entry in zip(paths, entries)]
    if len({checked["manifest"]["driver_pid"] for checked in checks}) != 4:
        raise RuntimeError("Scratch pairs reused startup process identities")
    first = checks[0]
    first_environment = normalized_environment(first["environment"], paths[0])
    audit_keys = ("installed_package_metadata", "sources_resolved_from_runtime_pythonpath",
                  "input_identities", "python_executable", "gpu_identity_csv")
    for path, checked in zip(paths[1:], checks[1:]):
        if checked["manifest"]["source_sha256"] != first["manifest"]["source_sha256"]:
            raise RuntimeError("Source changed across scratch optimizer startups")
        if any(checked["audit"][key] != first["audit"][key] for key in audit_keys):
            raise RuntimeError("Runtime stack or input identity changed across scratch startups")
        if normalized_environment(checked["environment"], path) != first_environment:
            raise RuntimeError("Runtime environment changed beyond the optimizer selector and owned paths")
        if checked["layouts"] != first["layouts"]:
            raise RuntimeError("Actual master tensor layouts changed across scratch startups")
    pairs = []
    for pair in (1, 2):
        members = {entry["variant"]: (path, check) for entry, path, check in zip(entries, paths, checks)
                   if entry["pair"] == pair}
        ref_path, ref = members["inplace-mul"]
        opt_path, opt = members["scratch"]
        matched = all(trajectory_identity(ref, i) == trajectory_identity(opt, i) for i in range(10))
        reduction = 1-opt["median"]/ref["median"]
        pairs.append(dict(pair=pair, all_trajectories_match=matched, wall_reduction=reduction,
                          reference_median_s=ref["median"], candidate_median_s=opt["median"],
                          reference=run_summary(ref_path, ref), candidate=run_summary(opt_path, opt)))
    median_reduction = statistics.median(pair["wall_reduction"] for pair in pairs)
    matched = all(pair["all_trajectories_match"] for pair in pairs) and all(
        trajectory_identity(first, i) == trajectory_identity(checked, i)
        for checked in checks[1:] for i in range(10))
    idle_targets_met = all(checked["idle_summary"]["target_met"] for checked in checks)
    accepted = (matched and idle_targets_met and all(pair["wall_reduction"] > 0 for pair in pairs)
                and median_reduction >= ACCEPTANCE["minimum_median_paired_wall_reduction"])
    return dict(accepted=accepted, all_numerical_gates_passed=True, all_trajectories_match=matched,
                identical_source_hashes=True, all_adaptive_idle_targets_met=idle_targets_met,
                actual_optimizer_classes_and_sources_passed=True, all_rank_scratch_pool_gates_passed=True,
                median_paired_wall_reduction=median_reduction, pairs=pairs, protocol=protocol,
                limitations="Two independent startup pairs in one allocation; previously used short diagnostic-reward/reset-state proxy, response128/context512. Only retained scratch capacity is bounded by 2GiB/rank; total optimizer or peak RSS is separate. Formal graph counts are aggregate over five iterations; no unseen-holdout, long-response, learning-quality or statistical-significance claim")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare_scratch_pairs(args.series), indent=2))
