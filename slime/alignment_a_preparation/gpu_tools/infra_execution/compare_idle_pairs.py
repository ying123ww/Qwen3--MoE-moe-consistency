"""Compare two new C/O, O/C startups of the abort-idle polling policy only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from compare_holdout import (DATASET_SHA256, actual_median, digest, read,
                             source_candidate, workload_rows)

HOST = "ai_hgx_03"
ORDER = [(1, "reference"), (1, "adaptive"), (2, "adaptive"), (2, "reference")]
ACCEPTANCE = dict(all_numerical_gates=True, identical_source_hashes=True,
                  identical_all_iteration_trajectories=True,
                  every_abort_call_must_confirm_idle=True,
                  minimum_reference_formal_idle_median_s=2.9,
                  maximum_adaptive_formal_idle_median_s=0.5,
                  every_pair_must_improve=True,
                  minimum_median_paired_wall_reduction=0.02)


def validate_protocol(protocol):
    fixed = dict(host=HOST, order=[list(x) for x in ORDER], iterations=10, warmup=5,
                 gate_versions=3, uninstrumented_warmups=2, formal=5,
                 optimizer_variant="inplace-mul", workload="w1-eos", reward="diagnostic",
                 rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                 prompt_data_sha256=DATASET_SHA256, restore_keepalive=False)
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise RuntimeError("Idle protocol differs from the predeclared experiment")
    if protocol.get("acceptance") != ACCEPTANCE:
        raise RuntimeError("Idle acceptance rule changed")
    if not protocol.get("selected_optimizer_sha256"):
        raise RuntimeError("Missing frozen accepted optimizer identity")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def finite_seconds(value, name, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value <= 0)):
        raise RuntimeError("Invalid " + name)
    return value


def idle_rows(run, policy, protocol):
    """Every abort call must report successful final idle, for all ten rollouts."""
    rows = jsonl(run / "metrics/idle-poll.jsonl")
    by_iteration = {i: [] for i in range(protocol["iterations"])}
    for row in rows:
        rollout_id = row.get("rollout_id")
        if type(rollout_id) is not int or rollout_id not in by_iteration:
            raise RuntimeError("Unexpected abort-idle rollout id")
        if (row.get("idle_policy") != policy or row.get("succeeded") is not True
                or type(row.get("final_num_requests")) is not int
                or row["final_num_requests"] != 0):
            raise RuntimeError("Abort-idle policy mismatch or missing successful final idle")
        if not isinstance(row.get("server_url"), str) or not row["server_url"]:
            raise RuntimeError("Missing abort-idle server identity")
        finite_seconds(row.get("wall_s"), "abort-idle wall time")
        finite_seconds(row.get("sleep_s"), "abort-idle sleep time")
        if row["wall_s"] + 1e-6 < row["sleep_s"]:
            raise RuntimeError("Abort-idle sleep exceeds elapsed wall time")
        if any(type(row.get(key)) is not int or row[key] <= 0 for key in ("poll_count", "abort_count")):
            raise RuntimeError("Missing abort-idle poll/abort counts")
        if type(row.get("expected_dp_size")) is not int or row["expected_dp_size"] != 2:
            raise RuntimeError("Abort-idle telemetry does not cover both DP ranks")
        expected_pre_abort_queries = 1 if policy == "adaptive" else 0
        if (type(row.get("pre_abort_query_count")) is not int
                or row["pre_abort_query_count"] != expected_pre_abort_queries):
            raise RuntimeError("Abort-idle pre-abort query count differs from policy")
        if policy == "adaptive":
            counts = row.get("observation_counts")
            if (row["poll_count"] < 2 or not isinstance(counts, list) or len(counts) < 2
                    or any(type(value) is not int or value != 0 for value in counts[-2:])):
                raise RuntimeError("Adaptive idle lacks two consecutive idle observations")
            baseline = finite_seconds(row.get("freshness_baseline_epoch_s"),
                                      "adaptive freshness baseline", positive=True)
            timestamps = row.get("last_snapshot_epoch_s")
            if not isinstance(timestamps, list) or len(timestamps) != 2:
                raise RuntimeError("Adaptive idle lacks both DP snapshot timestamps")
            for timestamp in timestamps:
                finite_seconds(timestamp, "adaptive DP snapshot timestamp", positive=True)
                if timestamp < baseline:
                    raise RuntimeError("Adaptive idle reused a stale DP snapshot")
        by_iteration[rollout_id].append(row)
    server_reference = None
    output = {}
    for rollout_id, calls in by_iteration.items():
        servers = [row["server_url"] for row in calls]
        if not servers or len(servers) != len(set(servers)):
            raise RuntimeError("Missing or duplicate per-server abort-idle call")
        if server_reference is None:
            server_reference = set(servers)
        if set(servers) != server_reference:
            raise RuntimeError("Abort-idle server set changed within startup")
        # Calls run concurrently via gather; max is the server-side critical wait,
        # not a sum of overlapped intervals. Outer wall is reported separately.
        output[rollout_id] = dict(calls=calls, server_count=len(calls),
                                 wall_s=max(row["wall_s"] for row in calls),
                                 sleep_s=max(row["sleep_s"] for row in calls))
    formal = [output[i] for i in range(protocol["warmup"], protocol["iterations"])]
    target = (statistics.median(row["wall_s"] for row in formal)
              >= ACCEPTANCE["minimum_reference_formal_idle_median_s"]
              if policy == "reference" else
              statistics.median(row["wall_s"] for row in formal)
              <= ACCEPTANCE["maximum_adaptive_formal_idle_median_s"])
    return output, dict(target_met=target,
                        median_formal_wall_s=statistics.median(row["wall_s"] for row in formal),
                        median_formal_sleep_s=statistics.median(row["sleep_s"] for row in formal),
                        server_count=len(server_reference), total_calls=len(rows))


def check_run(run, policy, protocol):
    manifest, result = read(run / "manifest.json"), read(run / "results.json")
    if (read(run / "state.json").get("status") != "complete" or result.get("complete") is not True
            or result.get("candidate_gates", {}).get("passed") is not True):
        raise RuntimeError("Unaccepted independent idle-policy run")
    expected = dict(host=HOST, optimizer_variant="inplace-mul", idle_policy=policy,
                    iterations=10, warmup=5, gate_versions=3, workload="w1-eos", reward="diagnostic",
                    rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                    prompt_data=protocol["prompt_data"], prompt_data_sha256=DATASET_SHA256,
                    profiled=False, restore_keepalive=False)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Run manifest differs from idle protocol")
    if (result.get("iterations") != 10 or result.get("warmup_iterations") != 5
            or result.get("formal_iterations") != 5):
        raise RuntimeError("Formal window differs from idle protocol")
    if source_candidate(manifest) != protocol["selected_optimizer_sha256"]:
        raise RuntimeError("Accepted optimizer implementation changed")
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
                idle=idle, idle_summary=idle_summary, timers=timers,
                rollout_median_s=statistics.median(x["phases_s"]["rollout_reward_data"] for x in formal))


def run_summary(path, checked):
    iterations = []
    for timer in checked["timers"]:
        i = timer["rollout_id"]
        work = checked["workloads"][i]
        iterations.append(dict(rollout_id=i, formal=i >= 5, total_s=timer["total_s"],
                               rollout_reward_data_s=timer["phases_s"]["rollout_reward_data"],
                               idle=checked["idle"][i], response_lengths=work["response_lengths"],
                               response_tokens=work["response_tokens"], requests=work["requests"]))
    return dict(run=str(path), median_iteration_s=checked["median"],
                median_rollout_reward_data_s=checked["rollout_median_s"], idle=checked["idle_summary"],
                all_requests_count=sum(len(row["requests"]) for row in checked["workloads"].values()),
                request_statuses=dict(Counter(request["status"] for row in checked["workloads"].values()
                                             for request in row["requests"])),
                native_graph_formal_aggregate=checked["result"]["native_graph_evidence"],
                iterations=iterations)


def trajectory_identity(checked, rollout_id):
    row = checked["workloads"][rollout_id]
    requests = sorted([{key: request[key] for key in ("sample_index", "response_length",
                                                     "sampling_seed", "status")}
                       for request in row["requests"]], key=lambda request: request["sample_index"])
    return dict(trajectory=row["trajectory"], response_lengths=row["response_lengths"],
                response_tokens=row["response_tokens"], prompt_sha256=row["prompt_sha256"], requests=requests)


def compare_idle_pairs(series):
    series = Path(series)
    protocol = read(series / "protocol.json")
    if (series / "protocol.sha256").read_text().strip() != digest(series / "protocol.json"):
        raise RuntimeError("Frozen idle protocol changed")
    validate_protocol(protocol)
    entries = read(series / "runs.json")
    if [(e["pair"], e["idle_policy"]) for e in entries] != ORDER:
        raise RuntimeError("Require exactly the predeclared C/O, O/C startup order")
    paths = [Path(entry["run"]) for entry in entries]
    if len({str(path.resolve()) for path in paths}) != 4:
        raise RuntimeError("Idle pairs reused run directories")
    checks = [check_run(path, entry["idle_policy"], protocol) for path, entry in zip(paths, entries)]
    if len({checked["manifest"]["driver_pid"] for checked in checks}) != 4:
        raise RuntimeError("Idle pairs reused startup process identities")
    first = checks[0]
    audit_keys = ("installed_package_metadata", "sources_resolved_from_runtime_pythonpath",
                  "input_identities", "python_executable", "gpu_identity_csv")
    for checked in checks[1:]:
        if checked["manifest"]["source_sha256"] != first["manifest"]["source_sha256"]:
            raise RuntimeError("Source changed across idle-policy startups")
        if any(checked["audit"][key] != first["audit"][key] for key in audit_keys):
            raise RuntimeError("Runtime stack or input identity changed across idle-policy startups")
    pairs = []
    for pair in (1, 2):
        members = {entry["idle_policy"]: (path, check) for entry, path, check in zip(entries, paths, checks)
                   if entry["pair"] == pair}
        ref_path, ref = members["reference"]
        opt_path, opt = members["adaptive"]
        matched = all(trajectory_identity(ref, i) == trajectory_identity(opt, i) for i in range(10))
        reduction = 1-opt["median"]/ref["median"]
        pairs.append(dict(pair=pair, all_trajectories_match=matched, wall_reduction=reduction,
                          reference_median_s=ref["median"], candidate_median_s=opt["median"],
                          reference=run_summary(ref_path, ref), candidate=run_summary(opt_path, opt)))
    median_reduction = statistics.median(pair["wall_reduction"] for pair in pairs)
    matched = all(pair["all_trajectories_match"] for pair in pairs) and all(
        trajectory_identity(first, i) == trajectory_identity(checked, i)
        for checked in checks[1:] for i in range(10))
    targets_met = all(checked["idle_summary"]["target_met"] for checked in checks)
    accepted = (matched and targets_met and all(pair["wall_reduction"] > 0 for pair in pairs)
                and median_reduction >= ACCEPTANCE["minimum_median_paired_wall_reduction"])
    return dict(accepted=accepted, all_numerical_gates_passed=True, all_trajectories_match=matched,
                identical_source_hashes=True, all_idle_targets_met=targets_met,
                median_paired_wall_reduction=median_reduction, pairs=pairs, protocol=protocol,
                limitations="Two independent startup pairs in one allocation; previously used 64-prompt E05 proxy, 40 prompts used per run; response128/context512 diagnostic-reward/reset-state workload. Formal graph counts are aggregate over five iterations unless separately recorded; no per-iteration replay inference or long-response/learning/statistical-significance claim")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare_idle_pairs(args.series), indent=2))
