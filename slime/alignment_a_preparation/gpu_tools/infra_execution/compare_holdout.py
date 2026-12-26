"""Audit the predeclared E05 pair; never select or retune a candidate here."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


DATASET_SHA256 = "f473efb64c1a07ceac0fc3fa7f62a3073f049180cfc41a84c72862b7b912e15f"
HOST = "ai_hgx_03"
ORDER = ["reference", "inplace-mul"]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_protocol(protocol):
    fixed = dict(host=HOST, order=ORDER, iterations=10, warmup=5, gate_versions=3,
                 formal=5, workload="w1-eos", reward="diagnostic", rollout_seed=4321,
                 chat_template_kwargs={"enable_thinking": False},
                 prompt_data_sha256=DATASET_SHA256, restore_keepalive=False)
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise RuntimeError("Holdout protocol differs from the predeclared workload")
    acceptance = dict(all_numerical_gates=True, identical_source_hashes=True,
                      identical_all_iteration_trajectories=True,
                      maximum_candidate_to_reference_median_ratio=1.0)
    if protocol.get("acceptance") != acceptance:
        raise RuntimeError("Holdout acceptance rule changed")
    if not protocol.get("selected_optimizer_sha256"):
        raise RuntimeError("Missing selected candidate identity")


def source_candidate(manifest):
    found = [value for name, value in manifest["source_sha256"].items()
             if Path(name).name == "optimizer_inplace.py"]
    if len(found) != 1:
        raise RuntimeError("Candidate source identity is ambiguous")
    return found[0]


def workload_rows(run, iterations):
    rows = [json.loads(line) for line in (run / "metrics/workload.jsonl").read_text().splitlines()
            if line.strip()]
    ids = [row["rollout_id"] for row in rows]
    if len(rows) != iterations or sorted(ids) != list(range(iterations)):
        raise RuntimeError("Missing, duplicate or unexpected holdout rollout ids")
    for row in rows:
        lengths, trajectory = row["response_lengths"], row["trajectory"]
        if (row["workload"] != "w1-eos" or row["samples"] != 8 or len(lengths) != 8
                or any(type(n) is not int or not 0 < n <= 128 for n in lengths)
                or row["response_tokens"] != sum(lengths) or len(trajectory) != 8
                or len({x["index"] for x in trajectory}) != 8):
            raise RuntimeError("Incomplete holdout trajectory or response lengths")
        if any(not math.isfinite(float(x["reward"])) for x in trajectory):
            raise RuntimeError("Nonfinite holdout reward")
    return {row["rollout_id"]: row for row in rows}


def actual_median(run, protocol, result):
    rows = [json.loads(line) for line in (run / "iterations.jsonl").read_text().splitlines()
            if line.strip()]
    if [row["rollout_id"] for row in rows] != list(range(protocol["iterations"])):
        raise RuntimeError("Iteration timer accounting differs from protocol")
    seconds = [row["total_s"] for row in rows]
    if any(not math.isfinite(x) or x <= 0 for x in seconds):
        raise RuntimeError("Invalid iteration wall time")
    median = statistics.median(seconds[protocol["warmup"]:])
    reported = result["median_iteration_s"]
    if not math.isfinite(reported) or not math.isclose(median, reported, rel_tol=1e-12):
        raise RuntimeError("Reported formal median differs from raw timers")
    return median


def check_run(run, variant, protocol):
    manifest, result = read(run / "manifest.json"), read(run / "results.json")
    if (read(run / "state.json")["status"] != "complete" or not result["complete"]
            or not result.get("candidate_gates", {}).get("passed")):
        raise RuntimeError("Unaccepted independent holdout run")
    fields = dict(host=protocol["host"], optimizer_variant=variant, iterations=10,
                  warmup=5, gate_versions=3, workload="w1-eos", reward="diagnostic",
                  rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                  prompt_data=protocol["prompt_data"], prompt_data_sha256=DATASET_SHA256,
                  profiled=False, restore_keepalive=False)
    if any(manifest.get(key) != value for key, value in fields.items()):
        raise RuntimeError("Run manifest differs from holdout protocol")
    if (result["iterations"] != 10 or result["warmup_iterations"] != 5
            or result["formal_iterations"] != 5):
        raise RuntimeError("Formal window differs from protocol")
    if source_candidate(manifest) != protocol["selected_optimizer_sha256"]:
        raise RuntimeError("Selected candidate implementation changed")
    argv = read(run / "argv.json")
    expected = {"--prompt-data": protocol["prompt_data"], "--rollout-seed": "4321"}
    for key, value in expected.items():
        if argv.count(key) != 1 or argv[argv.index(key)+1] != value:
            raise RuntimeError("Actual argv differs from holdout protocol: " + key)
    key = "--apply-chat-template-kwargs"
    if argv.count(key) != 1 or json.loads(argv[argv.index(key)+1]) != {"enable_thinking": False}:
        raise RuntimeError("Actual chat template differs from holdout protocol")
    graph = result["native_graph_evidence"]
    if (len(graph) != 8 or {x["rank"] for x in graph} != set(range(8))
            or any(x["counts"].get("eager_decode", 0) or x["counts"].get("full_replays", 0) <= 0
                   for x in graph)):
        raise RuntimeError("Formal graph replay gate failed")
    handover = read(run / "handover.json")
    if (handover.get("remaining_gpu_pids") or handover.get("other_active_jobs")
            or handover.get("restore_keepalive") is not False):
        raise RuntimeError("Run cleanup has not established GPU release")
    audit = read(run / "environment-and-source-audit.json")
    if (audit["host"].split(".")[0] != protocol["host"]
            or audit["input_identities"]["--prompt-data"]["sha256"] != DATASET_SHA256):
        raise RuntimeError("Runtime audit has the wrong host or input")
    return dict(manifest=manifest, result=result, audit=audit,
                median=actual_median(run, protocol, result),
                workloads=workload_rows(run, protocol["iterations"]))


def length_summary(rows):
    lengths = [n for row in rows for n in row["response_lengths"]]
    statuses = Counter(request["status"] for row in rows for request in row.get("requests", []))
    return dict(count=len(lengths), min=min(lengths), max=max(lengths),
                below_configured_max=sum(n < 128 for n in lengths),
                at_configured_max=sum(n == 128 for n in lengths),
                total_response_tokens=sum(lengths), recorded_request_statuses=dict(statuses))


def compare_holdout(series):
    series = Path(series)
    protocol = read(series / "protocol.json")
    if (series / "protocol.sha256").read_text().strip() != digest(series / "protocol.json"):
        raise RuntimeError("Frozen protocol changed")
    validate_protocol(protocol)
    entries = read(series / "runs.json")
    if len(entries) != 2 or [entry["variant"] for entry in entries] != ORDER:
        raise RuntimeError("Require exactly the predeclared reference/candidate startup order")
    paths = [Path(entry["run"]) for entry in entries]
    if paths[0].resolve() == paths[1].resolve():
        raise RuntimeError("Holdout pair must use independent run directories")
    ref, opt = [check_run(path, variant, protocol) for path, variant in zip(paths, ORDER)]
    if ref["manifest"]["driver_pid"] == opt["manifest"]["driver_pid"]:
        raise RuntimeError("Holdout pair reused the same startup process")
    if ref["manifest"]["source_sha256"] != opt["manifest"]["source_sha256"]:
        raise RuntimeError("Source changed across holdout startups")
    audit_keys = ("installed_package_metadata", "sources_resolved_from_runtime_pythonpath",
                  "input_identities", "python_executable", "gpu_identity_csv")
    if any(ref["audit"][key] != opt["audit"][key] for key in audit_keys):
        raise RuntimeError("Runtime stack or input identity changed across holdout startups")
    matched = all(
        all(ref["workloads"][i][key] == opt["workloads"][i][key]
            for key in ("trajectory", "response_lengths", "response_tokens", "prompt_sha256"))
        for i in range(protocol["iterations"]))
    ratio = opt["median"] / ref["median"]
    return dict(accepted=matched and ratio <= 1.0, all_numerical_gates_passed=True,
                all_trajectories_match=matched, identical_source_hashes=True,
                same_selected_candidate=True, reference=str(paths[0]), candidate=str(paths[1]),
                reference_median_s=ref["median"], candidate_median_s=opt["median"],
                candidate_to_reference_median_ratio=ratio, wall_reduction=1-ratio,
                actual_response_lengths=dict(
                    all_iterations=length_summary(list(ref["workloads"].values())),
                    formal=length_summary([ref["workloads"][i] for i in range(5, 10)])),
                protocol=protocol,
                limitations="One unselected holdout startup pair on ai_hgx_03; short natural-EOS diagnostic-reward/reset-state proxy, max response128/context512; no long-response, stateful-Adam, learning-quality or statistical-significance claim")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_holdout(args.series), indent=2))
