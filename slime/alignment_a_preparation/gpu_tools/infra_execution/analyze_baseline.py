"""Summarize completed E01 evidence; host intervals are not GPU kernel time."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def analyze(run):
    manifest = json.loads((run / "manifest.json").read_text())
    state = json.loads((run / "state.json").read_text())
    results = json.loads((run / "results.json").read_text())
    if state["status"] != "complete" or not results["complete"]:
        raise RuntimeError("Require a completed and accepted E01 run")
    iterations = read_rows(run / "iterations.jsonl")
    ids = [x["rollout_id"] for x in iterations[manifest["warmup"]:]]
    if len(ids) != results["formal_iterations"]:
        raise RuntimeError("Formal iteration accounting differs")
    actor = {}
    identities = {}
    for rank in range(8):
        rows = read_rows(run / "metrics" / f"actor-rank-{rank}.jsonl")
        formal = [x for x in rows if x["rollout_id"] in ids]
        if {x["rollout_id"] for x in formal if x["method"] == "train"} != set(ids):
            raise RuntimeError(f"Missing formal train intervals for rank {rank}")
        actor[rank] = formal
        rows = read_rows(run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl")
        if len(rows) != 1 or rows[0]["rank"] != rank:
            raise RuntimeError("Optimizer identity accounting differs")
        identities[rank] = rows[0]
    span_rows = []
    for rank, rows in actor.items():
        for row in rows:
            if not row["succeeded"]:
                raise RuntimeError("Failed actor interval in accepted results")
            if row["method"] != "train":
                continue
            totals = {}
            for span in row["spans"]:
                totals[span["name"]] = totals.get(span["name"], 0) + span["wall_s"]
            for name, seconds in totals.items():
                span_rows.append(dict(rank=rank, rollout_id=row["rollout_id"],
                                      name=name, host_wall_s=seconds))
    spans = {}
    for name in sorted({x["name"] for x in span_rows}):
        selected = [x for x in span_rows if x["name"] == name]
        per_iteration = []
        for rollout_id in ids:
            values = [x["host_wall_s"] for x in selected if x["rollout_id"] == rollout_id]
            if values:
                per_iteration.append(max(values))
        spans[name] = dict(
            median_max_rank_host_wall_s=statistics.median(per_iteration),
            rank_observations=len(selected), formal_iterations_observed=len(per_iteration))
    workload = [x for x in read_rows(run / "metrics/workload.jsonl") if x["rollout_id"] in ids]
    lengths = [n for row in workload for n in row["response_lengths"]]
    memory = read_rows(run / "memory-observations.jsonl")
    stages = sorted(results["phases"].items(), key=lambda item: -item[1]["fraction_of_formal_wall"])
    report = dict(
        host=manifest["host"], formal_rollout_ids=ids,
        median_iteration_s=results["median_iteration_s"], phases=dict(stages),
        host_span_summary=spans,
        actual_response_lengths=dict(min=min(lengths), max=max(lengths), count=len(lengths),
                                     at_configured_max=sum(n == 128 for n in lengths)),
        optimizer_identities=identities,
        total_fp32_cpu_master_GiB=sum(x["cpu_master_elements"] for x in identities.values())*4/2**30,
        all_observed_cpu_masters_pinned=all(x["cpu_master_tensors"] == x["pinned_cpu_master_tensors"] for x in identities.values()),
        peak_cgroup_GiB=max(x["memory_usage_bytes"] for x in memory)/2**30,
        graph_replays_by_rank={x["rank"]: x["counts"].get("full_replays", 0)
                              for x in results["native_graph_evidence"]},
        limitations=[
            "One independent startup; five formal iterations are not five independent experiments",
            "Host span maxima across ranks are not additive or equivalent to a measured GPU critical path",
            "Warmup uses the manifest count, not the original timer's first-iteration-only flag",
            f"Short DAPO prompts/{manifest['reward']} reward/StatelessAdam are a systems proxy, not learning validation",
        ])
    return report, span_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    report, rows = analyze(args.run)
    (args.run / "baseline-analysis.json").write_text(json.dumps(report, indent=2)+"\n")
    with (args.run / "host-span-breakdown.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "rollout_id", "name", "host_wall_s"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: report[k] for k in (
        "median_iteration_s", "phases", "host_span_summary", "actual_response_lengths",
        "total_fp32_cpu_master_GiB", "all_observed_cpu_masters_pinned", "peak_cgroup_GiB")}))


if __name__ == "__main__":
    main()
