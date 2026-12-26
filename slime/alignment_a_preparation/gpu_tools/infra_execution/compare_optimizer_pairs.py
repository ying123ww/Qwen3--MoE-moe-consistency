"""Compare accepted independent runs, refusing unmatched workload trajectories."""
import argparse
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def compare_pairs(series):
    series = Path(series)
    protocol, runs = read(series / "protocol.json"), read(series / "runs.json")
    pairs = []
    all_matched = True
    source_reference = None
    for pair in range(1, 4):
        variants = {}
        for entry in [x for x in runs if x["pair"] == pair]:
            run = Path(entry["run"])
            manifest, result = read(run / "manifest.json"), read(run / "results.json")
            if read(run / "state.json")["status"] != "complete" or not result["candidate_gates"]["passed"]:
                raise RuntimeError("Unaccepted independent run")
            if manifest["optimizer_variant"] != entry["variant"] or result["formal_iterations"] != protocol["formal"]:
                raise RuntimeError("Protocol mismatch")
            if source_reference is None:
                source_reference = manifest["source_sha256"]
            if manifest["source_sha256"] != source_reference:
                raise RuntimeError("Source changed across paired startups")
            variants[entry["variant"]] = (run, result, read(run / "baseline-analysis.json"))
        if set(variants) != {"reference", "inplace-mul"}:
            raise RuntimeError("Missing pair member")
        ref, opt = variants["reference"], variants["inplace-mul"]
        workloads = []
        for run in (ref[0], opt[0]):
            rows = [json.loads(line) for line in (run / "metrics/workload.jsonl").read_text().splitlines()]
            workloads.append({row["rollout_id"]: row["trajectory"] for row in rows})
        matched = workloads[0] == workloads[1] and len(workloads[0]) == protocol["iterations"]
        all_matched = all_matched and matched
        reduction = 1 - opt[1]["median_iteration_s"] / ref[1]["median_iteration_s"]
        span = "optimizer_step"
        pairs.append(dict(pair=pair, reference=str(ref[0]), candidate=str(opt[0]), matched_trajectories=matched,
                          reference_median_s=ref[1]["median_iteration_s"], candidate_median_s=opt[1]["median_iteration_s"],
                          wall_reduction=reduction,
                          reference_optimizer_host_s=ref[2]["host_span_summary"][span]["median_max_rank_host_wall_s"],
                          candidate_optimizer_host_s=opt[2]["host_span_summary"][span]["median_max_rank_host_wall_s"]))
    median = statistics.median(row["wall_reduction"] for row in pairs)
    accepted = (all_matched and all(row["wall_reduction"] > 0 for row in pairs)
                and median >= protocol["acceptance"]["minimum_median_paired_wall_reduction"])
    return dict(accepted=accepted, median_paired_wall_reduction=median, all_trajectories_match=all_matched,
                pairs=pairs, protocol=protocol,
                limitations="Three startup pairs in one allocation; short diagnostic-reward/reset-state proxy; no long-response or learning claim")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare_pairs(args.series), indent=2))
