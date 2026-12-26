"""Acceptance must reject noise-sized gains and nonmatching workloads."""
import json

import pytest

from compare_optimizer_pairs import compare_pairs


def save(path, data):
    path.write_text(json.dumps(data))


def fixture_series(tmp_path):
    save(tmp_path / "protocol.json", dict(formal=5, iterations=10,
         acceptance=dict(minimum_median_paired_wall_reduction=.02)))
    runs = []
    for pair in range(1, 4):
        for variant in ("reference", "inplace-mul"):
            run = tmp_path / f"p{pair}-{variant}"
            (run / "metrics").mkdir(parents=True)
            save(run / "manifest.json", dict(optimizer_variant=variant, source_sha256={"source": "frozen"}))
            save(run / "state.json", dict(status="complete"))
            save(run / "results.json", dict(candidate_gates=dict(passed=True), formal_iterations=5,
                 median_iteration_s=100 if variant == "reference" else 95))
            save(run / "baseline-analysis.json", dict(host_span_summary=dict(optimizer_step=dict(median_max_rank_host_wall_s=10))))
            (run / "metrics/workload.jsonl").write_text("".join(json.dumps(dict(rollout_id=i, trajectory=["same"]))+"\n" for i in range(10)))
            runs.append(dict(pair=pair, variant=variant, run=str(run)))
    save(tmp_path / "runs.json", runs)
    return runs


def test_consistent_matched_gain_passes(tmp_path):
    fixture_series(tmp_path)
    assert compare_pairs(tmp_path)["accepted"]


def test_one_pair_regression_rejects_even_with_positive_median(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "p2-inplace-mul/results.json"
    data = json.loads(path.read_text())
    data["median_iteration_s"] = 101
    save(path, data)
    assert not compare_pairs(tmp_path)["accepted"]


def test_different_sampled_trajectory_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "p1-inplace-mul/metrics/workload.jsonl"
    path.write_text(path.read_text().replace("same", "different", 1))
    result = compare_pairs(tmp_path)
    assert not result["accepted"] and not result["all_trajectories_match"]


def test_changed_source_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "p1-inplace-mul/manifest.json"
    data = json.loads(path.read_text())
    data["source_sha256"]["source"] = "changed"
    save(path, data)
    with pytest.raises(RuntimeError, match="Source changed"):
        compare_pairs(tmp_path)
