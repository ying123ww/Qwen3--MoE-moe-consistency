"""E05 acceptance rejects protocol drift and mismatched or invalid raw evidence."""
import json
from pathlib import Path

import pytest

from compare_holdout import DATASET_SHA256, HOST, compare_holdout, digest
from run_holdout import command_for


def save(path, value):
    path.write_text(json.dumps(value))


def update(path, **values):
    value = json.loads(path.read_text())
    value.update(values)
    save(path, value)


def fixture_series(tmp_path, candidate_seconds=95):
    protocol = dict(host=HOST, order=["reference", "inplace-mul"], iterations=10,
                    warmup=5, gate_versions=3, formal=5, workload="w1-eos", reward="diagnostic",
                    rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                    prompt_data="/reserved.jsonl", prompt_data_sha256=DATASET_SHA256,
                    selected_optimizer_sha256="selected", restore_keepalive=False,
                    acceptance=dict(all_numerical_gates=True, identical_source_hashes=True,
                                    identical_all_iteration_trajectories=True,
                                    maximum_candidate_to_reference_median_ratio=1.0))
    save(tmp_path / "protocol.json", protocol)
    (tmp_path / "protocol.sha256").write_text(digest(tmp_path / "protocol.json"))
    runs = []
    for pid, variant in enumerate(("reference", "inplace-mul"), start=100):
        run = tmp_path / variant
        (run / "metrics").mkdir(parents=True)
        save(run / "manifest.json", dict(
            host=HOST, driver_pid=pid, optimizer_variant=variant, iterations=10, warmup=5,
            gate_versions=3, workload="w1-eos", reward="diagnostic", rollout_seed=4321,
            chat_template_kwargs={"enable_thinking": False}, prompt_data="/reserved.jsonl",
            prompt_data_sha256=DATASET_SHA256, profiled=False, restore_keepalive=False,
            source_sha256={"/source/optimizer_inplace.py": "selected", "/other.py": "frozen"}))
        save(run / "state.json", dict(status="complete"))
        seconds = 100 if variant == "reference" else candidate_seconds
        save(run / "results.json", dict(
            complete=True, candidate_gates=dict(passed=True), iterations=10,
            warmup_iterations=5, formal_iterations=5, median_iteration_s=seconds,
            native_graph_evidence=[dict(rank=i, counts=dict(full_replays=10)) for i in range(8)]))
        save(run / "argv.json", ["python", "train.py", "--prompt-data", "/reserved.jsonl",
                                  "--rollout-seed", "4321", "--apply-chat-template-kwargs",
                                  '{"enable_thinking": false}'])
        save(run / "handover.json", dict(remaining_gpu_pids="", other_active_jobs=False,
                                         restore_keepalive=False))
        save(run / "environment-and-source-audit.json", dict(
            host=HOST, input_identities={"--prompt-data": dict(sha256=DATASET_SHA256)},
            installed_package_metadata={"torch": "frozen"}, sources_resolved_from_runtime_pythonpath={},
            python_executable="/python", gpu_identity_csv="same-eight-gpus"))
        (run / "iterations.jsonl").write_text("".join(
            json.dumps(dict(rollout_id=i, total_s=seconds)) + "\n" for i in range(10)))
        lengths = [12, 128, 20, 64, 30, 128, 40, 90]
        (run / "metrics/workload.jsonl").write_text("".join(json.dumps(dict(
            rollout_id=i, workload="w1-eos", samples=8, response_lengths=lengths,
            response_tokens=sum(lengths), prompt_sha256="same-prompts",
            trajectory=[dict(index=i*8+j, token_sha256="same-tokens", logprob_fp32_sha256="same-lps",
                             reward=j % 2) for j in range(8)],
            requests=[dict(status="COMPLETED") for j in range(8)])) + "\n" for i in range(10)))
        runs.append(dict(variant=variant, run=str(run)))
    save(tmp_path / "runs.json", runs)
    return protocol


def change_workloads(tmp_path, change):
    path = tmp_path / "inplace-mul/metrics/workload.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def test_disjoint_workload_pair_with_variable_natural_lengths_passes(tmp_path):
    fixture_series(tmp_path)
    result = compare_holdout(tmp_path)
    assert result["accepted"]
    assert result["actual_response_lengths"]["all_iterations"]["count"] == 80
    assert result["actual_response_lengths"]["formal"]["below_configured_max"] == 30
    assert result["wall_reduction"] == pytest.approx(.05)


def test_equal_formal_median_passes_no_regression_rule(tmp_path):
    fixture_series(tmp_path, candidate_seconds=100)
    assert compare_holdout(tmp_path)["accepted"]


def test_regression_rejects(tmp_path):
    fixture_series(tmp_path, candidate_seconds=100.01)
    assert not compare_holdout(tmp_path)["accepted"]


def test_warmup_trajectory_mismatch_rejects(tmp_path):
    fixture_series(tmp_path)
    change_workloads(tmp_path, lambda rows: rows[0]["trajectory"][0].update(logprob_fp32_sha256="different"))
    result = compare_holdout(tmp_path)
    assert not result["accepted"] and not result["all_trajectories_match"]


@pytest.mark.parametrize("mutator", [
    lambda rows: rows.pop(),
    lambda rows: rows[0].update(rollout_id=1),
    lambda rows: rows[0]["response_lengths"].__setitem__(0, 0),
    lambda rows: rows[0]["response_lengths"].__setitem__(0, 129),
    lambda rows: rows[0]["trajectory"][0].update(index=rows[0]["trajectory"][1]["index"]),
    lambda rows: rows[0]["trajectory"][0].update(reward=float("nan")),
])
def test_incomplete_or_invalid_raw_workload_rejects(tmp_path, mutator):
    fixture_series(tmp_path)
    change_workloads(tmp_path, mutator)
    with pytest.raises(RuntimeError):
        compare_holdout(tmp_path)


def test_source_changed_between_startups_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "inplace-mul/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_sha256"]["/other.py"] = "changed"
    save(path, manifest)
    with pytest.raises(RuntimeError, match="Source changed"):
        compare_holdout(tmp_path)


def test_candidate_retuned_in_both_startups_rejects(tmp_path):
    fixture_series(tmp_path)
    for variant in ("reference", "inplace-mul"):
        path = tmp_path / variant / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["source_sha256"]["/source/optimizer_inplace.py"] = "retuned"
        save(path, manifest)
    with pytest.raises(RuntimeError, match="implementation changed"):
        compare_holdout(tmp_path)


@pytest.mark.parametrize("fields", [
    dict(host="ai_hgx_05"), dict(prompt_data_sha256="wrong"), dict(rollout_seed=1234),
    dict(chat_template_kwargs={}), dict(profiled=True), dict(warmup=2),
])
def test_manifest_protocol_drift_rejects(tmp_path, fields):
    fixture_series(tmp_path)
    update(tmp_path / "inplace-mul/manifest.json", **fields)
    with pytest.raises(RuntimeError, match="manifest differs"):
        compare_holdout(tmp_path)


def test_unfrozen_protocol_edit_rejects(tmp_path):
    fixture_series(tmp_path)
    update(tmp_path / "protocol.json", host="ai_hgx_05")
    with pytest.raises(RuntimeError, match="Frozen protocol"):
        compare_holdout(tmp_path)


def test_weakened_acceptance_rejects_even_if_hash_rewritten(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol["acceptance"]["maximum_candidate_to_reference_median_ratio"] = 1.1
    save(path, protocol)
    (tmp_path / "protocol.sha256").write_text(digest(path))
    with pytest.raises(RuntimeError, match="acceptance rule changed"):
        compare_holdout(tmp_path)


def test_actual_argv_template_override_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "inplace-mul/argv.json"
    argv = json.loads(path.read_text())
    argv[-1] = '{"enable_thinking":true}'
    save(path, argv)
    with pytest.raises(RuntimeError, match="Actual chat template"):
        compare_holdout(tmp_path)


def test_missing_numerical_gate_rejects(tmp_path):
    fixture_series(tmp_path)
    update(tmp_path / "inplace-mul/results.json", candidate_gates=dict(passed=False))
    with pytest.raises(RuntimeError, match="Unaccepted independent"):
        compare_holdout(tmp_path)


def test_graph_fallback_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "inplace-mul/results.json"
    result = json.loads(path.read_text())
    result["native_graph_evidence"][0]["counts"]["eager_decode"] = 1
    save(path, result)
    with pytest.raises(RuntimeError, match="graph replay gate"):
        compare_holdout(tmp_path)


def test_unreleased_gpu_rejects(tmp_path):
    fixture_series(tmp_path)
    update(tmp_path / "reference/handover.json", remaining_gpu_pids="12345")
    with pytest.raises(RuntimeError, match="GPU release"):
        compare_holdout(tmp_path)


def test_runtime_environment_drift_rejects(tmp_path):
    fixture_series(tmp_path)
    update(tmp_path / "inplace-mul/environment-and-source-audit.json", installed_package_metadata={"torch": "new"})
    with pytest.raises(RuntimeError, match="Runtime stack"):
        compare_holdout(tmp_path)


def test_median_must_match_all_five_raw_formal_iterations(tmp_path):
    fixture_series(tmp_path)
    update(tmp_path / "inplace-mul/results.json", median_iteration_s=94)
    with pytest.raises(RuntimeError, match="raw timers"):
        compare_holdout(tmp_path)


def test_exactly_two_independent_startups_required(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "runs.json"
    runs = json.loads(path.read_text())
    runs.reverse()
    save(path, runs)
    with pytest.raises(RuntimeError, match="startup order"):
        compare_holdout(tmp_path)


def test_runner_passes_predeclared_inputs_and_host(tmp_path):
    protocol = fixture_series(tmp_path)
    command = command_for("infra-test", "inplace-mul", protocol)
    expected = {"--expected-host": HOST, "--optimizer-variant": "inplace-mul",
                "--gate-versions": "3", "--iterations": "10", "--warmup": "5",
                "--workload": "w1-eos", "--reward": "diagnostic",
                "--prompt-data": "/reserved.jsonl", "--rollout-seed": "4321"}
    assert all(command[command.index(key)+1] == value for key, value in expected.items())
    assert json.loads(command[command.index("--chat-template-kwargs")+1]) == {"enable_thinking": False}
