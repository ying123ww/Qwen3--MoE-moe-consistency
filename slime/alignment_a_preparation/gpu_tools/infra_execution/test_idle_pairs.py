"""Idle optimization cannot pass without exact trajectories and confirmed server idle."""
import json
from pathlib import Path

import pytest

from compare_idle_pairs import ACCEPTANCE, DATASET_SHA256, HOST, ORDER, compare_idle_pairs, digest
from run_idle_pairs import command_for


def save(path, value):
    path.write_text(json.dumps(value))


def update(path, **values):
    data = json.loads(path.read_text())
    data.update(values)
    save(path, data)


def jsonl(path, values):
    path.write_text("".join(json.dumps(row)+"\n" for row in values))


def mutate_rows(path, mutator):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutator(rows)
    jsonl(path, rows)


def fixture_series(tmp_path, opt_seconds=(90, 92), ref_idle=3.02, opt_idle=.12):
    protocol = dict(host=HOST, order=[list(x) for x in ORDER], iterations=10,
                    warmup=5, gate_versions=3, uninstrumented_warmups=2, formal=5,
                    optimizer_variant="inplace-mul", workload="w1-eos", reward="diagnostic",
                    rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                    prompt_data="/reserved.jsonl", prompt_data_sha256=DATASET_SHA256,
                    selected_optimizer_sha256="selected", restore_keepalive=False,
                    acceptance=ACCEPTANCE.copy())
    save(tmp_path / "protocol.json", protocol)
    (tmp_path / "protocol.sha256").write_text(digest(tmp_path / "protocol.json"))
    entries = []
    for pid, (pair, policy) in enumerate(ORDER, start=100):
        run = tmp_path / f"p{pair}-{policy}"
        (run / "metrics").mkdir(parents=True)
        save(run / "manifest.json", dict(
            host=HOST, driver_pid=pid, optimizer_variant="inplace-mul", idle_policy=policy,
            iterations=10, warmup=5, gate_versions=3, workload="w1-eos", reward="diagnostic",
            rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
            prompt_data="/reserved.jsonl", prompt_data_sha256=DATASET_SHA256,
            profiled=False, restore_keepalive=False,
            source_sha256={"/optimizer_inplace.py": "selected", "/server_control.py": "frozen"}))
        save(run / "state.json", dict(status="complete"))
        seconds = 100 if policy == "reference" else opt_seconds[pair-1]
        save(run / "results.json", dict(complete=True, candidate_gates=dict(passed=True), iterations=10,
            warmup_iterations=5, formal_iterations=5, median_iteration_s=seconds,
            native_graph_evidence=[dict(rank=i, counts=dict(full_replays=640)) for i in range(8)]))
        save(run / "argv.json", ["python", "train.py", "--prompt-data", "/reserved.jsonl",
            "--rollout-seed", "4321", "--apply-chat-template-kwargs", '{"enable_thinking":false}'])
        save(run / "runtime_env.json", dict(env_vars={"SLIME_ABORT_IDLE_POLICY": policy,
                                                        "SLIME_ABORT_EXPECTED_DP_SIZE": "2"}))
        save(run / "handover.json", dict(remaining_gpu_pids="", other_active_jobs=False,
                                         restore_keepalive=False))
        save(run / "environment-and-source-audit.json", dict(
            host=HOST, input_identities={"--prompt-data": dict(sha256=DATASET_SHA256)},
            installed_package_metadata={"torch": "same"}, sources_resolved_from_runtime_pythonpath={},
            python_executable="/python", gpu_identity_csv="same-eight-gpus"))
        jsonl(run / "iterations.jsonl", [dict(rollout_id=i, total_s=seconds,
            phases_s=dict(rollout_reward_data=6 if policy == "reference" else 3)) for i in range(10)])
        lengths = [12, 128, 20, 64, 30, 128, 40, 90]
        jsonl(run / "metrics/workload.jsonl", [dict(
            rollout_id=i, workload="w1-eos", samples=8, response_lengths=lengths,
            response_tokens=sum(lengths), prompt_sha256="same-prompts",
            trajectory=[dict(index=i*8+j, token_sha256="same-tokens", logprob_fp32_sha256="same-lps",
                             reward=j % 2) for j in range(8)],
            requests=[dict(sample_index=i*8+j, wall_s=.2, status="COMPLETED", response_length=lengths[j],
                           sampling_seed=4321+j % 2) for j in range(8)]) for i in range(10)])
        wall_s = ref_idle if policy == "reference" else opt_idle
        jsonl(run / "metrics/idle-poll.jsonl", [dict(
            rollout_id=i, server_url="http://localhost:12345", idle_policy=policy,
            succeeded=True, final_num_requests=0, wall_s=wall_s,
            sleep_s=max(0, wall_s-.02), poll_count=2, abort_count=2, expected_dp_size=2,
            pre_abort_query_count=1 if policy == "adaptive" else 0,
            observation_counts=[0, 0] if policy == "adaptive" else [1, 0],
            freshness_baseline_epoch_s=1000.0, last_snapshot_epoch_s=[1000.0, 1000.1]) for i in range(10)])
        entries.append(dict(pair=pair, idle_policy=policy, run=str(run)))
    save(tmp_path / "runs.json", entries)
    return protocol


def target(tmp_path, name="metrics/idle-poll.jsonl", member="p1-adaptive"):
    return tmp_path / member / name


def test_two_new_pairs_pass_with_all_requests_and_formal_aggregate_replays(tmp_path):
    fixture_series(tmp_path)
    result = compare_idle_pairs(tmp_path)
    assert result["accepted"] and result["all_trajectories_match"]
    assert result["median_paired_wall_reduction"] == pytest.approx(.09)
    for pair in result["pairs"]:
        assert pair["candidate"]["all_requests_count"] == 80
        assert len(pair["candidate"]["iterations"]) == 10
        assert len(pair["candidate"]["native_graph_formal_aggregate"]) == 8
        assert pair["candidate"]["idle"]["median_formal_wall_s"] == .12


@pytest.mark.parametrize("fields", [
    dict(idle_policy="reference"), dict(succeeded=False), dict(final_num_requests=1),
    dict(final_num_requests=-1), dict(final_num_requests=False), dict(poll_count=0),
    dict(abort_count=0), dict(wall_s=float("nan")), dict(sleep_s=10), dict(rollout_id=-1),
    dict(server_url=""),
])
def test_each_call_including_warmups_requires_real_idle_and_policy_evidence(tmp_path, fields):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), lambda rows: rows[0].update(fields))
    with pytest.raises(RuntimeError):
        compare_idle_pairs(tmp_path)


@pytest.mark.parametrize("mutation", [
    lambda rows: rows.pop(), lambda rows: rows.append(rows[0].copy()),
    lambda rows: rows[0].update(server_url="different-server"),
])
def test_missing_duplicate_or_changed_server_rejects(tmp_path, mutation):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), mutation)
    with pytest.raises(RuntimeError):
        compare_idle_pairs(tmp_path)


def test_reference_without_observed_three_second_wait_does_not_establish_hypothesis(tmp_path):
    fixture_series(tmp_path, ref_idle=2.8)
    result = compare_idle_pairs(tmp_path)
    assert not result["accepted"] and not result["all_idle_targets_met"]


def test_adaptive_real_idle_longer_than_target_is_not_claimed_as_success(tmp_path):
    fixture_series(tmp_path, opt_idle=.51)
    assert not compare_idle_pairs(tmp_path)["accepted"]


def test_wait_target_uses_concurrent_server_maximum_then_formal_median(tmp_path):
    fixture_series(tmp_path)
    for pair, policy in ORDER:
        path = target(tmp_path, member=f"p{pair}-{policy}")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows += [dict(row, server_url="http://localhost:67890", wall_s=.01, sleep_s=0) for row in rows]
        jsonl(path, rows)
    result = compare_idle_pairs(tmp_path)
    assert result["accepted"]
    assert result["pairs"][0]["reference"]["idle"]["median_formal_wall_s"] == 3.02


@pytest.mark.parametrize("seconds", [(90, 101), (99, 99), (100, 100)])
def test_both_pairs_must_improve_and_paired_median_must_reach_two_percent(tmp_path, seconds):
    fixture_series(tmp_path, opt_seconds=seconds)
    assert not compare_idle_pairs(tmp_path)["accepted"]


def test_warmup_trajectory_mismatch_rejects(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/workload.jsonl"),
                lambda rows: rows[0]["trajectory"][0].update(logprob_fp32_sha256="different"))
    assert not compare_idle_pairs(tmp_path)["accepted"]


def test_same_pair_matching_but_different_across_pairs_rejects(tmp_path):
    fixture_series(tmp_path)
    for policy in ("reference", "adaptive"):
        mutate_rows(target(tmp_path, "metrics/workload.jsonl", f"p2-{policy}"),
                    lambda rows: rows[0]["trajectory"][0].update(token_sha256="different"))
    assert not compare_idle_pairs(tmp_path)["accepted"]


def test_request_status_changes_reject_even_when_tokens_match(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/workload.jsonl"),
                lambda rows: rows[0]["requests"][0].update(status="ABORTED"))
    assert not compare_idle_pairs(tmp_path)["accepted"]


def test_all_requests_required(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/workload.jsonl"), lambda rows: rows[0]["requests"].pop())
    with pytest.raises(RuntimeError, match="per-request"):
        compare_idle_pairs(tmp_path)


def test_source_change_rejects(tmp_path):
    fixture_series(tmp_path)
    path = target(tmp_path, "manifest.json")
    manifest = json.loads(path.read_text())
    manifest["source_sha256"]["/server_control.py"] = "changed"
    save(path, manifest)
    with pytest.raises(RuntimeError, match="Source changed"):
        compare_idle_pairs(tmp_path)


@pytest.mark.parametrize("fields", [dict(idle_policy="reference"), dict(optimizer_variant="reference"),
    dict(host="ai_hgx_05"), dict(prompt_data_sha256="changed"), dict(profiled=True)])
def test_wrong_manifest_policy_optimizer_or_workload_rejects(tmp_path, fields):
    fixture_series(tmp_path)
    update(target(tmp_path, "manifest.json"), **fields)
    with pytest.raises(RuntimeError, match="manifest differs"):
        compare_idle_pairs(tmp_path)


def test_runtime_policy_must_match_manifest(tmp_path):
    fixture_series(tmp_path)
    update(target(tmp_path, "runtime_env.json"), env_vars={"SLIME_ABORT_IDLE_POLICY": "reference"})
    with pytest.raises(RuntimeError, match="runtime idle policy"):
        compare_idle_pairs(tmp_path)


def test_missing_numerical_gate_rejects(tmp_path):
    fixture_series(tmp_path)
    update(target(tmp_path, "results.json"), candidate_gates=dict(passed=False))
    with pytest.raises(RuntimeError, match="Unaccepted independent"):
        compare_idle_pairs(tmp_path)


def test_graph_fallback_rejects(tmp_path):
    fixture_series(tmp_path)
    path = target(tmp_path, "results.json")
    result = json.loads(path.read_text())
    result["native_graph_evidence"][0]["counts"]["eager_decode"] = 1
    save(path, result)
    with pytest.raises(RuntimeError, match="graph replay"):
        compare_idle_pairs(tmp_path)


def test_unreleased_gpu_rejects(tmp_path):
    fixture_series(tmp_path)
    update(target(tmp_path, "handover.json"), remaining_gpu_pids="123")
    with pytest.raises(RuntimeError, match="GPU release"):
        compare_idle_pairs(tmp_path)


def test_wrong_startup_order_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "runs.json"
    entries = json.loads(path.read_text())
    entries.reverse()
    save(path, entries)
    with pytest.raises(RuntimeError, match="startup order"):
        compare_idle_pairs(tmp_path)


def test_reused_driver_pid_rejects(tmp_path):
    fixture_series(tmp_path)
    update(target(tmp_path, "manifest.json"), driver_pid=100)
    with pytest.raises(RuntimeError, match="startup process"):
        compare_idle_pairs(tmp_path)


def test_unfrozen_protocol_edit_rejects(tmp_path):
    fixture_series(tmp_path)
    update(tmp_path / "protocol.json", host="ai_hgx_05")
    with pytest.raises(RuntimeError, match="Frozen idle protocol"):
        compare_idle_pairs(tmp_path)


def test_weakened_acceptance_with_rewritten_protocol_hash_rejects(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol["acceptance"]["maximum_adaptive_formal_idle_median_s"] = 9
    save(path, protocol)
    (tmp_path / "protocol.sha256").write_text(digest(path))
    with pytest.raises(RuntimeError, match="acceptance rule changed"):
        compare_idle_pairs(tmp_path)


def test_runner_keeps_accepted_optimizer_fixed_and_explicit_new_host(tmp_path):
    protocol = fixture_series(tmp_path)
    command = command_for("infra-idle-test", "adaptive", protocol)
    expected = {"--expected-host": HOST, "--optimizer-variant": "inplace-mul", "--idle-policy": "adaptive",
                "--gate-versions": "3", "--iterations": "10", "--warmup": "5", "--rollout-seed": "4321",
                "--prompt-data": "/reserved.jsonl", "--workload": "w1-eos", "--reward": "diagnostic"}
    assert all(command[command.index(key)+1] == value for key, value in expected.items())
    assert json.loads(command[command.index("--chat-template-kwargs")+1]) == {"enable_thinking": False}


@pytest.mark.parametrize("fields", [
    dict(expected_dp_size=1), dict(expected_dp_size=True), dict(expected_dp_size=None),
    dict(pre_abort_query_count=0), dict(pre_abort_query_count=2), dict(pre_abort_query_count=True),
    dict(poll_count=1), dict(observation_counts=[1, 0]), dict(observation_counts=[0]),
    dict(observation_counts=[False, False]), dict(observation_counts=None),
    dict(freshness_baseline_epoch_s=None), dict(freshness_baseline_epoch_s=float("nan")),
    dict(freshness_baseline_epoch_s=0), dict(freshness_baseline_epoch_s=True),
    dict(last_snapshot_epoch_s=[999.9, 1000.1]), dict(last_snapshot_epoch_s=[1000.0, 999.9]),
    dict(last_snapshot_epoch_s=[1000.0]), dict(last_snapshot_epoch_s=None),
    dict(last_snapshot_epoch_s=[1000.0, float("inf")]),
])
def test_adaptive_requires_actual_two_dp_freshness_proof(tmp_path, fields):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), lambda rows: rows[0].update(fields))
    with pytest.raises(RuntimeError):
        compare_idle_pairs(tmp_path)


@pytest.mark.parametrize("fields", [dict(expected_dp_size=1), dict(pre_abort_query_count=1),
                                     dict(pre_abort_query_count=None)])
def test_reference_actual_dp_and_no_pre_abort_query_are_verified(tmp_path, fields):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, member="p1-reference"), lambda rows: rows[0].update(fields))
    with pytest.raises(RuntimeError):
        compare_idle_pairs(tmp_path)


@pytest.mark.parametrize("value", [None, "1", 2, "02"])
def test_runtime_expected_dp_size_must_be_explicit_two(tmp_path, value):
    fixture_series(tmp_path)
    update(target(tmp_path, "runtime_env.json"), env_vars={"SLIME_ABORT_IDLE_POLICY": "adaptive",
                                                         "SLIME_ABORT_EXPECTED_DP_SIZE": value})
    with pytest.raises(RuntimeError, match="runtime abort-idle DP size"):
        compare_idle_pairs(tmp_path)
