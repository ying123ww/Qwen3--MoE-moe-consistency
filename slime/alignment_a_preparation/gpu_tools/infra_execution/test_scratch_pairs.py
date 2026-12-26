"""Scratch adoption needs actual class/source, every rank's reused pool and unchanged trajectories."""
import json
from pathlib import Path

import pytest

from compare_scratch_pairs import (ACCEPTANCE, DATASET_SHA256, HOST, MAX_BYTES, ORDER,
                                   compare_scratch_pairs, digest)
from run_scratch_pairs import command_for, validate_cpu_pilot
from validate_candidate import WRAPPER_CLASSES


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def update(path, **values):
    data = json.loads(path.read_text())
    data.update(values)
    save(path, data)


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def mutate_rows(path, mutator):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutator(rows)
    jsonl(path, rows)


def pool(**changes):
    return dict(dict(max_bytes=MAX_BYTES, capacity_bytes=128, allocations=1, reuses=100,
                     fallbacks={}), **changes)


def fixture_series(tmp_path, opt_seconds=(95, 96), idle=.12):
    source_bytes = {"/source/infra_execution/optimizer_inplace.py": b"accepted in-place source\n",
                    "/source/infra_execution/optimizer_scratch.py": b"selected scratch source\n"}
    archives = {}
    for source, data in source_bytes.items():
        archive = tmp_path / "archives" / Path(source).name
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(data)
        archives[source] = str(archive)
    source_hashes = {source: digest(archive) for source, archive in archives.items()}
    for cls in WRAPPER_CLASSES:
        source_hashes["/source/"+cls.replace(".", "/")+".py"] = "a"*64
    inplace_hash = source_hashes["/source/infra_execution/optimizer_inplace.py"]
    scratch_hash = source_hashes["/source/infra_execution/optimizer_scratch.py"]
    protocol = dict(host=HOST, order=[list(x) for x in ORDER], iterations=10, warmup=5,
                    gate_versions=3, uninstrumented_warmups=2, formal=5, idle_policy="adaptive",
                    workload="w1-eos", reward="diagnostic", rollout_seed=4321,
                    chat_template_kwargs={"enable_thinking": False}, prompt_data="/reserved.jsonl",
                    prompt_data_sha256=DATASET_SHA256, selected_optimizer_sha256=inplace_hash,
                    selected_scratch_sha256=scratch_hash, restore_keepalive=False,
                    acceptance=ACCEPTANCE.copy())
    save(tmp_path / "protocol.json", protocol)
    (tmp_path / "protocol.sha256").write_text(digest(tmp_path / "protocol.json"))
    entries = []
    for pid, (pair, variant) in enumerate(ORDER, start=100):
        run = tmp_path / f"p{pair}-{variant}"
        (run / "metrics").mkdir(parents=True)
        manifest = dict(host=HOST, driver_pid=pid, optimizer_variant=variant, idle_policy="adaptive",
                        iterations=10, warmup=5, gate_versions=3, workload="w1-eos", reward="diagnostic",
                        rollout_seed=4321, chat_template_kwargs={"enable_thinking": False},
                        prompt_data="/reserved.jsonl", prompt_data_sha256=DATASET_SHA256,
                        profiled=False, restore_keepalive=False, source_sha256=source_hashes,
                        source_snapshots=archives)
        save(run / "manifest.json", manifest)
        save(run / "state.json", dict(status="complete"))
        seconds = 100 if variant == "inplace-mul" else opt_seconds[pair-1]
        save(run / "results.json", dict(complete=True, candidate_gates=dict(passed=True), iterations=10,
            warmup_iterations=5, formal_iterations=5, median_iteration_s=seconds,
            native_graph_evidence=[dict(rank=i, counts=dict(full_replays=640)) for i in range(8)]))
        save(run / "argv.json", ["python", "train.py", "--prompt-data", "/reserved.jsonl", "--rollout-seed",
            "4321", "--apply-chat-template-kwargs", '{"enable_thinking":false}'])
        save(run / "runtime_env.json", dict(env_vars={"SLIME_ABORT_IDLE_POLICY": "adaptive",
             "SLIME_ABORT_EXPECTED_DP_SIZE": "2", "SLIME_INFRA_OPTIMIZER_VARIANT": variant,
             "TMPDIR": "/tmp/owned-"+run.name, "TMP": "/tmp/owned-"+run.name,
             "OMP_NUM_THREADS": "4", "CUDA_HOME": str(run.resolve())+"/cuda",
             "TRITON_CACHE_DIR": "/dev/shm/"+run.name+"/triton"}))
        save(run / "handover.json", dict(remaining_gpu_pids="", other_active_jobs=False,
                                         restore_keepalive=False))
        save(run / "environment-and-source-audit.json", dict(
            host=HOST, input_identities={"--prompt-data": dict(sha256=DATASET_SHA256)},
            installed_package_metadata={"torch": "same"}, sources_resolved_from_runtime_pythonpath={},
            python_executable="/python", gpu_identity_csv="same-eight-gpus"))
        jsonl(run / "iterations.jsonl", [dict(rollout_id=i, total_s=seconds,
            phases_s=dict(rollout_reward_data=3)) for i in range(10)])
        lengths = [12, 128, 20, 64, 30, 128, 40, 90]
        jsonl(run / "metrics/workload.jsonl", [dict(
            rollout_id=i, workload="w1-eos", samples=8, response_lengths=lengths,
            response_tokens=sum(lengths), prompt_sha256="same-prompts",
            trajectory=[dict(index=i*8+j, token_sha256="same-tokens", logprob_fp32_sha256="same-lps",
                             reward=j % 2) for j in range(8)],
            requests=[dict(sample_index=i*8+j, wall_s=.2, status="COMPLETED", response_length=lengths[j],
                           sampling_seed=4321+j % 2) for j in range(8)]) for i in range(10)])
        jsonl(run / "metrics/idle-poll.jsonl", [dict(
            rollout_id=i, server_url="http://localhost:12345", idle_policy="adaptive", succeeded=True,
            final_num_requests=0, wall_s=idle, sleep_s=max(0, idle-.02), poll_count=2, abort_count=1,
            expected_dp_size=2, pre_abort_query_count=1, observation_counts=[0, 0],
            freshness_baseline_epoch_s=1000., last_snapshot_epoch_s=[1000., 1000.1]) for i in range(10)])
        source = "/source/infra_execution/optimizer_"+("inplace.py" if variant == "inplace-mul" else "scratch.py")
        cls = "optimizer_inplace.InplaceStatelessAdam" if variant == "inplace-mul" else "optimizer_scratch.ScratchStatelessAdam"
        wrappers = [dict(class_name=cls, source="/source/"+cls.replace(".", "/")+".py", source_sha256="a"*64)
                    for cls in WRAPPER_CLASSES]
        for rank in range(8):
            objects = [dict(class_name=cls, source=source, source_sha256=source_hashes[source]) for _ in range(2)]
            jsonl(run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl", [dict(
                rank=rank, rollout_id=0, stateless_adam=True, reset_optimizer_states=True,
                cpu_master_tensors=2, cpu_master_elements=48, pinned_cpu_master_tensors=2,
                optimizer_objects=objects+wrappers,
                cpu_master_layouts=[dict(shape=[32], stride=[1], numel=32),
                                    dict(shape=[4, 4], stride=[4, 1], numel=16)])])
            if variant == "scratch":
                jsonl(run / "metrics" / f"scratch-rank-{rank}.jsonl", [dict(
                    rank=rank, rollout_id=i, **pool(reuses=(i+1)*2-1)) for i in range(10)])
        entries.append(dict(pair=pair, variant=variant, run=str(run)))
    save(tmp_path / "runs.json", entries)
    cpu_dir = (tmp_path / "cpu-pilot").resolve()
    fixture_cpu_pilot(cpu_dir, {Path(name).name: data for name, data in source_bytes.items()})
    cpu = json.loads((cpu_dir / "result.json").read_text())
    from compare_scratch_pairs import layout_summary
    shape_run = Path(cpu["shape_source_run"])
    layouts = [layout_summary(json.loads((shape_run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl").read_text()))
               for rank in range(8)]
    protocol.update(cpu_pilot=str(cpu_dir), accepted_idle_runs=[str(shape_run)]+[str(tmp_path / f"e06-other-{i}") for i in range(3)],
                    cpu_shape_source_run=str(shape_run), cpu_shape_source_sha256=cpu["shape_source_sha256"],
                    cpu_master_layouts=layouts, accepted_idle_source_sha256=source_hashes,
                    source_sha256=source_hashes,
                    frozen_inputs_sha256={str(cpu_dir / "result.json"): digest(cpu_dir / "result.json")})
    save(tmp_path / "protocol.json", protocol)
    (tmp_path / "protocol.sha256").write_text(digest(tmp_path / "protocol.json"))
    return protocol


def target(tmp_path, name="metrics/scratch-rank-0.jsonl", member="p1-scratch"):
    return tmp_path / member / name


def test_real_class_sources_pool_and_same_trajectories_required_for_adoption(tmp_path):
    fixture_series(tmp_path)
    result = compare_scratch_pairs(tmp_path)
    assert result["accepted"]
    assert result["median_paired_wall_reduction"] == pytest.approx(.045)
    assert result["all_rank_scratch_pool_gates_passed"]
    ref = result["pairs"][0]["reference"]
    opt = result["pairs"][0]["candidate"]
    assert ref["idle"]["median_formal_wall_s"] == .12  # No old reference-3s gate.
    assert ref["scratch_pool"] is None
    assert len(opt["scratch_pool"]) == 8
    assert opt["all_requests_count"] == 80


@pytest.mark.parametrize("fields", [dict(max_bytes=MAX_BYTES+1), dict(capacity_bytes=MAX_BYTES+1),
    dict(capacity_bytes=129), dict(capacity_bytes=0), dict(allocations=0), dict(reuses=0),
    dict(fallbacks={"busy": 1}), dict(fallbacks={"layout_or_dtype": 1}),
    dict(fallbacks={"storage_alias": 1}), dict(fallbacks={"empty_or_over_limit": 1}),
    dict(fallbacks={"unexpected_reason": 1}), dict(fallbacks={"busy": -1}), dict(fallbacks=None),
    dict(reuses=True), dict(rank=1), dict(rollout_id=-1)])
def test_every_rank_iteration_proves_bounded_real_use_without_fallback(tmp_path, fields):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), lambda rows: rows[0].update(fields))
    with pytest.raises(RuntimeError):
        compare_scratch_pairs(tmp_path)


@pytest.mark.parametrize("mutator", [lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
    lambda rows: rows[5].update(reuses=rows[4]["reuses"]),
    lambda rows: rows[5].update(allocations=0), lambda rows: rows[5].update(capacity_bytes=64)])
def test_complete_monotonic_actual_pool_evidence_required(tmp_path, mutator):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), mutator)
    with pytest.raises(RuntimeError):
        compare_scratch_pairs(tmp_path)


def test_all_eight_ranks_required(tmp_path):
    fixture_series(tmp_path)
    target(tmp_path, "metrics/scratch-rank-7.jsonl").unlink()
    with pytest.raises(RuntimeError, match="eight-rank"):
        compare_scratch_pairs(tmp_path)


def test_reference_cannot_secretly_use_scratch(tmp_path):
    fixture_series(tmp_path)
    jsonl(target(tmp_path, member="p1-inplace-mul"), [])
    with pytest.raises(RuntimeError, match="Reference run unexpectedly"):
        compare_scratch_pairs(tmp_path)


@pytest.mark.parametrize("field,value", [("class_name", "optimizer_inplace.InplaceStatelessAdam"),
                                         ("source_sha256", "changed")])
def test_observed_actual_optimizer_class_and_source_are_checked(tmp_path, field, value):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/optimizer-identity-rank-0.jsonl"),
                lambda rows: rows[0]["optimizer_objects"][0].update({field: value}))
    with pytest.raises(RuntimeError, match="Actual CPU optimizer"):
        compare_scratch_pairs(tmp_path)


def test_source_archive_bytes_must_match_observed_source_sha(tmp_path):
    fixture_series(tmp_path)
    (tmp_path / "archives/optimizer_scratch.py").write_text("retuned")
    with pytest.raises(RuntimeError, match="Archived optimizer source SHA"):
        compare_scratch_pairs(tmp_path)


@pytest.mark.parametrize("fields", [dict(cpu_master_layouts=[]), dict(cpu_master_elements=49)])
def test_actual_master_layout_coverage_required(tmp_path, fields):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/optimizer-identity-rank-0.jsonl"), lambda rows: rows[0].update(fields))
    with pytest.raises(RuntimeError, match="layout"):
        compare_scratch_pairs(tmp_path)


def test_noncontiguous_actual_layout_not_eligible(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/optimizer-identity-rank-0.jsonl"),
                lambda rows: rows[0]["cpu_master_layouts"][1].update(stride=[1, 4]))
    with pytest.raises(RuntimeError, match="not contiguous"):
        compare_scratch_pairs(tmp_path)


def test_actual_layouts_must_be_identical_across_startups(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/optimizer-identity-rank-0.jsonl"),
                lambda rows: rows[0]["cpu_master_layouts"][1].update(shape=[16], stride=[1]))
    with pytest.raises(RuntimeError, match="layouts differ"):
        compare_scratch_pairs(tmp_path)


def test_runtime_environment_cannot_change_threads_or_determinism(tmp_path):
    fixture_series(tmp_path)
    path = target(tmp_path, "runtime_env.json")
    value = json.loads(path.read_text())
    value["env_vars"]["OMP_NUM_THREADS"] = "8"
    save(path, value)
    with pytest.raises(RuntimeError, match="Runtime environment changed"):
        compare_scratch_pairs(tmp_path)


@pytest.mark.parametrize("fields", [dict(idle_policy="reference"), dict(expected_dp_size=1),
    dict(last_snapshot_epoch_s=[999., 1001.]), dict(succeeded=False)])
def test_existing_adaptive_fresh_two_dp_idle_guard_must_keep_passing(tmp_path, fields):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/idle-poll.jsonl"), lambda rows: rows[0].update(fields))
    with pytest.raises(RuntimeError):
        compare_scratch_pairs(tmp_path)


def test_warmup_trajectory_mismatch_rejects(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path, "metrics/workload.jsonl"),
                lambda rows: rows[0]["trajectory"][0].update(logprob_fp32_sha256="different"))
    assert not compare_scratch_pairs(tmp_path)["accepted"]


@pytest.mark.parametrize("seconds", [(95, 101), (99, 99), (100, 100)])
def test_both_pairs_improve_with_two_percent_median_required(tmp_path, seconds):
    fixture_series(tmp_path, opt_seconds=seconds)
    assert not compare_scratch_pairs(tmp_path)["accepted"]


def test_adaptive_idle_regression_does_not_pass_on_optimizer_speedalone(tmp_path):
    fixture_series(tmp_path, idle=.6)
    assert not compare_scratch_pairs(tmp_path)["accepted"]


def test_runner_keeps_adaptive_idle_fixed_for_both_optimizer_variants(tmp_path):
    protocol = fixture_series(tmp_path)
    for variant in ("inplace-mul", "scratch"):
        command = command_for("infra-scratch-test", variant, protocol)
        expected = {"--expected-host": HOST, "--optimizer-variant": variant, "--idle-policy": "adaptive",
                    "--gate-versions": "3", "--iterations": "10", "--warmup": "5", "--rollout-seed": "4321"}
        assert all(command[command.index(key)+1] == value for key, value in expected.items())


def fixture_cpu_pilot(tmp_path, source_bytes=None):
    import hashlib
    import statistics
    import torch
    from compare_scratch_pairs import layout_summary
    tmp_path.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in ("optimizer_inplace.py", "optimizer_scratch.py", "stateless_adam.py", "infra-scratch-cpu-pilot.py"):
        path = tmp_path / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((source_bytes or {}).get(name, name.encode()))
        sources[str(path)] = digest(path)
    selected = sources[str(tmp_path / "source/optimizer_inplace.py")]
    shape_run = (tmp_path / "e06-source").resolve()
    save(shape_run / "manifest.json", dict(host=HOST, optimizer_variant="inplace-mul", source_sha256=sources))
    save(shape_run / "state.json", dict(status="complete"))
    shape, config = {}, {}
    cpu_config = dict(lr=1e-6, betas=[.9, .98], eps=1e-8, weight_decay=0.,
                      bias_correction=True, adam_w_mode=True, maximize=False, use_decoupled_grad=False)
    for rank in range(8):
        path = shape_run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl"
        identity = dict(rank=rank, cpu_master_tensors=2, cpu_master_elements=48,
            cpu_master_layouts=[dict(shape=[32], stride=[1], numel=32), dict(shape=[4, 4], stride=[4, 1], numel=16)],
            optimizer_objects=[dict(class_name="optimizer_inplace.InplaceStatelessAdam", source_sha256=selected)]*2)
        jsonl(path, [identity])
        shape[str(path)] = digest(path)
        packet = shape_run / "optimizer-gate" / f"samples-rank-{rank}-rollout-0.pt"
        packet.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(rank=rank, rollout_id=0, samples=[dict(config=cpu_config)]*2), packet)
        config[str(packet)] = digest(packet)
    order = [["inplace-mul", "scratch"], ["scratch", "inplace-mul"], ["inplace-mul", "scratch"]]
    memory = "Pageable CPU tensors; actual training masters/gradients are pinned; NUMA placement not reproduced"
    protocol = dict(host=HOST, self_test=False, source_sha256=sources, identity_sha256={**shape, **config},
        identity_run=str(shape_run), shape_source_run=str(shape_run), shape_source_sha256=shape,
        optimizer_config_source_sha256=config, memory_placement=memory, optimizer_config=cpu_config,
        order=order, ranks=8, warmup_steps=2, formal_steps=5, omp_threads_per_rank=4,
        cuda_visible_devices="", retained_scratch_cap_bytes_per_rank=MAX_BYTES,
        rank_tensor_counts=[2]*8, rank_elements=[48]*8)
    save(tmp_path / "protocol.json", protocol)
    per_rank, pools, all_rows = [], [], []
    for rank in range(8):
        rows, calls = [], 0
        for rep, variants in enumerate(order):
            for variant in variants:
                for step in range(7):
                    if variant == "scratch":
                        calls += 2
                    snapshot = pool(capacity_bytes=128 if calls else 0, allocations=1 if calls else 0,
                                    reuses=calls-1 if calls else 0)
                    rows.append(dict(round=rep, variant=variant, step=step, warmup=step < 2,
                        seconds=(10 if variant == "inplace-mul" else 9) + rank*.01 + step*.001,
                        sha256=hashlib.sha256(f"{rank}-{rep}-{step}".encode()).hexdigest(), pool=snapshot))
        raw = dict(rank=rank, status="complete", cuda_initialized=False, torch_num_threads=4,
                   deterministic_algorithms=True, fill_uninitialized_memory=True,
                   num_parameters=2, elements=48, rows=rows, pool=rows[-1]["pool"])
        report = (tmp_path / f"rank-{rank}.json").resolve()
        save(report, raw)
        pools.append(raw["pool"])
        per_rank.append(dict(rank=rank, cuda_initialized=False, torch_num_threads=4,
                             cpu_master_tensors=2, cpu_master_elements=48, pool=raw["pool"],
                             report=str(report), report_sha256=digest(report)))
        all_rows.append({(row["round"], row["variant"], row["step"]): row for row in rows})
    rounds = []
    for rep in range(3):
        times = {variant: [max(all_rows[rank][rep, variant, step]["seconds"] for rank in range(8))
                           for step in range(2, 7)] for variant in order[0]}
        before, after = (statistics.median(times[variant]) for variant in order[0])
        rounds.append(dict(round=rep, max_rank_step_seconds=times,
                           inplace_median_s=before, scratch_median_s=after, reduction=1-after/before))
    result = dict(status="complete", accepted=True, accepted_for_gpu_gate=True, self_test=False,
                  cuda_initialized=False, sources_and_identity_unchanged=True,
                  all_rank_all_step_fp32_sha256_equal=True, no_fallbacks_or_pool_over_limit=True,
                  median_paired_cpu_reduction=statistics.median(row["reduction"] for row in rounds),
                  rounds=rounds, paired_reductions=[row["reduction"] for row in rounds], source_sha256=sources,
                  selected_candidate_sha256=sources[str(tmp_path / "source/optimizer_scratch.py")],
                  shape_source_run=str(shape_run), shape_source_sha256=shape,
                  optimizer_config_source_sha256=config, memory_placement=memory,
                  per_rank=per_rank, pools=pools)
    save(tmp_path / "result.json", result)
    save(tmp_path / "state.json", dict(status="complete"))
    return selected


def test_real_complete_cpu_pilot_prerequisite_passes(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    result, _, scratch_sha = validate_cpu_pilot(tmp_path, selected)
    assert result["accepted"] and len(scratch_sha) == 64


@pytest.mark.parametrize("fields", [dict(self_test=True), dict(accepted=False),
    dict(accepted_for_gpu_gate=False), dict(cuda_initialized=True), dict(sources_and_identity_unchanged=False),
    dict(all_rank_all_step_fp32_sha256_equal=False), dict(no_fallbacks_or_pool_over_limit=False),
    dict(median_paired_cpu_reduction=.049), dict(median_paired_cpu_reduction=float("nan")),
    dict(selected_candidate_sha256="retuned"), dict(shape_source_sha256={}), dict(per_rank=[]), dict(pools=[])])
def test_cpu_pilot_selftest_unsafe_or_unqualified_results_cannot_launch_gpu(tmp_path, fields):
    selected = fixture_cpu_pilot(tmp_path)
    update(tmp_path / "result.json", **fields)
    with pytest.raises(RuntimeError):
        validate_cpu_pilot(tmp_path, selected)


def test_cpu_pilot_candidate_source_cannot_change_after_acceptance(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    (tmp_path / "source/optimizer_scratch.py").write_text("retuned")
    with pytest.raises(RuntimeError, match="inputs changed"):
        validate_cpu_pilot(tmp_path, selected)


def test_cpu_pilot_actual_shape_inputs_cannot_change_after_acceptance(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    (tmp_path / "e06-source/metrics/optimizer-identity-rank-0.jsonl").write_text("changed")
    with pytest.raises(RuntimeError, match="inputs changed"):
        validate_cpu_pilot(tmp_path, selected)


def update_cpu_raw(tmp_path, rank, mutate):
    path = tmp_path / f"rank-{rank}.json"
    data = json.loads(path.read_text())
    mutate(data)
    save(path, data)
    result_path = tmp_path / "result.json"
    result = json.loads(result_path.read_text())
    next(row for row in result["per_rank"] if row["rank"] == rank)["report_sha256"] = digest(path)
    save(result_path, result)


@pytest.mark.parametrize("mutate", [lambda raw: raw.update(rows=[]),
    lambda raw: raw["rows"].pop(), lambda raw: raw["rows"].append(raw["rows"][0]),
    lambda raw: raw["rows"][7].update(sha256="f"*64),
    lambda raw: raw["rows"][9].update(seconds=100.),
    lambda raw: raw.update(deterministic_algorithms=False),
    lambda raw: raw.update(fill_uninitialized_memory=False),
    lambda raw: raw.update(num_parameters=1),
    lambda raw: raw["rows"][7]["pool"].update(reuses=0),
    lambda raw: raw["rows"][7]["pool"].update(fallbacks={"busy": 1}),
    lambda raw: raw["rows"][8]["pool"].update(capacity_bytes=64),
    lambda raw: raw["rows"][0]["pool"].update(capacity_bytes=128),
    lambda raw: raw["rows"][14]["pool"].update(reuses=999)])
def test_cpu_pilot_raw_workers_override_accepted_summary_even_when_report_sha_is_current(tmp_path, mutate):
    selected = fixture_cpu_pilot(tmp_path)
    update_cpu_raw(tmp_path, 0, mutate)
    with pytest.raises(RuntimeError):
        validate_cpu_pilot(tmp_path, selected)


def test_cpu_warmup_updates_are_also_covered_by_independent_hash_gate(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    update_cpu_raw(tmp_path, 7, lambda raw: raw["rows"][7].update(sha256="f"*64))
    with pytest.raises(RuntimeError, match="hashes differ"):
        validate_cpu_pilot(tmp_path, selected)


def test_cpu_summary_cannot_inflate_measured_five_percent_gain(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    update(tmp_path / "result.json", median_paired_cpu_reduction=.9)
    with pytest.raises(RuntimeError, match="5%"):
        validate_cpu_pilot(tmp_path, selected)


def test_cpu_shape_source_must_be_an_accepted_e06_run(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    with pytest.raises(RuntimeError, match="accepted E06"):
        validate_cpu_pilot(tmp_path, selected, [tmp_path / "a-different-run"])


def test_cpu_config_sources_are_verified_beyond_file_hashes(tmp_path):
    import torch
    selected = fixture_cpu_pilot(tmp_path)
    packet = tmp_path / "e06-source/optimizer-gate/samples-rank-3-rollout-0.pt"
    data = torch.load(packet, weights_only=False)
    data["samples"][0]["config"]["betas"] = [.9, .999]
    torch.save(data, packet)
    for filename in ["protocol.json", "result.json"]:
        value = json.loads((tmp_path / filename).read_text())
        value["optimizer_config_source_sha256"][str(packet)] = digest(packet)
        if filename == "protocol.json":
            value["identity_sha256"][str(packet)] = digest(packet)
        save(tmp_path / filename, value)
    with pytest.raises(RuntimeError, match="configs"):
        validate_cpu_pilot(tmp_path, selected)


def test_cpu_shape_order_cannot_change_without_matching_raw_worker_elements(tmp_path):
    selected = fixture_cpu_pilot(tmp_path)
    path = tmp_path / "e06-source/metrics/optimizer-identity-rank-0.jsonl"
    mutate_rows(path, lambda rows: rows[0].update(cpu_master_elements=49))
    for filename in ["protocol.json", "result.json"]:
        value = json.loads((tmp_path / filename).read_text())
        value["shape_source_sha256"][str(path)] = digest(path)
        if filename == "protocol.json":
            value["identity_sha256"][str(path)] = digest(path)
        save(tmp_path / filename, value)
    with pytest.raises(RuntimeError, match="layout"):
        validate_cpu_pilot(tmp_path, selected)


def test_gpu_pool_monotonic_but_partial_master_coverage_is_rejected(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), lambda rows: rows[5].update(reuses=rows[5]["reuses"]-1))
    with pytest.raises(RuntimeError, match="every actual master"):
        compare_scratch_pairs(tmp_path)


def test_gpu_pool_cannot_stay_smaller_than_largest_actual_master(tmp_path):
    fixture_series(tmp_path)
    mutate_rows(target(tmp_path), lambda rows: [row.update(capacity_bytes=64) for row in rows])
    with pytest.raises(RuntimeError, match="capacity"):
        compare_scratch_pairs(tmp_path)


def test_gpu_sources_cannot_all_change_together_from_accepted_e06(tmp_path):
    fixture_series(tmp_path)
    for pair, variant in ORDER:
        path = tmp_path / f"p{pair}-{variant}" / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["source_sha256"]["/source/frozen-idle.py"] = "a"*64
        save(path, manifest)
    path = tmp_path / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol["accepted_idle_source_sha256"]["/source/frozen-idle.py"] = "b"*64
    save(path, protocol)
    (tmp_path / "protocol.sha256").write_text(digest(path))
    with pytest.raises(RuntimeError, match="inherit"):
        compare_scratch_pairs(tmp_path)


def test_gpu_protocol_shapes_are_rechecked_against_raw_cpu_source(tmp_path):
    fixture_series(tmp_path)
    path = tmp_path / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol["cpu_master_layouts"][0]["layouts_sha256"] = "f"*64
    save(path, protocol)
    (tmp_path / "protocol.sha256").write_text(digest(path))
    with pytest.raises(RuntimeError, match="independently verified CPU"):
        compare_scratch_pairs(tmp_path)
