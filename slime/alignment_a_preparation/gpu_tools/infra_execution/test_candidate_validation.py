"""CPU-only regressions for actual implementation identity and natural EOS gates."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from validate_candidate import (CANDIDATE_CLASS, REFERENCE_CLASS, WRAPPER_CLASSES,
                                compare, load_reference, validate_candidate, validate_identity)


SOURCE = Path(__file__).resolve().parents[3] / "slime/backends/megatron_utils/stateless_adam.py"


def packets(lengths=(1, 2, 3, 4, 8, 16, 64, 128)):
    rollout, train = dict(rollout_id=5, samples=[]), dict(rollout_id=5, samples=[])
    for position, length in enumerate(lengths):
        tokens = list(range(length + 3))
        logprobs = -torch.arange(length, dtype=torch.float32) / 8
        rollout["samples"].append(dict(index=100 + position, tokens=tokens,
                                       response_length=length, rollout_log_probs=logprobs.tolist()))
        train["samples"].append(dict(rollout_position=position, sample_index=100 + position,
                                    tokens=torch.tensor(tokens), response_lengths=length,
                                    total_lengths=len(tokens), log_probs=logprobs,
                                    rollout_log_probs=logprobs.clone()))
    train["samples"].reverse()
    return rollout, train


def teacher(train, position=0):
    return next(x for x in train["samples"] if x["rollout_position"] == position)


def test_variable_eos_lengths_and_arbitrary_train_order():
    result = compare(*packets())
    assert result == dict(target_tokens=226, bit_mismatches=0, bitwise_exact=True,
                          samples=8, response_lengths=[1, 2, 3, 4, 8, 16, 64, 128])
    assert not torch.cuda.is_initialized()


def test_fixed_selection_workload_remains_supported():
    assert compare(*packets((128,) * 8), fixed_response_length=128)["target_tokens"] == 1024
    with pytest.raises(RuntimeError, match="response length"):
        compare(*packets(), fixed_response_length=128)


def test_signed_zero_is_a_real_bit_mismatch():
    rollout, train = packets()
    teacher(train)["log_probs"][0] = 0.0  # Rollout -0.0 has the opposite sign bit.
    result = compare(rollout, train)
    assert result["bit_mismatches"] == 1
    assert not result["bitwise_exact"]


@pytest.mark.parametrize("damage,match", [
    (lambda r, t: r["samples"].pop(), "8 rollout/train"),
    (lambda r, t: t["samples"].append(copy.deepcopy(t["samples"][0])), "8 rollout/train"),
    (lambda r, t: r["samples"][1].update(index=100), "unique 8"),
    (lambda r, t: teacher(t, 1).update(rollout_position=0), "unique 8"),
    (lambda r, t: teacher(t).update(sample_index=999), "sample identity"),
    (lambda r, t: t.update(rollout_id=99), "version mismatch"),
    (lambda r, t: r["samples"][0].update(response_length=0), "response length"),
    (lambda r, t: r["samples"][0].update(response_length=129), "response length"),
    (lambda r, t: r["samples"][0].update(response_length=True), "integer"),
    (lambda r, t: teacher(t).update(response_lengths=2), "response length"),
    (lambda r, t: teacher(t)["tokens"].add_(1), "actual rollout token"),
    (lambda r, t: r["samples"][0].update(tokens=[1]), "context length"),
    (lambda r, t: r["samples"][0].update(tokens=list(range(513))), "context length"),
    (lambda r, t: r["samples"][0].update(tokens=[-1, 2, 3, 4]), "integer token"),
    (lambda r, t: teacher(t).update(tokens=teacher(t)["tokens"].float()), "integer token"),
    (lambda r, t: teacher(t).update(total_lengths=999), "total length"),
    (lambda r, t: teacher(t).update(log_probs=torch.zeros(1, dtype=torch.float64)), "FP32"),
    (lambda r, t: teacher(t).update(log_probs=torch.zeros(1, 1)), "Incomplete"),
    (lambda r, t: teacher(t).update(log_probs=torch.zeros(0)), "Incomplete"),
    (lambda r, t: r["samples"][0].update(rollout_log_probs=[float("nan")]), "nonfinite"),
    (lambda r, t: teacher(t).update(log_probs=torch.tensor([float("inf")])), "nonfinite"),
    (lambda r, t: teacher(t).update(rollout_log_probs=torch.ones(1)), "Training rollout logprobs"),
])
def test_bad_variable_length_evidence_is_rejected(damage, match):
    rollout, train = packets()
    damage(rollout, train)
    with pytest.raises(RuntimeError, match=match):
        compare(rollout, train)


@pytest.fixture
def evidence(tmp_path):
    ref = str(SOURCE)
    candidate = str(Path(__file__).parent / "optimizer_inplace.py")
    sources = {ref: SOURCE.read_bytes(), candidate: Path(candidate).read_bytes()}
    wrappers = []
    for name in sorted(WRAPPER_CLASSES):
        path = "/observed/" + name.rsplit(".", 1)[0].replace(".", "/") + ".py"
        sources[path] = name.encode()
        wrappers.append(dict(class_name=name, source=path,
                             source_sha256=hashlib.sha256(sources[path]).hexdigest()))
    snapshots = {}
    for index, (source, data) in enumerate(sources.items()):
        snapshot = tmp_path / f"source-{index}.py"
        snapshot.write_bytes(data)
        snapshots[source] = str(snapshot)
    manifest = dict(optimizer_variant="inplace-mul", workload="w1-eos",
                    source_sha256={k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
                    source_snapshots=snapshots)
    identity = dict(rank=0, rollout_id=0, stateless_adam=True, reset_optimizer_states=True,
                    cpu_master_tensors=1, cpu_master_elements=4, pinned_cpu_master_tensors=1,
                    optimizer_objects=wrappers + [dict(class_name=CANDIDATE_CLASS, source=candidate,
                                                       source_sha256=manifest["source_sha256"][candidate])])
    return manifest, identity


def test_candidate_identity_binds_all_actual_children_to_frozen_source(evidence):
    manifest, identity = evidence
    result = validate_identity(identity, manifest, 0)
    assert result["cpu_suboptimizers"] == 1
    assert result["expected_class"] == CANDIDATE_CLASS
    assert result["observed_wrapper_sources_not_archived"] == []


def test_reference_identity_is_supported(evidence):
    manifest, identity = evidence
    manifest["optimizer_variant"] = "reference"
    child = identity["optimizer_objects"][-1]
    child.update(class_name=REFERENCE_CLASS, source=str(SOURCE),
                 source_sha256=manifest["source_sha256"][str(SOURCE)])
    assert validate_identity(identity, manifest, 0)["expected_class"] == REFERENCE_CLASS


def test_scratch_identity_requires_its_own_frozen_source(evidence, tmp_path):
    manifest, identity = evidence
    source = Path(__file__).parent / "optimizer_scratch.py"
    archived = tmp_path / "scratch-source.py"
    archived.write_bytes(source.read_bytes())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["source_sha256"][str(source)] = digest
    manifest["source_snapshots"][str(source)] = str(archived)
    manifest["optimizer_variant"] = "scratch"
    child = identity["optimizer_objects"][-1]
    with pytest.raises(RuntimeError, match="class differs"):
        validate_identity(identity, manifest, 0)
    child.update(class_name="optimizer_scratch.ScratchStatelessAdam", source=str(source), source_sha256=digest)
    assert validate_identity(identity, manifest, 0)["expected_class"] == "optimizer_scratch.ScratchStatelessAdam"


def test_old_e03_wrapper_provenance_gap_is_explicit(evidence):
    manifest, identity = evidence
    for obj in identity["optimizer_objects"]:
        if obj["class_name"].endswith((".ChainedOptimizer", ".DistributedOptimizer")):
            del manifest["source_sha256"][obj["source"]]
    result = validate_identity(identity, manifest, 0)
    assert len(result["observed_wrapper_sources_not_archived"]) == 2


@pytest.mark.parametrize("damage,match", [
    (lambda m, i: m.update(optimizer_variant="other"), "Unsupported optimizer variant"),
    (lambda m, i: i.update(rank=7), "rank/initial version"),
    (lambda m, i: i.update(stateless_adam=False), "rank/initial version"),
    (lambda m, i: i.update(reset_optimizer_states=False), "rank/initial version"),
    (lambda m, i: i.update(pinned_cpu_master_tensors=0), "unpinned"),
    (lambda m, i: i.update(cpu_master_elements=0), "CPU masters"),
    (lambda m, i: i["optimizer_objects"][-1].update(class_name=REFERENCE_CLASS), "class differs"),
    (lambda m, i: i["optimizer_objects"][-1].update(source="/wrong/path"), "source SHA"),
    (lambda m, i: i["optimizer_objects"][-1].update(source_sha256="0" * 64), "source SHA"),
    (lambda m, i: i["optimizer_objects"][0].update(source_sha256="0" * 64), "source SHA"),
    (lambda m, i: i["optimizer_objects"].pop(), "Incomplete actual optimizer"),
    (lambda m, i: i["optimizer_objects"].pop(0), "Incomplete actual optimizer"),
])
def test_wrong_actual_optimizer_identity_is_rejected(evidence, damage, match):
    manifest, identity = evidence
    damage(manifest, identity)
    with pytest.raises(RuntimeError, match=match):
        validate_identity(identity, manifest, 0)


def test_archived_candidate_source_hash_must_match(evidence):
    manifest, identity = evidence
    Path(manifest["source_snapshots"][identity["optimizer_objects"][-1]["source"]]).write_text("changed")
    with pytest.raises(RuntimeError, match="Archived optimizer source SHA"):
        validate_identity(identity, manifest, 0)


def synthetic_run(tmp_path, evidence):
    manifest, identity = evidence
    run = tmp_path / "run"
    for directory in ("metrics", "optimizer-gate", "rollout", "train"):
        (run / directory).mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "argv.json").write_text(json.dumps([
        "--rollout-batch-size", "4", "--n-samples-per-prompt", "2",
        "--rollout-max-response-len", "128", "--rollout-max-context-len", "512"]))
    reference = load_reference(SOURCE)
    before, grad = torch.ones(4), torch.tensor([.1, -.2, .3, -.4])
    after = before.clone()
    after.grad = grad
    reference([after], lr=1e-6).step()
    for rank in range(8):
        (run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl").write_text(
            json.dumps(dict(identity, rank=rank)) + "\n")
        rows = []
        for version in (0, 1):
            packet = run / "optimizer-gate" / f"samples-rank-{rank}-rollout-{version}.pt"
            torch.save(dict(rank=rank, rollout_id=version,
                            samples=[dict(before=before, grad=grad, after=after, config=dict(lr=1e-6))]), packet)
            rows.append(dict(rank=rank, rollout_id=version, elements=4, with_gradient_elements=4,
                             bit_mismatches=0, sampled_changed_elements=4, gradient_norm=1.,
                             cpu_suboptimizers=1, master_tensors=1, sample_packet=str(packet)))
        (run / "metrics" / f"optimizer-gate-rank-{rank}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows))
    for version in range(3):
        rollout, train = packets()
        rollout["rollout_id"] = train["rollout_id"] = version
        torch.save(rollout, run / "rollout" / f"{version}.pt")
        torch.save(train, run / "train" / f"{version}.pt")
    return run


def test_full_cpu_validation_all_8_ranks_and_preserves_old_evidence(tmp_path, evidence):
    run = synthetic_run(tmp_path, evidence)
    old = run / "candidate-gates.json"
    old.write_text("original evidence\n")
    destination = run / "candidate-gates-revalidated.json"
    result = validate_candidate(run, destination)
    assert result["passed"]
    assert len(result["optimizer_identities"]) == 8
    assert result["independent_sample_elements"] == 64
    assert sum(x["elements"] for x in result["full_update_rows"]) == 64
    assert all(x["target_tokens"] == 226 for x in result["target_logprobs"].values())
    assert json.loads(destination.read_text()) == result
    assert old.read_text() == "original evidence\n"
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("field,value", [("cpu_suboptimizers", 2), ("master_tensors", 2),
                                         ("gradient_norm", float("nan"))])
def test_full_update_rows_must_cover_actual_optimizer_identity(tmp_path, evidence, field, value):
    run = synthetic_run(tmp_path, evidence)
    path = run / "metrics" / "optimizer-gate-rank-7.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0][field] = value
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(RuntimeError, match="Actual full CPU-master update gate"):
        validate_candidate(run)


def test_incomplete_rank_set_fails(tmp_path, evidence):
    run = synthetic_run(tmp_path, evidence)
    (run / "metrics" / "optimizer-identity-rank-7.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        validate_candidate(run)
