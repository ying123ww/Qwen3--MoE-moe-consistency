"""Independent replay of raw update samples plus full-update and online LP gates."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import torch

FOLDER = Path(__file__).resolve().parent
REFERENCE_CLASS = "slime.backends.megatron_utils.stateless_adam.StatelessAdam"
CANDIDATE_CLASS = "optimizer_inplace.InplaceStatelessAdam"
WRAPPER_CLASSES = {
    "megatron.core.optimizer.optimizer.ChainedOptimizer",
    "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer",
    "megatron.core.optimizer.cpu_offloading.hybrid_optimizer.HybridDeviceOptimizer",
}


def integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"Expected integer {label}")
    return value


def token_vector(value):
    tokens = torch.as_tensor(value)
    if (tokens.ndim != 1 or tokens.dtype not in
            (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or not tokens.numel() or bool((tokens < 0).any())):
        raise RuntimeError("Expected a nonempty vector of integer token IDs")
    return tokens.to(dtype=torch.int64, device="cpu")


def fp32_vector(value, length):
    # Python floats are the serialization used by rollout; tensors must retain
    # their actual FP32 dtype rather than silently narrowing a different dtype.
    if isinstance(value, torch.Tensor) and value.dtype != torch.float32:
        raise RuntimeError("Target logprobs must be FP32")
    tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if tensor.ndim != 1 or tensor.numel() != length or not bool(torch.isfinite(tensor).all()):
        raise RuntimeError("Incomplete/nonfinite target logprobs")
    return tensor.contiguous()


def compare(rollout, train, *, max_response_length=128, max_context_length=512,
            fixed_response_length=None):
    """Compare all eight actual token sequences with variable EOS lengths."""
    if integer(rollout["rollout_id"], "rollout_id") != integer(train["rollout_id"], "rollout_id"):
        raise RuntimeError("Rollout/train version mismatch")
    samples, teachers = rollout["samples"], train["samples"]
    if len(samples) != 8 or len(teachers) != 8:
        raise RuntimeError("Expected all 8 rollout/train samples")
    positions = [integer(x["rollout_position"], "training rollout position") for x in teachers]
    indices = [integer(x["index"], "rollout sample index") for x in samples]
    if len(set(indices)) != 8 or len(set(positions)) != 8 or set(positions) != set(range(8)):
        raise RuntimeError("Expected unique 8 sample indices and training positions")
    training = dict(zip(positions, teachers, strict=True))
    total = mismatches = 0
    lengths = []
    for position, sample in enumerate(samples):
        teacher = training[position]
        if integer(teacher["sample_index"], "training sample index") != indices[position]:
            raise RuntimeError("Training sample identity differs from rollout")
        length = integer(sample["response_length"], "response length")
        if (not 0 < length <= max_response_length
                or (fixed_response_length is not None and length != fixed_response_length)
                or integer(teacher["response_lengths"], "training response length") != length):
            raise RuntimeError("Invalid or inconsistent response length")
        actual_tokens, train_tokens = token_vector(sample["tokens"]), token_vector(teacher["tokens"])
        if not length < actual_tokens.numel() <= max_context_length:
            raise RuntimeError("Invalid prompt/response/context length")
        if not torch.equal(actual_tokens, train_tokens):
            raise RuntimeError("Training did not use the actual rollout token sequence")
        if "total_lengths" in teacher and integer(teacher["total_lengths"], "training total length") != actual_tokens.numel():
            raise RuntimeError("Training total length differs from actual tokens")
        observed = fp32_vector(sample["rollout_log_probs"], length)
        expected = fp32_vector(teacher["log_probs"], length)
        if "rollout_log_probs" in teacher:
            transferred = fp32_vector(teacher["rollout_log_probs"], length)
            if not torch.equal(transferred.view(torch.int32), observed.view(torch.int32)):
                raise RuntimeError("Training rollout logprobs differ from actual rollout")
        mismatches += int((observed.view(torch.int32) != expected.view(torch.int32)).sum())
        total += length
        lengths.append(length)
    return dict(target_tokens=total, bit_mismatches=mismatches,
                bitwise_exact=mismatches == 0, samples=8, response_lengths=lengths)


def archived_source(manifest, suffix):
    names = [path for path in manifest["source_sha256"] if path.endswith(suffix)]
    if len(names) != 1:
        raise RuntimeError(f"Missing/ambiguous frozen source: {suffix}")
    name, = names
    archived = Path(manifest["source_snapshots"][name])
    if hashlib.sha256(archived.read_bytes()).hexdigest() != manifest["source_sha256"][name]:
        raise RuntimeError("Archived optimizer source SHA mismatch")
    return name, archived


def validate_identity(identity, manifest, rank):
    """Bind every observed CPU optimizer to the requested frozen implementation."""
    variant = manifest["optimizer_variant"]
    if variant == "reference":
        expected_class, suffix = REFERENCE_CLASS, "/slime/backends/megatron_utils/stateless_adam.py"
    elif variant == "inplace-mul":
        expected_class, suffix = CANDIDATE_CLASS, "/infra_execution/optimizer_inplace.py"
    elif variant == "scratch":
        expected_class, suffix = "optimizer_scratch.ScratchStatelessAdam", "/infra_execution/optimizer_scratch.py"
    else:
        raise RuntimeError("Unsupported optimizer variant")
    source, _ = archived_source(manifest, suffix)
    if (integer(identity["rank"], "optimizer identity rank") != rank or identity["rollout_id"] != 0
            or not identity["stateless_adam"] or not identity["reset_optimizer_states"]):
        raise RuntimeError("Optimizer identity rank/initial version/mode mismatch")
    masters = integer(identity["cpu_master_tensors"], "CPU master tensor count")
    if (masters <= 0 or integer(identity["cpu_master_elements"], "CPU master elements") <= 0
            or identity["pinned_cpu_master_tensors"] != masters):
        raise RuntimeError("Missing/unpinned actual CPU masters")
    count, wrappers, unarchived = 0, set(), set()
    for obj in identity["optimizer_objects"]:
        cls = obj["class_name"]
        if cls == expected_class:
            if obj["source"] != source or obj["source_sha256"] != manifest["source_sha256"][source]:
                raise RuntimeError("Actual CPU optimizer source SHA differs from manifest variant")
            count += 1
        elif cls in WRAPPER_CLASSES:
            wrappers.add(cls)
            if obj["source"] not in manifest["source_sha256"]:
                # Older E03 runs recorded these two wrapper SHAs in runtime
                # identities but omitted them from the startup archive map.
                if cls not in WRAPPER_CLASSES - {"megatron.core.optimizer.cpu_offloading.hybrid_optimizer.HybridDeviceOptimizer"}:
                    raise RuntimeError("Missing frozen hybrid optimizer source")
                if not isinstance(obj["source_sha256"], str) or len(obj["source_sha256"]) != 64:
                    raise RuntimeError("Missing observed wrapper source SHA")
                unarchived.add(obj["source"])
        else:
            raise RuntimeError("Actual CPU optimizer class differs from manifest variant")
        if (obj["source"] in manifest["source_sha256"]
                and obj["source_sha256"] != manifest["source_sha256"][obj["source"]]):
            raise RuntimeError("Actual optimizer/wrapper source SHA differs from frozen source")
    if not count or wrappers != WRAPPER_CLASSES:
        raise RuntimeError("Incomplete actual optimizer chain")
    return dict(rank=rank, cpu_suboptimizers=count, expected_class=expected_class,
                source=source, source_sha256=manifest["source_sha256"][source],
                observed_wrapper_sources_not_archived=sorted(unarchived))


def length_limits(run):
    argv = json.loads((run / "argv.json").read_text())
    def argument(name):
        positions = [i for i, value in enumerate(argv) if value == name]
        if len(positions) != 1:
            raise RuntimeError(f"Missing/ambiguous frozen workload argument: {name}")
        return int(argv[positions[0] + 1])
    if argument("--rollout-batch-size") * argument("--n-samples-per-prompt") != 8:
        raise RuntimeError("Expected the frozen 8-sample workload")
    response, context = argument("--rollout-max-response-len"), argument("--rollout-max-context-len")
    if not 0 < response < context:
        raise RuntimeError("Invalid frozen workload length limits")
    return response, context


def load_reference(source):
    spec = importlib.util.spec_from_file_location("gate_reference_adam", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StatelessAdam


def validate_candidate(run, output_path=None):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    _, original = archived_source(manifest, "/slime/backends/megatron_utils/stateless_adam.py")
    reference = load_reference(original)
    response_limit, context_limit = length_limits(run)
    report = dict(full_update_rows=[], independent_sample_elements=0, target_logprobs={},
                  optimizer_variant=manifest["optimizer_variant"], optimizer_identities=[],
                  workload_limits=dict(max_response_length=response_limit, max_context_length=context_limit))
    for rank in range(8):
        rows = [json.loads(line) for line in
                (run / "metrics" / f"optimizer-gate-rank-{rank}.jsonl").read_text().splitlines()]
        identity, = map(json.loads, (run / "metrics" / f"optimizer-identity-rank-{rank}.jsonl").read_text().splitlines())
        actual = validate_identity(identity, manifest, rank)
        report["optimizer_identities"].append(actual)
        if len(rows) != 2 or {row["rollout_id"] for row in rows} != {0, 1}:
            raise RuntimeError("Require exactly two actual full updates per rank")
        for row in rows:
            if (row["rank"] != rank or row["elements"] != identity["cpu_master_elements"]
                    or not 0 < row["with_gradient_elements"] <= row["elements"] or row["bit_mismatches"]
                    or row["cpu_suboptimizers"] != actual["cpu_suboptimizers"]
                    or row["master_tensors"] != identity["cpu_master_tensors"]
                    or row["sampled_changed_elements"] <= 0 or not math.isfinite(row["gradient_norm"])
                    or row["gradient_norm"] <= 0):
                raise RuntimeError("Actual full CPU-master update gate failed")
            packet = torch.load(row["sample_packet"], map_location="cpu", weights_only=False)
            if packet["rank"] != rank or packet["rollout_id"] != row["rollout_id"]:
                raise RuntimeError("Update sample identity mismatch")
            if len(packet["samples"]) != row["master_tensors"]:
                raise RuntimeError("Missing update sample tensors")
            for sample in packet["samples"]:
                param = sample["before"].clone()
                if sample["config"].get("use_decoupled_grad"):
                    param.decoupled_grad = sample["grad"]
                else:
                    param.grad = sample["grad"]
                reference([dict(sample["config"], params=[param])]).step()
                if not torch.equal(param.view(torch.int32), sample["after"].view(torch.int32)):
                    raise RuntimeError("Independent actual-update sample recomputation failed")
                report["independent_sample_elements"] += param.numel()
            report["full_update_rows"].append(row)
    for version in range(3):
        rollout = torch.load(run / "rollout" / f"{version}.pt", map_location="cpu", weights_only=False)
        train = torch.load(run / "train" / f"{version}.pt", map_location="cpu", weights_only=False)
        result = compare(rollout, train, max_response_length=response_limit, max_context_length=context_limit,
                         fixed_response_length=response_limit if manifest["workload"] == "w0-fixed" else None)
        if not result["bitwise_exact"]:
            raise RuntimeError("Candidate updated target logprobs differ")
        report["target_logprobs"][str(version)] = result
    if {int(path.stem) for path in (run / "rollout").glob("*.pt")} != {0, 1, 2}:
        raise RuntimeError("Debug rollout dumps leaked into timing window")
    if {int(path.stem) for path in (run / "train").glob("*.pt")} != {0, 1, 2}:
        raise RuntimeError("Debug train dumps leaked into timing window")
    report["passed"] = True
    destination = Path(output_path) if output_path is not None else run / "candidate-gates.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write a new audit artifact instead of replacing original evidence")
    args = parser.parse_args()
    print(json.dumps(validate_candidate(args.run, args.output)))
