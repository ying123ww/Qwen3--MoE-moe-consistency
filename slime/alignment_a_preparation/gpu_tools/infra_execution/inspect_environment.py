"""Record environment metadata and small-file identities without initializing CUDA."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import socket
import subprocess
import sys


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    env = json.loads((args.run / "runtime_env.json").read_text())["env_vars"]
    roots = [Path(x) for x in env["PYTHONPATH"].split(":") if x]
    modules = (
        "sglang/srt/models/qwen3_moe.py", "sglang/srt/models/qwen3_router_tile.py",
        "sglang/srt/layers/sampler.py", "sglang/srt/batch_invariant_ops/batch_invariant_ops.py",
        "sglang/srt/batch_invariant_ops/fused_rmsnorm_candidate.py",
        "megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py",
        "slime/backends/megatron_utils/loss.py", "slime/backends/megatron_utils/actor.py",
        "slime/backends/megatron_utils/alignment/qwen3.py",
    )
    sources = {}
    for name in modules:
        found = next((root/name for root in roots if (root/name).is_file()), None)
        if found is None:
            raise RuntimeError("Runtime source not resolved: "+name)
        sources[name] = dict(path=str(found), resolved=str(found.resolve()), sha256=digest(found))
    versions = {}
    for name in ("torch", "triton", "ray", "transformer-engine", "deep-ep", "sglang", "nvidia-nccl-cu12"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    argv = json.loads((args.run / "argv.json").read_text())
    input_paths = {key: Path(argv[argv.index(key)+1]) for key in ("--hf-checkpoint", "--load", "--prompt-data")}
    inputs = {}
    for key, path in input_paths.items():
        record = dict(path=str(path), exists=path.exists())
        if not path.exists():
            raise RuntimeError("Missing experiment input: "+str(path))
        if path.is_file():
            record.update(bytes=path.stat().st_size, sha256=digest(path))
        else:
            record["small_file_sha256"] = {
                str(p.relative_to(path)): digest(p)
                for p in path.rglob("*")
                if p.is_file() and p.name in ("config.json", "model.safetensors.index.json", ".metadata", "latest_checkpointed_iteration.txt")
            }
            record["limitation"] = "Checkpoint contents are not fully rehashed during active loading"
        inputs[key] = record
    report = dict(
        host=socket.gethostname(), python=sys.version, python_executable=sys.executable,
        installed_package_metadata=versions, sources_resolved_from_runtime_pythonpath=sources,
        input_identities=inputs,
        gpu_identity_csv=subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv"], text=True),
        scope="Static runtime-path resolution and installed metadata; optimizer actual class/source captured separately in E01")
    (args.run / "environment-and-source-audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(dict(host=report["host"], versions=versions, source_files=len(sources), inputs_verified=True)))


if __name__ == "__main__":
    main()
