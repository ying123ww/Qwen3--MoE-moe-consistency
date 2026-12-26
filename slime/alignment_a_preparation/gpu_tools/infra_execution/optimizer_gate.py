"""Full actual CPU-master update comparison, only outside formal timing."""
import functools
import math
import os
from pathlib import Path

import torch


GROUP_KEYS = ("lr", "betas", "eps", "weight_decay", "adam_w_mode", "bias_correction",
              "maximize", "use_decoupled_grad")


def walk(root):
    pending, seen = [root], set()
    while pending:
        obj = pending.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        chained = getattr(obj, "chained_optimizers", None)
        for key in (("gpu_optimizer",) if chained is not None else ("optimizer", "gpu_optimizer")):
            pending.append(getattr(obj, key, None))
        for key in ("chained_optimizers", "sub_optimizers", "cpu_optimizers"):
            pending.extend(getattr(obj, key, []) or [])


class UpdateGate:
    def __init__(self, root, reference, rank, directory, emit):
        self.root, self.reference, self.rank = root, reference, rank
        self.directory, self.emit = Path(directory), emit
        self.directory.mkdir(parents=True, exist_ok=True)
        self.active = False
        self.handles = []
        self.optimizers = [obj for obj in walk(root) if isinstance(obj, reference)]
        self.master_ids = {id(p) for opt in self.optimizers for g in opt.param_groups for p in g["params"]}
        if not self.optimizers:
            raise RuntimeError("No actual StatelessAdam children for update gate")
        for opt in self.optimizers:
            # Existing Hybrid posthooks remain first. D2H has already completed
            # before Hybrid calls the CPU optimizer's prehooks.
            self.handles.extend((opt.register_step_pre_hook(self.pre), opt.register_step_post_hook(self.post)))
        self.original_step = root.step

        @functools.wraps(self.original_step)
        def measured(*args, **kwargs):
            self.samples = []
            self.elements = self.mismatches = self.changed = self.calls = self.with_grad = 0
            self.visited = set()
            self.active = True
            try:
                result = self.original_step(*args, **kwargs)
            finally:
                self.active = False
            if not result[0]:
                raise RuntimeError("Actual optimizer update failed")
            norm = float(result[1])
            if not math.isfinite(norm) or norm <= 0 or self.changed <= 0:
                raise RuntimeError("Missing real nonzero gradient/update witness")
            if self.visited != self.master_ids or self.calls != len(self.optimizers):
                raise RuntimeError("Update gate did not cover every actual CPU master")
            packet = self.directory / f"samples-rank-{rank}-rollout-{self.rollout_id}.pt"
            torch.save(dict(rank=rank, rollout_id=self.rollout_id, samples=self.samples), packet)
            self.emit(f"optimizer-gate-rank-{rank}.jsonl", dict(
                rank=rank, rollout_id=self.rollout_id, elements=self.elements,
                with_gradient_elements=self.with_grad, bit_mismatches=self.mismatches,
                sampled_changed_elements=self.changed, gradient_norm=norm,
                cpu_suboptimizers=self.calls, master_tensors=len(self.visited),
                sample_packet=str(packet), scope="Full actual FP32 CPU masters vs original update on clones using identical actual gradients"))
            if self.mismatches:
                raise RuntimeError("Actual optimizer candidate differs from reference bits")
            self.samples = []
            return result

        root.step = measured

    def pre(self, optimizer, args, kwargs):
        if not self.active:
            return
        if any(value is not None for value in args[1:]) or kwargs.get("closure") is not None:
            raise RuntimeError("Update gate supports the actual closure-free optimizer path")
        groups, self.expected, self.current = [], [], []
        for group in optimizer.param_groups:
            clones = []
            for param in group["params"]:
                if param.device.type != "cpu" or param.dtype != torch.float32:
                    raise RuntimeError("Unsupported update-gate parameter")
                if id(param) in self.visited:
                    raise RuntimeError("Duplicate actual CPU master")
                self.visited.add(id(param))
                clone = param.detach().clone()
                grad = getattr(param, "decoupled_grad", None) if group.get("use_decoupled_grad") else param.grad
                if group.get("use_decoupled_grad"):
                    clone.decoupled_grad = grad
                else:
                    clone.grad = grad
                config = {key: group[key] for key in GROUP_KEYS if key in group}
                self.current.append(dict(
                    config=config, before=param.detach().reshape(-1)[:64].clone(),
                    grad=grad.detach().reshape(-1)[:64].clone() if grad is not None else None))
                self.expected.append((param, clone))
                self.with_grad += param.numel() if grad is not None else 0
                clones.append(clone)
            groups.append(dict(group, params=clones))
        shadow = self.reference(groups)
        shadow.step()

    def post(self, optimizer, args, kwargs):
        if not self.active:
            return
        for (actual, expected), sample in zip(self.expected, self.current, strict=True):
            self.elements += actual.numel()
            if not torch.equal(actual.detach().view(torch.int32), expected.view(torch.int32)):
                self.mismatches += int((actual.detach().view(torch.int32) != expected.view(torch.int32)).sum())
            after = actual.detach().reshape(-1)[:64].clone()
            self.changed += int((after.view(torch.int32) != sample["before"].view(torch.int32)).sum())
            self.samples.append(dict(sample, after=after))
        self.expected, self.current = [], []
        self.calls += 1

    def close(self):
        if self.active:
            raise RuntimeError("Cannot remove hooks while optimizer is stepping")
        for handle in self.handles:
            handle.remove()
        self.root.step = self.original_step


def configure(root, rollout_id, rank, emit):
    if not int(os.environ.get("SLIME_INFRA_GATE_VERSIONS", "0")):
        return
    gate = getattr(root, "_infra_update_gate", None)
    if int(rollout_id) >= 2:
        if gate is not None:
            gate.close()
            root._infra_update_gate = None
        return
    if gate is None:
        from slime.backends.megatron_utils import stateless_adam as module
        reference = getattr(module, "InfraReferenceStatelessAdam", module.StatelessAdam)
        gate = UpdateGate(root, reference, rank, Path(os.environ["SLIME_INFRA_RUN_DIR"]) / "optimizer-gate", emit)
        root._infra_update_gate = gate
    gate.rollout_id = int(rollout_id)
