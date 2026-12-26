"""Opt-in CPU FP32 temporary reuse; the shared StatelessAdam stays unchanged."""
import math

import torch


@torch.no_grad()
def inplace_step(self, closure=None):
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()

    for group in self.param_groups:
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weight_decay = group["weight_decay"]
        adam_w_mode = group.get("adam_w_mode", True)
        bias_correction = group.get("bias_correction", True)
        maximize = group.get("maximize", False)
        use_decoupled_grad = group.get("use_decoupled_grad", False)

        group["step"] = 1

        if bias_correction:
            numerator_scale = 1.0
            denominator_scale = 1.0
        else:
            numerator_scale = 1.0 - beta1
            denominator_scale = math.sqrt(1.0 - beta2)

        for param in group["params"]:
            grad = getattr(param, "decoupled_grad", None) if use_decoupled_grad else param.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("StatelessAdam does not support sparse gradients.")

            grad_for_update = grad.neg() if maximize else grad
            if weight_decay != 0 and adam_w_mode:
                param.mul_(1.0 - lr * weight_decay)
            elif weight_decay != 0:
                grad_for_update = grad_for_update.add(param, alpha=weight_decay)

            denom = grad_for_update.abs().mul_(denominator_scale).add_(eps)
            param.addcdiv_(grad_for_update, denom, value=-lr * numerator_scale)

    return loss


def make_candidate(reference):
    class InplaceStatelessAdam(reference):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if any(p.device.type != "cpu" or p.dtype != torch.float32
                   for group in self.param_groups for p in group["params"]):
                raise ValueError("inplace-mul supports only CPU FP32 master parameters")

        step = inplace_step

    InplaceStatelessAdam.__qualname__ = "InplaceStatelessAdam"
    globals()["InplaceStatelessAdam"] = InplaceStatelessAdam
    return InplaceStatelessAdam


def install(module):
    module.InfraReferenceStatelessAdam = module.StatelessAdam
    module.StatelessAdam = make_candidate(module.StatelessAdam)
