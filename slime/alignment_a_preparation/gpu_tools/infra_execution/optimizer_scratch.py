"""Opt-in bounded CPU FP32 denominator scratch shared across child optimizers.

The pool is local to one Python process. A nonblocking lease covers the complete
use of each denominator, so another thread or a reentrant update falls back to
the accepted allocating implementation. No optimizer instance owns a buffer.
"""
import math
import threading
from contextlib import contextmanager

import torch

MAX_SCRATCH_BYTES = 2 * 1024**3


class ScratchPool:
    """One flat, bounded buffer; unsupported layouts retain allocating behavior."""

    def __init__(self, max_bytes=MAX_SCRATCH_BYTES):
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self._buffer = None
        self._lock = threading.Lock()
        self.allocations = 0
        self.reuses = 0
        self.fallbacks = {}

    def _fallback(self, reason):
        self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1

    @staticmethod
    def _shares_storage(left, right):
        return left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()

    @contextmanager
    def lease(self, grad, param):
        if (grad.device.type != "cpu" or grad.dtype != torch.float32
                or grad.layout != torch.strided or not grad.is_contiguous()):
            self._fallback("layout_or_dtype")
            yield None
            return
        elements = grad.numel()
        if elements == 0 or elements * grad.element_size() > self.max_bytes:
            self._fallback("empty_or_over_limit")
            yield None
            return
        if not self._lock.acquire(blocking=False):
            self._fallback("busy")
            yield None
            return
        try:
            if self._buffer is not None and (
                self._shares_storage(self._buffer, grad)
                or self._shares_storage(self._buffer, param)
            ):
                self._fallback("storage_alias")
                yield None
                return
            if self._buffer is None or self._buffer.numel() < elements:
                # Release our old allocation before growing; the configured cap
                # bounds retained scratch, independently of allocating fallbacks.
                self._buffer = None
                self._buffer = torch.empty(elements, dtype=torch.float32, device="cpu")
                self.allocations += 1
            else:
                self.reuses += 1
            yield self._buffer[:elements].view(grad.shape)
        finally:
            self._lock.release()

    def clear(self):
        """Drop retained storage only when no denominator is in use."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self._buffer = None
            return True
        finally:
            self._lock.release()

    def snapshot(self):
        return {
            "max_bytes": self.max_bytes,
            "capacity_bytes": 0 if self._buffer is None else self._buffer.numel() * 4,
            "allocations": self.allocations,
            "reuses": self.reuses,
            "fallbacks": dict(self.fallbacks),
        }


SHARED_POOL = ScratchPool()


@torch.no_grad()
def scratch_step(self, closure=None):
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

            with self._scratch_pool.lease(grad_for_update, param) as scratch:
                if scratch is None:
                    denom = grad_for_update.abs()
                else:
                    denom = torch.abs(grad_for_update, out=scratch)
                denom.mul_(denominator_scale).add_(eps)
                param.addcdiv_(grad_for_update, denom, value=-lr * numerator_scale)

    return loss


def make_candidate(reference, pool=None):
    selected_pool = SHARED_POOL if pool is None else pool

    class ScratchStatelessAdam(reference):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if any(p.device.type != "cpu" or p.dtype != torch.float32
                   for group in self.param_groups for p in group["params"]):
                raise ValueError("scratch supports only CPU FP32 master parameters")
            self._scratch_pool = selected_pool

        step = scratch_step

    ScratchStatelessAdam.__qualname__ = "ScratchStatelessAdam"
    globals()["ScratchStatelessAdam"] = ScratchStatelessAdam
    return ScratchStatelessAdam


def install(module):
    module.InfraReferenceStatelessAdam = module.StatelessAdam
    module.StatelessAdam = make_candidate(module.StatelessAdam)
