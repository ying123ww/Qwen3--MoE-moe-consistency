"""Bitwise and ownership checks for bounded CPU denominator scratch reuse."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import optimizer_scratch
from validate_candidate import load_reference

SOURCE = Path(__file__).resolve().parents[3] / "slime/backends/megatron_utils/stateless_adam.py"
Reference = load_reference(SOURCE)


def bits(tensor):
    return tensor.detach().contiguous().view(torch.int32)


def updated(cls, initial, grad, **kwargs):
    param = torch.nn.Parameter(initial.clone(memory_format=torch.preserve_format))
    if kwargs.get("use_decoupled_grad", False):
        param.decoupled_grad = grad.clone(memory_format=torch.preserve_format)
    else:
        param.grad = grad.clone(memory_format=torch.preserve_format)
    opt = cls([param], lr=1e-6, **kwargs)
    for _ in range(3):
        opt.step()
    return param


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("adamw", [True, False])
@pytest.mark.parametrize("decoupled", [True, False])
@pytest.mark.parametrize("decay", [0., .1])
@pytest.mark.parametrize("eps", [0., 1e-8])
def test_fp32_bits_all_numeric_branches(correction, maximize, adamw, decoupled, decay, eps):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    generator = torch.Generator().manual_seed(321)
    initial = torch.randn(1003, generator=generator)
    grad = torch.randn(1003, generator=generator)
    # Preserve explicit quiet/signaling NaN payloads as well as signed zeros.
    grad[:12] = torch.tensor([
        0, -2147483648, 71362, -2147412286, 2139095040, -8388608,
        2143289345, -4194303, 2139095041, -8388607, 1900671690, -246811958,
    ], dtype=torch.int32).view(torch.float32)
    pool = optimizer_scratch.ScratchPool()
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    kwargs = dict(bias_correction=correction, maximize=maximize, adam_w_mode=adamw,
                  use_decoupled_grad=decoupled, weight_decay=decay, eps=eps)
    assert torch.equal(bits(updated(Reference, initial, grad, **kwargs)),
                       bits(updated(Candidate, initial, grad, **kwargs)))
    assert pool.snapshot()["allocations"] == 1
    assert pool.snapshot()["reuses"] == 2
    assert not torch.cuda.is_initialized()


def test_one_shared_buffer_grows_reuses_and_releases_across_optimizer_instances():
    pool = optimizer_scratch.ScratchPool(max_bytes=256)
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    params = [torch.nn.Parameter(torch.ones(n)) for n in [16, 8, 32, 4]]
    opts = [Candidate([p]) for p in params]
    assert all(opt._scratch_pool is pool for opt in opts)
    for p, opt in zip(params, opts):
        p.grad = torch.full_like(p, .2)
        opt.step()
    assert pool.snapshot() == dict(max_bytes=256, capacity_bytes=128,
                                   allocations=2, reuses=2, fallbacks={})
    assert all(not opt.state for opt in opts)
    assert pool.clear()
    assert pool.snapshot()["capacity_bytes"] == 0
    opts[-1].step()
    assert pool.snapshot()["allocations"] == 3
    assert pool.snapshot()["capacity_bytes"] == 16


@pytest.mark.parametrize("layout", ["transpose", "expanded", "zero", "over_limit"])
def test_unsupported_layouts_and_limit_fall_back_exactly(layout):
    if layout == "transpose":
        initial, grad = torch.ones(3, 5).t(), torch.arange(15.).view(3, 5).t()
    elif layout == "expanded":
        initial, grad = torch.ones(5), torch.tensor([.2]).expand(5)
    elif layout == "zero":
        initial, grad = torch.empty(0), torch.empty(0)
    else:
        initial, grad = torch.ones(12), torch.arange(12.)
    pool = optimizer_scratch.ScratchPool(max_bytes=4 if layout == "over_limit" else 256)
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    # Preserve expanded gradients explicitly; clone would make them contiguous.
    actual, expected = torch.nn.Parameter(initial.clone()), torch.nn.Parameter(initial.clone())
    actual.grad = grad
    expected.grad = grad.clone(memory_format=torch.preserve_format)
    for cls, param in [(Reference, expected), (Candidate, actual)]:
        opt = cls([param])
        for _ in range(3):
            opt.step()
    assert torch.equal(bits(actual), bits(expected))
    assert sum(pool.snapshot()["fallbacks"].values()) == 3
    assert pool.snapshot()["capacity_bytes"] == 0


@pytest.mark.parametrize("alias", ["param", "gradient"])
def test_pool_storage_alias_falls_back_without_corrupting_input(alias):
    pool = optimizer_scratch.ScratchPool()
    with pool.lease(torch.ones(4), torch.ones(4)) as scratch:
        scratch.copy_(torch.tensor([.1, -.2, .3, -.4]))
        alias_tensor = scratch.view(4)
    initial = alias_tensor if alias == "param" else torch.ones(4)
    grad = alias_tensor if alias == "gradient" else torch.full((4,), .2)
    param = torch.nn.Parameter(initial)
    param.grad = grad
    expected = torch.nn.Parameter(initial.detach().clone())
    expected.grad = grad.clone()
    original_grad = grad.clone()
    Reference([expected]).step()
    optimizer_scratch.make_candidate(Reference, pool)([param]).step()
    assert torch.equal(bits(param), bits(expected))
    assert torch.equal(bits(grad), bits(original_grad))
    assert pool.snapshot()["fallbacks"] == {"storage_alias": 1}


def test_overlapping_param_and_gradient_remain_reference_equivalent():
    pool = optimizer_scratch.ScratchPool()
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    outputs = []
    for cls in [Reference, Candidate]:
        param = torch.nn.Parameter(torch.tensor([1., -2., 3., -4.]))
        param.grad = param.detach()
        cls([param], weight_decay=.1).step()
        outputs.append(bits(param))
    assert torch.equal(*outputs)


def test_busy_thread_and_reentrant_lease_use_allocating_fallback():
    pool = optimizer_scratch.ScratchPool()
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    param = torch.nn.Parameter(torch.ones(100))
    param.grad = torch.full_like(param, .2)
    expected = torch.nn.Parameter(param.detach().clone())
    expected.grad = param.grad.clone()
    Reference([expected]).step()
    errors = []

    def update():
        try:
            Candidate([param]).step()
        except BaseException as exc:
            errors.append(exc)

    with pool.lease(torch.ones(100), torch.ones(100)) as scratch:
        scratch.fill_(123.)
        assert not pool.clear()
        with pool.lease(torch.ones(10), torch.ones(10)) as nested:
            assert nested is None
        thread = threading.Thread(target=update)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert torch.equal(scratch, torch.full_like(scratch, 123.))
    assert not errors
    assert torch.equal(bits(param), bits(expected))
    assert pool.snapshot()["fallbacks"]["busy"] == 2


def test_exception_releases_lease():
    pool = optimizer_scratch.ScratchPool()
    with pytest.raises(RuntimeError, match="injected"):
        with pool.lease(torch.ones(3), torch.ones(3)):
            raise RuntimeError("injected")
    assert pool.clear()


def test_constructor_closure_sparse_domain_and_inherited_state_reset():
    pool = optimizer_scratch.ScratchPool()
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    param = torch.nn.Parameter(torch.ones(4))
    opt = Candidate([param])

    def closure():
        assert torch.is_grad_enabled()
        return 19

    assert opt.step(closure) == 19
    assert pool.snapshot()["allocations"] == 0
    opt.load_state_dict({"state": {0: {"exp_avg": torch.ones(4)}},
                         "param_groups": opt.state_dict()["param_groups"]})
    assert not opt.state
    param.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([.2]), (4,), check_invariants=True)
    with pytest.raises(RuntimeError, match="sparse gradients"):
        opt.step()
    with pytest.raises(ValueError, match="CPU FP32"):
        Candidate([torch.ones(2, dtype=torch.float64)])
    for invalid in [-1, 1.5, True]:
        with pytest.raises(ValueError, match="nonnegative integer"):
            optimizer_scratch.ScratchPool(invalid)


def test_install_keeps_original_constructor_and_module_reference():
    module = SimpleNamespace(StatelessAdam=Reference)
    optimizer_scratch.install(module)
    assert module.InfraReferenceStatelessAdam is Reference
    assert issubclass(module.StatelessAdam, Reference)
    param = torch.nn.Parameter(torch.ones(1))
    assert module.StatelessAdam([param])._scratch_pool is optimizer_scratch.SHARED_POOL


def test_multiple_groups_strides_scalar_and_repeated_steps():
    pool = optimizer_scratch.ScratchPool()
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    generator = torch.Generator().manual_seed(73)
    initials = [torch.randn((), generator=generator),
                torch.randn(3, 9, generator=generator).t(),
                torch.randn(2, 1, 17, generator=generator)]
    grads = [torch.randn(x.shape, generator=generator) for x in initials]
    outputs = []
    for cls in [Reference, Candidate]:
        params = [torch.nn.Parameter(x.clone()) for x in initials]
        groups = []
        for index, (param, grad) in enumerate(zip(params, grads)):
            param.grad = grad.clone()
            groups.append(dict(params=[param], lr=(index + 1) * 1e-6,
                               bias_correction=bool(index % 2), maximize=bool(index % 2),
                               weight_decay=.1 * index, adam_w_mode=not bool(index % 2)))
        opt = cls(groups)
        for _ in range(7):
            opt.step()
        assert all(group["step"] == 1 for group in opt.param_groups)
        outputs.append([bits(p) for p in params])
    assert all(torch.equal(a, b) for a, b in zip(*outputs))
    assert pool.snapshot()["capacity_bytes"] == 2 * 17 * 4


def test_two_steps_overlap_without_sharing_a_live_denominator(monkeypatch):
    pool = optimizer_scratch.ScratchPool()
    Candidate = optimizer_scratch.make_candidate(Reference, pool)
    params = [torch.nn.Parameter(torch.full((100,), x)) for x in [1., 2.]]
    expected = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for param, ref in zip(params, expected):
        param.grad = torch.full_like(param, -.25)
        ref.grad = param.grad.clone()
        Reference([ref], bias_correction=False).step()
    opts = [Candidate([p], bias_correction=False) for p in params]
    entered, release = threading.Event(), threading.Event()
    original_abs = torch.abs
    errors = []

    def paused_abs(*args, **kwargs):
        # The allocating fallback calls Tensor.abs(), so only the pool user waits.
        result = original_abs(*args, **kwargs)
        entered.set()
        if not release.wait(timeout=10):
            raise RuntimeError("test synchronization timed out")
        return result

    def update(opt):
        try:
            opt.step()
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(torch, "abs", paused_abs)
    first = threading.Thread(target=update, args=(opts[0],))
    first.start()
    assert entered.wait(timeout=10)
    second = threading.Thread(target=update, args=(opts[1],))
    second.start()
    second.join(timeout=10)
    release.set()
    first.join(timeout=10)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(params, expected))
    assert pool.snapshot()["fallbacks"] == {"busy": 1}
