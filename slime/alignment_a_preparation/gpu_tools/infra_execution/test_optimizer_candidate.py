"""CPU checks for the exact candidate and the real-update gate protocol."""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import optimizer_inplace
from optimizer_gate import UpdateGate
from validate_candidate import load_reference

SOURCE = Path(__file__).resolve().parents[3] / "slime/backends/megatron_utils/stateless_adam.py"
Reference = load_reference(SOURCE)
Candidate = optimizer_inplace.make_candidate(Reference)


def test_candidate_changes_only_new_abs_temporary_multiply():
    original = ast.parse(SOURCE.read_text())
    step = next(item for item in ast.walk(original) if isinstance(item, ast.FunctionDef) and item.name == "step")
    step.name = "inplace_step"
    for item in ast.walk(step):
        if (isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
                and item.func.attr == "mul" and isinstance(item.func.value, ast.Call)
                and isinstance(item.func.value.func, ast.Attribute) and item.func.value.func.attr == "abs"):
            item.func.attr = "mul_"
    candidate = ast.parse(inspect.getsource(optimizer_inplace.inplace_step)).body[0]
    assert ast.dump(step) == ast.dump(candidate)


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("adamw", [True, False])
@pytest.mark.parametrize("decoupled", [True, False])
@pytest.mark.parametrize("decay", [0., .1])
@pytest.mark.parametrize("eps", [0., 1e-8])
def test_fp32_bits_all_numeric_branches(correction, maximize, adamw, decoupled, decay, eps):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    torch.manual_seed(321)
    initial = torch.randn(1003)
    grad = torch.randn_like(initial)
    grad[:9] = torch.tensor([0., -0., 1e-38, -1e-38, float("inf"), -float("inf"), float("nan"), 1e30, -1e30])
    outputs = []
    for cls in (Reference, Candidate):
        param = torch.nn.Parameter(initial.clone())
        if decoupled:
            param.decoupled_grad = grad.clone()
        else:
            param.grad = grad.clone()
        opt = cls([param], lr=1e-6, bias_correction=correction, maximize=maximize,
                  adam_w_mode=adamw, use_decoupled_grad=decoupled, weight_decay=decay, eps=eps)
        for _ in range(3):
            opt.step()
        outputs.append(param.detach().view(torch.int32))
    assert torch.equal(*outputs)
    assert not torch.cuda.is_initialized()


def test_full_update_gate_preserves_existing_hooks_and_detaches(tmp_path):
    param = torch.nn.Parameter(torch.tensor([1., 2., 3.]))
    param.grad = torch.tensor([.1, -.2, .3])
    child = Candidate([param], lr=1e-3)
    calls, records = [], []
    child.register_step_pre_hook(lambda *args: calls.append("existing-pre"))
    child.register_step_post_hook(lambda *args: calls.append("existing-post"))

    class Root:
        chained_optimizers = [SimpleNamespace(optimizer=child)]

        @property
        def optimizer(self):
            raise AssertionError("multiple children")

        def step(self):
            child.step(None)
            return True, 1., 0

    root = Root()
    gate = UpdateGate(root, Reference, 0, tmp_path, lambda filename, row: records.append(row))
    gate.rollout_id = 0
    assert root.step() == (True, 1., 0)
    assert calls == ["existing-pre", "existing-post"]
    assert records[0]["elements"] == 3
    assert records[0]["with_gradient_elements"] == 3
    assert records[0]["bit_mismatches"] == 0
    gate.close()
    assert len(child._optimizer_step_pre_hooks) == len(child._optimizer_step_post_hooks) == 1
    root.step()
    assert len(records) == 1
    assert calls == ["existing-pre", "existing-post"] * 2


def test_gate_rejects_changed_update(tmp_path):
    class Wrong(Reference):
        @torch.no_grad()
        def step(self, closure=None):
            result = inspect.unwrap(Reference.step)(self, closure)
            self.param_groups[0]["params"][0].add_(.01)
            return result

    param = torch.nn.Parameter(torch.ones(4))
    param.grad = torch.full_like(param, .1)
    child = Wrong([param])

    class Root:
        optimizer = child

        def step(self):
            child.step(None)
            return True, 1., 0

    root = Root()
    gate = UpdateGate(root, Reference, 0, tmp_path, lambda *args: None)
    gate.rollout_id = 0
    with pytest.raises(RuntimeError, match="differs from reference"):
        root.step()
    gate.close()


def test_closure_none_grad_and_domain():
    for cls in (Reference, Candidate):
        param = torch.nn.Parameter(torch.ones(2))
        opt = cls([param])

        def closure():
            assert torch.is_grad_enabled()
            return 7

        assert opt.step(closure) == 7
        assert torch.equal(param, torch.ones(2))
    with pytest.raises(ValueError, match="CPU FP32"):
        Candidate([torch.ones(2, dtype=torch.float64)])
