"""Check result accounting and that host instrumentation preserves execution."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_baseline
import runtime_metrics as metrics


def write_run(tmp_path):
    (tmp_path / "metrics").mkdir()
    rows = [
        dict(rollout_id=0, total_s=100, phases_s=dict(rollout=40, train=60)),
        dict(rollout_id=1, total_s=10, phases_s=dict(rollout=4, train=6)),
        dict(rollout_id=2, total_s=20, phases_s=dict(rollout=8, train=12)),
    ]
    work = [dict(rollout_id=i, response_tokens=80) for i in range(3)]
    (tmp_path / "iterations.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    (tmp_path / "metrics/workload.jsonl").write_text("".join(json.dumps(x)+"\n" for x in work))
    return rows


def test_summary_excludes_warmup_and_counts_allocated_gpu_seconds(tmp_path):
    write_run(tmp_path)
    out = run_baseline.summarize(tmp_path, 1)
    assert out["formal_wall_s"] == 30
    assert out["allocated_gpu_seconds"] == 240
    assert out["median_iteration_s"] == 15
    assert out["output_tokens"] == 160
    assert out["phases"]["train"]["fraction_of_formal_wall"] == pytest.approx(.6)


def test_summary_rejects_nonpartitioning_phase_data(tmp_path):
    rows = write_run(tmp_path)
    rows[1]["phases_s"]["train"] = 100
    (tmp_path / "iterations.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    with pytest.raises(RuntimeError, match="partition"):
        run_baseline.summarize(tmp_path, 1)


def test_summary_rejects_missing_workload(tmp_path):
    write_run(tmp_path)
    (tmp_path / "metrics/workload.jsonl").write_text("")
    with pytest.raises(RuntimeError, match="incomplete"):
        run_baseline.summarize(tmp_path, 1)


def test_span_preserves_exception_and_original_context():
    entered = []

    @contextmanager
    def original(name):
        entered.append(name)
        yield

    target = SimpleNamespace(span=original)
    metrics._EVENTS.clear()
    metrics.install_spans(target)
    with pytest.raises(ValueError, match="sentinel"):
        with target.span("forward_backward"):
            raise ValueError("sentinel")
    assert entered == ["forward_backward"]
    assert metrics._EVENTS[-1]["name"] == "forward_backward"


def test_actor_wrapper_preserves_return_and_records_failed_calls(monkeypatch):
    rows = []
    monkeypatch.setattr(metrics, "emit", lambda filename, row: rows.append(row))
    monkeypatch.setattr(metrics, "rank_id", lambda: 3)

    class Actor:
        args = SimpleNamespace(rank=3)

        def init(self):
            return "ready"

        def train(self, rollout_id):
            return rollout_id + 2

        def update_weights(self):
            raise RuntimeError("update sentinel")

        def clear_memory(self):
            return None

    metrics.install_actor(SimpleNamespace(MegatronTrainRayActor=Actor))
    actor = Actor()
    assert actor.init() == "ready"
    assert actor.train(4) == 6
    with pytest.raises(RuntimeError, match="update sentinel"):
        actor.update_weights()
    assert rows[-1]["succeeded"] is False
    assert rows[-1]["rollout_id"] == 4


def test_incomplete_logprobs_are_not_reported_as_success(monkeypatch):
    monkeypatch.setenv("SLIME_INFRA_WORKLOAD", "w1-eos")
    args = SimpleNamespace(rollout_batch_size=1, n_samples_per_prompt=1)
    sample = SimpleNamespace(response_length=2, rollout_log_probs=[-1.])
    with pytest.raises(RuntimeError, match="Incomplete rollout logprobs"):
        metrics.log_workload(0, args, [sample], {}, 1.)


def test_graph_audit_control_occurs_outside_iteration_timing(monkeypatch):
    calls = []
    monkeypatch.setenv("SLIME_INFRA_WARMUP", "2")
    monkeypatch.setenv("SLIME_INFRA_ITERATIONS", "4")
    monkeypatch.setattr(metrics, "graph_control", lambda action: calls.append(action))

    class Timer:
        def start(self, rollout_id):
            self.rollout_id = rollout_id
            calls.append("timer_start")

        def finish(self):
            calls.append("timer_finish")

    metrics.install_iteration_timer(SimpleNamespace(RLIterationTimer=Timer))
    timer = Timer()
    timer.start(2)
    assert calls == ["reset", "timer_start"]
    calls.clear()
    timer.start(3)
    timer.finish()
    assert calls == ["timer_start", "timer_finish", "flush"]


def test_optimizer_identity_traverses_multiple_children_without_convenience_property():
    class Child:
        pass

    class Chain:
        chained_optimizers = [Child(), Child()]

        @property
        def optimizer(self):
            raise AssertionError("Multiple optimizers")

    rows = metrics.optimizer_identities(Chain())
    assert len(rows) == 3
    assert sum(x["class_name"].endswith(".Child") for x in rows) == 2
