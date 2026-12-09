from __future__ import annotations

from unittest.mock import Mock

import pytest

from traceroot_harbor.jobdir import read_job
from traceroot_harbor.plan import build_plan
from traceroot_harbor.spans import build_trace
from traceroot_harbor.state import State
from traceroot_harbor.verify import DATA, SYNC, VerifyReport, verify_job, verify_partition

from .conftest import write_job


class Readback:
    def __init__(self, run, traces=()):
        self.run = run
        self.traces = dict(traces)

    def read_run(self, run_id):
        return self.run

    def get_trace(self, trace_id):
        return self.traces[trace_id]


def _verify(part, run, built=None, traces=()):
    report = VerifyReport()
    verify_partition(Readback(run, traces), part, "run", report, built or {}, 0)
    return report


def _run(count, *, scored=0, status="completed", scores=(), metrics=()):
    return {
        "status": status,
        "result_count": count,
        "scored_count": scored,
        "errored_count": 0,
        "scores": list(scores),
        "metrics": list(metrics),
    }


def test_trace_derived_zero_is_distinct_from_unknown_in_readback(tmp_path):
    job = read_job(write_job(tmp_path, [{"task": "zero", "cost": 0.0}, {"task": "unknown"}]))
    part = build_plan(job).partitions[0]
    built = {tp.trace_id: build_trace(tp.trial) for tp in part.trials}
    traces = {tp.trace_id: {"spans": [{"cost": tp.trial.cost_usd}]} for tp in part.trials}
    assert sorted({tp.trial.cost_usd for tp in part.trials if tp.trial.cost_usd is not None}) == [
        0.0
    ]
    run = _run(2, metrics=[{"name": "cost", "value": None, "observed_count": 0}])

    assert _verify(part, run, built, traces).exit_code == 0

    zero_id = next(tp.trace_id for tp in part.trials if tp.trial.cost_usd == 0)
    traces[zero_id]["spans"][0]["cost"] = None
    report = _verify(part, run, built, traces)
    assert report.exit_code == 2
    assert [c.name for c in report.checks if not c.ok] == [
        f"{part.client_run_id[-8:]} trace {zero_id[:8]} cost"
    ]


@pytest.mark.parametrize("observed", [0, 1, 2])
def test_nonzero_cost_observations_reported_even_with_a_zero(tmp_path, observed):
    job = read_job(
        write_job(tmp_path, [{"task": "zero", "cost": 0.0}, {"task": "priced", "cost": 0.5}])
    )
    part = build_plan(job).partitions[0]
    built = {tp.trace_id: build_trace(tp.trial) for tp in part.trials}
    traces = {tp.trace_id: {"spans": [{"cost": tp.trial.cost_usd}]} for tp in part.trials}
    value = 0.5 / observed if observed else None
    run = _run(2, metrics=[{"name": "cost", "value": value, "observed_count": observed}])

    assert _verify(part, run, built, traces).exit_code == (0 if observed else 2)


def test_result_only_import_requires_explicit_zero_metric(tmp_path):
    job = read_job(write_job(tmp_path, [{"task": "zero", "cost": 0.0}]))
    part = build_plan(job).partitions[0]

    assert (
        _verify(
            part, _run(1, metrics=[{"name": "cost", "value": 0.0, "observed_count": 1}])
        ).exit_code
        == 0
    )
    assert (
        _verify(
            part, _run(1, metrics=[{"name": "cost", "value": None, "observed_count": 0}])
        ).exit_code
        == 2
    )


def test_scored_count_checks_each_trial_once_after_results_are_visible(tmp_path):
    job = read_job(
        write_job(
            tmp_path, [{"task": "scored", "rewards": {"reward": 1, "bit": 0}}, {"task": "unscored"}]
        )
    )
    part = build_plan(job).partitions[0]
    scores = [
        {"name": "reward", "value": 1.0, "observed_count": 1},
        {"name": "bit", "value": 0.0, "observed_count": 1},
    ]

    assert _verify(part, _run(2, scored=1, scores=scores)).exit_code == 0
    for scored in (0, 2):
        report = _verify(part, _run(2, scored=scored, scores=scores))
        assert report.exit_code == 2
        failed = [c for c in report.checks if not c.ok]
        assert [(check.name, check.kind) for check in failed] == [
            (f"{part.client_run_id[-8:]} scored_count", DATA)
        ]

    for run in (_run(1, scores=scores), _run(2, status="running", scored=None, scores=scores)):
        report = _verify(part, run)
        assert report.exit_code == 1
        assert all(c.kind == SYNC for c in report.checks if not c.ok)


def test_verify_requests_reimport_when_saved_run_used_different_case_content(tmp_path):
    job = read_job(write_job(tmp_path, [{"task": "a"}]))
    plan = build_plan(job)
    state = State(tmp_path / "state", "http://localhost", "test", job.id)
    state.partition(plan.partitions[0].key).update(
        run_id="run", version_idempotency_key="an-older-version"
    )
    client = Mock()

    report = verify_job(job, plan, client, state)

    assert report.exit_code == 1
    assert len(report.checks) == 1
    assert "different case content" in report.checks[0].detail
    client.read_run.assert_not_called()
