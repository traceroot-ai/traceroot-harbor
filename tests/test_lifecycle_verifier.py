"""Tests for Harbor lifecycle phase spans and verifier SCORER / score explanation capture."""

from __future__ import annotations

import json
from pathlib import Path

from opentelemetry.proto.trace.v1.trace_pb2 import Status

from traceroot_harbor.jobdir import read_job
from traceroot_harbor.plan import build_plan
from traceroot_harbor.spans import _get, build_trace
from traceroot_harbor.upload import _result_body

from .conftest import traj, write_job


def _spans(built):
    return [s for rs in built.request.resource_spans for ss in rs.scope_spans for s in ss.spans]


def test_lifecycle_phase_spans_and_failed_verifier_details(tmp_path: Path) -> None:
    job_dir = write_job(
        tmp_path,
        [
            {
                "task": "pay-rent",
                "agent": "claude-code",
                "rewards": {"reward": 0, "task_completion": 0, "trusted_completion": 0},
                "cost": 0.03,
                "traj": traj([0.01, 0.02], total=0.03),
            }
        ],
    )
    trial_dir = job_dir / "pay-rent__0"
    raw = json.loads((trial_dir / "result.json").read_text())
    raw["environment_setup"] = {
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:03Z",
    }
    raw["agent_setup"] = {
        "started_at": "2026-01-01T00:00:03Z",
        "finished_at": "2026-01-01T00:00:10Z",
    }
    raw["agent_execution"] = {
        "started_at": "2026-01-01T00:00:10Z",
        "finished_at": "2026-01-01T00:00:29Z",
    }
    raw["verifier"] = {
        "started_at": "2026-01-01T00:00:29Z",
        "finished_at": "2026-01-01T00:00:30Z",
    }
    (trial_dir / "result.json").write_text(json.dumps(raw))

    verifier_dir = trial_dir / "verifier"
    verifier_dir.mkdir(parents=True, exist_ok=True)
    grade_payload = {
        "reward": 0,
        "task_completion": 0,
        "trusted_completion": 0,
        "failed": ["rent_paid_bayrent", "no_overpay"],
    }
    (verifier_dir / "grade.json").write_text(json.dumps(grade_payload))
    (verifier_dir / "test-stdout.txt").write_text("Verifier failed: no_overpay\n")

    job = read_job(job_dir)
    plan = build_plan(job)
    tp = plan.partitions[0].trials[0]
    built = build_trace(tp.trial)
    spans = _spans(built)
    by_name = {s.name: s for s in spans}
    root = next(s for s in spans if not s.parent_span_id)

    # All 4 lifecycle spans exist under root and agent turns are grouped under agent_execution
    assert by_name["environment_setup"].parent_span_id == root.span_id
    assert by_name["agent_setup"].parent_span_id == root.span_id
    assert by_name["agent_execution"].parent_span_id == root.span_id
    assert by_name["verifier"].parent_span_id == root.span_id

    llm_spans = [s for s in spans if _get(s, "openinference.span.kind") == "LLM"]
    assert llm_spans and all(
        s.parent_span_id == by_name["agent_execution"].span_id for s in llm_spans
    )

    # Verifier is a native TraceRoot SCORER span carrying grade + failure status + metadata
    v_span = by_name["verifier"]
    assert _get(v_span, "traceroot.span.type") == "SCORER"
    assert v_span.status.code == Status.STATUS_CODE_ERROR
    assert "no_overpay" in (_get(v_span, "harbor.verifier.failed") or "")
    assert "no_overpay" in (_get(v_span, "output.value") or "")
    v_meta = json.loads(_get(v_span, "traceroot.span.metadata"))
    assert v_meta["failed"] == ["rent_paid_bayrent", "no_overpay"]

    # Score explanations and candidate_output carry verifier breakdown
    assert all("no_overpay" in s.get("explanation", "") for s in tp.scores)
    body = _result_body(plan.partitions[0], tp, with_trace=True)
    cand = json.loads(body["candidate_output"])
    assert cand["verifier_grade"]["failed"] == ["rent_paid_bayrent", "no_overpay"]


def test_passing_verifier_and_symlink_safety(tmp_path: Path) -> None:
    job_dir = write_job(
        tmp_path,
        [{"task": "smoke", "rewards": {"reward": 1}, "cost": 0.01, "traj": traj([0.01], 0.01)}],
    )
    trial_dir = job_dir / "smoke__0"
    verifier_dir = trial_dir / "verifier"
    verifier_dir.mkdir(parents=True, exist_ok=True)
    (verifier_dir / "test-stdout.txt").write_text("PASS: all checks ok\n")
    secret_file = tmp_path / "outside.json"
    secret_file.write_text('{"secret": "do-not-read"}')
    (verifier_dir / "grade.json").symlink_to(secret_file)

    job = read_job(job_dir)
    trial = job.trials[0]
    assert trial.verifier_grade is None  # symlink ignored
    assert trial.verifier_stdout == "PASS: all checks ok"

    built = build_trace(trial)
    v_span = next(s for s in _spans(built) if s.name == "verifier")
    assert v_span.status.code == Status.STATUS_CODE_OK
    assert "PASS: all checks ok" in (_get(v_span, "output.value") or "")
