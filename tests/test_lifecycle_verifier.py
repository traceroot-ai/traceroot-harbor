"""Tests for Harbor lifecycle phase spans and verifier SCORER / score explanation capture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from opentelemetry.proto.trace.v1.trace_pb2 import Status

from traceroot_harbor.jobdir import _read_log, read_job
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
    # The verifier ran and graded the run: failed checks are an outcome, not a span error.
    assert v_span.status.code == Status.STATUS_CODE_OK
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


def _verifier_span_for(tmp_path: Path, trial: dict, *, verifier_ran: bool = True):
    job_dir = write_job(tmp_path, [trial])
    trial_dir = job_dir / f"{trial['task']}__0"
    if verifier_ran:
        raw = json.loads((trial_dir / "result.json").read_text())
        raw["verifier"] = {
            "started_at": "2026-01-01T00:00:29Z",
            "finished_at": "2026-01-01T00:00:30Z",
        }
        (trial_dir / "result.json").write_text(json.dumps(raw))
    built = build_trace(read_job(job_dir).trials[0])
    return next(s for s in _spans(built) if s.name == "verifier")


def test_zero_reward_without_failed_list_is_not_a_verifier_error(tmp_path: Path) -> None:
    v_span = _verifier_span_for(
        tmp_path, {"task": "pay-rent", "rewards": {"reward": 0, "task_completion": 0}}
    )
    assert v_span.status.code == Status.STATUS_CODE_OK


@pytest.mark.parametrize(
    "exc",
    [
        "VerifierTimeoutError",
        "VerifierOutputParseError",
        "DownloadVerifierDirError",
        "RewardFileNotFoundError",
        "RewardFileEmptyError",
        "AddTestsDirError",
    ],
)
def test_verifier_exception_marks_verifier_span_error(tmp_path: Path, exc: str) -> None:
    # A reward is present, so only the exception (not the no-reward rule) can mark ERROR.
    v_span = _verifier_span_for(
        tmp_path, {"task": "pay-rent", "exc": exc, "rewards": {"reward": 0}}
    )
    assert v_span.status.code == Status.STATUS_CODE_ERROR
    assert v_span.status.message == exc


def test_non_verifier_exception_leaves_verifier_span_ok(tmp_path: Path) -> None:
    v_span = _verifier_span_for(
        tmp_path, {"task": "pay-rent", "exc": "AgentTimeoutError", "rewards": {"reward": 0}}
    )
    assert v_span.status.code == Status.STATUS_CODE_OK


def test_verifier_that_ran_without_reward_marks_span_error(tmp_path: Path) -> None:
    v_span = _verifier_span_for(tmp_path, {"task": "pay-rent", "valid": False})
    assert v_span.status.code == Status.STATUS_CODE_ERROR
    assert v_span.status.message == "verifier produced no usable reward"


def _verifier_text(tmp_path: Path, files: dict[str, str]) -> dict[str, str]:
    """Every place an import shows the verifier's log, for one failed trial."""
    job_dir = write_job(
        tmp_path,
        [{"task": "t", "rewards": {"reward": 0}, "cost": 0.01, "traj": traj([0.01], 0.01)}],
    )
    verifier_dir = job_dir / "t__0" / "verifier"
    verifier_dir.mkdir()
    for name, text in files.items():
        (verifier_dir / name).write_text(text, encoding="utf-8")
    plan = build_plan(read_job(job_dir))
    tp = plan.partitions[0].trials[0]
    span = next(s for s in _spans(build_trace(tp.trial)) if s.name == "verifier")
    candidate = json.loads(_result_body(plan.partitions[0], tp, with_trace=True)["candidate_output"])
    return {
        "explanation": tp.scores[0]["explanation"],
        "span": _get(span, "output.value"),
        "candidate": candidate.get("verifier_stdout", "") + candidate.get("verifier_stderr", ""),
    }


SETUP = "Unpacking package ...\n" * 2000
SUMMARY = "FAILED test_outputs.py::test_total - assert 3 == 4\n1 failed, 5 passed in 0.42s"


def test_long_verifier_log_keeps_the_test_summary(tmp_path: Path) -> None:
    shown = _verifier_text(tmp_path, {"test-stdout.txt": SETUP + SUMMARY})
    for place, text in shown.items():
        assert text.startswith("[earlier output left out]\n"), place
        assert text.endswith(SUMMARY), place
    assert len(shown["explanation"]) <= 4800
    assert len(shown["span"]) <= 10240


def test_long_stdout_does_not_push_out_stderr(tmp_path: Path) -> None:
    error = "ImportError: No module named 'solution'"
    shown = _verifier_text(
        tmp_path, {"test-stdout.txt": SETUP + SUMMARY, "test-stderr.txt": SETUP + error}
    )
    for place, text in shown.items():
        assert SUMMARY in text, place
        assert text.endswith(error), place
    assert len(shown["explanation"]) <= 4800
    assert len(shown["span"]) <= 10240


@pytest.mark.parametrize("extra", range(3))
def test_long_verifier_log_is_not_cut_inside_a_character(tmp_path: Path, extra: int) -> None:
    log = tmp_path / "log.txt"
    log.write_text("✓" * 100 + "x" * extra, encoding="utf-8")
    text = _read_log(log, max_bytes=30)
    assert text is not None and "\ufffd" not in text
    assert text.endswith("✓" * 9 + "x" * extra)


def test_short_verifier_log_is_unchanged(tmp_path: Path) -> None:
    shown = _verifier_text(tmp_path, {"test-stdout.txt": SUMMARY, "test-stderr.txt": "warning"})
    assert shown["explanation"] == f"{SUMMARY}\nstderr: warning"
    assert shown["span"] == f"{SUMMARY}\n\nstderr:\nwarning"
