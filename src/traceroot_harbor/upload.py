"""Ordered, idempotent delivery: dataset -> run -> results -> traces -> readback -> complete."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .client import ApiError, Client, trace_summary
from .ids import digest
from .jobdir import Job
from .plan import JobPlan, PartitionPlan
from .spans import REQUEST_LIMIT_BYTES, BuiltTrace, build_trace
from .state import State

STAGES = ("dataset", "run", "results", "traces")
DEFAULT_IMPORT_WAIT_SECONDS = 120.0


@dataclass
class PartitionReport:
    key: str
    run_id: str | None = None
    dataset_version_id: str | None = None
    stage_reached: str = "none"
    missing_traces: list[str] = field(default_factory=list)
    completed: bool = False
    evaluation_status: str | None = None
    cost_cases: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ImportReport:
    partitions: list[PartitionReport]
    stopped_after: str | None = None

    @property
    def sync_ok(self) -> bool:
        return self.stopped_after is None and all(
            p.completed and not p.missing_traces for p in self.partitions
        )


MAX_VERSION_CHANGES = 1000  # the public dataset-version endpoint rejects longer change lists
MAX_TRACE_REQUEST_BYTES = REQUEST_LIMIT_BYTES  # TraceRoot's default for an uncompressed trace POST


class ImportLimitError(Exception):
    """The requested import exceeds a limit or has incompatible options."""


def _version_cases_match(items: list[dict[str, Any]], part: PartitionPlan) -> bool:
    return (
        len(items) == len(part.cases)
        and {
            item["test_case_id"]: {
                "test_case_id": item["test_case_id"],
                "input": item.get("input"),
                "metadata": item.get("metadata"),
            }
            for item in items
        }
        == part.cases
    )


def _ensure_version(client: Client, part: PartitionPlan) -> str:
    client.upsert_dataset(
        part.dataset_id, part.dataset_name, f"Harbor dataset {part.dataset_name}", part.dataset_name
    )
    desired = [
        {"op": "upsert", "test_case_id": cid, "input": c["input"], "metadata": c["metadata"]}
        for cid, c in sorted(part.cases.items())
    ]
    repair = False
    for _ in range(4):
        dataset = client.get_dataset(part.dataset_id)
        current = dataset.get("current_dataset_version_id")
        stale: list[str] = []
        if current:
            items = client.get_version_cases(current)
            if _version_cases_match(items, part):
                return str(current)
            stale = [i["test_case_id"] for i in items if i["test_case_id"] not in part.cases]
        changes = desired + [{"op": "delete", "test_case_id": s} for s in sorted(stale)]
        if len(changes) > MAX_VERSION_CHANGES:
            raise ImportLimitError(
                f"{len(changes)} dataset changes exceed the public limit of {MAX_VERSION_CHANGES}; "
                "import a smaller job"
            )
        key = part.version_idempotency_key
        if repair:
            # Reserve the repair key for explicit-base publications. Every
            # successful repair targets the same content, so a later import
            # can reuse the immutable snapshot even after the base changes.
            if not current:
                continue
            key = "hbrv_" + digest("verified-version-repair", key)[:60]
        try:
            res = client.publish_version(
                part.dataset_id,
                base_version_id=current,
                label=part.dataset_version_label,
                changes=changes,
                idempotency_key=key,
            )
        except ApiError as exc:
            if exc.status != 409:
                raise
            continue
        # Publication can replay a previous snapshot. Read the immutable
        # version by ID to verify the identities and fields Harbor supplies.
        published = str(res["dataset_version_id"])
        if res["case_count"] == len(part.cases) and _version_cases_match(
            client.get_version_cases(published), part
        ):
            return published
        repair = True
    if repair:
        raise ApiError(409, "could not publish a dataset version with exactly the job's cases")
    raise ApiError(409, "dataset version kept changing while publishing")


def _register(client: Client, part: PartitionPlan, version_id: str) -> tuple[str, str]:
    body = {
        "evaluation_name": part.evaluation_name,
        "evaluation_key": part.evaluation_key,
        "dataset_id": part.dataset_id,
        "dataset_version_id": version_id,
        "candidate_version": part.candidate_version,
        "environment": "harbor",
        "scorers": [
            {
                "name": n,
                "version": "1",
                "key": n,
                "value_type": "numeric",
                "direction": "higher_is_better",
            }
            for n in part.scorer_names
        ],
        "client_run_id": part.client_run_id,
        "case_count": len(part.trials),
        "metadata": part.metadata,
    }
    response = client.register_run(body)
    pinned = str(response["dataset_version_id"])
    if pinned != version_id and not _version_cases_match(client.get_version_cases(pinned), part):
        # Registration replays the old pin. Keep its results and start a run for the new content.
        body["client_run_id"] = (
            "hbrj_" + digest("run-version", part.client_run_id, part.version_idempotency_key)[:48]
        )
        response = client.register_run(body)
        pinned = str(response["dataset_version_id"])
        if pinned != version_id and not _version_cases_match(
            client.get_version_cases(pinned), part
        ):
            raise ApiError(409, "the evaluation run is pinned to different dataset content")
    return str(response["evaluation_run_id"]), pinned


def _result_body(part: PartitionPlan, tp: Any, with_trace: bool) -> dict[str, Any]:
    t = tp.trial
    candidate: dict[str, Any] = {
        "trial_uuid": t.uuid,
        "trial_name": t.name,
        "rep_ordinal": tp.rep_ordinal,
        "reward_state": tp.state,
        "rewards": t.rewards,
        "exceptions": t.exception_types,
        "attempt_history": part.metadata["attempt_history"],
        "warnings": tp.warnings,
        "tokens": {
            "input": t.n_input_tokens,
            "cache": t.n_cache_tokens,
            "output": t.n_output_tokens,
        },
    }
    if t.verifier_grade is not None:
        candidate["verifier_grade"] = t.verifier_grade
    if t.verifier_stdout:
        candidate["verifier_stdout"] = t.verifier_stdout[:4000]
    if t.verifier_stderr:
        candidate["verifier_stderr"] = t.verifier_stderr[:2000]
    if t.environment_type:
        candidate["environment_type"] = t.environment_type
    if t.mcp_servers:
        candidate["mcp_servers"] = list(t.mcp_servers)
    if t.external_links:
        candidate["external_links"] = t.external_links
    body: dict[str, Any] = {
        "test_case_id": tp.result_key,
        "input": part.cases[tp.case_id]["input"],
        "candidate_output": json.dumps(candidate, sort_keys=True),
        "status": tp.status,
        "scores": tp.scores,
    }
    if with_trace:
        body["trace_id"] = tp.trace_id
    if tp.task_error:
        body["task_error"] = tp.task_error[:9000]
    if t.duration_ms is not None:
        body["duration_ms"] = t.duration_ms
    if t.cost_usd is not None:
        body["cost"] = t.cost_usd
    return body


def wait_for_traces(
    client: Client,
    built: dict[str, BuiltTrace],
    timeout: float,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Poll until each expected trace is readable with its span count. Returns the missing ids."""
    deadline = time.monotonic() + timeout
    pending = dict(built)
    while pending:
        for tid, b in list(pending.items()):
            if _already_visible(client, b):
                del pending[tid]
        if not pending or time.monotonic() >= deadline:
            break
        sleep(2.0)
    return sorted(pending)


def _already_visible(client: Client, built: BuiltTrace) -> bool:
    """A trace that is readable with at least the planned span count is not posted again: a
    repeat post would add duplicate rows to the raw span table until a background merge runs."""
    trace = client.get_trace(built.trace_id)
    return trace is not None and trace_summary(trace)["span_count"] >= built.span_count


def _is_outdated(client: Client, built: BuiltTrace, posted_spans: Any) -> bool:
    """Whether an earlier release posted this trace with fewer spans, and that post has arrived.

    An unreadable trace may still be in flight, so it is never sent again.
    """
    if posted_spans == built.span_count:
        return False
    trace = client.get_trace(built.trace_id)
    return trace is not None and trace_summary(trace)["span_count"] < built.span_count


def import_job(
    job: Job,
    plan: JobPlan,
    client: Client,
    state: State,
    *,
    stop_after: str | None = None,
    no_traces: bool = False,
    wait_seconds: float = DEFAULT_IMPORT_WAIT_SECONDS,
    retry_unconfirmed_trace: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
) -> ImportReport:
    """Import a planned job: dataset version, run, results, traces, then complete the run.

    Args:
        job: the parsed job.
        plan: the plan built from the job.
        client: API client.
        state: resume hint file.
        stop_after: stop after this stage (dataset, run, results, traces).
        no_traces: skip trace upload.
        wait_seconds: how long to wait for traces to become readable.
        retry_unconfirmed_trace: the pending trace the operator confirmed was not accepted.
        log: progress callback.

    Returns:
        A report; the run is completed only when every expected trace is readable.
    """
    for part in plan.partitions:
        if len(part.cases) > MAX_VERSION_CHANGES:
            raise ImportLimitError(
                f"Partition {part.key} has {len(part.cases)} cases, exceeding the public "
                f"limit of {MAX_VERSION_CHANGES} changes per dataset version; import a smaller job"
            )

    uploads_traces = not no_traces and stop_after not in STAGES[:3]
    if uploads_traces:
        # Validate every trial before any API writes. Build one trace at a time
        # so large jobs do not hold all encoded requests in memory.
        for part in plan.partitions:
            for tp in part.trials:
                size = build_trace(tp.trial).request.ByteSize()
                if size > MAX_TRACE_REQUEST_BYTES:
                    raise ImportLimitError(
                        f"Trial {tp.trial.name} has a {size}-byte trace, exceeding TraceRoot's "
                        f"default request limit of {MAX_TRACE_REQUEST_BYTES} bytes; "
                        "rerun with --no-traces to import results only"
                    )

    with state.locked():
        if retry_unconfirmed_trace:
            if not uploads_traces:
                raise ImportLimitError("--retry-unconfirmed-trace requires trace upload")
            pending = any(
                tp.trace_id == retry_unconfirmed_trace
                and state.partition(part.key)
                .get("trials", {})
                .get(tp.trial.uuid, {})
                .get("trace_posted")
                for part in plan.partitions
                for tp in part.trials
            )
            if not pending:
                raise ImportLimitError(
                    f"Trace {retry_unconfirmed_trace} is not pending in this job's import state"
                )
        return _import_locked(
            plan, client, state, stop_after, no_traces, wait_seconds, retry_unconfirmed_trace, log
        )


def _import_locked(
    plan: JobPlan,
    client: Client,
    state: State,
    stop_after: str | None,
    no_traces: bool,
    wait_seconds: float,
    retry_unconfirmed_trace: str | None,
    log: Callable[[str], None],
) -> ImportReport:
    report = ImportReport([])
    for part in plan.partitions:
        pr = PartitionReport(part.key)
        report.partitions.append(pr)
        st = state.partition(part.key)
        pr.dataset_version_id = st["dataset_version_id"] = _ensure_version(client, part)
        state.save()
        pr.stage_reached = "dataset"
        log(f"dataset {part.dataset_id} version {pr.dataset_version_id}")
        if stop_after == "dataset":
            report.stopped_after = "dataset"
            continue
        pr.run_id, pr.dataset_version_id = _register(client, part, pr.dataset_version_id)
        st.update(
            run_id=pr.run_id,
            dataset_version_id=pr.dataset_version_id,
            version_idempotency_key=part.version_idempotency_key,
        )
        state.save()
        pr.stage_reached = "run"
        log(f"run {pr.run_id}")
        if stop_after == "run":
            report.stopped_after = "run"
            continue
        for (
            tp
        ) in part.trials:  # results first, carrying the trace id (cost settles at trace ingest)
            res = client.upsert_result(pr.run_id, _result_body(part, tp, not no_traces))
            st["trials"].setdefault(tp.trial.uuid, {})["result_id"] = res["evaluation_result_id"]
        state.save()
        pr.stage_reached = "results"
        if stop_after == "results":
            report.stopped_after = "results"
            continue
        built: dict[str, BuiltTrace] = {}
        if not no_traces:
            for tp in part.trials:
                b = build_trace(tp.trial)
                built[b.trace_id] = b.without_request()
                pr.warnings += [f"{tp.trial.name}: {w}" for w in b.warnings]
                pr.cost_cases[b.cost_case] = pr.cost_cases.get(b.cost_case, 0) + 1
                trial_state = st["trials"][tp.trial.uuid]
                if trial_state.get("trace_posted") and b.trace_id != retry_unconfirmed_trace:
                    posted_spans = trial_state.get("trace_spans")
                    if not (tp.trial.trajectory_optional and _is_outdated(client, b, posted_spans)):
                        continue
                elif _already_visible(client, b):
                    continue
                payload = b.request.SerializeToString()
                # Persist before sending. Resume can poll for this trace even if the reply is lost.
                trial_state["trace_posted"] = True
                trial_state["trace_spans"] = b.span_count
                state.save()
                try:
                    client.post_traces(payload)
                except ApiError as exc:
                    # Timeout responses, including proxy disconnects, do not prove rejection.
                    rejected = 400 <= exc.status < 500 and exc.status not in (408, 499)
                    if exc.request_not_sent or rejected:
                        trial_state.pop("trace_posted", None)
                        trial_state.pop("trace_spans", None)
                        state.save()
                        if exc.status == 413:
                            raise ImportLimitError(
                                f"Trace {b.trace_id} exceeds the destination's request limit; "
                                "use --no-traces to skip trace upload"
                            ) from exc
                        raise
                    pr.warnings.append(f"{b.trace_id}: trace upload outcome unknown ({exc})")
        pr.stage_reached = "traces"
        if stop_after == "traces":
            report.stopped_after = "traces"
            continue
        pr.missing_traces = wait_for_traces(client, built, wait_seconds) if built else []
        if pr.missing_traces:
            log(
                f"{len(pr.missing_traces)} trace upload(s) still pending confirmation. "
                "The run remains open. Rerun import with the same state to check again."
            )
            continue
        valid = sum(1 for t in part.trials if t.state == "valid")
        errored = sum(1 for t in part.trials if t.status == "errored")
        invalid = sum(1 for t in part.trials if t.state == "invalid")
        body = {
            "status": "completed_with_errors" if errored else "completed",
            "case_count": len(part.trials),
            "scored_count": valid,
            "task_error_count": errored - invalid,
            "scorer_error_count": invalid,
        }
        pr.evaluation_status = str(client.complete_run(pr.run_id, body)["status"])
        pr.completed = True
        st["completed"] = True
        state.save()
    return report
