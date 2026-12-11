"""Shared workflow for importing and verifying a saved Harbor job."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from .client import Client
from .jobdir import Job
from .plan import JobPlan
from .state import State, default_state_dir
from .upload import DEFAULT_IMPORT_WAIT_SECONDS, ImportReport, import_job
from .verify import VerifyReport, verify_job

DEFAULT_HOST_URL = "https://app.traceroot.ai"


class JobNotReadyError(Exception):
    """The saved job is unfinished or missing completed trial results."""


class ConfigurationError(Exception):
    """The TraceRoot destination or its credentials are missing or invalid."""


def connect() -> Client:
    """Create a client from the TraceRoot settings in the current process."""
    raw_host = os.environ.get("TRACEROOT_HOST_URL")
    host = raw_host.strip() if raw_host and raw_host.strip() else DEFAULT_HOST_URL
    key = os.environ.get("TRACEROOT_API_KEY")
    if not key or not key.strip():
        raise ConfigurationError("set TRACEROOT_API_KEY")
    try:
        return Client(host, key)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


@contextmanager
def job_connection(job: Job, state_dir: Path | None = None) -> Iterator[tuple[Client, State]]:
    """Validate the saved job before opening its client and state."""
    if job.unfinished:
        raise JobNotReadyError("Harbor job is still running. Wait for it to finish.")
    if mismatch := job.trial_count_mismatch:
        raise JobNotReadyError(f"{mismatch} Check or re-copy the saved Harbor job before retrying.")
    with closing(connect()) as client:
        yield (
            client,
            State(state_dir or default_state_dir(), client.host, client.fingerprint, job.id),
        )


def import_and_verify(
    job: Job,
    plan: JobPlan,
    *,
    state_dir: Path | None = None,
    stop_after: str | None = None,
    no_traces: bool = False,
    wait_seconds: float = DEFAULT_IMPORT_WAIT_SECONDS,
    retry_unconfirmed_trace: str | None = None,
    log: Callable[[str], None],
) -> tuple[ImportReport, VerifyReport | None]:
    """Import with the existing state and verify the readback once sync completes."""
    with job_connection(job, state_dir) as (client, state):
        report = import_job(
            job,
            plan,
            client,
            state,
            stop_after=stop_after,
            no_traces=no_traces,
            wait_seconds=wait_seconds,
            retry_unconfirmed_trace=retry_unconfirmed_trace,
            log=log,
        )
        verification = (
            verify_job(
                job, plan, client, state, wait_seconds=wait_seconds, check_traces=not no_traces
            )
            if report.sync_ok
            else None
        )
        return report, verification
