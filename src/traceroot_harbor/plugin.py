"""Opt-in Harbor job plugin for importing the completed job into TraceRoot."""

from __future__ import annotations

import asyncio
import logging
import shlex
import sys
from pathlib import Path
from typing import Protocol

from .client import ApiError
from .importer import ConfigurationError, JobNotReadyError, import_and_verify
from .jobdir import JobReadError, read_job
from .plan import build_plan
from .state import StateBusyError
from .upload import ImportLimitError

logger = logging.getLogger(__name__)


class _HarborJob(Protocol):
    @property
    def job_dir(self) -> Path: ...


class TraceRootPlugin:
    """Use Harbor's job lifecycle without importing Harbor into the standalone CLI."""

    def __init__(self) -> None:
        self._job_dir: Path | None = None

    async def on_job_start(self, job: _HarborJob) -> None:
        """Remember the output directory before Harbor starts the evaluation."""
        self._job_dir = job.job_dir.absolute()

    async def on_job_end(self, job_result: object) -> None:
        """Import the files Harbor saved and wait for the sync outcome."""
        if self._job_dir is not None:
            await asyncio.to_thread(_sync_job, self._job_dir)


def _sync_job(job_dir: Path) -> None:
    retry = shlex.join(["traceroot-harbor", "import", str(job_dir)])
    print(f"TraceRoot: importing {job_dir}", file=sys.stderr)
    try:
        job = read_job(job_dir)
        report, verification = import_and_verify(job, build_plan(job), log=logger.info)
    except (
        ApiError,
        ConfigurationError,
        ImportLimitError,
        JobNotReadyError,
        JobReadError,
        OSError,
        StateBusyError,
        ValueError,
    ) as exc:
        logger.warning("TraceRoot import failed: %s. To retry, run %s", exc, retry)
        return
    for part in report.partitions:
        for warning in part.warnings:
            logger.warning("TraceRoot import: %s", warning)
    if verification is None:
        pending = ", ".join(
            trace_id for part in report.partitions for trace_id in part.missing_traces
        )
        logger.warning(
            "TraceRoot import is still waiting for confirmation of traces %s. To retry, run %s",
            pending,
            retry,
        )
        return
    if verification.exit_code:
        failures = ", ".join(
            f"{check.name}: {check.detail}" for check in verification.checks if not check.ok
        )
        logger.warning("TraceRoot verification failed: %s. To retry, run %s", failures, retry)
        return
    run_ids = ", ".join(part.run_id for part in report.partitions if part.run_id)
    print(f"TraceRoot import complete. Run IDs: {run_ids}", file=sys.stderr)
