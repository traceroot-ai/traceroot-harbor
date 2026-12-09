"""Verify trace costs after TraceRoot ingests the importer payload."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from tests.conftest import traj, write_job

from . import harness as H
from .test_acceptance import first_json, wait_costs


def test_aggregate_with_unpriced_model_steps(
    tmp_path: Path, project: Callable[[str], H.Project], ev: dict
) -> None:
    start = datetime.now(UTC) - timedelta(seconds=10)
    trajectory = traj([None, None], total=0.20)
    for seconds, step in enumerate(trajectory["steps"]):
        step["timestamp"] = (start + timedelta(seconds=seconds)).isoformat()
    job_dir = write_job(
        tmp_path,
        [
            {
                "task": "aggregate-with-unpriced-steps",
                "rewards": {"reward": 1},
                "cost": 0.50,
                "traj": trajectory,
            }
        ],
    )
    [trial_result] = job_dir.glob("*/result.json")
    trial = json.loads(trial_result.read_text())
    trial["started_at"] = start.isoformat()
    trial["finished_at"] = (start + timedelta(seconds=3)).isoformat()
    trial_result.write_text(json.dumps(trial))

    p = project("r9aggregate")
    result = H.cli(p, "import", str(job_dir), "--json")
    assert result.stdout and first_json(result.stdout)["sync"]["complete"], result.stderr
    wait_costs(p, 1)
    [row] = H.db_results(p)
    trace_cost = H.chq(
        "select sum(cost) from spans FINAL "
        f"where project_id='{p.project_id}' and trace_id='{row['trace_id']}'"
    )
    ev.update(trace_cost=trace_cost, result_cost=row["cost"])
    assert Decimal(trace_cost) == Decimal("0.50")
    assert row["cost"] == 0.50
    assert result.returncode == 0, result.stdout
