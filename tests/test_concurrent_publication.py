"""Deterministic import interleavings against the Core publication contract."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from unittest.mock import Mock

import pytest

from traceroot_harbor.client import ApiError, Client
from traceroot_harbor.jobdir import read_job
from traceroot_harbor.plan import build_plan
from traceroot_harbor.state import State
from traceroot_harbor.upload import import_job

from .conftest import write_job


@pytest.mark.parametrize("layout", ["disjoint", "overlap", "shared_ids"])
def test_three_concurrent_importers_and_reimports(tmp_path, layout):
    barrier = Barrier(3, timeout=10)
    mutex = Lock()
    current = None
    versions = {}
    replay = {}
    runs = {}
    results = {}
    dropped = set()

    def arrange(index):
        tasks = {
            "disjoint": [f"a{index}", f"b{index}"],
            "overlap": ["shared", f"unique{index}"],
            "shared_ids": ["same-a", "same-b"],
        }[layout]
        job_path = write_job(
            tmp_path / str(index),
            [{"task": task, "rewards": {"reward": 1}} for task in tasks],
            job_id=f"job-{index}",
        )
        for task in job_path.iterdir():
            if not task.is_dir():
                continue
            instructions = tmp_path / f"input-{index}-{task.name}"
            instructions.mkdir()
            (instructions / "instruction.md").write_text(f"{task.name}, job {index}")
            (task / "lock.json").write_text(
                json.dumps(
                    {
                        "task": {
                            "type": "local",
                            "name": task.name.rsplit("__", 1)[0],
                            "path": str(instructions),
                        }
                    }
                )
            )
        job = read_job(job_path)
        plan = build_plan(job)
        client = Mock(spec=Client)
        first_read = True

        def get_dataset(_):
            nonlocal first_read
            with mutex:
                snapshot = current
            if first_read:
                first_read = False
                barrier.wait()
            return {"current_dataset_version_id": snapshot}

        def get_version_cases(version):
            with mutex:
                return list(versions[version].values())

        def publish(_, *, base_version_id, changes, idempotency_key, **kwargs):
            nonlocal current
            with mutex:
                if idempotency_key in replay:
                    version = replay[idempotency_key]
                    return {"dataset_version_id": version, "case_count": len(versions[version])}
                if base_version_id is not None and base_version_id != current:
                    raise ApiError(409, "base conflict")
                cases = dict(versions.get(current, {}))
                for change in changes:
                    if change["op"] == "delete":
                        del cases[change["test_case_id"]]
                    else:
                        cases[change["test_case_id"]] = {
                            k: v for k, v in change.items() if k != "op"
                        }
                if base_version_id is None and current and cases == versions[current]:
                    return {"dataset_version_id": current, "case_count": len(cases)}
                version = current = f"v{len(versions) + 1}"
                versions[current] = cases
                replay[idempotency_key] = current
                if index == 1 and index not in dropped:
                    dropped.add(index)
                    raise ApiError(0, "lost success response")
                return {"dataset_version_id": version, "case_count": len(cases)}

        def register(body):
            with mutex:
                key = body["client_run_id"]
                return runs.setdefault(
                    key,
                    {
                        "evaluation_run_id": key,
                        "dataset_version_id": body["dataset_version_id"],
                    },
                )

        def upsert(run_id, body):
            with mutex:
                key = (run_id, body["test_case_id"])
                if index == 2 and index not in dropped and any(r == run_id for r, _ in results):
                    dropped.add(index)
                    raise ApiError(503, "second result write interrupted")
                results[key] = body
                return {"evaluation_result_id": body["test_case_id"]}

        client.get_dataset.side_effect = get_dataset
        client.get_version_cases.side_effect = get_version_cases
        client.publish_version.side_effect = publish
        client.register_run.side_effect = register
        client.upsert_result.side_effect = upsert
        client.complete_run.side_effect = lambda _, body: {"status": body["status"]}
        return client, job, plan

    inputs = [arrange(i) for i in range(3)]
    assert len({plan.partitions[0].dataset_id for _, _, plan in inputs}) == 1

    def run(index, fresh_state=False):
        client, job, plan = inputs[index]
        directory = tmp_path / ("fresh" if fresh_state else "state")
        state = State(directory, "http://localhost", "test", job.id)
        return import_job(job, plan, client, state, no_traces=True)

    def first_import(index):
        try:
            return run(index)
        except ApiError as exc:
            assert exc.status in (0, 503)
            return run(index)

    with ThreadPoolExecutor(max_workers=3) as workers:
        reports = list(workers.map(first_import, range(3)))

    assert dropped == {1, 2}
    assert len(results) == 6 and len(runs) == 3
    expected = {}
    for index, report in enumerate(reports):
        assert report.sync_ok
        (partition,) = report.partitions
        expected[index] = (partition.run_id, partition.dataset_version_id)
        assert versions[partition.dataset_version_id] == inputs[index][2].partitions[0].cases

    snapshots = json.loads(json.dumps(versions))
    for index in range(3):
        (partition,) = run(index, fresh_state=True).partitions
        assert (partition.run_id, partition.dataset_version_id) == expected[index]
    assert len(runs) == 3 and len(results) == 6
    assert versions == snapshots  # historical snapshots and count stay unchanged
