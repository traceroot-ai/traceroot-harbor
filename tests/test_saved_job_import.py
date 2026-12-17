"""Regression tests for Harbor job completeness, step traces, and dataset identity."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from traceroot_harbor import cli, importer
from traceroot_harbor.client import ApiError, Client
from traceroot_harbor.jobdir import read_job
from traceroot_harbor.plan import build_plan
from traceroot_harbor.spans import KIND, build_trace
from traceroot_harbor.state import State
from traceroot_harbor.upload import import_job

from .conftest import traj, write_job


@pytest.mark.parametrize("command", ["import", "verify"])
@pytest.mark.parametrize("unfinished", [True, False])
def test_import_and_verify_reject_incomplete_job_before_api_access(
    tmp_path, monkeypatch, capsys, command, unfinished
):
    root = write_job(tmp_path, [{"task": "a"}, {"task": "b"}])
    result_path = root / "result.json"
    result = json.loads(result_path.read_text())
    result["finished_at"] = None if unfinished else "2026-01-01T00:00:30Z"
    if unfinished:
        result["stats"]["n_completed_trials"] = 1
    result_path.write_text(json.dumps(result))
    (root / "b__1" / "result.json").unlink()
    connect = Mock()
    monkeypatch.setattr(importer, "connect", connect)

    assert cli.main([command, str(root)]) == cli.DATA_MISMATCH
    expected = "still running" if unfinished else "Trial count mismatch"
    assert expected in capsys.readouterr().err
    connect.assert_not_called()


def _trial_with_step_trajectories(tmp_path, trajectories, *, resumes=False):
    root = write_job(tmp_path, [{"task": "a", "uuid": "steps-id"}])
    trial_dir = root / "a__0"
    result_path = trial_dir / "result.json"
    result = json.loads(result_path.read_text())
    result["config"]["agent"]["resume_trajectory"] = resumes
    result["step_results"] = [{"step_name": name} for name, _ in trajectories]
    result_path.write_text(json.dumps(result))
    for name, trajectory in trajectories:
        agent_dir = trial_dir / "steps" / name / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / "trajectory.json").write_text(json.dumps(trajectory))
    return read_job(root).trials[0]


def _model_names(trial):
    built = build_trace(trial)
    spans = [
        span for rs in built.request.resource_spans for ss in rs.scope_spans for span in ss.spans
    ]
    assert {span.trace_id.hex() for span in spans} == {built.trace_id}
    assert len({span.span_id for span in spans}) == len(spans)
    return [
        attributes["llm.model_name"]
        for span in spans
        if (attributes := {item.key: item.value.string_value for item in span.attributes}).get(KIND)
        == "LLM"
    ]


def test_multistep_trace_retains_model_calls_in_recorded_order(tmp_path):
    first, second = traj([0.10], 0.10), traj([0.20], 0.20)
    first["steps"][1]["model_name"] = "model-z"
    second["steps"][1]["model_name"] = "model-a"
    trial = _trial_with_step_trajectories(tmp_path, [("z-prepare", first), ("a-finish", second)])

    assert _model_names(trial) == ["model-z", "model-a"]


def test_resumed_multistep_trace_retains_each_model_call_once(tmp_path):
    first, cumulative = traj([0.10], 0.10), traj([0.10, 0.20], 0.30)
    for trajectory in (first, cumulative):
        trajectory["steps"][1]["model_name"] = "model-z"
    cumulative["steps"][2]["model_name"] = "model-a"
    trial = _trial_with_step_trajectories(
        tmp_path, [("z-prepare", first), ("a-finish", cumulative)], resumes=True
    )

    assert _model_names(trial) == ["model-z", "model-a"]


def test_tasks_keep_their_versions_under_the_recorded_dataset_revision(tmp_path):
    root = write_job(tmp_path, [{"task": "a", "source": "suite"}, {"task": "b", "source": "suite"}])
    config = root / "config.json"
    config.write_text(
        json.dumps(
            {
                **json.loads(config.read_text()),
                "datasets": [{"name": "suite", "ref": "v9", "version": "old"}],
            }
        )
    )
    for dirname, version in [("a__0", "1.0"), ("b__1", "2.0")]:
        lock = root / dirname / "lock.json"
        lock.write_text(
            json.dumps({"task": {"type": "package", "name": dirname, "version": version}})
        )

    (part,) = build_plan(read_job(root)).partitions
    assert part.dataset_name == "harbor/suite"
    assert part.dataset_version_label == "v9"
    assert {case["metadata"]["task_version"] for case in part.cases.values()} == {"1.0", "2.0"}
    assert len(part.trials) == 2


def test_import_keeps_run_pinned_to_the_cases_it_uploads(tmp_path):
    root = write_job(tmp_path, [{"task": "a", "rewards": {"reward": 1}}])
    task_dir = tmp_path / "task"
    (root / "a__0" / "lock.json").write_text(
        json.dumps(
            {
                "task": {
                    "name": "x/a",
                    "type": "local",
                    "digest": "unchanged-lock",
                    "path": str(task_dir),
                }
            }
        )
    )

    client = Mock(spec=Client)
    client.host = "https://traceroot.example"
    client.fingerprint = "test"
    versions = {}
    runs = {}
    current = None

    def publish(_dataset, *, changes, idempotency_key, **_kwargs):
        nonlocal current
        if idempotency_key not in versions:
            current = idempotency_key
            versions[current] = [
                {key: value for key, value in c.items() if key != "op"} for c in changes
            ]
        return {"dataset_version_id": idempotency_key, "case_count": len(versions[idempotency_key])}

    def register(body):
        key = body["client_run_id"]
        return runs.setdefault(
            key,
            {
                "evaluation_run_id": key,
                "dataset_version_id": body["dataset_version_id"],
            },
        )

    client.get_dataset.side_effect = lambda _id: {"current_dataset_version_id": current}
    client.get_version_cases.side_effect = versions.__getitem__
    client.publish_version.side_effect = publish
    client.register_run.side_effect = register
    client.upsert_result.return_value = {"evaluation_result_id": "result"}
    client.complete_run.return_value = {"status": "completed"}

    def import_from(machine):
        job = read_job(root)
        state = State(tmp_path / machine, client.host, client.fingerprint, job.id)
        report = import_job(job, build_plan(job), client, state, no_traces=True)
        assert report.sync_ok
        return report.partitions[0]

    first = import_from("offline-files")
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("A complete new task instruction.")
    second = import_from("online-files")
    resumed = import_from("third-machine")

    assert first.dataset_version_id != second.dataset_version_id
    assert first.run_id != second.run_id
    assert resumed.run_id == second.run_id
    assert len(versions) == len(runs) == 2
    assert versions[first.dataset_version_id][0]["input"] == "x/a"
    assert versions[second.dataset_version_id][0]["input"] == "A complete new task instruction."
    assert runs[second.run_id]["dataset_version_id"] == second.dataset_version_id
    assert client.upsert_result.call_args.args[1]["input"] == "A complete new task instruction."


@pytest.mark.parametrize("retry_after_lost_reply", [False, True])
@pytest.mark.parametrize("repair_conflict", ["none", "once", "always"])
def test_import_repairs_a_first_publish_that_inherited_concurrent_cases(
    tmp_path, retry_after_lost_reply, repair_conflict
):
    root = write_job(tmp_path, [{"task": "a", "rewards": {"reward": 1}}])
    job = read_job(root)
    plan = build_plan(job)
    (part,) = plan.partitions
    client = Mock(spec=Client)
    current = None
    other_case = {"test_case_id": "other", "input": "another job", "metadata": None}
    versions = {"concurrent": {"other": other_case}}
    replay = {}
    proposals = []
    repair_attempts = 0

    def get_dataset(_id):
        return {"current_dataset_version_id": current}

    def publish(_id, *, base_version_id, changes, idempotency_key, **_):
        nonlocal current, repair_attempts
        proposals.append((base_version_id, idempotency_key))
        if idempotency_key in replay:
            version = replay[idempotency_key]
        else:
            if current is None:
                # A distinct import won between get_dataset and publish. Core treats a
                # null base as a content-addressed upsert over the now-current snapshot.
                assert base_version_id is None
                current = "concurrent"
            elif base_version_id is not None and base_version_id != current:
                raise ApiError(409, "base conflict")
            if base_version_id is not None and idempotency_key != part.version_idempotency_key:
                repair_attempts += 1
                if repair_conflict == "always" or (
                    repair_conflict == "once" and repair_attempts == 1
                ):
                    # A competing writer advanced the base again.
                    newer = f"conflict-{repair_attempts}"
                    versions[newer] = dict(versions[current])
                    current = newer
                    raise ApiError(409, "base conflict")
            cases = dict(versions[current])
            for change in changes:
                case_id = change["test_case_id"]
                if change["op"] == "delete":
                    cases.pop(case_id, None)
                else:
                    cases[case_id] = {k: v for k, v in change.items() if k != "op"}
            version = current = f"version-{len(versions)}"
            versions[version] = cases
            replay[idempotency_key] = version
            if retry_after_lost_reply and len(proposals) == 1:
                raise ApiError(0, "connection interrupted after commit")
        return {"dataset_version_id": version, "case_count": len(versions[version])}

    client.get_dataset.side_effect = get_dataset
    client.get_version_cases.side_effect = lambda v: list(versions[v].values())
    client.publish_version.side_effect = publish
    client.register_run.side_effect = lambda body: {
        "evaluation_run_id": "run",
        "dataset_version_id": body["dataset_version_id"],
    }
    state = State(tmp_path / "state", "http://localhost:8000", "test", job.id)

    if retry_after_lost_reply:
        with pytest.raises(ApiError, match="connection interrupted"):
            import_job(job, plan, client, state, stop_after="run")
        client.register_run.assert_not_called()

    if repair_conflict == "always":
        with pytest.raises(ApiError, match="exactly the job's cases"):
            import_job(job, plan, client, state, stop_after="run")
        client.register_run.assert_not_called()
        assert len(proposals) == 4 + retry_after_lost_reply
        return

    report = import_job(job, plan, client, state, stop_after="run")
    version = report.partitions[0].dataset_version_id
    assert versions[version] == part.cases
    assert versions["concurrent"] == {"other": other_case}
    assert len(versions["version-1"]) == 2  # the mixed snapshot remains immutable
    assert client.register_run.call_args.args[0]["dataset_version_id"] == version
    assert proposals[0][1] != proposals[-1][1]  # repair must bypass the bad idempotency replay
    before = len(proposals)
    import_job(job, plan, client, state, stop_after="run")
    assert len(proposals) == before  # the matching current version remains reusable


@pytest.mark.parametrize("mismatch", ["identity", "input", "metadata"])
def test_import_validates_contents_of_equal_count_publish_replay(tmp_path, mismatch):
    root = write_job(tmp_path, [{"task": "a", "rewards": {"reward": 1}}])
    job = read_job(root)
    plan = build_plan(job)
    (part,) = plan.partitions
    [case] = part.cases.values()
    wrong = dict(case)
    if mismatch == "identity":
        wrong["test_case_id"] = "foreign"
    elif mismatch == "input":
        wrong["input"] = "different instruction"
    else:
        wrong["metadata"] = {"source": "different"}

    client = Mock(spec=Client)
    client.get_dataset.return_value = {"current_dataset_version_id": "previous"}
    client.get_version_cases.side_effect = {"previous": [wrong], "repaired": [case]}.__getitem__
    client.publish_version.side_effect = [
        {"dataset_version_id": "previous", "case_count": 1},
        {"dataset_version_id": "repaired", "case_count": 1},
    ]
    client.register_run.side_effect = lambda body: {
        "evaluation_run_id": "run",
        "dataset_version_id": body["dataset_version_id"],
    }
    state = State(tmp_path / "state", "http://localhost:8000", "test", job.id)

    import_job(job, plan, client, state, stop_after="run")

    assert client.register_run.call_args.args[0]["dataset_version_id"] == "repaired"
    assert client.publish_version.call_count == 2
    first, corrected = client.publish_version.call_args_list
    assert first.kwargs["idempotency_key"] != corrected.kwargs["idempotency_key"]
    assert corrected.kwargs["base_version_id"] == "previous"


def test_import_resumes_after_published_version_readback_fails(tmp_path):
    root = write_job(tmp_path, [{"task": "a", "rewards": {"reward": 1}}])
    job = read_job(root)
    plan = build_plan(job)
    (part,) = plan.partitions
    client = Mock(spec=Client)
    client.get_dataset.side_effect = [
        {"current_dataset_version_id": None},
        {"current_dataset_version_id": "published"},
    ]
    client.publish_version.return_value = {"dataset_version_id": "published", "case_count": 1}
    client.get_version_cases.side_effect = [
        ApiError(503, "readback unavailable"),
        list(part.cases.values()),
    ]
    client.register_run.return_value = {
        "evaluation_run_id": "run",
        "dataset_version_id": "published",
    }
    state = State(tmp_path / "state", "http://localhost:8000", "test", job.id)

    with pytest.raises(ApiError, match="readback unavailable"):
        import_job(job, plan, client, state, stop_after="run")
    client.register_run.assert_not_called()

    import_job(job, plan, client, state, stop_after="run")
    assert client.publish_version.call_count == 1
    assert client.register_run.call_args.args[0]["dataset_version_id"] == "published"
