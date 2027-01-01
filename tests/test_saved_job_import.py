"""Regression tests for Harbor job completeness, step traces, and dataset identity."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from traceroot_harbor import cli, importer
from traceroot_harbor.client import Client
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
        return {"dataset_version_id": idempotency_key}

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


def test_lone_surrogate_in_a_trajectory_does_not_fail_the_import(tmp_path):
    # An agent that cut its output inside an emoji leaves half of a surrogate pair, which
    # json.dumps writes as an escape and json.loads reads back.
    trajectory = traj([0.1], 0.1)
    trajectory["steps"][-1]["message"] = "cut \ud83d here, whole \U0001f642"
    root = write_job(tmp_path, [{"task": "a", "traj": trajectory, "cost": 0.1}])

    built = build_trace(read_job(root).trials[0])

    text = built.request.SerializeToString().decode("utf-8", "ignore")
    assert "cut ? here, whole \U0001f642" in text


def test_lone_surrogate_in_a_trial_result_is_replaced(tmp_path):
    root = write_job(tmp_path, [{"task": "a"}])
    result_path = root / "a__0" / "result.json"
    result = json.loads(result_path.read_text())
    result["exception_info"] = {"exception_type": "AgentError", "exception_message": "\ud83d"}
    result_path.write_text(json.dumps(result))

    assert read_job(root).trials[0].exceptions[0]["exception_message"] == "?"
