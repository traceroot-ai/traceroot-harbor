"""State-file containment, CLI contract and verify classification (synthetic placeholders only)."""

from __future__ import annotations

import asyncio
import json
import shlex
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from traceroot_harbor import cli, importer, upload, verify
from traceroot_harbor.client import ApiError
from traceroot_harbor.jobdir import read_job
from traceroot_harbor.plan import build_plan
from traceroot_harbor.plugin import TraceRootPlugin
from traceroot_harbor.spans import build_trace
from traceroot_harbor.state import State, StateBusyError
from traceroot_harbor.upload import MAX_VERSION_CHANGES, ImportLimitError, import_job
from traceroot_harbor.verify import DATA, SYNC, VerifyReport, verify_job, verify_partition

from .conftest import traj, v2_file, write_job


@pytest.mark.parametrize(
    "job_id",
    ["../outside", "../../outside", "/abs/placeholder", "a/b/c", "..", ".", "", "x\\y", "a\x00b"],
)
def test_state_path_stays_inside_the_configured_directory(tmp_path, job_id):
    root = tmp_path / "state"
    st = State(root, "http://localhost:8000", "abc123abc123", job_id)
    st.partition("p")
    st.save()
    assert st.path.resolve().is_relative_to(root.resolve())
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written and all(p.resolve().is_relative_to(root.resolve()) for p in written)


def test_different_job_ids_never_share_a_state_file(tmp_path):
    a = State(tmp_path, "h", "f", "job/1").path
    b = State(tmp_path, "h", "f", "job_1").path
    assert a != b


def test_state_ignores_files_with_the_wrong_shape(tmp_path):
    st = State(tmp_path, "h", "f", "job")
    st.path.parent.mkdir(parents=True)
    for bad in ("[]", '"x"', '{"partitions": []}', "{not json"):
        st.path.write_text(bad)
        assert State(tmp_path, "h", "f", "job").data == {"partitions": {}}


def test_concurrent_saves_use_distinct_temp_files(tmp_path, monkeypatch):
    st = State(tmp_path, "h", "f", "job")
    seen = []
    orig = __import__("os").replace
    monkeypatch.setattr("os.replace", lambda a, b: (seen.append(str(a)), orig(a, b)))
    st.save()
    st.save()
    assert str(__import__("os").getpid()) in seen[0] and seen[0] != seen[1]


def test_state_ignores_partitions_with_the_wrong_shape(tmp_path):
    st = State(tmp_path, "h", "f", "job")
    st.path.parent.mkdir(parents=True)
    for bad in ('{"partitions": {"k": 1}}', '{"partitions": {"k": {"trials": []}}}',
                '{"partitions": {"k": {"trials": {"u": 3}}}}'):  # fmt: skip
        st.path.write_text(bad)
        assert State(tmp_path, "h", "f", "job").data == {"partitions": {}}


# ---------------------------------------------------------------- CLI contract
def test_malformed_arguments_exit_with_the_usage_code(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["import"])
    assert exc.value.code == cli.USAGE
    with pytest.raises(SystemExit) as exc:
        cli.main(["verify", "x", "--wait", "nan"])
    assert exc.value.code == cli.USAGE
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "x", "--wait", "-1"])
    assert exc.value.code == cli.USAGE


def test_help_still_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0


class FakeApi:
    """In-memory stand-in for the public API (a unit-level fake, not the e2e result)."""

    host = "http://localhost:8000"
    fingerprint = "f" * 12

    def __init__(self, *, fail_status: int | None = None, visible: bool = True):
        self.fail_status, self.visible = fail_status, visible
        self.posted = 0
        self.runs: dict[str, dict] = {}
        self.results: dict[str, dict] = {}
        self.cases: list[dict] = []

    def close(self): ...
    def _maybe_fail(self):
        if self.fail_status:
            raise ApiError(self.fail_status, "denied")

    def upsert_dataset(self, *a, **k):
        self._maybe_fail()

    def get_dataset(self, *_):
        return {"current_dataset_version_id": None}

    def get_version_cases(self, *_):
        return self.cases

    def publish_version(self, *a, changes, **k):
        self.cases = [{k: v for k, v in case.items() if k != "op"} for case in changes]
        return {"dataset_version_id": "v1", "case_count": len(self.cases)}

    def register_run(self, body):
        self.runs["r1"] = body
        return {"evaluation_run_id": "r1", "dataset_version_id": body["dataset_version_id"]}

    def upsert_result(self, run_id, body):
        self.results[body["test_case_id"]] = body
        return {"evaluation_result_id": "res-" + body["test_case_id"]}

    def post_traces(self, payload):
        self.posted += 1

    def get_trace(self, tid):
        return {"spans": [{"span_id": str(i)} for i in range(1)]} if self.visible else None

    def complete_run(self, run_id, body):
        return {"status": body["status"]}

    def read_run(self, run_id):
        n = len(self.results)
        return {
            "status": "completed",
            "result_count": n,
            "errored_count": 0,
            "scored_count": n,
            "scores": [{"name": "reward", "value": 1.0, "observed_count": n}],
            "metrics": [],
        }


def _job(tmp_path):
    return write_job(tmp_path, [{"task": "a", "rewards": {"reward": 1}}])


def _run_cli(monkeypatch, tmp_path, api, *args):
    monkeypatch.setattr(importer, "connect", lambda: api)
    return cli.main([*args, "--state-dir", str(tmp_path / "st")])


def _finish_plugin_job(job, api):
    async def run_hooks():
        plugin = TraceRootPlugin()
        await plugin.on_job_start(SimpleNamespace(job_dir=job))
        if api is not None:
            assert api.runs == {}
        await plugin.on_job_end(object())

    asyncio.run(run_hooks())


def test_plugin_imports_finished_job_and_cli_reuses_it(monkeypatch, tmp_path, capsys):
    job = _job(tmp_path / "custom jobs directory")
    api = FakeApi()
    api.get_trace = lambda tid: {"spans": [{"span_id": "0"}]} if api.posted else None
    monkeypatch.setattr(importer, "connect", lambda: api)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    _finish_plugin_job(job, api)

    assert "TraceRoot import complete. Run IDs: r1" in capsys.readouterr().err
    assert len(api.results) == api.posted == 1
    assert cli.main(["import", str(job), "--json", "--wait", "0"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert [run["run_id"] for run in saved["evaluation"].values()] == ["r1"]
    assert len(api.results) == api.posted == 1


def test_import_warnings_are_shown_and_requests_released(monkeypatch, tmp_path, capsys, caplog):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    job = _job(tmp_path)
    api = FakeApi()
    monkeypatch.setattr(importer, "connect", lambda: api)
    held = []
    for module, name in ((upload, "wait_for_traces"), (verify, "verify_partition")):
        original = getattr(module, name)

        def spy(*args, _original=original, **kwargs):
            held.extend(next(a for a in args if isinstance(a, dict)).values())
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)

    assert cli.main(["import", str(job), "--wait", "0"]) == 0
    captured = capsys.readouterr()
    assert "warning: a__0: no trajectory" in captured.err and "no trajectory" not in captured.out
    assert [(b.span_count, b.request.ByteSize()) for b in held] == [(1, 0)] * 2
    _finish_plugin_job(job, None)
    assert "TraceRoot import: a__0: no trajectory" in caplog.text


def test_plugin_pending_trace_can_be_confirmed_by_cli(monkeypatch, tmp_path, caplog):
    job = _job(tmp_path)
    api = FakeApi(visible=False)
    monkeypatch.setattr(importer, "connect", lambda: api)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    wait_for_traces = upload.wait_for_traces
    monkeypatch.setattr(
        upload, "wait_for_traces", lambda client, traces, wait: wait_for_traces(client, traces, 0)
    )

    _finish_plugin_job(job, api)

    assert api.posted == 1
    assert "still waiting for confirmation" in caplog.text
    assert shlex.join(["traceroot-harbor", "import", str(job)]) in caplog.text
    api.visible = True
    assert cli.main(["import", str(job), "--wait", "0"]) == 0
    assert api.posted == 1


def test_plugin_rejects_unfinished_job_before_connecting(monkeypatch, tmp_path, caplog):
    job = _job(tmp_path)
    path = job / "result.json"
    data = json.loads(path.read_text())
    data["finished_at"] = None
    path.write_text(json.dumps(data))
    connect = Mock()
    monkeypatch.setattr(importer, "connect", connect)

    _finish_plugin_job(job, None)

    connect.assert_not_called()
    assert "Harbor job is still running" in caplog.text


def test_plugin_reports_missing_destination_without_exiting(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("TRACEROOT_HOST_URL", raising=False)
    monkeypatch.delenv("TRACEROOT_API_KEY", raising=False)
    job = _job(tmp_path / "custom jobs directory")

    _finish_plugin_job(job, None)

    assert "TraceRoot import failed: set TRACEROOT_API_KEY" in caplog.text
    assert shlex.join(["traceroot-harbor", "import", str(job)]) in caplog.text


def test_connect_defaults_host_url_to_cloud(monkeypatch):
    monkeypatch.delenv("TRACEROOT_HOST_URL", raising=False)
    monkeypatch.setenv("TRACEROOT_API_KEY", "synthetic-test-key")

    client = importer.connect()
    try:
        assert client.host == importer.DEFAULT_HOST_URL == "https://app.traceroot.ai"
    finally:
        client.close()


def test_connect_blank_host_url_uses_default(monkeypatch):
    monkeypatch.setenv("TRACEROOT_HOST_URL", "   ")
    monkeypatch.setenv("TRACEROOT_API_KEY", "synthetic-test-key")

    client = importer.connect()
    try:
        assert client.host == "https://app.traceroot.ai"
    finally:
        client.close()


def test_connect_respects_custom_host_url(monkeypatch):
    monkeypatch.setenv("TRACEROOT_HOST_URL", " http://localhost:8000/ ")
    monkeypatch.setenv("TRACEROOT_API_KEY", "synthetic-test-key")

    client = importer.connect()
    try:
        assert client.host == "http://localhost:8000"
    finally:
        client.close()


def test_connect_rejects_invalid_host_url(monkeypatch):
    monkeypatch.setenv("TRACEROOT_HOST_URL", "http://example.com")
    monkeypatch.setenv("TRACEROOT_API_KEY", "synthetic-test-key")

    with pytest.raises(importer.ConfigurationError, match="plain http"):
        importer.connect()


def test_connect_rejects_blank_api_key(monkeypatch):
    monkeypatch.delenv("TRACEROOT_HOST_URL", raising=False)
    monkeypatch.setenv("TRACEROOT_API_KEY", "   ")

    with pytest.raises(importer.ConfigurationError, match="set TRACEROOT_API_KEY"):
        importer.connect()


def test_auth_failure_is_a_usage_error_not_a_retryable_sync_failure(monkeypatch, tmp_path, capsys):
    job = _job(tmp_path)
    assert (
        _run_cli(monkeypatch, tmp_path, FakeApi(fail_status=401), "import", str(job)) == cli.USAGE
    )
    assert (
        _run_cli(monkeypatch, tmp_path, FakeApi(fail_status=500), "import", str(job))
        == cli.SYNC_INCOMPLETE
    )


def test_import_json_is_one_document_with_the_verification_inside(monkeypatch, tmp_path, capsys):
    job = _job(tmp_path)
    rc = _run_cli(monkeypatch, tmp_path, FakeApi(), "import", str(job), "--json", "--wait", "0")
    doc = json.loads(capsys.readouterr().out)  # raises if two documents were printed
    assert rc == 0 and doc["sync"]["complete"] is True and doc["verify"]["exit_code"] == 0


@pytest.mark.parametrize("command", ["import", "verify"])
def test_completed_trial_count_mismatch_fails_before_api_access(
    command, monkeypatch, tmp_path, capsys
):
    job = write_job(tmp_path, [{"task": "first"}, {"task": "second"}])
    (job / "second__1" / "result.json").unlink()
    connect = Mock(side_effect=AssertionError("partial job must not reach the API"))
    monkeypatch.setattr(importer, "connect", connect)

    rc = cli.main([command, str(job)])

    assert rc == cli.DATA_MISMATCH
    assert "1 readable trial results out of 2 completed trials" in capsys.readouterr().err
    connect.assert_not_called()


def test_no_traces_import_still_verifies_results(monkeypatch, tmp_path, capsys):
    api = FakeApi()
    job = _job(tmp_path)
    api.read_run = lambda run_id: {  # a run that lost its result
        **FakeApi().read_run(run_id), "result_count": 0, "scores": [],
    }  # fmt: skip
    rc = _run_cli(monkeypatch, tmp_path, api, "import", str(job), "--no-traces", "--wait", "0")
    assert rc != 0 and api.posted == 0


def test_oversized_second_partition_fails_before_any_api_write(tmp_path):
    job = read_job(write_job(tmp_path, [{"task": "a", "agent": "a"}, {"task": "b", "agent": "b"}]))
    plan = build_plan(job)
    first, second = plan.partitions
    assert len(first.cases) == 1
    second.cases = {f"c{i}": {"input": "x", "metadata": {}} for i in range(MAX_VERSION_CHANGES + 1)}
    api = Mock(wraps=FakeApi())
    state = State(tmp_path / "state", FakeApi.host, FakeApi.fingerprint, job.id)

    with pytest.raises(
        ImportLimitError, match="has 1001 cases, exceeding the public limit of 1000"
    ):
        import_job(job, plan, api, state)

    assert api.mock_calls == []


def test_oversized_trace_in_later_partition_fails_before_any_api_call(tmp_path, monkeypatch):
    job = read_job(
        write_job(
            tmp_path,
            [
                {"task": "a", "agent": "a"},
                {"task": "b", "agent": "b", "traj": traj([0.25, 0.25], 0.5)},
            ],
        )
    )
    plan = build_plan(job)
    first, second = [build_trace(p.trials[0].trial).request.ByteSize() for p in plan.partitions]
    assert first < second
    monkeypatch.setattr(upload, "MAX_TRACE_REQUEST_BYTES", first)
    api = Mock(wraps=FakeApi(visible=False))
    state = State(tmp_path / "state", FakeApi.host, FakeApi.fingerprint, job.id)

    with pytest.raises(ImportLimitError, match=rf"has a {second}-byte trace.*--no-traces"):
        import_job(job, plan, api, state)

    assert api.mock_calls == []
    assert not state.path.exists()


def test_long_and_malformed_trials_do_not_stop_the_other_trials(tmp_path):
    long = traj([None] * 40, None)
    for step in long["steps"]:
        step["message"] += "x" * 200_000
    malformed = {"trajectory_id": "\ud83d", "steps": [{"source": "agent", "message": "x"}]}
    tasks = {"long": long, "malformed": malformed, "fine": traj([0.1], 0.1)}
    root = write_job(tmp_path, [{"task": k, "traj": t} for k, t in tasks.items()])
    job = read_job(root)
    api = FakeApi(visible=False)
    state = State(tmp_path / "st", api.host, api.fingerprint, job.id)

    report = import_job(job, build_plan(job), api, state, wait_seconds=0)
    assert api.posted == 3
    warnings = [w for p in report.partitions for w in p.warnings]
    assert len([w for w in warnings if w.startswith("long__") and "trace shortened" in w]) == 1
    assert len([w for w in warnings if w.startswith("malformed__") and "converted" in w]) == 1


def test_trace_size_limit_does_not_block_results_only_imports(tmp_path, monkeypatch):
    job = read_job(_job(tmp_path))
    plan = build_plan(job)
    api = FakeApi(visible=False)
    state = State(tmp_path / "st", api.host, api.fingerprint, job.id)
    monkeypatch.setattr(upload, "MAX_TRACE_REQUEST_BYTES", 1)

    report = import_job(job, plan, api, state, stop_after="results")
    assert report.stopped_after == "results"
    assert len(api.results) == 1 and api.posted == 0
    assert import_job(job, plan, api, state, no_traces=True).sync_ok
    assert api.posted == 0


def test_destination_specific_trace_limit_is_actionable(monkeypatch, tmp_path, capsys):
    job = _job(tmp_path)
    api = _failing_post(ApiError(413, "too large"))
    rc = _run_cli(monkeypatch, tmp_path, api, "import", str(job), "--wait", "0")
    assert rc == cli.USAGE
    assert "destination's request limit" in capsys.readouterr().err
    assert _posted_flags(_saved_state(tmp_path, api)) == [None]


# ---------------------------------------------------------------- import never duplicates traces
def _import(tmp_path, api, **kw):
    from traceroot_harbor.state import State as S

    job = read_job(_job(tmp_path))
    plan = build_plan(job)
    state = S(tmp_path / "st", api.host, api.fingerprint, job.id)
    return (
        import_job(job, plan, api, state, wait_seconds=kw.pop("wait", 0.0), **kw),
        job,
        plan,
        state,
    )  # type: ignore[arg-type]


def test_readable_trace_is_not_posted_again(tmp_path):
    api = FakeApi(visible=True)
    _import(tmp_path, api)
    assert api.posted == 0


def test_missing_trace_is_posted_once_and_marked(tmp_path):
    api = FakeApi(visible=False)
    _, _, _, state = _import(tmp_path, api)
    assert api.posted == 1
    assert all(
        t.get("trace_posted")
        for t in next(iter(state.data["partitions"].values()))["trials"].values()
    )


class StoringApi(FakeApi):
    """Stores spans by id like the platform, so a stale span would stay visible."""

    def __init__(self):
        super().__init__()
        self.stored: dict[bytes, object] = {}
        self.arrived = True
        self.delayed = False  # accepts posts, but they are not readable yet

    def post_traces(self, payload):
        super().post_traces(payload)
        if self.delayed:
            return
        for resource in ExportTraceServiceRequest.FromString(payload).resource_spans:
            for scope in resource.scope_spans:
                self.stored |= {s.span_id: s for s in scope.spans}

    def get_trace(self, tid):
        if not self.stored or not self.arrived:
            return None
        return {"spans": [{"span_id": i.hex()} for i in self.stored]}


@pytest.mark.parametrize("state_kept", [True, False])
def test_trial_imported_before_its_format_was_read_gets_the_full_trace(tmp_path, state_kept):
    steps = [
        {"step_id": 1, "source": "user", "content": [{"text": "go"}]},
        {"step_id": 2, "source": "agent", "actions": [{"action_id": "a", "name": "bash"}]},
    ]
    job_dir = write_job(tmp_path, [{"task": "a", "cost": 0.5, "rewards": {"reward": 1}}])
    result = job_dir / "a__0" / "result.json"
    window = {"started_at": "2026-01-01T00:00:01Z", "finished_at": "2026-01-01T00:00:09Z"}
    phases = dict.fromkeys(("environment_setup", "agent_execution", "verifier"), window)
    result.write_text(json.dumps({**json.loads(result.read_text()), **phases}))
    api = StoringApi()

    def run(state_dir):
        job = read_job(job_dir)
        state = State(tmp_path / state_dir, api.host, api.fingerprint, job.id)
        return import_job(job, build_plan(job), api, state, wait_seconds=0.0), state

    _, state = run("st")  # the earlier release: no trajectory, and no span count in the state
    for trial_state in next(iter(state.data["partitions"].values()))["trials"].values():
        del trial_state["trace_spans"]
    state.save()
    fallback_ids = set(api.stored)
    v2 = v2_file({"main": ({}, steps)})
    (job_dir / "a__0" / "agent" / "trajectory.atif.jsonl").write_text(v2)

    if state_kept:  # the old post may still be in flight, so it must not be doubled
        api.arrived = False
        assert not run("st")[0].sync_ok
        assert api.posted == 1
        api.arrived = True

    state_dir = "st" if state_kept else "new"
    assert run(state_dir)[0].sync_ok
    assert api.posted == 2
    planned = build_trace(read_job(job_dir).trials[0]).request.resource_spans[0].scope_spans[0]
    assert set(api.stored) == {s.span_id for s in planned.spans} > fallback_ids
    costs = [a.value.double_value for s in api.stored.values() for a in s.attributes
             if a.key == "llm.cost.total"]  # fmt: skip
    assert sum(costs) == 0.5

    assert run(state_dir)[0].sync_ok
    assert api.posted == 2


def test_replacing_post_in_flight_is_not_doubled(tmp_path):
    job_dir = write_job(tmp_path, [{"task": "a", "cost": 0.5}])
    api = StoringApi()

    def run():
        job = read_job(job_dir)
        state = State(tmp_path / "st", api.host, api.fingerprint, job.id)
        return import_job(job, build_plan(job), api, state, wait_seconds=0.0)

    assert run().sync_ok
    v2 = v2_file({"main": ({}, [{"step_id": 1, "source": "agent"}])})
    (job_dir / "a__0" / "agent" / "trajectory.atif.jsonl").write_text(v2)
    api.delayed = True
    assert [run().sync_ok for _ in range(4)] == [False] * 4
    assert api.posted == 2


def test_v1_trace_with_fewer_stored_spans_is_not_posted_again(tmp_path):
    api = StoringApi()
    job = read_job(write_job(tmp_path, [{"task": "a", "traj": traj([0.1], 0.1)}]))
    state = State(tmp_path / "st", api.host, api.fingerprint, job.id)
    import_job(job, build_plan(job), api, state, wait_seconds=0.0)
    for trial_state in next(iter(state.data["partitions"].values()))["trials"].values():
        del trial_state["trace_spans"]  # as an earlier release saved it
    state.save()
    api.stored.popitem()
    assert not import_job(job, build_plan(job), api, state, wait_seconds=0.0).sync_ok
    assert api.posted == 1


def test_concurrent_imports_post_once_even_when_first_reply_is_lost(tmp_path, monkeypatch):
    job_dir = _job(tmp_path)
    job = read_job(job_dir)
    plan = build_plan(job)
    api = FakeApi(visible=False)
    first = State(tmp_path / "st", api.host, api.fingerprint, job.id)
    second = State(tmp_path / "st", api.host, api.fingerprint, job.id)
    posted, release = Event(), Event()

    def post(_payload):
        api.posted += 1
        if api.posted == 1:
            posted.set()
            assert release.wait(timeout=5)
        raise ApiError(0, "read timed out")

    monkeypatch.setattr(api, "post_traces", post)
    with ThreadPoolExecutor(max_workers=1) as workers:
        active = workers.submit(import_job, job, plan, api, first, wait_seconds=0.0)
        try:
            assert posted.wait(timeout=5)
            with pytest.raises(StateBusyError, match="another import"):
                import_job(job, plan, api, second, wait_seconds=0.0)
            assert (
                _run_cli(monkeypatch, tmp_path, api, "import", str(job_dir), "--wait", "0")
                == cli.SYNC_INCOMPLETE
            )
        finally:
            release.set()
        assert not active.result(timeout=5).sync_ok

    assert not import_job(job, plan, api, second, wait_seconds=0.0).sync_ok
    assert api.posted == 1


def test_trace_accepted_earlier_but_pending_is_awaited_not_reposted(tmp_path, monkeypatch):
    from traceroot_harbor.state import State as S

    api = FakeApi(visible=False)
    job = read_job(_job(tmp_path))
    plan = build_plan(job)
    state = S(tmp_path / "st", api.host, api.fingerprint, job.id)
    import_job(job, plan, api, state, stop_after="results")  # type: ignore[arg-type]
    state.partition(plan.partitions[0].key)["trials"][job.trials[0].uuid]["trace_posted"] = True
    state.save()
    calls = {"n": 0}
    visible = FakeApi(visible=True).get_trace

    def appearing(tid):  # becomes readable on the third look
        calls["n"] += 1
        return visible(tid) if calls["n"] >= 3 else None

    api.get_trace = appearing  # type: ignore[method-assign]
    monkeypatch.setattr("time.sleep", lambda _s: None)
    import_job(job, plan, api, state, wait_seconds=30.0)  # type: ignore[arg-type]
    assert api.posted == 0


def _failing_post(error):
    api = FakeApi(visible=False)

    def post(_payload):
        raise error

    api.post_traces = post  # type: ignore[method-assign]
    return api


def _saved_state(tmp_path, api):
    from traceroot_harbor.state import State as S

    job = read_job(tmp_path / next(p.name for p in tmp_path.iterdir() if p.name != "st"))
    return S(tmp_path / "st", api.host, api.fingerprint, job.id)


def _posted_flags(state):
    return [
        t.get("trace_posted")
        for t in next(iter(state.data["partitions"].values()))["trials"].values()
    ]


@pytest.mark.parametrize("status", [None, 0, 408, 499, 503])
def test_pending_trace_is_not_reposted_after_timeout(status, monkeypatch, tmp_path, capsys):
    job = _job(tmp_path)
    api = FakeApi(visible=False)

    def post(_payload):
        api.posted += 1
        if status is not None:
            raise ApiError(status, "response missing or inconclusive")

    monkeypatch.setattr(api, "post_traces", post)
    args = ("import", str(job), "--json", "--wait", "0")
    for attempt in range(2):
        assert _run_cli(monkeypatch, tmp_path, api, *args) == cli.SYNC_INCOMPLETE
        out = capsys.readouterr()
        doc = json.loads(out.out)
        assert doc["sync"]["complete"] is False
        assert len(doc["sync"]["missing_traces"]) == 1
        assert "pending confirmation" in out.err
        if attempt == 0 and status is not None:
            assert any("trace upload outcome unknown" in warning for warning in doc["warnings"])
    assert api.posted == 1
    assert _posted_flags(_saved_state(tmp_path, api)) == [True]

    api.visible = True
    assert _run_cli(monkeypatch, tmp_path, api, *args) == cli.OK
    assert json.loads(capsys.readouterr().out)["sync"]["complete"] is True
    assert api.posted == 1


@pytest.mark.parametrize(
    "error", [ApiError(400, "refused"), ApiError(0, "connect failed", request_not_sent=True)]
)
def test_trace_known_not_accepted_can_be_retried(error, monkeypatch, tmp_path):
    job = _job(tmp_path)
    api = _failing_post(error)
    args = ("import", str(job), "--wait", "0")
    assert _run_cli(monkeypatch, tmp_path, api, *args) == cli.SYNC_INCOMPLETE
    assert _posted_flags(_saved_state(tmp_path, api)) == [None]
    next_api = FakeApi(visible=False)
    assert _run_cli(monkeypatch, tmp_path, next_api, *args) == cli.SYNC_INCOMPLETE
    assert next_api.posted == 1


@pytest.mark.parametrize("visible", [False, True])
def test_explicit_retry_rechecks_visibility_and_sends_only_the_selected_trace(
    visible, monkeypatch, tmp_path
):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    job_dir = write_job(tmp_path, [{"task": "first"}, {"task": "second"}])
    job = read_job(job_dir)
    part = build_plan(job).partitions[0]
    first, second = part.trials
    api = FakeApi(visible=visible)
    state = State(tmp_path / "st", api.host, api.fingerprint, job.id)
    state.partition(part.key)["trials"] = {
        t.trial.uuid: {"trace_posted": True} for t in (first, second)
    }
    state.save()
    sent = []

    def post(payload):
        request = ExportTraceServiceRequest.FromString(payload)
        sent.append(request.resource_spans[0].scope_spans[0].spans[0].trace_id.hex())

    monkeypatch.setattr(api, "post_traces", post)
    args = ("import", str(job_dir), "--stop-after", "traces")
    assert _run_cli(monkeypatch, tmp_path, api, *args) == cli.SYNC_INCOMPLETE
    assert sent == []
    assert (
        _run_cli(monkeypatch, tmp_path, api, *args, "--retry-unconfirmed-trace", first.trace_id)
        == cli.SYNC_INCOMPLETE
    )
    assert sent == ([] if visible else [first.trace_id])


def test_explicit_retry_rejects_a_trace_without_a_pending_upload(monkeypatch, tmp_path, capsys):
    job_dir = _job(tmp_path)
    trace = build_plan(read_job(job_dir)).partitions[0].trials[0]
    api = Mock(wraps=FakeApi())
    api.host, api.fingerprint = FakeApi.host, FakeApi.fingerprint
    rc = _run_cli(
        monkeypatch,
        tmp_path,
        api,
        "import",
        str(job_dir),
        "--retry-unconfirmed-trace",
        trace.trace_id,
    )
    assert rc == cli.USAGE
    assert "not pending" in capsys.readouterr().err
    assert api.mock_calls == [call.close()]


# ---------------------------------------------------------------- verify classification
class _Run(FakeApi):
    def __init__(self, **over):
        super().__init__()
        self.over = over

    def read_run(self, run_id):
        base = {
            "status": "completed", "result_count": 1, "errored_count": 0, "scored_count": 1,
            "scores": [{"name": "reward", "value": 1.0, "observed_count": 1}], "metrics": [],
        }  # fmt: skip
        return {**base, **self.over}


def _verify(tmp_path, api, built=None, **job_kw):
    job = read_job(
        write_job(tmp_path, [{"task": "a", "rewards": {"reward": 1}, "cost": 0.0}], **job_kw)
    )
    job.trials[0].cost_usd = None
    plan = build_plan(job)
    plan.partitions[0].expected["cost_total"] = None
    rep = VerifyReport()
    verify_partition(api, plan.partitions[0], "r1", rep, built or {}, 0.0, sleep=lambda _s: None)  # type: ignore[arg-type]
    return rep


def test_verify_reports_wrong_scored_data_as_a_data_mismatch(tmp_path):
    assert _verify(tmp_path, _Run()).exit_code == 0
    assert _verify(tmp_path / "c", _Run(errored_count=1)).exit_code == 2
    assert (
        _verify(
            tmp_path / "b", _Run(scores=[{"name": "reward", "value": 0.5, "observed_count": 1}])
        ).exit_code
        == 2
    )


def test_verify_treats_a_running_run_or_missing_results_as_sync_incomplete(tmp_path):
    assert _verify(tmp_path, _Run(status="running")).exit_code == 1
    rep = _verify(tmp_path / "b", _Run(result_count=0, scores=[], errored_count=0))
    assert rep.exit_code == 1 and all(c.kind == SYNC for c in rep.checks if not c.ok)


def test_verify_treats_more_results_than_planned_as_a_data_mismatch(tmp_path):
    rep = _verify(tmp_path, _Run(result_count=5))
    assert rep.exit_code == 2


@pytest.mark.parametrize(("job_cost", "expected_ok"), [(0.5, True), (0.2, False)])
def test_verify_reports_job_and_trial_costs(tmp_path, job_cost, expected_ok):
    job = read_job(
        write_job(
            tmp_path, [{"task": "a", "rewards": {"reward": 1}, "cost": 0.5}], job_cost=job_cost
        )
    )
    rep = verify_job(
        job, build_plan(job), _Run(), State(tmp_path / "s", "h", "f", "j"), wait_seconds=0.0
    )
    check = next(c for c in rep.checks if c.name == "job cost covers every trial cost")
    assert check.kind == DATA
    assert check.ok is expected_ok
    assert (
        check.detail == f"Harbor reported ${job_cost} for the job and $0.5 across recorded trials."
    )
