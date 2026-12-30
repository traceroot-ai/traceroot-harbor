"""The trace of an ATIF v1 trajectory, with the converter that earlier releases used as the oracle."""

from __future__ import annotations

import copy
import json

import pytest
from harbor_atif2otel.convert import convert_trajectory

from traceroot_harbor.jobdir import read_job
from traceroot_harbor.spans import COST, KIND, TOK_CACHE, TOK_COMPLETION, TOK_PROMPT, _get
from traceroot_harbor.spans import build_trace as build

from .conftest import write_job
from .trajectories import _agent, _everything, _said, _trajectory


def _trial(tmp_path, trajectory, **fields):
    job = write_job(tmp_path, [{"task": "a", "uuid": "u", "traj": trajectory, **fields}])
    return read_job(job).trials[0]


def _spans(built):
    return [s for rs in built.request.resource_spans for ss in rs.scope_spans for s in ss.spans]


def _of(built, kind):
    return [s for s in _spans(built) if _get(s, KIND) == kind]


def _inputs(built):
    return [json.loads(_get(s, "input.value")) for s in _of(built, "LLM")]


def _said_in(messages):
    return [(m["role"], m["content"]) for m in messages]


def test_structure_and_content_match_earlier_releases(tmp_path):
    """The pinned converter plus the tool nesting is what earlier releases sent for v1."""
    trial = _trial(tmp_path, _everything())
    built = build(trial)
    converted = convert_trajectory(copy.deepcopy(trial.trajectory), trace_seed="u")
    old = [s for ss in converted.scope_spans for s in ss.spans]
    new = _spans(built)

    assert [s.span_id for s in new] == [s.span_id for s in old]
    kinds = {s.span_id: _get(s, KIND) for s in old}
    in_subagent: set[bytes] = set()
    for s in old:
        if s.parent_span_id in in_subagent or kinds.get(s.parent_span_id) == "TOOL":
            in_subagent.add(s.span_id)
    model_call = None
    for was, now in zip(old[1:], new[1:], strict=True):  # the root takes the trial's window
        kind = kinds[was.span_id]
        assert (now.name, now.start_time_unix_nano, _get(now, KIND)) == (
            was.name,
            was.start_time_unix_nano,
            kind,
        )
        assert now.end_time_unix_nano == max(was.end_time_unix_nano, was.start_time_unix_nano)
        if kind == "LLM":
            model_call = was
        # Tools moved under the model call of their step. Without one they stay where they were.
        nested = (
            kind == "TOOL"
            and was.span_id not in in_subagent
            and model_call.parent_span_id == was.parent_span_id
            and model_call.start_time_unix_nano == was.start_time_unix_nano - 1_000_000
        )
        assert now.parent_span_id == (model_call.span_id if nested else was.parent_span_id)
        if kind == "LLM" and _get(was, TOK_PROMPT) is not None:
            for key in (TOK_PROMPT, TOK_COMPLETION, TOK_CACHE, COST):
                assert _get(now, key) == _get(was, key)
    assert [s.status.message for s in new if s.status.code == 2] == ["Error: no"]

    for was, now in zip(old, new, strict=True):
        for key in ("input.value", "output.value", "metadata.reasoning_content"):
            value = _get(now, key)
            if key == "output.value" and value and value.startswith('[{"tool"'):
                assert _get(was, key) == "" and len(value) <= 10_240
            else:  # the same cut at the same byte
                assert value == _get(was, key), (now.name, key)


def test_text_is_escaped_as_in_earlier_releases(tmp_path):
    odd = 'é 😀 日本 \x7f "q" \\ ' * 400
    trajectory = _trajectory(
        _said("user", '{"a": "é"}'), _agent(odd, ("c1", {"x": odd}, odd), ("c2", odd, odd))
    )
    trajectory["agent"]["tool_definitions"] = [{"name": "bash", "description": odd}]
    old = convert_trajectory(copy.deepcopy(trajectory), trace_seed="u").scope_spans[0].spans
    for was, now in zip(old, _spans(build(_trial(tmp_path, trajectory))), strict=True):
        for key in ("input.value", "output.value", "llm.tools.0.tool.json_schema"):
            assert _get(now, key) == _get(was, key), (now.name, key)


@pytest.mark.parametrize(
    "broken",
    [
        {"metrics": None},
        {"tool_calls": None},
        {"observation": None, "extra": None},
        {"timestamp": "not a time"},
        {"metrics": {"prompt_tokens": float("inf"), "cost_usd": float("nan")}},
        {"message": {"odd": 1}, "tool_calls": ["x"]},
        {"message": "lone \ud83d", "reasoning_content": "\ud83d"},
    ],
)
def test_a_malformed_step_keeps_the_rest_of_the_trace(tmp_path, broken):
    trajectory = _trajectory(_said("user", "go"), {**_agent("x"), **broken}, _agent("fine"))
    trajectory["final_metrics"] = trajectory["subagent_trajectories"] = None
    built = build(_trial(tmp_path, trajectory, cost=0.4))
    assert len(_of(built, "LLM")) == 3  # two calls and the residual cost
    assert built.cost_total == pytest.approx(0.4)
    assert built.request.SerializeToString()


def test_each_step_of_a_multistep_trial_has_its_own_history(tmp_path):
    job = write_job(tmp_path, [{"task": "a", "uuid": "u"}])
    path = job / "a__0" / "result.json"
    raw = json.loads(path.read_text())
    raw["step_results"] = [{"step_name": "one"}, {"step_name": "two"}]
    path.write_text(json.dumps(raw))
    old = []
    for i, name in enumerate(("one", "two"), start=1):
        trajectory = _trajectory(_said("user", name), _agent("r", ("c", {}, "x" * 5000)))
        agent_dir = job / "a__0" / "steps" / name / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / "trajectory.json").write_text(json.dumps(trajectory))
        converted = convert_trajectory(trajectory, trace_seed=f"u:step:{i}")
        old += [s.span_id for ss in converted.scope_spans for s in ss.spans]
    built = build(read_job(job).trials[0])
    root, *rest = _spans(built)
    assert [s.span_id for s in rest] == old
    assert [s.name for s in rest if s.parent_span_id == root.span_id] == ["one", "two"]
    assert [_said_in(m) for m in _inputs(built)] == [[("user", "one")], [("user", "two")]]
    assert {len(_get(s, "output.value")) for s in _of(built, "TOOL")} == {2048}
