"""ATIF v2 files: the tree they become, whose usage counts, and files that cannot be trusted."""

from __future__ import annotations

import json
import os
import time

import atif
import pytest

from traceroot_harbor import atif_v2
from traceroot_harbor import spans as spans_module
from traceroot_harbor.jobdir import read_job
from traceroot_harbor.spans import (
    COST,
    KIND,
    TOK_CACHE,
    TOK_CACHE_WRITE,
    TOK_COMPLETION,
    TOK_PROMPT,
    _get,
    build_trace,
)

from .conftest import traj, v2_file, write_job

T0 = 1_767_225_600  # 2026-01-01T00:00:00Z, when write_job's first trial starts


def _at(second):
    return f"2026-01-01T00:00:{second:02d}Z"


def _said(source, text, step_id, **extra):
    return {"step_id": step_id, "source": source, "content": [{"text": text}], **extra}


def _call(text, step_id, *actions, cost=0.01, **extra):
    """An agent step of 10 input and 2 output tokens."""
    metrics = {"input_tokens": 10, "output_tokens": 2}
    if cost is not None:
        metrics["cost_usd"] = cost
    return _said("agent", text, step_id, metrics=metrics, actions=list(actions), **extra)


def _action(action_id, output="ok", **extra):
    body = {"action_id": action_id, "name": "bash", "arguments": {"cmd": action_id}}
    return {**body, "output": [{"text": output}], **extra}


def _child(reason, **extra):
    return {"parent_trajectory_id": "main", "parent_reason": reason, **extra}


def _trial(tmp_path, runs, **fields):
    v2 = runs if isinstance(runs, str) else v2_file(runs)
    job = write_job(tmp_path, [{"task": "a", "uuid": "u", "v2": v2, **fields}])
    return read_job(job).trials[0]


def _spans(built):
    return [s for rs in built.request.resource_spans for ss in rs.scope_spans for s in ss.spans]


def _outline(built):
    """``[(depth, name, kind)]`` in upload order."""
    spans = _spans(built)
    depth = {}
    for s in spans:
        depth[s.span_id] = depth[s.parent_span_id] + 1 if s.parent_span_id else 0
    assert len(depth) == len(spans)  # no id twice, no parent missing
    return [(depth[s.span_id], s.name, _get(s, KIND)) for s in spans]


def _llm(built, output):
    (span,) = [
        s for s in _spans(built) if _get(s, KIND) == "LLM" and _get(s, "output.value") == output
    ]
    return span


def _input(built, output):
    return [m["content"] for m in json.loads(_get(_llm(built, output), "input.value"))]


def _sum(built, key):
    return sum(_get(s, key) or 0 for s in _spans(built))


def test_steps_and_actions_become_model_and_tool_spans(tmp_path):
    step = {
        **_call("", 2, start_time=_at(2), end_time=_at(5), stop_reason="completed"),
        "content": [
            {"reasoning": {"text": "think"}},
            {"text": "both"},
            {"action_id": "second"},
            {"action_id": "first"},
        ],
        "actions": [
            _action("first", "Error: only text", errored=False, start_time=_at(9)),
            _action("second", "no", errored=True, start_time=_at(5), end_time=_at(8)),
            _action("inner", "deep", parent_action_id="second", metrics={"input_tokens": 7}),
        ],
        "metrics": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_tokens": 60,
            "cache_write_tokens": 30,
            "reasoning_tokens": 5,
            "cost_usd": 0.02,
        },
    }
    agent = {"name": "a", "model": {"name": "m"}, "system_instructions": "rules"}
    runs = {"main": ({"agent": agent}, [_said("user", "go", 1), step, _call("done", 3)])}
    built = build_trace(_trial(tmp_path, runs, cost=0.03))

    assert _outline(built) == [
        (0, "a", "AGENT"),
        (1, "m", "LLM"),
        (2, "bash", "TOOL"),
        (3, "bash", "TOOL"),
        (4, "m", "LLM"),  # the tool called a model itself
        (2, "bash", "TOOL"),
        (1, "m", "LLM"),
    ]
    root, llm, second, inner, _, first, _ = _spans(built)
    assert (_get(root, "input.value"), _get(root, "output.value")) == ("go", "done")
    assert _get(llm, "llm.reasoning") == "think"
    # v2 input counts already include the cache, which is what TraceRoot expects.
    assert [_get(llm, k) for k in (TOK_PROMPT, TOK_COMPLETION, TOK_CACHE, TOK_CACHE_WRITE)] == [
        100, 20, 60, 30,
    ]  # fmt: skip
    assert json.loads(_get(second, "input.value")) == {"cmd": "second"}
    assert second.start_time_unix_nano == (T0 + 5) * 10**9
    assert second.end_time_unix_nano == (T0 + 8) * 10**9
    # The recorded outcome wins over what the output text looks like.
    assert [s.status.code for s in (first, second, inner)] == [1, 2, 1]
    messages = json.loads(_get(_llm(built, "done"), "input.value"))
    assert [(m["role"], m["content"]) for m in messages] == [
        ("system", "rules"),
        ("user", "go"),
        ("assistant", "both"),
        ("tool", "no"),
        ("tool", "Error: only text"),
    ]
    assert [c["id"] for c in messages[2]["tool_calls"]] == ["second", "first"]
    assert (built.cost_case, built.cost_total) == ("B", pytest.approx(0.03))


def test_subagents_branches_and_lost_parents_have_a_place(tmp_path):
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("one", 2, _action("start")), _call("two", 3)]),
        "sub": (_child("subagent", parent_action_id="start"), [_call("sub", 1)]),
        "again": (_child("retry", parent_steps_excluded=True), [_call("retried", 3)]),
        "judge": (_child("review"), [_call("judged", 1)]),
        "lost": ({"parent_trajectory_id": "gone"}, [_call("lost", 1)]),
        "x": ({"parent_trajectory_id": "y"}, [_call("x", 1)]),
        "y": ({"parent_trajectory_id": "x"}, [_call("y", 1)]),
    }
    trial = _trial(tmp_path, runs)
    built = build_trace(trial)

    assert [(depth, name) for depth, name, kind in _outline(built) if kind == "AGENT"] == [
        (0, "a"),
        (1, "a"),
        (4, "a"),  # the subagent, under the tool call that started it
        (2, "retry: a"),
        (2, "review: a"),
        (1, "a"),
        (1, "a"),
        (2, "a"),
    ]
    assert _input(built, "retried") == ["go", "one", "ok"]  # its parent's history up to the fork
    assert any("their own ancestor" in w for w in trial.warnings)
    # Without a recorded trial cost every real call counts once.
    assert (_sum(built, TOK_PROMPT), built.cost_total) == (80, pytest.approx(0.08))


@pytest.mark.parametrize(
    ("trial_cost", "branch_cost", "counted_tokens", "case"),
    [
        (0.03, 0.01, 30, "B"),  # the recorded cost includes the discarded work
        (0.05, 0.01, 30, "B-residual"),
        (0.02, 0.01, 20, "B"),  # it does not
        (0.02, None, 30, "B"),  # nothing says that it does not
        (0.01, 0.01, 20, "B-conflict"),  # the kept steps alone cost more
    ],
)
def test_discarded_branches_count_only_when_the_trial_cost_has_room(
    tmp_path, trial_cost, branch_cost, counted_tokens, case
):
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("one", 2), _call("two", 3)]),
        "again": (_child("rewind"), [_call("thrown away", 2, cost=branch_cost)]),
    }
    built = build_trace(_trial(tmp_path, runs, cost=trial_cost))
    assert (_sum(built, TOK_PROMPT), built.cost_case) == (counted_tokens, case)
    assert built.cost_total == pytest.approx(max(trial_cost, 0.02))
    branch = _llm(built, "thrown away")
    if counted_tokens == 20:  # still visible, and explicit zeros stop a price being derived
        assert [_get(branch, k) for k in (TOK_PROMPT, TOK_COMPLETION, COST)] == [0, 0, 0.0]
        assert _get(branch, "harbor.discarded.token_count.prompt") == 10
        assert _get(branch, "harbor.discarded.cost.total") == 0.01


@pytest.mark.parametrize(
    ("reason", "trial_cost", "tokens", "cost"),
    [("subagent", None, 1010, 1.2), ("subagent", 1.2, 1010, 1.2), ("retry", 1.0, 1000, 1.0)],
)
def test_run_totals_cover_only_the_steps_of_that_run(tmp_path, reason, trial_cost, tokens, cost):
    totals = {"total_input_tokens": 1000, "total_output_tokens": 100, "total_cost_usd": 1.0}
    unmetered = _said("agent", "done", 2, actions=[_action("x")])
    runs = {
        "main": ({"final_metrics": totals}, [_said("user", "go", 1), unmetered]),
        "child": (_child(reason, parent_action_id="x"), [_call("metered", 1, cost=0.2)]),
    }
    built = build_trace(_trial(tmp_path, runs, cost=trial_cost))
    assert (_sum(built, TOK_PROMPT), built.cost_total) == (tokens, pytest.approx(cost))
    assert built.cost_case == ("B" if trial_cost else "none")


def test_totals_that_repeat_other_calls_are_not_counted(tmp_path):
    totals = {"final_metrics": {"total_input_tokens": 1000}}
    unmetered = _said("agent", "done", 2, actions=[_action("x")])
    child = [_call("child", 1)]
    # Some v1 agents add their subagents to the totals, and the upgrade to v2 keeps those.
    upgraded = {**totals, "extensions": {"com.harborframework.v1": {"schema_version": "ATIF-v1.7"}}}
    runs = {"main": (upgraded, [unmetered]), "sub": (_child("subagent"), child)}
    assert _sum(build_trace(_trial(tmp_path / "upgraded", runs)), TOK_PROMPT) == 10
    # Totals of a run with copied steps include the copies.
    copied = _call("one", 1, original_trajectory_id="main", original_trajectory_reason="fork")
    runs = {
        "main": ({}, [_call("one", 1)]),
        "fork": (_child("fork", **totals), [copied, unmetered]),
    }
    assert _sum(build_trace(_trial(tmp_path / "copied", runs)), TOK_PROMPT) == 10


@pytest.mark.parametrize("with_retry", [False, True])
def test_usage_that_only_harbor_recorded_goes_on_the_root(tmp_path, with_retry):
    runs = {"main": ({"agent": {"name": "a"}}, [_said("user", "go", 1), _said("agent", "hi", 2)])}
    if with_retry:  # its cost is over the trial's, so its tokens are not the trial's either
        runs["again"] = (_child("retry"), [_call("thrown away", 2, cost=0.9)])
    built = build_trace(_trial(tmp_path, runs, cost=0.5))
    root = _spans(built)[0]
    assert [_get(root, k) for k in (TOK_PROMPT, TOK_COMPLETION, TOK_CACHE)] == [100, 10, 20]
    assert _get(root, "llm.model_name") == "m"
    assert (_sum(built, TOK_PROMPT), built.cost_total) == (100, 0.5)


def test_odd_but_valid_records(tmp_path):
    routed = {"extensions": {"com.harborframework.v1": {"llm_call_count": 0}}}
    text_numbers = {**_call("two", 2), "metrics": {"input_tokens": "10", "output_tokens": "2"}}
    steps = [_said("agent", "routed", 1, actions=[_action("a")], **routed), text_numbers]
    steps.append(_call("same id", 2))
    text = v2_file({"main": ({}, steps)})
    header, trajectory, *rest = text.splitlines()
    repeated = trajectory.replace('"name": "a"', '"name": "other"')
    assert repeated != trajectory
    trial = _trial(tmp_path, "\n".join([header, trajectory, *rest, repeated]))
    built = build_trace(trial)
    assert _outline(built) == [
        (0, "a", "AGENT"),
        (1, "bash", "TOOL"),
        (1, "m", "LLM"),
        (1, "m", "LLM"),
    ]
    assert _sum(built, TOK_PROMPT) == 20
    assert any("repeated trajectory" in w for w in trial.warnings)


def test_runs_without_a_model_use_the_parent_or_trial_model(tmp_path):
    nameless = {"agent": {"name": "a"}}
    named = {"agent": {"name": "a", "model": {"name": "big"}}}
    runs = {
        "main": (nameless, [_call("one", 1)]),
        "fork": (_child("fork", **named), [_call("two", 1)]),
        "sub": ({**nameless, "parent_trajectory_id": "fork"}, [_call("three", 1)]),
    }
    built = build_trace(_trial(tmp_path, runs))
    models = [_get(_llm(built, text), "llm.model_name") for text in ("one", "two", "three")]
    assert models == ["m", "big", "big"]


def test_steps_that_are_all_copied_from_elsewhere_are_the_only_record(tmp_path):
    copied = {"original_trajectory_id": "(unknown)", "original_trajectory_reason": "continuation"}
    steps = [_said("user", "go", 1, **copied), _call("one", 2, **copied)]
    built = build_trace(_trial(tmp_path / "all", {"main": ({}, steps)}))
    assert (_sum(built, TOK_PROMPT), _get(_spans(built)[0], "input.value")) == (10, "go")
    built = build_trace(_trial(tmp_path / "some", {"main": ({}, [*steps, _call("two", 3)])}))
    assert _sum(built, TOK_PROMPT) == 10


@pytest.mark.parametrize("source_in_file", [True, False])
def test_merged_candidate_counts_once(tmp_path, source_in_file):
    copied = {"original_trajectory_id": "arm", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, **copied), _call("end", 3)]),
        "loser": (_child("candidate"), [_call("lost", 2)]),
    }
    if source_in_file:
        runs["arm"] = (_child("candidate"), [_call("won", 2)])
    built = build_trace(_trial(tmp_path, runs, cost=0.02))
    assert (_sum(built, TOK_PROMPT), built.cost_total) == (20, pytest.approx(0.02))
    assert _input(built, "end") == ["go", "won"]
    parent = next(s for s in _spans(built) if s.span_id == _llm(built, "won").parent_span_id)
    assert parent.name == ("candidate: a" if source_in_file else "a")


@pytest.mark.parametrize("parent_in_file", [True, False])
def test_a_candidates_copied_prefix_is_not_a_merged_winner(tmp_path, parent_in_file):
    copied = {"original_trajectory_id": "main", "original_trajectory_reason": "candidate"}
    prefix = [_said("user", "go", 1, **copied), _call("one", 2, **copied)]
    runs = {"main": ({}, [_said("user", "go", 1), _call("one", 2)])} if parent_in_file else {}
    runs["x"] = (_child("candidate"), [*prefix, _call("x", 3)])
    runs["y"] = (_child("candidate"), [*prefix, _call("y", 3)])
    built = build_trace(_trial(tmp_path, runs, cost=0.01 if parent_in_file else None))
    assert _sum(built, TOK_PROMPT) == (10 if parent_in_file else 20)
    assert built.cost_case == ("B" if parent_in_file else "none")


def test_a_winner_copied_again_by_a_fork_counts_once(tmp_path):
    won = {"original_trajectory_id": "gone", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, **won)]),
        "fork": (_child("fork"), [_call("won", 2, **won), _call("more", 3)]),
    }
    assert _sum(build_trace(_trial(tmp_path, runs)), TOK_PROMPT) == 20


def test_a_copied_run_with_its_parent_in_the_file_is_not_counted_again(tmp_path):
    copied = {"original_trajectory_id": "(unknown)", "original_trajectory_reason": "continuation"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("one", 2)]),
        "next": (
            _child("continuation"),
            [_said("user", "go", 1, **copied), _call("one", 2, **copied)],
        ),
    }
    built = build_trace(_trial(tmp_path, runs, cost=0.01))
    assert (_sum(built, TOK_PROMPT), built.cost_case) == (10, "B")


@pytest.mark.parametrize(("reason", "second", "tokens"), [("subagent", 7, 30), ("fork", 5, 20)])
def test_winners_of_unknown_source_count_once_each(tmp_path, reason, second, tokens):
    won = {"original_trajectory_id": "(unknown)", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, start_time=_at(5), **won)]),
        "child": (
            _child(reason),
            [_call("won", 2, start_time=_at(second), **won), _call("more", 3)],
        ),
    }
    assert _sum(build_trace(_trial(tmp_path, runs)), TOK_PROMPT) == tokens


def test_steps_nested_too_deeply_to_compare_do_not_stop_the_job():
    def nested():
        value = []
        for _ in range(100_000):
            value = [value]
        return atif_v2.Document("ATIF-v2.0", [atif_v2.Run("main", steps=[{"x": value}])])

    assert nested().extends(nested())


def test_a_winner_merged_last_gives_the_run_its_output(tmp_path):
    copied = {"original_trajectory_id": "arm", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, **copied)]),
        "arm": (_child("candidate"), [_call("won", 2)]),
    }
    assert _get(_spans(build_trace(_trial(tmp_path, runs)))[0], "output.value") == "won"


@pytest.mark.parametrize(
    ("compaction", "seen"),
    [
        ({"boundary": "replace", "summary": "sum"}, ["rules", "sum", "new"]),
        (
            {"boundary": "replace", "summary": "sum", "step_id_start": 1, "step_id_end": 1},
            ["rules", "sum", "old answer", "new"],
        ),
        ({"boundary": "truncate", "step_id_start": 2, "step_id_end": 2}, ["rules", "old", "new"]),
        ({"boundary": "append", "summary": "sum"}, ["rules", "old", "old answer", "sum", "new"]),
    ],
)
def test_compaction_changes_what_later_calls_see(tmp_path, compaction, seen):
    marker = {"step_id": 3, "source": "system", "compaction": compaction}
    steps = [_said("user", "old", 1), _call("old answer", 2), marker]
    steps += [_said("user", "new", 4), _call("end", 5)]
    record = {"agent": {"name": "a", "model": {"name": "m"}, "system_instructions": "rules"}}
    built = build_trace(_trial(tmp_path, {"main": (record, steps)}))
    assert _input(built, "end") == seen
    assert "context-management" in [s.name for s in _spans(built)]


def test_a_branch_compaction_drops_the_summary_it_inherited(tmp_path):
    prompt = {"agent": {"name": "a", "system_instructions": "rules"}}

    def compact(step_id, summary):
        compaction = {"boundary": "replace", "summary": summary}
        return {"step_id": step_id, "source": "system", "compaction": compaction}

    runs = {
        "main": (prompt, [_said("user", "go", 1), compact(2, "old summary"), _call("one", 3)]),
        "fork": (
            _child("fork", parent_steps_excluded=True, **prompt),
            [_call("before", 3), compact(4, "new summary"), _call("after", 5)],
        ),
    }
    built = build_trace(_trial(tmp_path, runs))
    assert _input(built, "before") == ["rules", "old summary"]
    assert _input(built, "after") == ["rules", "new summary"]


def test_a_branch_without_its_parent_keeps_its_own_system_prompt(tmp_path):
    record = _child("retry", parent_steps_excluded=True)
    record["agent"] = {"name": "a", "system_instructions": "rules"}
    built = build_trace(_trial(tmp_path, {"branch": (record, [_call("one", 3)])}))
    assert _input(built, "one")[0] == "rules"
    assert "not in this file" in _input(built, "one")[1]


def test_stored_and_changed_content_is_noted_and_never_opened(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("do not read")
    cut = {"truncation": {"original_bytes": 9000, "blob": {"uri": secret.as_uri()}}}
    image = {"type": "image", "source": {"uri": secret.as_uri(), "media_type": "image/png"}}
    step = _call("start", 2, _action("a", "short", modified_fields={"output": cut}))
    step["content"].append(image)
    built = build_trace(_trial(tmp_path, {"main": ({}, [_said("user", "go", 1), step])}))
    sent = str(built.request)
    assert "[image: file://" in sent
    assert "output was shortened in the file from 9000 bytes" in sent
    assert "do not read" not in sent


def test_inline_media_is_left_out(tmp_path):
    uri = "data:image/png;base64," + "QUJD" * 500
    image = {"type": "image", "source": {"uri": uri}}
    action = _action("a", f"saw {uri}", arguments={"image": uri})
    action["output"].append(image)
    steps = [_said("user", f"look {uri}", 1), _call("one", 2, action), _call("two", 3)]
    sent = str(build_trace(_trial(tmp_path, {"main": ({}, steps)})).request)
    assert "QUJD" not in sent
    assert "base64 characters left out" in sent and "inline data left out" in sent


def test_times_stay_inside_the_trial(tmp_path):
    steps = [
        _call("early", 1, start_time="1999-01-01T00:00:00Z"),
        _call("one", 2, _action("a", start_time="soon"), start_time=_at(4)),
        _call("late", 3, end_time="2030-01-01T00:00:00Z"),
        _call("never", 4, end_time="9999-01-01T00:00:00Z"),
    ]
    built = build_trace(_trial(tmp_path, {"main": ({}, steps)}))
    for span in _spans(built):
        assert T0 * 10**9 <= span.start_time_unix_nano <= span.end_time_unix_nano
        assert span.end_time_unix_nano <= (T0 + 30) * 10**9


def test_model_duration_ends_the_call_and_not_its_tools(tmp_path):
    slow = _call("one", 2, _action("a", end_time=_at(20)), start_time=_at(1), end_time=_at(20))
    slow["metrics"]["duration_ms"] = 3000
    last = _call("two", 3)
    last["metrics"]["duration_ms"] = 1e300
    built = build_trace(_trial(tmp_path, {"main": ({}, [_said("user", "go", 1), slow, last])}))
    times = [
        ((s.start_time_unix_nano / 10**9) - T0, (s.end_time_unix_nano / 10**9) - T0)
        for s in (_llm(built, "one"), _llm(built, "two"))
    ]
    assert times == [(1, 4), (20, 30)]


def test_v1_wins_when_both_files_exist(tmp_path):
    fields = {"task": "a", "uuid": "u", "cost": 0.03, "traj": traj([0.01, 0.02], 0.03)}
    only_v1 = read_job(write_job(tmp_path / "1", [fields])).trials[0]
    v2 = v2_file({"main": ({}, [_call("from v2", 1)])})
    both = read_job(write_job(tmp_path / "2", [{**fields, "v2": v2}])).trials[0]
    assert both.warnings == only_v1.warnings
    assert (
        build_trace(both).request.SerializeToString()
        == build_trace(only_v1).request.SerializeToString()
    )


@pytest.mark.parametrize("resumes", [False, True])
def test_multistep_trials_read_v2_from_each_step(tmp_path, resumes):
    first = [_said("user", "go", 1), _call("one", 2)]
    second = [*first, _call("two", 3)] if resumes else [_call("two", 1)]
    job = write_job(tmp_path, [{"task": "a", "uuid": "u"}])
    result = job / "a__0" / "result.json"
    raw = json.loads(result.read_text())
    raw["step_results"] = [{"step_name": "s1"}, {"step_name": "s2"}]
    raw["config"]["agent"]["resume_trajectory"] = resumes
    result.write_text(json.dumps(raw))
    for name, steps in (("s1", first), ("s2", second)):
        agent_dir = job / "a__0" / "steps" / name / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / atif_v2.FILE_NAME).write_text(v2_file({"main": ({}, steps)}))
    built = build_trace(read_job(job).trials[0])
    assert [name for depth, name, _ in _outline(built) if depth == 1] == (
        ["s1"] if resumes else ["s1", "s2"]
    )
    assert (_sum(built, TOK_PROMPT), built.cost_total) == (20, pytest.approx(0.02))


def test_steps_with_only_v2_are_named_when_v1_wins(tmp_path):
    job = write_job(tmp_path, [{"task": "a", "uuid": "u"}])
    result = job / "a__0" / "result.json"
    raw = json.loads(result.read_text())
    raw["step_results"] = [{"step_name": "s1"}, {"step_name": "s2"}]
    result.write_text(json.dumps(raw))
    v2 = v2_file({"main": ({}, [_call("one", 1)])})
    files = {"s1": ("trajectory.json", json.dumps(traj([0.1], 0.1))), "s2": (atif_v2.FILE_NAME, v2)}
    for name, (file, text) in files.items():
        agent_dir = job / "a__0" / "steps" / name / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / file).write_text(text)
    trial = read_job(job).trials[0]
    assert [name for _, name, _ in trial.step_trajectories] == ["s1"]
    assert any("s2" in w and "v2" in w for w in trial.warnings)


# ---------------------------------------------------------------- files that cannot be trusted
GOOD = v2_file({"main": ({}, [_said("user", "go", 1), _call("one", 2)])}).encode()


def _write_and_build(tmp_path, content):
    job = write_job(tmp_path, [{"task": "a", "uuid": "u", "cost": 0.5}, {"task": "b"}])
    (job / "a__0" / "agent" / atif_v2.FILE_NAME).write_bytes(content)
    trials = read_job(job).trials
    assert len(trials) == 2
    return trials[0], build_trace(trials[0])


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\xff\xfe\x00",
        b"[1]\nnull\n",
        GOOD.replace(b"ATIF-v2.0", b"ATIF-v3.0"),
        GOOD.split(b"\n")[0],
        b"[" * 200_000,
    ],
)
def test_unusable_file_leaves_the_minimal_trace(tmp_path, content):
    trial, built = _write_and_build(tmp_path, content)
    assert (built.cost_case, built.span_count, built.cost_total) == ("fallback", 1, 0.5)
    assert any("was not imported" in w for w in trial.warnings)


@pytest.mark.parametrize(
    "bad",
    [
        b'{"type": "step", "trajectory_id": "main", "st',  # the writer was killed
        b'{"type": "step", "trajectory_id": "main", "step": "text"}',
        b" " * 300 + b"{}",  # over the line limit set below
    ],
)
def test_bad_lines_are_skipped_with_a_warning(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(atif_v2, "MAX_LINE_BYTES", 290)
    trial, built = _write_and_build(tmp_path, GOOD + bad)
    assert _get(_llm(built, "one"), TOK_PROMPT) == 10
    assert any("skipped" in w for w in trial.warnings)


def test_wrong_types_and_bad_text_do_not_stop_the_trial(tmp_path):
    odd = {"step_id": "x", "source": 5, "content": {}, "actions": [None, {"arguments": 3}]}
    odd |= {"metrics": [], "compaction": "no", "start_time": {}, "error": [], "extensions": 1}
    text = v2_file({"main": ({"agent": None, "final_metrics": 7}, [odd, _call("fine", 2)])})
    text = text.replace('"fine"', '"caf\u00e9 \\ud800"')
    _, built = _write_and_build(tmp_path, text.encode("latin-1"))
    assert built.cost_case != "fallback"
    assert any(str(_get(s, "output.value")).startswith("caf") for s in _spans(built))


@pytest.mark.parametrize(
    ("limit", "value", "sign"),
    [
        ("MAX_RECORDS", 5, "has more than 5"),
        ("MAX_RUN_DEPTH", 2, "nested too deeply"),
        ("MAX_COPIED_MESSAGES", 0, "earlier steps are left out here"),
        ("MAX_COPIED_MESSAGES", 0, "too many context changes"),
        ("MAX_ACTION_DEPTH", 1, None),
    ],
)
def test_limits_on_hostile_files(tmp_path, monkeypatch, limit, value, sign):
    nested = [_action("a"), _action("b", parent_action_id="a"), _action("c", parent_action_id="b")]
    compaction = {"boundary": "replace", "summary": "s"}
    runs = {
        "main": (
            {},
            [
                _call("one", 1, *nested),
                {"step_id": 2, "source": "system", "compaction": compaction},
                _call("two", 3),
            ],
        ),
        "fork": (_child("fork", parent_steps_excluded=True), [_call("three", 4)]),
        "deep": ({"parent_trajectory_id": "fork"}, [_call("four", 1)]),
    }

    def read(directory):
        trial = _trial(directory, runs)
        built = build_trace(trial)
        deepest_tool = max((d for d, _, kind in _outline(built) if kind == "TOOL"), default=0)
        return str(trial.warnings) + str(built.request), deepest_tool

    text, depth = read(tmp_path / "default")
    assert (sign is None or sign not in text) and depth == 4
    monkeypatch.setattr(atif_v2, limit, value)
    text, depth = read(tmp_path / "limited")
    assert sign in text if sign else depth == 3


def test_links_pipes_and_large_files_are_refused(tmp_path, monkeypatch):
    job = write_job(tmp_path, [{"task": t, "cost": 0.5} for t in "abcde"])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_bytes(GOOD)
    (job / "a__0" / "agent" / atif_v2.FILE_NAME).symlink_to(elsewhere)
    os.mkfifo(job / "b__1" / "agent" / atif_v2.FILE_NAME)
    (job / "c__2" / "agent" / atif_v2.FILE_NAME).write_bytes(GOOD * 10)
    (job / "d__3" / "agent" / atif_v2.EVENTS_FILE_NAME).write_bytes(GOOD)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / atif_v2.FILE_NAME).write_bytes(GOOD)
    (job / "e__4" / "agent").rmdir()
    (job / "e__4" / "agent").symlink_to(outside)
    monkeypatch.setattr(atif_v2, "MAX_FILE_BYTES", len(GOOD) * 5)
    trials = read_job(job).trials
    reasons = ["symbolic link", "not a regular file", "larger than", "only the event stream"]
    reasons.append("symbolic link")
    for trial, reason in zip(trials, reasons, strict=True):
        assert any(reason in w for w in trial.warnings)
        assert build_trace(trial).cost_case == "fallback"


@pytest.mark.parametrize(
    "limits", [{"TARGET_REQUEST_BYTES": 100, "REQUEST_LIMIT_BYTES": 100}, {"MAX_SPANS": 3}]
)
def test_too_large_a_trajectory_does_not_refuse_the_job(tmp_path, monkeypatch, limits):
    trial = _trial(tmp_path, {"main": ({}, [_call("one", 1)])}, cost=0.5)
    # Harbor's phases count too: root, call, residual cost and verifier are four spans.
    trial.phases["verifier"] = (trial.started_at, trial.finished_at)
    for name, value in limits.items():
        monkeypatch.setattr(spans_module, name, value)
    built = build_trace(trial)
    assert (built.cost_case, built.span_count, built.cost_total) == ("fallback", 2, 0.5)
    assert any("too large" in w for w in built.warnings)


def test_many_turns_are_read_in_linear_time(tmp_path):
    steps = [_said("user", "go", i) for i in range(1, 15_001)]
    trial = _trial(tmp_path, {"main": ({}, steps)})
    start = time.process_time()
    atif_v2.read_trajectory(trial.trajectory, "u")
    assert time.process_time() - start < 3  # about 0.2 s, and 10 s when each turn counts the others


# ---------------------------------------------------------------- the same run in v1 and v2
def test_a_v1_file_and_its_official_v2_upgrade_give_the_same_trace(tmp_path):
    v1 = {
        "schema_version": "ATIF-v1.7",
        "session_id": "s",
        "agent": {"name": "a", "version": "1", "model_name": "m"},
        "steps": [
            {"step_id": 1, "source": "system", "message": "rules"},
            {"step_id": 2, "source": "user", "message": "go"},
            {
                "step_id": 3,
                "source": "agent",
                "message": "look",
                "reasoning_content": "think",
                "tool_calls": [
                    {"tool_call_id": c, "function_name": "bash", "arguments": {"cmd": c}}
                    for c in ("c1", "c2")
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "c1", "content": "files"},
                        {"source_call_id": "c2", "content": "Error: no such file"},
                    ]
                },
                "metrics": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "cached_tokens": 60,
                    "cost_usd": 0.02,
                },
            },
            {"step_id": 4, "source": "user", "message": "more"},
            {
                "step_id": 5,
                "source": "agent",
                "message": "done",
                "metrics": {"prompt_tokens": 150, "completion_tokens": 5, "cost_usd": 0.01},
            },
        ],
    }
    upgraded = atif.dumps(atif.upgrade_v1(atif.v1.Trajectory.model_validate(v1))).decode()
    fields = {"task": "a", "uuid": "u", "cost": 0.03}
    old = build_trace(read_job(write_job(tmp_path / "1", [{**fields, "traj": v1}])).trials[0])
    new = build_trace(read_job(write_job(tmp_path / "2", [{**fields, "v2": upgraded}])).trials[0])

    def facts(built):
        keys = ["input.value", "output.value", "llm.reasoning", COST, TOK_PROMPT, TOK_COMPLETION]
        keys += [TOK_CACHE, "llm.model_name", "tool.name"]
        return [
            (place, s.status.code, [_get(s, k) for k in keys])
            for place, s in zip(_outline(built), _spans(built), strict=True)
        ]

    assert facts(new) == facts(old)
    assert (new.cost_case, new.cost_total) == (old.cost_case, old.cost_total)
