"""Trials that recorded ATIF v2: which file is read, whose usage counts, and parity with v1."""

from __future__ import annotations

import json

import atif
import pytest

from traceroot_harbor import atif_v2
from traceroot_harbor import spans as spans_module
from traceroot_harbor.jobdir import read_job
from traceroot_harbor.spans import (
    COST,
    KIND,
    TOK_CACHE,
    TOK_COMPLETION,
    TOK_PROMPT,
    _get,
    build_trace,
)

from .atif_v2_trees import _action, _call, _child, _said
from .conftest import traj, v2_file, write_job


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


def _sum(built, key):
    return sum(_get(s, key) or 0 for s in _spans(built))


def test_every_real_call_counts_without_a_recorded_trial_cost(tmp_path):
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("one", 2, _action("start")), _call("two", 3)]),
        "sub": (_child("subagent", parent_action_id="start"), [_call("sub", 1)]),
        "again": (_child("retry", parent_steps_excluded=True), [_call("retried", 3)]),
        "lost": ({"parent_trajectory_id": "gone"}, [_call("lost", 1)]),
    }
    built = build_trace(_trial(tmp_path, runs))
    assert [(depth, name) for depth, name, kind in _outline(built) if kind == "AGENT"] == [
        (0, "a"),
        (1, "a"),
        (4, "a"),  # the subagent, under the tool call that started it
        (2, "retry: a"),
        (1, "a"),
    ]
    assert (_sum(built, TOK_PROMPT), built.cost_total) == (50, pytest.approx(0.05))


@pytest.mark.parametrize(
    ("reason", "origin", "tokens"),
    [
        ("candidate", "arm", 20),
        ("candidate", "gone", 20),
        ("candidate", "main", 10),
        ("continuation", "(unknown)", 10),
    ],
    ids=["merged winner", "winner left out", "copied prefix", "copied run"],
)
def test_copied_steps_match_the_recorded_trial_cost(tmp_path, reason, origin, tokens):
    copied = {"original_trajectory_id": origin, "original_trajectory_reason": reason}
    if tokens == 20:
        runs = {
            "main": ({}, [_call("won", 2, **copied), _call("end", 3)]),
            "loser": (_child(reason), [_call("lost", 2)]),
        }
        if origin == "arm":
            runs["arm"] = (_child(reason), [_call("won", 2)])
    else:
        runs = {
            "main": ({}, [_call("one", 2)]),
            "x": (_child(reason), [_call("one", 2, **copied)]),
        }
    built = build_trace(_trial(tmp_path, runs, cost=tokens / 1000))
    assert (_sum(built, TOK_PROMPT), built.cost_case) == (tokens, "B")
    assert built.cost_total == pytest.approx(tokens / 1000)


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


def test_wrong_types_still_give_a_full_trace(tmp_path):
    odd = {"step_id": "x", "source": 5, "content": {}, "actions": [None, {"arguments": 3}]}
    odd |= {"metrics": [], "compaction": "no", "start_time": {}, "error": [], "extensions": 1}
    runs = {"main": ({"agent": None, "final_metrics": 7}, [odd, _call("fine", 2)])}
    built = build_trace(_trial(tmp_path, runs))
    assert built.cost_case != "fallback" and _llm(built, "fine")


def test_history_that_is_copied_to_a_new_list_still_counts_as_repeated(tmp_path):
    """Dropping a range of steps, and a retry, continue a conversation in a new list."""

    def trim(i):
        dropped = {"boundary": "truncate", "step_id_start": i, "step_id_end": i}
        return {"step_id": 1000 + i, "source": "system", "compaction": dropped}

    calls = [_call(f"r{i}", i, _action(f"a{i}", "r" * 4096)) for i in range(1, 101)]
    steps = [s for i, c in enumerate(calls, 1) for s in ([c, trim(i - 30)] if i > 30 else [c])]
    retries = {
        f"again{i}": (_child("retry", parent_steps_excluded=True), [_call(f"x{i}", 60)])
        for i in range(30)
    }
    for name, runs in (
        ("trimmed", {"main": ({}, steps)}),
        ("retried", {"main": ({}, calls[:60]), **retries}),
    ):
        built = build_trace(_trial(tmp_path / name, runs))
        assert ["limit repeated history" in w for w in built.warnings] == [True]
        sizes = [len(_get(s, "input.value")) for s in _spans(built) if _get(s, KIND) == "LLM"]
        assert sum(sizes) - max(sizes) <= 2**22


def test_a_refused_file_leaves_the_minimal_trace(tmp_path):
    good = v2_file({"main": ({}, [_call("one", 1)])})
    job = write_job(tmp_path, [{"task": t, "cost": 0.5, "v2": "[1]\n"} for t in "abc"])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text(good)
    (job / "b__1" / "agent" / atif_v2.FILE_NAME).unlink()
    (job / "b__1" / "agent" / atif_v2.FILE_NAME).symlink_to(elsewhere)
    (job / "c__2" / "agent" / atif_v2.FILE_NAME).rename(
        job / "c__2" / "agent" / atif_v2.EVENTS_FILE_NAME
    )
    signs = ("first line is not the header", "symbolic link", "only the event stream")
    for trial, sign in zip(read_job(job).trials, signs, strict=True):
        assert sign in str(trial.warnings)
        built = build_trace(trial)
        assert (built.cost_case, built.span_count, built.cost_total) == ("fallback", 1, 0.5)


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
