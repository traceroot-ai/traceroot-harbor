"""Relatives of an ATIF v2 run: subagents, retries, rewinds, candidates and copied steps."""

from __future__ import annotations

import pytest

from traceroot_harbor import atif_v2

from .atif_v2_trees import (
    _action,
    _at,
    _call,
    _child,
    _input,
    _llm,
    _nodes,
    _outline,
    _said,
    _tokens,
    _tree,
)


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
    root = _tree(tmp_path, runs)

    assert [(depth, name) for depth, name, kind in _outline(root) if kind == "AGENT"] == [
        (0, "a"),
        (1, "a"),
        (4, "a"),  # the subagent, under the tool call that started it
        (2, "retry: a"),
        (2, "review: a"),
        (1, "a"),
        (1, "a"),
        (2, "a"),
    ]
    assert _input(root, "retried") == ["go", "one", "ok"]  # its parent's history up to the fork
    assert [n.name for n in _nodes(root) if n.discarded] == ["retry: a"]
    assert _tokens(root) == 70  # every call but the retry's


def test_runs_without_a_model_use_the_parent_or_trial_model(tmp_path):
    nameless = {"agent": {"name": "a"}}
    named = {"agent": {"name": "a", "model": {"name": "big"}}}
    runs = {
        "main": (nameless, [_call("one", 1)]),
        "fork": (_child("fork", **named), [_call("two", 1)]),
        "sub": ({**nameless, "parent_trajectory_id": "fork"}, [_call("three", 1)]),
    }
    root = _tree(tmp_path, runs)
    models = [_llm(root, text).attrs["llm.model_name"] for text in ("one", "two", "three")]
    assert models == ["m", "big", "big"]


def test_steps_that_are_all_copied_from_elsewhere_are_the_only_record(tmp_path):
    copied = {"original_trajectory_id": "(unknown)", "original_trajectory_reason": "continuation"}
    steps = [_said("user", "go", 1, **copied), _call("one", 2, **copied)]
    root = _tree(tmp_path / "all", {"main": ({}, steps)})
    assert (_tokens(root), root.input) == (10, "go")
    root = _tree(tmp_path / "some", {"main": ({}, [*steps, _call("two", 3)])})
    assert _tokens(root) == 10


@pytest.mark.parametrize("source_in_file", [True, False])
def test_merged_candidate_counts_once(tmp_path, source_in_file):
    copied = {"original_trajectory_id": "arm", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, **copied), _call("end", 3)]),
        "loser": (_child("candidate"), [_call("lost", 2)]),
    }
    if source_in_file:
        runs["arm"] = (_child("candidate"), [_call("won", 2)])
    root = _tree(tmp_path, runs)
    assert _tokens(root) == 20
    assert _input(root, "end") == ["go", "won"]
    parent = next(n for n in _nodes(root) if _llm(root, "won") in n.children)
    assert parent.name == ("candidate: a" if source_in_file else "a")


@pytest.mark.parametrize("parent_in_file", [True, False])
def test_a_candidates_copied_prefix_is_not_a_merged_winner(tmp_path, parent_in_file):
    copied = {"original_trajectory_id": "main", "original_trajectory_reason": "candidate"}
    prefix = [_said("user", "go", 1, **copied), _call("one", 2, **copied)]
    runs = {"main": ({}, [_said("user", "go", 1), _call("one", 2)])} if parent_in_file else {}
    runs["x"] = (_child("candidate"), [*prefix, _call("x", 3)])
    runs["y"] = (_child("candidate"), [*prefix, _call("y", 3)])
    root = _tree(tmp_path, runs)
    assert _tokens(root) == (10 if parent_in_file else 20)


def test_a_winner_copied_again_by_a_fork_counts_once(tmp_path):
    won = {"original_trajectory_id": "gone", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, **won)]),
        "fork": (_child("fork"), [_call("won", 2, **won), _call("more", 3)]),
    }
    assert _tokens(_tree(tmp_path, runs)) == 20


def test_a_copied_run_with_its_parent_in_the_file_is_not_counted_again(tmp_path):
    copied = {"original_trajectory_id": "(unknown)", "original_trajectory_reason": "continuation"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("one", 2)]),
        "next": (
            _child("continuation"),
            [_said("user", "go", 1, **copied), _call("one", 2, **copied)],
        ),
    }
    root = _tree(tmp_path, runs)
    assert _tokens(root) == 10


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
    assert _tokens(_tree(tmp_path, runs)) == tokens


def test_a_winner_merged_last_gives_the_run_its_output(tmp_path):
    copied = {"original_trajectory_id": "arm", "original_trajectory_reason": "candidate"}
    runs = {
        "main": ({}, [_said("user", "go", 1), _call("won", 2, **copied)]),
        "arm": (_child("candidate"), [_call("won", 2)]),
    }
    assert _tree(tmp_path, runs).output == "won"


def test_totals_of_a_run_with_copied_steps_are_left_out(tmp_path):
    copied = _call("one", 1, original_trajectory_id="main", original_trajectory_reason="fork")
    totals = {"final_metrics": {"total_input_tokens": 1000}}
    runs = {
        "main": (totals, [_call("one", 1)]),
        "fork": (_child("fork", **totals), [copied, _call("two", 2)]),
    }
    root = _tree(tmp_path, runs)
    assert [n.usage.prompt for n in _nodes(root) if n.kind == "AGENT"] == [1000, None]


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
    root = _tree(tmp_path, runs)
    assert _input(root, "before") == ["rules", "old summary"]
    assert _input(root, "after") == ["rules", "new summary"]


def test_a_branch_without_its_parent_keeps_its_own_system_prompt(tmp_path):
    record = _child("retry", parent_steps_excluded=True)
    record["agent"] = {"name": "a", "system_instructions": "rules"}
    root = _tree(tmp_path, {"branch": (record, [_call("one", 3)])})
    assert _input(root, "one")[0] == "rules"
    assert "not in this file" in _input(root, "one")[1]


def test_history_copies_are_bounded(tmp_path, monkeypatch):
    compaction = {"boundary": "replace", "summary": "s"}
    marker = {"step_id": 2, "source": "system", "compaction": compaction}
    runs = {
        "main": ({}, [_call("one", 1), marker, _call("two", 3)]),
        "fork": (_child("fork", parent_steps_excluded=True), [_call("three", 4)]),
    }
    signs = ("earlier steps are left out here", "too many context changes")
    text = str(_nodes(_tree(tmp_path, runs)))
    assert not any(sign in text for sign in signs)
    monkeypatch.setattr(atif_v2, "MAX_COPIED_MESSAGES", 0)
    text = str(_nodes(_tree(tmp_path, runs)))
    assert all(sign in text for sign in signs)
