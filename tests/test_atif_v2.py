"""The tree that one ATIF v2 run becomes: steps, tools, compaction, times and content."""

from __future__ import annotations

import json
import time

import pytest

from traceroot_harbor import atif_v2
from traceroot_harbor.atif_v2 import FILE_NAME, read_document, read_trajectory
from traceroot_harbor.nodes import Usage

from .atif_v2_trees import (
    T0,
    _action,
    _at,
    _call,
    _input,
    _llm,
    _messages,
    _nodes,
    _outline,
    _said,
    _tokens,
    _tree,
)
from .conftest import v2_file


def test_steps_and_actions_become_model_and_tool_nodes(tmp_path):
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
    root = _tree(tmp_path, runs)

    assert _outline(root) == [
        (0, "a", "AGENT"),
        (1, "m", "LLM"),
        (2, "bash", "TOOL"),
        (3, "bash", "TOOL"),
        (4, "m", "LLM"),  # the tool called a model itself
        (2, "bash", "TOOL"),
        (1, "m", "LLM"),
    ]
    _, llm, second, inner, _, first, _ = _nodes(root)
    assert (root.input, root.output) == ("go", "done")
    assert llm.text_attrs["llm.reasoning"] == "think"
    # v2 input counts already include the cache, which is what TraceRoot expects.
    assert llm.usage == Usage(
        prompt=100, completion=20, cache_read=60, cache_write=30, reasoning=5, cost=0.02
    )
    assert json.loads(second.input) == {"cmd": "second"}
    assert second.start == (T0 + 5) * 10**9
    assert second.end == (T0 + 8) * 10**9
    # The recorded outcome wins over what the output text looks like.
    assert [n.error for n in (first, second, inner)] == [None, "no", None]
    messages = _messages(root, "done")
    assert [(m["role"], m["content"]) for m in messages] == [
        ("system", "rules"),
        ("user", "go"),
        ("assistant", "both"),
        ("tool", "no"),
        ("tool", "Error: only text"),
    ]
    assert [c["id"] for c in messages[2]["tool_calls"]] == ["second", "first"]


def test_errors_approvals_and_turns_are_kept(tmp_path):
    denied = {"decision": "denied", "authority": "policy", "reason": "no network"}
    steps = [
        _said("user", "go", 1),
        _call("one", 2, _action("a", approval=denied), error={"message": "overloaded"}),
        _said("user", "again", 3),
        _said("system", "", 4, error={"code": "timeout"}),
        _call("two", 5),
    ]
    root = _tree(tmp_path, {"main": ({"status": "failed", "error": {}}, steps)})
    assert (root.error, root.attrs["harbor.trajectory_status"]) == ("failed", "failed")
    assert [(t.name, t.input, t.output) for t in root.children] == [
        ("turn-0", "go", "one"),
        ("turn-1", "again", "two"),
    ]
    assert _llm(root, "one").error == "overloaded"
    assert [(n.name, n.error) for n in _nodes(root) if n.kind == "CHAIN"] == [("error", "timeout")]
    (tool,) = [n for n in _nodes(root) if n.kind == "TOOL"]
    assert tool.attrs["harbor.approval"] == "denied by policy: no network"


def test_odd_but_valid_records(tmp_path):
    routed = {"extensions": {"com.harborframework.v1": {"llm_call_count": 0}}}
    text_numbers = {**_call("two", 2), "metrics": {"input_tokens": "10", "output_tokens": "2"}}
    steps = [_said("agent", "routed", 1, actions=[_action("a")], **routed), text_numbers]
    steps.append(_call("same id", 2))
    text = v2_file({"main": ({}, steps)})
    header, trajectory, *rest = text.splitlines()
    repeated = trajectory.replace('"name": "a"', '"name": "other"')
    assert repeated != trajectory
    root = _tree(tmp_path, "\n".join([header, trajectory, *rest, repeated]))
    assert _outline(root) == [
        (0, "a", "AGENT"),
        (1, "bash", "TOOL"),
        (1, "m", "LLM"),
        (1, "m", "LLM"),
    ]
    assert _tokens(root) == 20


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
    root = _tree(tmp_path, {"main": (record, steps)})
    assert _input(root, "end") == seen
    assert "context-management" in [s.name for s in _nodes(root)]


def test_stored_and_changed_content_is_noted_and_never_opened(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("do not read")
    cut = {"truncation": {"original_bytes": 9000, "blob": {"uri": secret.as_uri()}}}
    image = {"type": "image", "source": {"uri": secret.as_uri(), "media_type": "image/png"}}
    step = _call("start", 2, _action("a", "short", modified_fields={"output": cut}))
    step["content"].append(image)
    root = _tree(tmp_path, {"main": ({}, [_said("user", "go", 1), step])})
    sent = str(_nodes(root))
    assert "[image: file://" in sent
    assert "output was shortened in the file from 9000 bytes" in sent
    assert "do not read" not in sent


def test_inline_media_is_left_out(tmp_path):
    uri = "data:image/png;base64," + "QUJD" * 500
    image = {"type": "image", "source": {"uri": uri}}
    action = _action("a", f"saw {uri}", arguments={"image": uri})
    action["output"].append(image)
    steps = [_said("user", f"look {uri}", 1), _call("one", 2, action), _call("two", 3)]
    sent = str(_nodes(_tree(tmp_path, {"main": ({}, steps)})))
    assert "QUJD" not in sent
    assert "base64 characters left out" in sent and "inline data left out" in sent


def test_times_stay_inside_the_trial(tmp_path):
    steps = [
        _call("early", 1, start_time="1999-01-01T00:00:00Z"),
        _call("one", 2, _action("a", start_time="soon"), start_time=_at(4)),
        _call("late", 3, end_time="2030-01-01T00:00:00Z"),
        _call("never", 4, end_time="9999-01-01T00:00:00Z"),
    ]
    root = _tree(tmp_path, {"main": ({}, steps)})
    for node in _nodes(root):
        assert T0 * 10**9 <= node.start <= node.end
        assert node.end <= (T0 + 30) * 10**9


def test_model_duration_ends_the_call_and_not_its_tools(tmp_path):
    slow = _call("one", 2, _action("a", end_time=_at(20)), start_time=_at(1), end_time=_at(20))
    slow["metrics"]["duration_ms"] = 3000
    last = _call("two", 3)
    last["metrics"]["duration_ms"] = 1e300
    root = _tree(tmp_path, {"main": ({}, [_said("user", "go", 1), slow, last])})
    times = [
        ((n.start / 10**9) - T0, (n.end / 10**9) - T0)
        for n in (_llm(root, "one"), _llm(root, "two"))
    ]
    assert times == [(1, 4), (20, 30)]


def test_wrong_types_and_bad_text_do_not_stop_the_trial(tmp_path):
    odd = {"step_id": "x", "source": 5, "content": {}, "actions": [None, {"arguments": 3}]}
    odd |= {"metrics": [], "compaction": "no", "start_time": {}, "error": [], "extensions": 1}
    text = v2_file({"main": ({"agent": None, "final_metrics": 7}, [odd, _call("fine", 2)])})
    text = text.replace('"fine"', '"caf\u00e9 \\ud800"')
    (tmp_path / FILE_NAME).write_bytes(text.encode("latin-1"))
    root = read_trajectory(read_document(tmp_path, []), "u")
    assert any((n.output or "").startswith("caf") for n in _nodes(root))


def test_actions_nested_too_deeply_move_up(tmp_path, monkeypatch):
    nested = [_action("a"), _action("b", parent_action_id="a"), _action("c", parent_action_id="b")]
    runs = {"main": ({}, [_call("one", 1, *nested)])}
    for limit, deepest in ((atif_v2.MAX_ACTION_DEPTH, 4), (1, 3)):
        monkeypatch.setattr(atif_v2, "MAX_ACTION_DEPTH", limit)
        outline = _outline(_tree(tmp_path, runs))
        assert max(depth for depth, _, kind in outline if kind == "TOOL") == deepest


def test_many_turns_are_read_in_linear_time(tmp_path):
    steps = [_said("user", "go", i) for i in range(1, 15_001)]
    (tmp_path / FILE_NAME).write_text(v2_file({"main": ({}, steps)}))
    document = read_document(tmp_path, [])
    start = time.process_time()
    read_trajectory(document, "u")
    assert time.process_time() - start < 3  # about 0.2 s, and 10 s when each turn counts the others
