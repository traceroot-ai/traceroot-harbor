"""The ATIF v1 reader: the tree it builds, and ids that match traces already imported."""

from __future__ import annotations

import copy
import json

import pytest
from harbor_atif2otel.convert import convert_trajectory

from traceroot_harbor.atif_v1 import read_trajectory
from traceroot_harbor.history import InputWriter, Level
from traceroot_harbor.nodes import Usage, span_id

from .trajectories import COPIED, _agent, _everything, _marker, _said, _trajectory


def _read(trajectory):
    return read_trajectory(trajectory, "u")[0]


def _walk(node, parent=None):
    """``(node, parent)`` in upload order."""
    yield node, parent
    for child in node.children:
        yield from _walk(child, node)


def _of(root, kind):
    return [n for n, _ in _walk(root) if n.kind == kind]


def _inputs(root):
    return [json.loads(InputWriter(Level()).text(n.context)) for n in _of(root, "LLM")]


def _said_in(messages):
    return [(m["role"], m["content"]) for m in messages]


def test_model_input_is_the_conversation_so_far():
    image = [
        {"type": "text", "text": "see "},
        {"type": "image", "source": {"path": "a.png"}},
        {"type": "audio", "source": {"path": "data:audio/wav;base64,AAAA"}},
        {"type": "output_text", "text": " ok"},
    ]
    root = _read(
        _trajectory(
            _said("system", "rules"),
            _said("user", "earlier", **COPIED),
            _agent("copied reply", **COPIED),
            _said("user", "go"),
            _agent("look", ("c1", {"cmd": "ls"}, image), results=[{"content": "terminal"}]),
            _agent("done"),
            _said("user", "again"),
            _agent("bye"),
        )
    )
    first, second, third = _inputs(root)  # the copied reply has no node
    before = [("system", "rules"), ("user", "earlier"), ("assistant", "copied reply")]
    assert _said_in(first) == [*before, ("user", "go")]
    assert second[4:] == [
        {
            "role": "assistant",
            "content": "look",
            "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"cmd": "ls"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "bash",
            "content": "see [image: a.png][audio: inline data] ok",
        },
        {"role": "tool", "content": "terminal"},
    ]
    assert third[: len(second)] == second
    assert _said_in(third[len(second) :]) == [("assistant", "done"), ("user", "again")]
    assert [(t.name, t.input, t.output) for t in root.children] == [
        ("turn-0", "go", "done"),
        ("turn-1", "again", "bye"),
    ]


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        (_marker("replace", results=["summary"]), ["rules", "summary"]),
        (_marker("replace", "handed off"), ["rules", "handed off"]),
        (_marker("replace", "handed off", results=[None]), ["rules", "earlier messages were"]),
        (_marker("append", results=["fact"]), ["rules", "go", "one", "fact"]),
        (_marker("truncate"), ["rules", "go", "one", "an unknown part"]),
        (_marker("fold", results=["x"]), ["rules", "go", "one", "unknown context change", "x"]),
    ],
)
def test_compaction_changes_later_inputs_only(marker, expected):
    root = _read(
        _trajectory(
            _said("system", "rules"),
            _said("user", "go"),
            _agent("one"),
            marker,
            _said("user", "next"),
            _agent("two"),
        )
    )
    before, after = _inputs(root)
    assert _said_in(before) == [("system", "rules"), ("user", "go")]
    assert len(after) == len(expected) + 1
    assert all(m["content"].startswith(e) for m, e in zip(after, [*expected, "next"], strict=True))
    assert [n.name for n in _of(root, "CHAIN")] == ["context-management"]


def test_structure_matches_the_converter():
    """Ids, names, order and times are the converter's. Tools move under their model call."""
    trajectory = _everything()
    converted = convert_trajectory(copy.deepcopy(trajectory), trace_seed="u")
    old = [s for ss in converted.scope_spans for s in ss.spans]
    new = list(_walk(_read(trajectory)))

    assert [span_id(n.seed) for n, _ in new] == [s.span_id for s in old]
    places = {id(n): p for n, p in new}
    for (node, parent), was in zip(new, old, strict=True):
        kind = next(a.value.string_value for a in was.attributes if a.key.endswith("span.kind"))
        assert (node.kind, node.name, node.start) == (kind, was.name, was.start_time_unix_nano)
        assert node.end == was.end_time_unix_nano
        if node.kind == "TOOL" and parent.kind == "LLM":
            parent = places[id(parent)]
        assert (span_id(parent.seed) if parent else b"") == was.parent_span_id
    moved = [n.output[:5] for n, p in new if n.kind == "TOOL" and p.kind == "LLM"]
    assert len(moved) == 4
    assert [n.error for n in _of(_read(trajectory), "TOOL")] == [
        None, None, "Error: broken", None, "Error: no",
    ]  # fmt: skip


def test_usage_and_facts_of_a_model_call():
    step = _agent("hi", reasoning_content="think", llm_call_count=2)
    step["extra"] = {"stop_reason": "end_turn"}
    step["metrics"] |= {
        "cached_tokens": 3,
        "extra": {
            "cache_creation_input_tokens": 2,
            "cache_creation": {"ephemeral_1h_input_tokens": 1},
            "output_tokens_details": {"thinking_tokens": 4},
        },
    }
    totals = {"total_prompt_tokens": 7, "total_cost_usd": 0.5}
    root = _read(_trajectory(_said("user", "go"), step, final_metrics=totals))
    (call,) = _of(root, "LLM")
    assert call.usage == Usage(
        prompt=5, completion=1, cache_read=3, cache_write=2, cache_write_1h=1, reasoning=4, cost=0.01
    )
    assert call.attrs["llm.stop_reason"] == "end_turn"
    assert call.attrs["metadata.aggregated_llm_calls"] == 2
    assert call.text_attrs["llm.reasoning"] == "think"
    assert root.usage == Usage(prompt=7, total=7, cost=0.5)


def test_subagents_that_nothing_references_are_counted():
    trajectory = _everything()
    assert read_trajectory(trajectory, "u")[1] == 0
    trajectory["subagent_trajectories"].append(_trajectory(trajectory_id="lost"))
    assert read_trajectory(trajectory, "u")[1] == 1


def test_inline_media_becomes_a_placeholder_wherever_it_is_nested():
    media = "iVBORw0K" * 500
    block = json.dumps({"type": "image", "source": {"type": "base64", "data": media}})
    again = {"file": {"base64": media}, "raw": json.dumps([block])}
    saved = f"{block}\n[metadata] {json.dumps(again)}"
    kept = json.dumps({"cert": media, "data": "aGVsbG8=", "note": "data:image/png is a prefix"})
    uri = f"<img src='data:image/svg+xml;charset=utf-8;base64,{media}'> end"
    arguments = {"file": {"data": media}, "text": block, "cert": media}
    trajectory = _trajectory(
        _agent("a", ("c1", arguments, saved), ("c2", {}, kept), ("c3", {}, uri)), _agent("b")
    )
    root = _read(trajectory)

    left_out = "[4000 base64 characters left out]"
    outputs = [n.output for n in _of(root, "TOOL")]
    assert outputs[0] == saved.replace(media, left_out) and outputs[0].count(left_out) == 3
    assert outputs[1] == kept
    assert outputs[2] == "<img src='[image/svg+xml: 4000 base64 characters left out]'> end"
    clean = json.loads(_of(root, "TOOL")[0].input)
    assert clean == {
        "file": {"data": left_out},
        "text": block.replace(media, left_out),
        "cert": media,
    }
    history = _inputs(root)[1]
    assert history[0]["tool_calls"][0]["arguments"] == clean
    assert [m["content"] for m in history[1:]] == outputs


@pytest.mark.parametrize("broken_id", [None, "", ["odd"]])
def test_unlinked_results_and_reused_call_ids(broken_id):
    """Every result lands on a node, and a reused id keeps each step's own result and status."""
    loose = [{"source_call_id": broken_id, "content": "loose"}]
    trajectory = _trajectory(
        _agent("", ("same", {}, "Error: first"), results=loose),
        _agent("", ("same", {}, "fine"), results=loose, llm_call_count=0),
        _agent("", results=loose, llm_call_count=0),
        _agent("", results=loose, llm_call_count=0),
    )
    trajectory["steps"][0]["tool_calls"].append({"tool_call_id": broken_id, "arguments": {}})
    root = _read(trajectory)
    failed, _, fine = _of(root, "TOOL")
    assert [(n.output, n.error) for n in (failed, fine)] == [
        ("Error: first", "Error: first"),
        ("fine", None),
    ]
    unlinked = [(n.kind, n.text_attrs.get("harbor.unlinked_tool_output")) for n, _ in _walk(root)]
    assert [u for u in unlinked if u[1]] == [
        ("AGENT", "loose\n\nloose"),
        ("LLM", "loose"),
        ("TOOL", "loose"),
    ]
