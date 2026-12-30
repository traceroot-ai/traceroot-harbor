"""The conversation of a model call and its text at each size level."""

from __future__ import annotations

import json
import time

import pytest

from traceroot_harbor.history import (
    History,
    InputWriter,
    Level,
    shorten_json,
    strip_media,
)
from traceroot_harbor.nodes import Message


def _said_in(messages):
    return [(m["role"], m["content"]) for m in messages]


def test_a_context_does_not_change_when_the_conversation_goes_on():
    history = History()
    history.add(Message("system", "rules"))
    history.add(Message("user", "go"))
    before = history.context()
    history.add(Message("assistant", "on it"))
    history.add(Message("user", "more"))
    after = history.context()
    writer = InputWriter(Level())
    first, second = json.loads(writer.text(before)), json.loads(writer.text(after))
    assert _said_in(first) == [("system", "rules"), ("user", "go")]
    assert second[:2] == first and _said_in(second[2:]) == [("assistant", "on it"), ("user", "more")]
    assert len(writer.text(after)) <= writer.size(after) <= len(writer.text(after)) + 2
    # The smallest form holds only the turn that the call belongs to.
    assert _said_in(json.loads(InputWriter(Level(floor=1)).text(after))) == [("user", "more")]


def test_a_history_level_keeps_the_prompt_the_summary_and_the_newest_messages():
    history = History()
    history.add(Message("system", "rules"))
    history.add(Message("user", "old"))
    history.compact("the summary")
    for i in range(100):
        history.add(Message("tool", f"result {i} " + "x" * 100))
    context = history.context()
    writer = InputWriter(Level(history=2048), InputWriter(Level()))
    text = writer.text(context)
    prompt, summary, note, *newest = json.loads(text)
    assert _said_in([prompt, summary]) == [("system", "rules"), ("system", "the summary")]
    assert note["content"].startswith(f"{100 - len(newest)} earlier messages left out")
    assert newest[-1]["content"].startswith("result 99 ")
    assert len(newest) > 10 and len(text) <= writer.size(context) <= 2048 + 400


def test_a_content_level_cuts_the_middle_and_keeps_json_valid():
    huge = "first " + "x" * 50_000 + " last"
    arguments = {"file": huge, "n": 1}
    cut = json.loads(shorten_json(json.dumps(arguments), 4096))
    assert cut["n"] == 1
    assert cut["file"].startswith("first ") and cut["file"].endswith(" last")

    history = History()
    history.add(Message("assistant", huge, [{"id": "c", "name": "write", "arguments": arguments}]))
    (message,) = json.loads(InputWriter(Level(content=4096)).text(history.context()))
    for text in (message["content"], message["tool_calls"][0]["arguments"]["file"]):
        assert len(text) <= 4096 and text.endswith(" last") and "[shortened from" in text


def test_compact_can_replace_a_range():
    history = History()
    rules, *old = [
        history.add(Message(r, c)) for r, c in [("system", "rules"), ("user", "a"), ("tool", "b")]
    ]
    history.add(Message("assistant", "kept"))
    before = history.context()
    history.compact("summary", old)
    history.compact("", [rules])
    assert _said_in(json.loads(InputWriter(Level()).text(history.context()))) == [
        ("system", "summary"),
        ("assistant", "kept"),
    ]
    assert len(json.loads(InputWriter(Level()).text(before))) == 4


@pytest.mark.parametrize("text", ["data:" * 200_000, "data:a/" + ";a=b" * 200_000])
def test_media_search_is_linear(text):
    text += '"data": "' + "\\" * 200_000 + "A" * 1_000_000
    started = time.perf_counter()
    assert strip_media(text + "base64,") == text + "base64,"
    assert time.perf_counter() - started < 2


def test_the_newest_message_stays_even_when_it_is_over_the_cap():
    history = History()
    history.add(Message("user", "go"))
    history.add(Message("tool", "\x01" * 5000))  # escaping makes it six times longer
    note, newest = json.loads(InputWriter(Level(history=1024)).text(history.context()))
    assert note["role"] == "note" and newest["role"] == "tool"


@pytest.mark.parametrize(
    "value",
    [list(range(300_000)), [{"path": f"/a/{i}", "line": i} for i in range(60_000)]],
)
def test_json_of_many_small_entries_is_cut_quickly(value):
    text = json.dumps(value)
    started = time.perf_counter()
    for _ in range(10):
        cut = shorten_json(text, 4096)
    assert time.perf_counter() - started < 4
    assert len(cut) <= 4096 and "shortened from" in json.loads(cut)
