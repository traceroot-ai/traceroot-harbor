"""Complete content, conversation history, the size budget, and ids that match earlier releases."""

from __future__ import annotations

import copy
import json
import time

import pytest
from harbor_atif2otel.convert import convert_trajectory

from traceroot_harbor import spans as spans_module
from traceroot_harbor.history import History, InputWriter, Level, shorten_json, strip_media
from traceroot_harbor.jobdir import read_job
from traceroot_harbor.nodes import Message
from traceroot_harbor.spans import COST, KIND, TOK_CACHE, TOK_COMPLETION, TOK_PROMPT, _get
from traceroot_harbor.spans import build_trace as build
from traceroot_harbor.upload import MAX_TRACE_REQUEST_BYTES

from .conftest import write_job

COPIED = {"is_copied_context": True}


def _steps(*steps):
    return [
        {"timestamp": f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z", **s}
        for i, s in enumerate(steps)
    ]


def _agent(message, *calls, results=None, **extra):
    """An agent step. ``calls`` are (id, arguments, result)."""
    results = [{"source_call_id": i, "content": c} for i, _, c in calls] + (results or [])
    return {
        "source": "agent",
        "message": message,
        "metrics": {"prompt_tokens": 5, "completion_tokens": 1, "cost_usd": 0.01},
        "tool_calls": [
            {"tool_call_id": i, "function_name": "bash", "arguments": a} for i, a, _ in calls
        ],
        "observation": {"results": results},
        **extra,
    }


def _said(source, message, **extra):
    return {"source": source, "message": message, **extra}


def _marker(boundary, message="marker", results=()):
    return _said(
        "system",
        message,
        observation={"results": [{"content": r} for r in results]},
        extra={"context_management": {"type": "compaction", "boundary": boundary}},
    )


def _trajectory(*steps, **extra):
    return {"agent": {"name": "a", "model_name": "m"}, "steps": _steps(*steps), **extra}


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


def test_every_content_arrives_complete(tmp_path):
    def long(name, n=150_000):
        return f"{name} start " + "é" * (n // 2) + f" {name} end"

    trajectory = _trajectory(
        _said("user", long("prompt")),
        _agent(
            "",
            ("c1", {"script": long("argument")}, long("result")),
            results=[{"source_call_id": None, "content": long("terminal")}],
            reasoning_content=long("reasoning"),
        ),
        _agent(long("answer")),
    )
    trajectory["agent"]["tool_definitions"] = [{"name": "bash", "description": long("schema")}]
    built = build(_trial(tmp_path, trajectory))

    (root,), (first, last), (tool,) = (_of(built, k) for k in ("AGENT", "LLM", "TOOL"))
    assert json.loads(_get(tool, "input.value")) == {"script": long("argument")}
    assert _get(tool, "output.value") == long("result")
    assert json.loads(_get(first, "output.value")) == [
        {"tool": "bash", "arguments": {"script": long("argument")}}
    ]
    assert _get(first, "llm.reasoning") == long("reasoning")
    # The older key repeats the same text, so it holds only a preview.
    assert len(_get(first, "metadata.reasoning_content").encode()) <= 1024
    assert _get(first, "harbor.unlinked_tool_output") == long("terminal")
    assert _get(last, "output.value") == long("answer")
    assert (_get(root, "input.value"), _get(root, "output.value")) == (
        long("prompt"),
        long("answer"),
    )
    assert json.loads(_get(root, "llm.tools.0.tool.json_schema"))["description"] == long("schema")
    assert built.warnings == []


def test_model_input_is_the_conversation_so_far(tmp_path):
    image = [
        {"type": "text", "text": "see "},
        {"type": "image", "source": {"path": "a.png"}},
        {"type": "audio", "source": {"path": "data:audio/wav;base64,AAAA"}},
        {"type": "output_text", "text": " ok"},
    ]
    built = build(
        _trial(
            tmp_path,
            _trajectory(
                _said("system", "rules"),
                _said("user", "earlier", **COPIED),
                _agent("copied reply", **COPIED),
                _said("user", "go"),
                _agent("look", ("c1", {"cmd": "ls"}, image), results=[{"content": "terminal"}]),
                _agent("done"),
                _said("user", "again"),
                _agent("bye"),
            ),
        )
    )
    first, second, third = _inputs(built)  # the copied reply has no span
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
    turns = [s for s in _of(built, "AGENT") if s.name.startswith("turn-")]
    assert [(_get(s, "input.value"), _get(s, "output.value")) for s in turns] == [
        ("go", "done"),
        ("again", "bye"),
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
def test_compaction_changes_later_inputs_only(tmp_path, marker, expected):
    built = build(
        _trial(
            tmp_path,
            _trajectory(
                _said("system", "rules"),
                _said("user", "go"),
                _agent("one"),
                marker,
                _said("user", "next"),
                _agent("two"),
            ),
        )
    )
    before, after = _inputs(built)
    assert _said_in(before) == [("system", "rules"), ("user", "go")]
    assert len(after) == len(expected) + 1
    assert all(m["content"].startswith(e) for m, e in zip(after, [*expected, "next"], strict=True))
    assert [s.name for s in _of(built, "CHAIN")] == ["context-management"]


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


def _everything():
    """Turns, copied context, a compaction, tools without a model call and nested subagents."""

    def delegating(call, child):
        step = _agent("delegate", (call, {"task": "t" * 9000}, "é" * 9000))
        step["observation"]["results"][0]["subagent_trajectory_ref"] = [{"trajectory_id": child}]
        return step

    grandchild = _trajectory(
        _said("user", "g"), _agent("g" * 30_000, reasoning_content="r" * 30_000), trajectory_id="g"
    )
    child = _trajectory(
        _said("user", "c" * 30_000),
        delegating("c1", "g"),
        _agent("", ("c2", {}, "Error: broken\n" + "x" * 9000)),
        trajectory_id="c",
        subagent_trajectories=[grandchild],
        final_metrics={"total_prompt_tokens": 7},
    )
    return _trajectory(
        _said("system", "rules " * 3000),
        _said("user", "old", **COPIED),
        _said("user", "do it"),
        delegating("c1", "c"),
        _agent("", ("c2", {"n": 1}, "a\n" * 2000 + "[ERROR] tool reported failure"), metrics={}),
        _marker("replace", results=["summary"]),
        _agent("free", ("c3", {}, "Error: no\nmore"), llm_call_count=0),
        _said("user", 'second "turn" ' * 2000),
        _agent("last", reasoning_content="r" * 30_000, llm_call_count=3),
        trajectory_id="main",
        session_id="s",
        subagent_trajectories=[child],
        final_metrics={"total_prompt_tokens": 9, "total_completion_tokens": 9},
    )


@pytest.mark.parametrize("target", [spans_module.TARGET_REQUEST_BYTES, 0])
def test_structure_matches_earlier_releases_and_smallest_form_is_not_larger(
    tmp_path, monkeypatch, target
):
    """The pinned converter plus the tool nesting is what earlier releases sent for v1."""
    monkeypatch.setattr(spans_module, "TARGET_REQUEST_BYTES", target)
    trial = _trial(tmp_path, _everything())
    built = build(trial)
    converted = convert_trajectory(copy.deepcopy(trial.trajectory), trace_seed="u")
    old = [s for ss in converted.scope_spans for s in ss.spans]
    new = _spans(built)

    assert [s.span_id for s in new] == [s.span_id for s in old]
    kinds = {s.span_id: _get(s, KIND) for s in old}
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
            and model_call.parent_span_id == was.parent_span_id
            and model_call.start_time_unix_nano == was.start_time_unix_nano - 1_000_000
        )
        assert now.parent_span_id == (model_call.span_id if nested else was.parent_span_id)
        if kind == "LLM" and _get(was, TOK_PROMPT) is not None:
            for key in (TOK_PROMPT, TOK_COMPLETION, TOK_CACHE, COST):
                assert _get(now, key) == _get(was, key)
    assert [s.status.message for s in new if s.status.code == 2] == (
        ["", "Error: no"] if target == 0 else ["Error: broken", "Error: no"]
    )

    if target == 0:
        assert "smallest form" in built.warnings[0]
        reasoning = ("llm.reasoning", "metadata.reasoning_content")
        nested: set[bytes] = set()
        for s in old:
            if s.parent_span_id in nested or kinds.get(s.parent_span_id) == "TOOL":
                nested.add(s.span_id)
        for was, now in zip(old, new, strict=True):
            for attribute in now.attributes:
                key, value = attribute.key, attribute.value.string_value
                if key in reasoning:  # subagents carried it under the older key only
                    key = "metadata.reasoning_content"
                if key.endswith(".value") or key in reasoning or key.startswith("llm.tools."):
                    # Earlier releases also listed the tool calls of the main agent.
                    limit = len((_get(was, key) or "").encode())
                    if value.startswith('[{"tool"') and was.span_id not in nested:
                        limit = 10_240
                    assert len(value.encode()) <= limit, (now.name, key)
        for messages in _inputs(built):
            assert {m["role"] for m in messages} <= {"user", "system"}


def test_inline_media_becomes_a_placeholder_wherever_it_is_nested(tmp_path):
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
    built = build(_trial(tmp_path, trajectory))

    left_out = "[4000 base64 characters left out]"
    outputs = [_get(s, "output.value") for s in _of(built, "TOOL")]
    assert outputs[0] == saved.replace(media, left_out) and outputs[0].count(left_out) == 3
    assert outputs[1] == kept
    assert outputs[2] == "<img src='[image/svg+xml: 4000 base64 characters left out]'> end"
    clean = json.loads(_get(_of(built, "TOOL")[0], "input.value"))
    assert clean == {
        "file": {"data": left_out},
        "text": block.replace(media, left_out),
        "cert": media,
    }
    history = _inputs(built)[1]
    assert history[0]["tool_calls"][0]["arguments"] == clean
    assert [m["content"] for m in history[1:]] == outputs


@pytest.mark.parametrize("text", ["data:" * 200_000, "data:a/" + ";a=b" * 200_000])
def test_media_search_is_linear(text):
    text += '"data": "' + "\\" * 200_000 + "A" * 1_000_000
    started = time.perf_counter()
    assert strip_media(text + "base64,") == text + "base64,"
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize("broken_id", [None, "", ["odd"]])
def test_unlinked_results_and_reused_call_ids(tmp_path, broken_id):
    """Every result lands on a span, and a reused id keeps each step's own result and status."""
    loose = [{"source_call_id": broken_id, "content": "loose"}]
    trajectory = _trajectory(
        _agent("", ("same", {}, "Error: first"), results=loose),
        _agent("", ("same", {}, "fine"), results=loose, llm_call_count=0),
        _agent("", results=loose, llm_call_count=0),
        _agent("", results=loose, llm_call_count=0),
    )
    trajectory["steps"][0]["tool_calls"].append({"tool_call_id": broken_id, "arguments": {}})
    built = build(_trial(tmp_path, trajectory))
    failed, _, fine = _of(built, "TOOL")
    assert [(_get(s, "output.value"), s.status.code) for s in (failed, fine)] == [
        ("Error: first", 2),
        ("fine", 1),
    ]
    unlinked = [(_get(s, KIND), _get(s, "harbor.unlinked_tool_output")) for s in _spans(built)]
    assert [u for u in unlinked if u[1]] == [
        ("AGENT", "loose\n\nloose"),
        ("LLM", "loose"),
        ("TOOL", "loose"),
    ]


def _long_trial(tmp_path, calls=150, size=6000):
    steps = [
        _agent(f"reply {i}", (f"c{i}", {"cmd": "x"}, f"result {i} " + "line\n" * (size // 5)))
        for i in range(calls)
    ]
    trajectory = _trajectory(_said("system", "rules"), _said("user", "go"), *steps[: calls // 2])
    trajectory["steps"] += [_marker("replace", results=["the summary"]), *steps[calls // 2 :]]
    return _trial(tmp_path, trajectory)


def test_a_long_trial_loses_old_history_first_and_builds_the_same_twice(tmp_path):
    trial = _long_trial(tmp_path, calls=220)
    before = copy.deepcopy(trial)
    built = build(trial)

    assert built.request.ByteSize() <= spans_module.TARGET_REQUEST_BYTES
    (warning,) = built.warnings
    assert "model inputs keep the newest" in warning and "cut" not in warning
    last = _inputs(built)[-1]
    assert _said_in(last[:2]) == [("system", "rules"), ("system", "the summary")]
    assert last[2]["role"] == "note"
    assert int(last[2]["content"].split()[0]) + len(last) == 3 + 2 * 109
    assert last[-1]["content"].startswith("result 218 ") and "left out" not in last[-1]["content"]
    # Every tool result is still complete on its own span.
    assert {len(_get(s, "output.value")) for s in _of(built, "TOOL")} == {6009, 6010, 6011}
    assert build(trial).request.SerializeToString() == built.request.SerializeToString()
    assert trial == before


def test_a_single_huge_content_keeps_its_start_and_end(tmp_path):
    huge = "first " + "x" * 20_000_000 + " last"
    trajectory = _trajectory(
        _said("user", "go"), _agent("", ("c1", {"files": [huge, "b"]}, huge)), _agent("done")
    )
    built = build(_trial(tmp_path, trajectory))

    assert built.request.ByteSize() <= spans_module.TARGET_REQUEST_BYTES
    assert "cut in the middle" in built.warnings[0]
    (tool,) = _of(built, "TOOL")
    first, second = json.loads(_get(tool, "input.value"))["files"]
    assert second == "b"
    for text in (first, _get(tool, "output.value"), _inputs(built)[1][-1]["content"]):
        assert text.startswith("first ") and text.endswith(" last") and "[shortened from" in text


NO_USAGE = {"metrics": {}}


@pytest.mark.parametrize(
    ("steps", "slack"),
    [
        ([_said("user", "u" * 20_000), *[_agent("m" * 20_000, ("c", {}, "t" * 5000))] * 60], 1.02),
        ([_said("user", "go"), *[_agent("x" * 2000, **NO_USAGE)] * 300], 1.02),
        ([_said("user", "p" * 20_000), _agent("a"), _said("user", ""), *[_agent("b")] * 300], 1.02),
        # A reused id used to show the last, short result everywhere. Now each call has its own.
        ([*[_agent("b", ("c", {}, "r" * 3000))] * 300, _agent("b", ("c", {}, "short"))], 1.5),
    ],
    ids=["long contents", "no usage", "empty user message", "reused call id"],
)
def test_what_fit_the_limit_before_still_fits(tmp_path, monkeypatch, steps, slack):
    trial = _trial(tmp_path, _trajectory(*steps))
    old = convert_trajectory(copy.deepcopy(trial.trajectory), trace_seed="u")
    limit = int(old.ByteSize() * slack)
    assert spans_module.REQUEST_LIMIT_BYTES == MAX_TRACE_REQUEST_BYTES
    monkeypatch.setattr(spans_module, "REQUEST_LIMIT_BYTES", limit)
    monkeypatch.setattr(spans_module, "TARGET_REQUEST_BYTES", limit * 15 // 16)
    built = build(trial)
    assert built.request.ByteSize() <= limit and built.cost_case != "fallback"
    assert ["trace shortened" in w for w in built.warnings] == [True]


def test_a_long_system_prompt_does_not_cost_tool_results(tmp_path, monkeypatch):
    monkeypatch.setattr(spans_module, "TARGET_REQUEST_BYTES", 2_000_000)
    calls = [_agent("x", (f"c{i}", {}, "r" * (40_000 if i < 3 else 10))) for i in range(60)]
    built = build(_trial(tmp_path, _trajectory(_said("system", "s" * 40_000), *calls)))
    assert [len(_get(s, "output.value")) for s in _of(built, "TOOL")][:4] == [40_000] * 3 + [10]
    prompts = {len(m[0]["content"]) for m in _inputs(built)}
    assert prompts == {16_384}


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


def test_malformed_steps_and_failed_conversions_never_raise(tmp_path):
    for i, steps in enumerate(({}, None, "x", ["a step"])):
        built = build(_trial(tmp_path / str(i), {"steps": steps}, cost=0.4))
        assert built.span_count == 1 and built.cost_total == pytest.approx(0.4)

    trial = _trial(tmp_path / "loop", _trajectory(), cost=0.4)
    loop = _trajectory(_agent("again", ("c", {}, "r")), trajectory_id="loop")
    ref = {"subagent_trajectory_ref": {"trajectory_id": "loop"}}
    loop["steps"][0]["observation"]["results"][0].update(ref)
    loop["subagent_trajectories"] = [loop]
    trial.trajectory = loop
    built = build(trial)
    assert (built.cost_case, built.span_count) == ("fallback", 1)
    assert "could not be converted (RecursionError)" in built.warnings[0]


def test_unreferenced_sibling_files_get_one_warning(tmp_path):
    job = write_job(tmp_path, [{"task": "a", "traj": _trajectory(_agent("x"))}])
    for name in ("trajectory.cont-1.json", "trajectory.summarization-1.json"):
        (job / "a__0" / "agent" / name).write_text(json.dumps(_trajectory(_agent("more"))))
    built = build(read_job(job).trials[0])
    assert built.span_count == 2
    assert [w[:23] for w in built.warnings] == ["2 recorded trajectories"]


def test_each_step_of_a_multistep_trial_has_its_own_history(tmp_path):
    job = write_job(tmp_path, [{"task": "a", "uuid": "u"}])
    path = job / "a__0" / "result.json"
    raw = json.loads(path.read_text())
    raw["step_results"] = [{"step_name": "one"}, {"step_name": "two"}]
    path.write_text(json.dumps(raw))
    old = []
    for i, name in enumerate(("one", "two"), start=1):
        trajectory = _trajectory(_said("user", name), _agent("r", ("c", {}, "x" * 5000)))
        trajectory["subagent_trajectories"] = [_trajectory(trajectory_id="unreferenced")]
        agent_dir = job / "a__0" / "steps" / name / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / "trajectory.json").write_text(json.dumps(trajectory))
        (agent_dir / "trajectory.cont-1.json").write_text(json.dumps(_trajectory(_agent("more"))))
        converted = convert_trajectory(trajectory, trace_seed=f"u:step:{i}")
        old += [s.span_id for ss in converted.scope_spans for s in ss.spans]
    built = build(read_job(job).trials[0])
    assert [w[:23] for w in built.warnings] == ["4 recorded trajectories"]
    root, *rest = _spans(built)
    assert [s.span_id for s in rest] == old
    assert [s.name for s in rest if s.parent_span_id == root.span_id] == ["one", "two"]
    assert [_said_in(m) for m in _inputs(built)] == [[("user", "one")], [("user", "two")]]
    assert {len(_get(s, "output.value")) for s in _of(built, "TOOL")} == {5000}
