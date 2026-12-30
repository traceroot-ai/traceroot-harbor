"""Build one OTLP trace per trial and make its usage count exactly once.

A trajectory reader supplies a tree of nodes. Trajectories record totals for the agent AND
values per step, and TraceRoot adopts the reported cost of every span that is not an aggregate,
so the usage must be normalized before it is sent.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import InstrumentationScope
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from . import atif_v1, atif_v2
from .history import (
    CONTENT_CAPS,
    FLOORS,
    HISTORY_CAPS,
    MODEL_FLOOR,
    TOOL_FLOOR,
    InputWriter,
    Level,
    shorten_json,
    size,
)
from .ids import trace_id_hex
from .jobdir import Trial, count_not_embedded
from .nodes import Context, Node, span_id

COST = "llm.cost.total"
TOK_PROMPT = "llm.token_count.prompt"
TOK_COMPLETION = "llm.token_count.completion"
TOK_TOTAL = "llm.token_count.total"
TOK_CACHE = "llm.token_count.prompt_details.cache_read"
TOK_CACHE_WRITE = "llm.token_count.prompt_details.cache_write"
TOK_CACHE_WRITE_1H = "llm.token_count.prompt_details.cache_write_1h"
TOK_REASONING = "llm.token_count.completion_details.reasoning"
KIND = "openinference.span.kind"
OP = "gen_ai.operation.name"
TOKEN_KEYS = (TOK_PROMPT, TOK_COMPLETION, TOK_TOTAL, TOK_CACHE, TOK_CACHE_WRITE)
COST_TOLERANCE = 1e-7
REQUEST_LIMIT_BYTES = 16 * 1024 * 1024  # the import refuses a job with a larger trace
TARGET_REQUEST_BYTES = 15 * 1024 * 1024
# Every model call repeats the conversation so far, so a long trial stores mostly repeated history.
REPEATED_HISTORY_BYTES = 4 * 1024 * 1024
MAX_SPANS = 50_000  # TraceRoot answers 200 to a larger batch and then drops it
_MAX_ATTR_CHARS = 10240
# Harbor's verifier exceptions whose names do not contain "verifier" (harbor/verifier/verifier.py).
_VERIFIER_EXCEPTION_TYPES = frozenset(
    {"AddTestsDirError", "RewardFileNotFoundError", "RewardFileEmptyError"}
)


def _is_verifier_exception(exception_type: str) -> bool:
    return exception_type in _VERIFIER_EXCEPTION_TYPES or "verifier" in exception_type.lower()


@dataclass
class BuiltTrace:
    request: ExportTraceServiceRequest
    trace_id: str
    span_count: int
    cost_total: float | None
    cost_case: str  # none | A | B | B-residual | B-conflict | fallback
    warnings: list[str] = field(default_factory=list)

    def without_request(self) -> BuiltTrace:
        """What readback needs. A job keeps this for every trial, but not every request."""
        return replace(self, request=ExportTraceServiceRequest())


def _get(span: Span, key: str) -> Any:
    for kv in span.attributes:
        if kv.key == key:
            which = kv.value.WhichOneof("value")
            return getattr(kv.value, which) if which else None
    return None


def _remove(span: Span, key: str) -> Any:
    value = _get(span, key)
    for i in reversed(range(len(span.attributes))):
        if span.attributes[i].key == key:
            del span.attributes[i]
    return value


def _add(span: Span, key: str, value: Any) -> None:
    if value is None:
        return
    target = span.attributes.add(key=key).value
    if isinstance(value, bool):
        target.bool_value = value
    elif isinstance(value, int):
        target.int_value = value
    elif isinstance(value, float):
        target.double_value = value
    else:
        text = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        target.string_value = _clean(text)


def _set(span: Span, key: str, value: Any) -> None:
    _remove(span, key)
    _add(span, key, value)


def _clean(text: str) -> str:
    """Protobuf refuses a lone surrogate, which JSON allows."""
    try:
        text.encode()
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode()
    return text


def _sid(*parts: str) -> bytes:
    return span_id(":".join(parts))


def _dt_to_ns(dt: datetime | None) -> int:
    return int(dt.timestamp() * 1_000_000_000) if dt else 0


def _ns(trial: Trial, which: str) -> int:
    t = trial.started_at if which == "start" else (trial.finished_at or trial.started_at)
    return _dt_to_ns(t)


def _with_lifecycle_spans(spans: list[Span], root: Span, trial: Trial) -> list[Span]:
    """Structure Harbor lifecycle phases under root:
    root -> [environment_setup, agent_setup, agent_execution -> agent spans, verifier].
    """
    pre_spans: list[Span] = []
    for phase in ("environment_setup", "agent_setup"):
        window = trial.phases.get(phase)
        if not window:
            continue
        p_start = _dt_to_ns(window[0]) or root.start_time_unix_nano
        p_end = max(p_start, _dt_to_ns(window[1]) or p_start)
        span = Span(
            trace_id=root.trace_id,
            span_id=_sid(trial.uuid, "phase", phase),
            parent_span_id=root.span_id,
            name=phase,
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=p_start,
            end_time_unix_nano=p_end,
            status=Status(code=Status.STATUS_CODE_OK),
        )
        _set(span, KIND, "CHAIN")
        _set(span, "harbor.phase", phase)
        if phase == "agent_setup":
            _set(span, "agent.name", trial.agent_name)
        pre_spans.append(span)

    exec_window = trial.phases.get("agent_execution")
    exec_span: Span | None = None
    existing_children = [
        s for s in spans if s.span_id != root.span_id and s.parent_span_id == root.span_id
    ]
    if exec_window and existing_children:
        e_start = _dt_to_ns(exec_window[0]) or root.start_time_unix_nano
        e_end = max(e_start, _dt_to_ns(exec_window[1]) or root.end_time_unix_nano)
        exec_span = Span(
            trace_id=root.trace_id,
            span_id=_sid(trial.uuid, "phase", "agent_execution"),
            parent_span_id=root.span_id,
            name="agent_execution",
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=e_start,
            end_time_unix_nano=e_end,
            status=Status(code=Status.STATUS_CODE_OK),
        )
        _set(exec_span, KIND, "CHAIN")
        _set(exec_span, "harbor.phase", "agent_execution")
        _set(exec_span, "agent.name", trial.agent_name)
        for child in existing_children:
            child.parent_span_id = exec_span.span_id

    post_spans: list[Span] = []
    v_window = trial.phases.get("verifier")
    has_verifier_detail = (
        v_window is not None
        or trial.verifier_grade is not None
        or trial.verifier_stdout is not None
        or trial.verifier_stderr is not None
    )
    if has_verifier_detail:
        v_start = _dt_to_ns(v_window[0]) if v_window and v_window[0] else root.end_time_unix_nano
        v_end = max(
            v_start,
            _dt_to_ns(v_window[1]) if v_window and v_window[1] else v_start,
        )
        failed_list = (
            trial.verifier_grade.get("failed")
            if isinstance(trial.verifier_grade, dict)
            else None
        )
        # ERROR means the verifier itself broke, not that the agent failed the task.
        # A graded run with failed checks is a successful verifier run: the outcome lives
        # in the scores and in harbor.verifier.failed below.
        verifier_exceptions = [t for t in trial.exception_types if _is_verifier_exception(t)]
        v_status = Status(code=Status.STATUS_CODE_OK)
        if verifier_exceptions:
            v_status = Status(
                code=Status.STATUS_CODE_ERROR,
                message=", ".join(verifier_exceptions)[:300],
            )
        elif v_window is not None and (trial.rewards is None or trial.rewards_unusable):
            v_status = Status(
                code=Status.STATUS_CODE_ERROR,
                message="verifier produced no usable reward",
            )
        out_parts: list[str] = []
        if trial.verifier_grade is not None:
            out_parts.append(json.dumps(trial.verifier_grade, ensure_ascii=False, indent=2))
        if trial.verifier_stdout and (
            trial.verifier_grade is None or trial.verifier_stdout.strip() not in out_parts[0]
        ):
            out_parts.append(trial.verifier_stdout)
        if trial.verifier_stderr:
            out_parts.append(f"stderr:\n{trial.verifier_stderr}")
        v_output = "\n\n".join(out_parts)[:_MAX_ATTR_CHARS] or (
            json.dumps(trial.rewards, sort_keys=True) if trial.rewards else ""
        )
        v_span = Span(
            trace_id=root.trace_id,
            span_id=_sid(trial.uuid, "phase", "verifier"),
            parent_span_id=root.span_id,
            name="verifier",
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=v_start,
            end_time_unix_nano=v_end,
            status=v_status,
        )
        _set(v_span, "traceroot.span.type", "SCORER")
        _set(v_span, "harbor.phase", "verifier")
        _set(v_span, "input.value", trial.task_name)
        _set(v_span, "output.value", v_output)
        v_meta: dict[str, Any] = {}
        if trial.rewards:
            _set(v_span, "harbor.verifier.rewards", json.dumps(trial.rewards, sort_keys=True))
            v_meta["rewards"] = trial.rewards
        if isinstance(failed_list, list):
            _set(v_span, "harbor.verifier.failed", ", ".join(str(x) for x in failed_list))
            v_meta["failed"] = failed_list
        if v_meta:
            _set(v_span, "traceroot.span.metadata", json.dumps(v_meta, ensure_ascii=False))
        post_spans.append(v_span)

    return [spans[0], *pre_spans, *([exec_span] if exec_span else []), *spans[1:], *post_spans]


def _descendants(
    span_id: bytes, children: dict[bytes, list[Span]], without: Collection[bytes] = ()
) -> list[Span]:
    """All spans below a span, except the ones named in ``without`` and everything below them."""
    out: list[Span] = []
    stack = list(children.get(span_id, []))
    while stack:
        s = stack.pop()
        if s.span_id in without:
            continue
        out.append(s)
        stack.extend(children.get(s.span_id, []))
    return out


def _trial_node(trial: Trial) -> Node:
    start = _ns(trial, "start")
    return Node(
        "AGENT",
        f"{trial.uuid}:root",
        trial.agent_name,
        start,
        max(start, _ns(trial, "end")),
        input=trial.task_name,
        attrs={"llm.model_name": trial.model or None},
    )


def _fallback(trial: Trial) -> Node:
    node = _trial_node(trial)
    node.output = "no trajectory recorded for this trial"
    node.usage.prompt = trial.n_input_tokens
    node.usage.completion = trial.n_output_tokens
    node.usage.cache_read = trial.n_cache_tokens
    return node


def _read_one(
    trial: Trial,
    trajectory: dict[str, Any] | atif_v2.Document,
    seed: str,
    siblings: list[dict[str, Any]] | None = None,
) -> tuple[Node, int]:
    """One trajectory file as a tree, and how many recorded trajectories it leaves out."""
    if isinstance(trajectory, atif_v2.Document):
        window = _ns(trial, "start"), _dt_to_ns(trial.finished_at)
        return atif_v2.read_trajectory(trajectory, seed, window, trial.model or ""), 0
    siblings = siblings or []
    ignored = count_not_embedded(trajectory, siblings)
    if siblings and not trajectory.get("subagent_trajectories"):
        trajectory = {**trajectory, "subagent_trajectories": siblings}
    node, unreferenced = atif_v1.read_trajectory(trajectory, seed)
    return node, unreferenced + ignored


def _read(trial: Trial) -> tuple[Node, list[str]]:
    """The trial's trajectories as one tree. Step trajectories share one trial root."""
    if trial.step_trajectories:
        root, unreferenced = _trial_node(trial), trial.ignored_step_files
        for index, name, trajectory in trial.step_trajectories:
            node, count = _read_one(trial, trajectory, f"{trial.uuid}:step:{index}")
            node.name = name
            node.attrs["harbor.step_index"] = index
            root.children.append(node)
            unreferenced += count
    else:
        root, unreferenced = _read_one(
            trial, trial.trajectory or {}, trial.uuid, trial.subagent_trajectories
        )
    warning = (
        f"{unreferenced} recorded trajectories (subagent, continuation or summarization) are not "
        "referenced by a tool result and were left out of the trace"
    )
    return root, [warning] if unreferenced else []


@dataclass
class _Content:
    key: str
    text: str
    floor: int  # bytes always sent. 0 leaves the attribute out of the smallest trace
    size: int = field(init=False)

    def __post_init__(self) -> None:
        self.size = size(self.text)


@dataclass
class _Planned:
    """A node with its place in the trace and its content, before a level is chosen."""

    node: Node
    parent: bytes
    nested: bool  # inside a tool call, so in a subagent
    discarded: bool  # in a branch the agent threw away
    contents: list[_Content]


def _plan(root: Node) -> list[_Planned]:
    planned: list[_Planned] = []
    stack: list[tuple[Node, Node | None, bool, bool]] = [(root, None, False, False)]
    while stack:
        node, parent, nested, discarded = stack.pop()
        discarded = discarded or node.discarded
        contents = _contents(node, parent, nested)
        parent_id = span_id(parent.seed) if parent else b""
        planned.append(_Planned(node, parent_id, nested, discarded, contents))
        inside = nested or node.kind == "TOOL"
        stack.extend((child, node, inside, discarded) for child in reversed(node.children))
    return planned


def _contents(node: Node, parent: Node | None, nested: bool) -> list[_Content]:
    """The attributes a size limit applies to. The floors are what earlier releases sent, so a
    trial that fit the request limit then still fits."""
    floor = TOOL_FLOOR if node.kind == "TOOL" else MODEL_FLOOR
    is_turn = node.kind == "AGENT" and parent is not None and parent.kind == "AGENT"
    if node.kind == "CHAIN" or (is_turn and "harbor.step_index" not in node.attrs):
        floor = 0
    output, output_floor = node.output, floor
    if node.kind == "LLM" and not output:
        tools = [c for c in node.children if c.kind == "TOOL"]
        if tools:
            output = _tool_calls_text(tools)
            output_floor = 0 if nested else floor
    contents = []
    if node.input is not None:
        contents.append(_Content("input.value", node.input, floor))
    if output is not None:
        contents.append(_Content("output.value", output, output_floor))
    for key, text in node.text_attrs.items():
        if key.startswith("llm.tools."):
            attr_floor = TOOL_FLOOR
        elif key == "llm.reasoning":
            attr_floor = MODEL_FLOOR
        else:
            attr_floor = 0
        contents.append(_Content(key, text, attr_floor))
    return contents


def _tool_calls_text(tools: list[Node]) -> str:
    items = []
    for tool in tools:
        text = tool.input or ""
        try:
            arguments = json.loads(text) if text[:1] in ("{", "[") else text
        except ValueError:
            arguments = text
        items.append({"tool": tool.name, "arguments": arguments})
    return json.dumps(items, ensure_ascii=False)


def _cap_repeated_history(contexts: list[Context], full: InputWriter) -> tuple[Level, InputWriter]:
    """The largest history level that holds a trial's repeated history under the cap.

    Repeated history is all model inputs minus one copy of each conversation. The first input of a
    conversation is that copy and stays whole, because the system prompt is on no other span. The
    cap is soft: pinned messages can keep a trial over it at the smallest level, which is then used.
    """
    conversations: dict[int, int] = {}  # by message list
    owners: dict[int, int] = {}  # by message: a list that shares one continues that conversation
    first: dict[int, Context] = {}
    for context in contexts:
        if (key := id(context.messages)) in conversations:
            continue
        own = [id(m) for m in context.messages if not m.pinned]
        conversation = next((owners[m] for m in own if m in owners), key)
        conversations[key] = conversation
        first.setdefault(conversation, context)
        for m in own:
            owners.setdefault(m, conversation)
    whole = {id(context) for context in first.values()}

    def repeated(writer: InputWriter) -> int:
        total, largest = 0, dict.fromkeys(first, 0)
        for context in contexts:
            length, conversation = writer.size(context), conversations[id(context.messages)]
            total += length
            largest[conversation] = max(largest[conversation], length)
        return total - sum(largest.values())

    level, writer = Level(), full
    purpose = f"limit repeated history to {REPEATED_HISTORY_BYTES} bytes per trial"
    for cap in HISTORY_CAPS:
        if repeated(writer) <= REPEATED_HISTORY_BYTES:
            break
        level = Level(cap, purpose=purpose)
        writer = InputWriter(level, full, whole)
    return level, writer


def _levels(planned: list[_Planned]) -> Iterator[tuple[Level, InputWriter]]:
    """The levels that should fit, from complete to smallest. Sizes are added up before anything
    is built, because complete histories of a long run can take gigabytes."""

    def fits(level: Level, writer: InputWriter) -> bool:
        total = 0
        for p in planned:
            total += 300  # ids, times, names, usage
            for content in p.contents:
                cap = level.cap(content.floor)
                total += 40 + (content.size if cap is None else min(content.size, cap))
            if p.node.context:
                total += 40 + writer.size(p.node.context)
        return total <= TARGET_REQUEST_BYTES

    full = InputWriter(Level())
    contexts = [p.node.context for p in planned if p.node.context]
    capped, writer = _cap_repeated_history(contexts, full)
    if fits(capped, writer):
        yield capped, writer
    history_caps, purpose = HISTORY_CAPS, Level.purpose
    if capped.history:
        history_caps = [cap for cap in HISTORY_CAPS if cap <= capped.history]
        purpose += f" and to {capped.purpose}"
    # Shrink the history first: a message it loses is still complete on its own span.
    for content_cap in (None, *CONTENT_CAPS):
        smallest = Level(history_caps[-1], content_cap)
        if not fits(smallest, InputWriter(smallest, full)):
            continue
        for history_cap in history_caps:
            level = Level(history_cap, content_cap, purpose=purpose)
            writer = InputWriter(level, full)
            if fits(level, writer):
                yield level, writer
    for divisor in FLOORS:
        yield Level(floor=divisor), InputWriter(Level(floor=divisor))


def _span(planned: _Planned, trace_id: bytes, level: Level, writer: InputWriter) -> Span:
    node, usage = planned.node, planned.node.usage
    status = Status(code=Status.STATUS_CODE_OK)
    if node.error is not None:
        message = "" if level.floor and planned.nested else _clean(node.error)
        status = Status(code=Status.STATUS_CODE_ERROR, message=message)
    span = Span(
        trace_id=trace_id,
        span_id=span_id(node.seed),
        parent_span_id=planned.parent,
        name=_clean(node.name),
        kind=Span.SPAN_KIND_INTERNAL,
        start_time_unix_nano=node.start,
        end_time_unix_nano=node.end,
        status=status,
    )
    _add(span, KIND, node.kind)
    for key, value in node.attrs.items():
        _add(span, key, value)
    for key, value in (
        (TOK_PROMPT, usage.prompt),
        (TOK_COMPLETION, usage.completion),
        (TOK_TOTAL, usage.total),
        (TOK_CACHE, usage.cache_read),
        (TOK_CACHE_WRITE, usage.cache_write),
        (TOK_CACHE_WRITE_1H, usage.cache_write_1h),
        (TOK_REASONING, usage.reasoning),
        (COST, usage.cost),
    ):
        _add(span, key, value)
    if node.context is not None:
        _add(span, "input.value", writer.text(node.context))
    for content in planned.contents:
        cap = level.cap(content.floor)
        if cap != 0:
            text = content.text if cap is None else shorten_json(content.text, cap)
            _add(span, content.key, text)
    return span


def build_trace(trial: Trial) -> BuiltTrace:
    """Build one trial's OTLP trace so its Harbor cost is counted exactly once.

    Args:
        trial: the trial whose trajectory (or recorded usage) becomes the trace.

    Returns:
        The request, trace id, span count, cost total and cost case.
    """
    problem = "no trajectory"
    if trial.step_trajectories or trial.trajectory:
        try:
            root, warnings = _read(trial)
            built = _fit_request(trial, root, "none", warnings)
            too_large = built.request.ByteSize() > REQUEST_LIMIT_BYTES
            if not trial.trajectory_optional or not (too_large or built.span_count > MAX_SPANS):
                return built
            problem = f"trajectory is too large for one trace ({built.span_count} spans)"
        except Exception as exc:  # noqa: BLE001  the agent wrote it, it must not stop the job
            problem = f"trajectory could not be converted ({type(exc).__name__})"
    warning = f"{problem}: minimal trace carries the trial's recorded usage"
    return _fit_request(trial, _fallback(trial), "fallback", [warning])


def _fit_request(trial: Trial, root: Node, case: str, warnings: list[str]) -> BuiltTrace:
    """Build at the most complete level that fits. The size check, the upload and verify each
    build the trace, so the choice depends on the trial alone."""
    planned = _plan(root)
    for level, writer in _levels(planned):
        notes = [*warnings, level.warning] if level.warning else list(warnings)
        built = _build(trial, planned, level, writer, case, notes)
        # The floors may use the headroom up to the limit, or a trial that fit could be cut more.
        if built.request.ByteSize() <= (
            REQUEST_LIMIT_BYTES if level.floor else TARGET_REQUEST_BYTES
        ):
            break
    return built


def _set_aside_discarded(
    discarded: list[Span], spans: list[Span], trial_cost: float | None
) -> None:
    """Keep discarded branches out of the counted usage when the trial cost has no room for them.

    Agents differ in whether the recorded cost includes work they threw away. All branches are
    counted or none, so the result does not depend on their order.
    """
    total = sum(_get(s, COST) or 0.0 for s in spans)
    if trial_cost is None or total <= trial_cost + COST_TOLERANCE:
        return
    for s in discarded:
        for key in (*TOKEN_KEYS, TOK_CACHE_WRITE_1H, TOK_REASONING, COST):
            if (value := _remove(s, key)) is not None:
                _set(s, "harbor.discarded." + key.removeprefix("llm."), value)
        if _get(s, KIND) == "LLM":  # without zeros TraceRoot would estimate tokens and a price
            _set(s, TOK_PROMPT, 0)
            _set(s, TOK_COMPLETION, 0)
            _set(s, COST, 0.0)


def _build(
    trial: Trial,
    planned: list[_Planned],
    level: Level,
    writer: InputWriter,
    case: str,
    warnings: list[str],
) -> BuiltTrace:
    trace_id = bytes.fromhex(trace_id_hex(trial.uuid))
    spans = [_span(p, trace_id, level, writer) for p in planned]
    start_ns, end_ns = _ns(trial, "start"), _ns(trial, "end")
    for s in spans:  # deterministic times: Harbor's own, never import time
        if s.start_time_unix_nano == 0:
            s.start_time_unix_nano = start_ns
        s.end_time_unix_nano = max(s.end_time_unix_nano, s.start_time_unix_nano)
    children: dict[bytes, list[Span]] = {}
    for s in spans:
        if s.parent_span_id:
            children.setdefault(s.parent_span_id, []).append(s)
    roots = [s for s in spans if not s.parent_span_id]
    root = roots[0]
    own_usage = {s.span_id for s, p in zip(spans, planned, strict=True) if p.node.own_usage}
    # 1. Aggregates (agent, turn, subagent roots) that restate usage their LLM descendants
    #    already carry: keep the numbers as plain metadata and out of the usage attributes.
    uncounted_tokens = False
    for s in spans:
        if _get(s, KIND) == "LLM":
            continue
        other_runs = own_usage if s.span_id in own_usage else ()
        below = _descendants(s.span_id, children, other_runs)
        desc = [d for d in below if _get(d, KIND) == "LLM"]
        if _get(s, COST) is not None and any(_get(d, COST) is not None for d in desc):
            _set(s, "harbor.reported_cost_total", _remove(s, COST))
            _set(s, OP, "invoke_agent")
        if any(_get(s, k) is not None for k in TOKEN_KEYS) and any(
            _get(d, TOK_PROMPT) is not None or _get(d, TOK_COMPLETION) is not None for d in desc
        ):
            in_calls = sum(_get(d, TOK_PROMPT) or 0 for d in desc)
            uncounted_tokens |= (_get(s, TOK_PROMPT) or 0) > in_calls
            for k in TOKEN_KEYS:
                v = _remove(s, k)
                if v is not None:
                    _set(s, "harbor." + k.rsplit(".", 1)[-1] + "_total", v)
            # The worker ignores cost on invoke_agent spans too. Keep a wrapper's
            # reported cost when its model-call children supply only tokens.
            if _get(s, COST) is None:
                _set(s, OP, "invoke_agent")
    if uncounted_tokens:
        warnings.append(
            "reported total prompt tokens exceed what the model calls report; the difference is "
            "kept in harbor.* metadata only"
        )
    _set_aside_discarded(
        [s for s, p in zip(spans, planned, strict=True) if p.discarded], spans, trial.cost_usd
    )
    # Usage that only Harbor's result recorded goes on the root, as in the minimal trace.
    recorded = {
        TOK_PROMPT: trial.n_input_tokens,
        TOK_COMPLETION: trial.n_output_tokens,
        TOK_CACHE: trial.n_cache_tokens,
    }
    if from_result := (
        any(recorded.values()) and not any(_get(s, k) for s in spans for k in TOKEN_KEYS)
    ):
        for key, count in recorded.items():
            if count is not None:
                _set(root, key, count)
        if not _get(root, "llm.model_name"):  # TraceRoot ignores tokens without a model
            named = (_get(s, "llm.model_name") for s in spans)
            if model := trial.model or next(filter(None, named), None):
                _set(root, "llm.model_name", model)
        _remove(root, OP)  # sole token carrier: must not be treated as an aggregate
    # TraceRoot estimates tokens from the text of a model call that reports none. The input is
    # the whole conversation, so that would invent millions: send zeros instead.
    for s in spans:
        if _get(s, KIND) == "LLM" and _get(s, TOK_PROMPT) is _get(s, TOK_COMPLETION) is None:
            _add(s, TOK_PROMPT, 0)
            _add(s, TOK_COMPLETION, 0)
            if not level.floor:
                _add(s, "harbor.usage_reported", False)
    # 2. Make the trial's recorded cost appear exactly once.
    counted = [c for c in (_get(s, COST) for s in spans) if isinstance(c, (int, float))]
    s_total = float(sum(counted)) if counted else None
    t_total = trial.cost_usd
    if t_total is not None:
        if s_total is None:
            _set(root, COST, float(t_total))
            case = "fallback" if case == "fallback" else "A"
            _remove(root, OP)  # sole cost carrier: must not be treated as an aggregate
        elif abs(s_total - t_total) <= COST_TOLERANCE:
            has_breakdown = any(_get(x, KIND) == "LLM" and _get(x, COST) is not None for x in spans)
            if case != "fallback":
                case = "B" if has_breakdown else "A"
            if case == "A":
                _remove(root, OP)
        elif s_total < t_total:
            extra = Span(
                trace_id=root.trace_id,
                span_id=_sid(trial.uuid, "unattributed"),
                parent_span_id=root.span_id,
                name="unattributed usage",
                kind=Span.SPAN_KIND_INTERNAL,
                start_time_unix_nano=root.end_time_unix_nano,
                end_time_unix_nano=root.end_time_unix_nano,
                status=Status(code=Status.STATUS_CODE_OK),
            )
            _set(extra, KIND, "LLM")
            _set(extra, COST, float(t_total - s_total))
            spans.append(extra)
            case = "B-residual"
            warnings.append("step costs sum below the trial cost; residual added as one span")
        else:
            case = "B-conflict"
            warnings.append(
                f"cost_conflict: step costs {s_total!r} exceed the trial cost {t_total!r}"
            )
    else:
        case = "none" if case != "fallback" else "fallback"
    # Other spans carry the cost, so the recorded tokens must not add a list price to it.
    if from_result and s_total is not None and _get(root, COST) is None:
        _set(root, COST, 0.0)
    # The trial cost is the authority. An LLM span with no reported cost would otherwise get a
    # list price derived from its tokens on top of it, so pin those to an explicit zero.
    if t_total is not None:
        for s in spans:
            if _get(s, KIND) == "LLM" and _get(s, COST) is None:
                _set(s, COST, 0.0)
    # 3. Trace-level facts
    if (start_ns, end_ns) != (0, 0):  # the root spans Harbor's own trial window
        root.start_time_unix_nano = start_ns
        root.end_time_unix_nano = max(end_ns, start_ns)
    _set(root, "harbor.trial_uuid", trial.uuid)
    _set(root, "harbor.task_name", trial.task_name)
    root_meta: dict[str, Any] = {
        "trial_uuid": trial.uuid,
        "task_name": trial.task_name,
    }
    if trial.environment_type:
        _set(root, "harbor.environment.type", trial.environment_type)
        root_meta["environment_type"] = trial.environment_type
    if trial.mcp_servers:
        _set(root, "harbor.mcp_servers", ", ".join(trial.mcp_servers))
        root_meta["mcp_servers"] = list(trial.mcp_servers)
    for link_key, link_val in sorted(trial.external_links.items()):
        attr_key = link_key if "." in link_key else f"harbor.link.{link_key}"
        _set(root, attr_key, link_val)
        root_meta[link_key] = link_val
    if trial.rewards:
        root_meta["rewards"] = trial.rewards
    _set(root, "traceroot.span.metadata", json.dumps(root_meta, ensure_ascii=False))
    without_phases = len(spans)
    spans = _with_lifecycle_spans(spans, root, trial)
    # With phase spans the root has always been sent as OK. Changing that is a separate fix.
    if trial.exceptions and len(spans) == without_phases:
        root.status.code = Status.STATUS_CODE_ERROR
        root.status.message = ", ".join(trial.exception_types)[:500]
    final = [c for c in (_get(s, COST) for s in spans) if isinstance(c, (int, float))]
    resource = Resource()
    resource.attributes.add(key="service.name").value.string_value = "harbor"
    scope = ScopeSpans(scope=InstrumentationScope(name="traceroot-harbor"), spans=spans)
    request = ExportTraceServiceRequest(
        resource_spans=[ResourceSpans(resource=resource, scope_spans=[scope])]
    )
    return BuiltTrace(
        request,
        trace_id_hex(trial.uuid),
        len(spans),
        float(sum(final)) if final else None,
        case,
        warnings,
    )
