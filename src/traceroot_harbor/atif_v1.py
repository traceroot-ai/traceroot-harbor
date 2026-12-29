"""Read a Harbor ATIF v1 trajectory into the neutral trace tree.

Span ids, names and times are a contract with traces that are already imported: a changed seed
would leave stale spans behind and count usage twice. Agents under test write these files, so a
null or wrong-typed field reads as absent.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import Any

from .history import History, shorten, strip_media
from .ids import trace_id_hex
from .jobdir import parse_time
from .nodes import Message, Node, Usage, span_id

_MAX_COUNT = 2**63 - 1  # the largest integer a span attribute holds
_TOOL_STEP_NS = 1_000_000  # v1 has no tool times, so calls are spaced 1 ms apart
_REASONING_PREVIEW_BYTES = 1024
_UNLINKED = "harbor.unlinked_tool_output"
_ERROR_PREFIXES = (
    "Error executing tool",
    "Error:",
    "ECONNRESET",
    "ETIMEDOUT",
    "ECONNREFUSED",
    "Traceback (most recent call last)",
)


def read_trajectory(trajectory: dict[str, Any], seed: str) -> tuple[Node, int]:
    """Turn one trajectory, and the subagents its tool results reference, into a tree.

    Args:
        trajectory: the parsed trajectory. It is not modified.
        seed: the trial uuid, plus the step index for a multi-step trial.

    Returns:
        The agent node, and how many recorded subagent trajectories nothing references.
    """
    reader = _Reader(trajectory, seed)
    return reader.read(), reader.unreferenced


class _Reader:
    def __init__(self, trajectory: dict[str, Any], seed: str) -> None:
        self._trajectory = trajectory
        self._seed = seed
        self._base = trace_id_hex(seed)
        if trajectory_id := trajectory.get("trajectory_id"):
            self._base += f":{trajectory_id}"
        self._agent = _dict(trajectory.get("agent"))
        self._model = _str(self._agent.get("model_name"))
        self._steps = _dicts(trajectory.get("steps"))
        # When every step is marked as copied, the mark says nothing: read them all.
        self._active = [s for s in self._steps if not s.get("is_copied_context")] or self._steps
        self._call_ids = {_str(c.get("tool_call_id")) for s in self._active for c in _calls(s)}
        self._call_ids.discard("")
        # The last result wins when an agent reuses a call id. Subagent span ids depend on it.
        self._results = {_call_id(r): r for s in self._active for r in _results(s) if _call_id(r)}
        subagents = _dicts(trajectory.get("subagent_trajectories"))
        self._subagents = {i: s for s in subagents if (i := _str(s.get("trajectory_id")))}
        self._referenced: set[str] = set()
        self.unreferenced = len(subagents)
        self._history = History()
        self._call_names: dict[str, str] = {}

    def read(self) -> Node:
        times = [_time(s) for s in self._active] or [0]
        root = self._root(times)
        many_turns = sum(s.get("source") == "user" for s in self._active) > 1
        active = {id(s) for s in self._active}
        turn, seen_user, index = root, False, -1
        for step in self._steps:
            if id(step) not in active:
                self._remember(step, in_turn=False)
                continue
            index += 1  # part of every seed, so it counts active steps only
            source, text = step.get("source"), _text(step.get("message"))
            if many_turns and (turn is root or (source == "user" and seen_user)):
                turn.end = times[index] if turn is not root else turn.end
                n = len(root.children)
                turn = self._node("AGENT", f"turn:{n}", f"turn-{n}", times[index], times[-1])
                root.children.append(turn)
            if source == "user":
                if not seen_user:
                    root.input = text
                if turn is not root:
                    turn.input = text
                seen_user = True
            elif source == "agent":
                root.output = turn.output = text
                end = times[min(index + 1, len(times) - 1)]
                self._agent_step(turn, step, index, times[index], end)
            elif marker := _marker(step):
                node = self._node(
                    "CHAIN", f"chain:{index}", "context-management", times[index], times[index]
                )
                node.attrs["context_management.action"] = str(marker)
                node.output = _results_text(step) or text
                turn.children.append(node)
            self._remember(step)
        self.unreferenced -= len(self._referenced)
        return root

    def _node(self, kind: Any, suffix: str, name: str, start: int, end: int) -> Node:
        return Node(kind, f"{self._base}:{suffix}", name, start, end)

    def _root(self, times: list[int]) -> Node:
        agent, trajectory = self._agent, self._trajectory
        root = self._node("AGENT", "root", _str(agent.get("name")) or "agent", times[0], times[-1])
        root.input = root.output = ""
        root.attrs = {
            "agent.name": agent.get("name"),
            "agent.version": agent.get("version"),
            "session.id": trajectory.get("session_id"),
            "trajectory.id": trajectory.get("trajectory_id"),
            "atif.schema_version": trajectory.get("schema_version"),
            "llm.model_name": self._model or None,
        }
        tools = agent.get("tool_definitions")
        for i, tool in enumerate(tools if isinstance(tools, list) else []):
            root.text_attrs[f"llm.tools.{i}.tool.json_schema"] = _json_text(tool)
        metrics = _dict(trajectory.get("final_metrics"))
        prompt = _count(metrics.get("total_prompt_tokens"))
        completion = _count(metrics.get("total_completion_tokens"))
        known = [n for n in (prompt, completion) if n is not None]
        root.usage = Usage(
            prompt=prompt,
            completion=completion,
            total=sum(known) if known else None,
            cost=_number(metrics.get("total_cost_usd")),
        )
        return root

    def _agent_step(self, turn: Node, step: dict[str, Any], index: int, ts: int, end: int) -> None:
        parent = turn
        calls = step.get("llm_call_count")
        if calls != 0:  # 0 marks tools that ran without a model call
            model = _str(step.get("model_name")) or self._model
            parent = self._node("LLM", f"llm:{index}", model or "llm", ts, end)
            parent.context = self._history.context()
            parent.output = _text(step.get("message"))
            parent.usage = _step_usage(step)
            parent.attrs = {
                "llm.model_name": model or None,
                "llm.stop_reason": _str(_dict(step.get("extra")).get("stop_reason")) or None,
                "metadata.aggregated_llm_calls": calls if (_count(calls) or 0) > 1 else None,
            }
            reasoning = step.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                # Nothing reads either key by name, both end up in the span's metadata. One
                # carries the complete text, the older key keeps a preview.
                parent.text_attrs["llm.reasoning"] = reasoning
                parent.text_attrs["metadata.reasoning_content"] = shorten(
                    reasoning, _REASONING_PREVIEW_BYTES
                )
            turn.children.append(parent)
        tools: list[Node] = []
        own = {_call_id(r): r for r in _results(step)}
        for i, call in enumerate(_calls(step)):
            call_id = _str(call.get("tool_call_id"))
            linked = self._results.get(call_id, {})
            result = own.get(call_id, linked) if call_id else {}
            start = ts + (i + 1) * _TOOL_STEP_NS
            tool = self._node("TOOL", f"tool:{index}:{i}", _tool_name(call), start, start)
            tool.attrs["tool.name"] = tool.name
            tool.input = _json_text(_arguments(call))
            tool.output = _text(result.get("content"))
            tool.error = _tool_error(result)
            tools.append(tool)
            refs = linked.get("subagent_trajectory_ref")
            for n, ref in enumerate(refs if isinstance(refs, list) else [refs]):
                ref_id = _str(_dict(ref).get("trajectory_id"))
                if ref_id in self._subagents:
                    seed = f"{self._seed}:subagent:{span_id(tool.seed).hex()}:{n}:{ref_id}"
                    reader = _Reader(self._subagents[ref_id], seed)
                    tool.children.append(reader.read())
                    self._referenced.add(ref_id)
                    self.unreferenced += reader.unreferenced
        parent.children.extend(tools)
        unlinked = _join(r for r in _results(step) if _call_id(r) not in self._call_ids)
        if unlinked:
            # Without a model call the first tool is closest, else the run or turn itself.
            holder = tools[0] if tools and parent is turn else parent
            earlier = holder.text_attrs.get(_UNLINKED)
            holder.text_attrs[_UNLINKED] = f"{earlier}\n\n{unlinked}" if earlier else unlinked

    def _remember(self, step: dict[str, Any], in_turn: bool = True) -> None:
        """Add what later model calls see of this step."""
        source, text = step.get("source"), _text(step.get("message"))
        if marker := _marker(step):
            summary = _results_text(step)
            boundary = _dict(marker).get("boundary")
            if boundary == "replace":
                # The spec drops the system prompt here too. Agents send it with every call.
                # Results without text only point to a subagent. The model did not see the
                # marker's own message then. Without results, the message is the summary.
                summary = summary or ("" if _results(step) else text)
                self._history.compact(summary)
                if not summary:
                    self._history.note(
                        "earlier messages were replaced by a compaction. The summary follows in "
                        "the next message or was not recorded"
                    )
            elif boundary == "truncate":  # v1 does not say which steps were trimmed
                self._history.note("an unknown part of the earlier context was trimmed here")
            else:
                if boundary != "append":
                    self._history.note(f"unknown context change: {_json_text(marker)}")
                if summary or text:
                    self._history.add(
                        Message("system", summary or text), in_turn=in_turn and not summary
                    )
            return
        calls = [
            {
                "id": _str(c.get("tool_call_id")),
                "name": _tool_name(c),
                "arguments": _arguments(c),
            }
            for c in _calls(step)
            if source == "agent"
        ]
        # An empty user message still starts a turn.
        if source == "user" or (source in ("system", "agent") and (text or calls)):
            role = "assistant" if source == "agent" else source
            self._history.add(Message(role, text, calls), in_turn=in_turn)
        self._call_names.update((c["id"], c["name"]) for c in calls)
        for result in _results(step):
            call_id, content = _call_id(result), _text(result.get("content"))
            if content or call_id:
                self._history.add(
                    Message(
                        "tool",
                        content,
                        tool_call_id=call_id or None,
                        name=self._call_names.get(call_id),
                    )
                )


def _step_usage(step: dict[str, Any]) -> Usage:
    metrics = _dict(step.get("metrics"))
    extra = _dict(metrics.get("extra"))
    details = _dict(extra.get("output_tokens_details"))
    return Usage(
        prompt=_count(metrics.get("prompt_tokens")),
        completion=_count(metrics.get("completion_tokens")),
        cache_read=_count(metrics.get("cached_tokens")),
        cache_write=_count(extra.get("cache_creation_input_tokens")),
        cache_write_1h=_count(_dict(extra.get("cache_creation")).get("ephemeral_1h_input_tokens"))
        or None,
        reasoning=_count(details.get("thinking_tokens"))
        or _count(details.get("reasoning_tokens"))
        or None,
        cost=_number(metrics.get("cost_usd")),
    )


def _tool_error(result: dict[str, Any]) -> str | None:
    """v1 has no error field for tools, so read the usual flags and the start of the output.

    Only the start counts: a marker deep inside a long log is usually quoted text.
    """
    text = _text(result.get("content"))
    raw = text.encode("utf-8", "replace")
    if len(raw) > 2048:  # the same bytes as before full content, so imported statuses hold
        text = raw[:2034].decode("utf-8", "ignore")
    lines = text.strip().splitlines()
    if result.get("is_error") is True or _dict(result.get("extra")).get("is_error") is True:
        return (lines or ["tool error"])[0][:300]
    if "[error] tool reported failure" in text.lower() or text.lstrip().startswith(_ERROR_PREFIXES):
        return lines[0][:300]
    return None


def _marker(step: dict[str, Any]) -> Any:
    """The context_management entry of a system step, if it has one."""
    if step.get("source") != "system":
        return None
    return _dict(step.get("extra")).get("context_management")


def _calls(step: dict[str, Any]) -> list[dict[str, Any]]:
    return _dicts(step.get("tool_calls"))


def _tool_name(call: dict[str, Any]) -> str:
    return _str(call.get("function_name")) or "unknown_tool"


def _arguments(call: dict[str, Any]) -> Any:
    arguments = call.get("arguments", {})
    if arguments is None or isinstance(arguments, str):
        return strip_media(arguments or "")
    text = _json_text(arguments)
    stripped = strip_media(text)
    return arguments if stripped == text else json.loads(stripped)


def _results(step: dict[str, Any]) -> list[dict[str, Any]]:
    return _dicts(_dict(step.get("observation")).get("results"))


def _call_id(result: dict[str, Any]) -> str:
    return _str(result.get("source_call_id"))


def _join(results: Iterable[dict[str, Any]]) -> str:
    return "\n\n".join(filter(None, (_text(r.get("content")) for r in results)))


def _results_text(step: dict[str, Any]) -> str:
    return _join(_results(step))


def _text(content: Any) -> str:
    """A message or tool result as plain text. Media becomes a placeholder, never its bytes."""
    if content is None:
        return ""
    if not isinstance(content, list):
        return strip_media(_json_text(content))
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            kind = _str(part.get("type")) or "text"
            source = _dict(part.get("source"))
            if kind == "text" or (not source and isinstance(part.get("text"), str)):
                parts.append(_str(part.get("text")))
                continue
            where = _str(source.get("path")) or _str(source.get("url")) or "unknown"
            parts.append(f"[{kind}: {'inline data' if where.startswith('data:') else where}]")
    return strip_media("".join(parts))


def _json_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _time(step: dict[str, Any]) -> int:
    parsed = parse_time(step.get("timestamp"))
    return max(0, int(parsed.timestamp() * 1_000_000_000)) if parsed else 0


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _number(value: Any) -> Any:
    """A finite number with its recorded type, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _count(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and 0 <= number <= _MAX_COUNT else None
