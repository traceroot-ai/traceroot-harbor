"""The neutral trace tree between trajectory readers and the span builder.

A reader turns one trajectory format into nodes. The builder turns nodes into spans and is the
only place that applies size limits, so nodes always hold the complete recorded content.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

Kind = Literal["AGENT", "LLM", "TOOL", "CHAIN"]


@dataclass
class Message:
    """One entry of a model call's input. Shared between calls, never copied."""

    role: str  # system | user | assistant | tool | note
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {"id", "name", "arguments"}
    tool_call_id: str | None = None
    name: str | None = None
    pinned: bool = False  # the system prompt and the latest compaction summary survive shrinking


@dataclass(frozen=True)
class Context:
    """The first ``length`` messages of an append-only list.

    A compaction starts a new list, so the contexts of earlier calls stay valid.
    ``turn`` holds the current turn's user and system messages, the only input that is left
    when a trace is cut down to its smallest form.
    """

    messages: list[Message]
    length: int
    turn: list[Message] = field(default_factory=list)
    turn_length: int = 0


@dataclass
class Usage:
    """Reported usage. ``None`` means the trajectory did not report it."""

    prompt: int | None = None
    completion: int | None = None
    total: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    cache_write_1h: int | None = None
    reasoning: int | None = None
    cost: float | None = None


@dataclass
class Node:
    kind: Kind
    seed: str  # the span id is sha256(seed)[:8]
    name: str
    start: int = 0  # nanoseconds, 0 when unknown
    end: int = 0
    input: str | None = None  # model calls use ``context`` instead
    context: Context | None = None
    output: str | None = None
    error: str | None = None  # status message, None when the node succeeded
    usage: Usage = field(default_factory=Usage)
    attrs: dict[str, Any] = field(default_factory=dict)
    text_attrs: dict[str, str] = field(default_factory=dict)  # content the size limit applies to
    children: list[Node] = field(default_factory=list)
    own_usage: bool = False  # ``usage`` leaves out the runs below, which report their own
    discarded: bool = False  # a branch the agent threw away. Applies to everything below it


def span_id(seed: str) -> bytes:
    return hashlib.sha256(seed.encode()).digest()[:8]
