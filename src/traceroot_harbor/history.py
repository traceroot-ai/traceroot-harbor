"""The conversation each model call saw, and its JSON text within a size limit.

Trajectory readers write to ``History``. The span builder reads through ``InputWriter``.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from .nodes import Context, Message


class History:
    """One conversation as it grows. Take ``context()`` before adding the call's own reply."""

    def __init__(self) -> None:
        self._messages: list[Message] = []
        self._turn: list[Message] = []
        self._prompt: list[Message] = []  # the leading system messages
        self._started = False
        self._seen_user = False

    def add(self, message: Message, *, in_turn: bool = True) -> Message:
        """Append a message. Leading system messages are pinned as the system prompt.

        Args:
            message: the next message, in recorded order.
            in_turn: False for text copied or injected from outside this conversation.

        Returns:
            The same message, to name it in a later ``compact``.
        """
        if message.role != "system":
            self._started = True
        elif not self._started:
            message.pinned = True
            self._prompt.append(message)
        self._messages.append(message)
        if in_turn and message.role in ("user", "system"):
            if message.role == "user":
                if self._seen_user:
                    self._turn = []
                self._seen_user = True
            self._turn.append(message)
        return message

    def note(self, text: str) -> Message:
        """Say something about the history that no participant said."""
        return self.add(Message("note", text))

    def compact(self, summary: str, dropped: Collection[Message] | None = None) -> Message | None:
        """Put a summary in place of messages. Contexts already taken do not change.

        Args:
            summary: the text that replaces them. Empty drops them without a summary.
            dropped: messages this history returned. None means all but the system prompt.

        Returns:
            The pinned summary message, or None without a summary.
        """
        self._started = True
        if dropped is None:
            kept, at = list(self._prompt), len(self._prompt)
        else:
            gone = {id(m) for m in dropped}
            kept = [m for m in self._messages if id(m) not in gone]
            first = next((i for i, m in enumerate(self._messages) if id(m) in gone), None)
            at = len(kept) if first is None else first
        message = Message("system", summary, pinned=True) if summary else None
        if message:
            kept.insert(at, message)
        self._messages = kept
        return message

    def context(self) -> Context:
        """What a model call made now would see."""
        return Context(self._messages, len(self._messages), self._turn, len(self._turn))


# Bytes of one content that are always sent. Earlier releases cut at 10,240 and 2,048, up to 3
# bytes less at a character boundary. Never sending more keeps every trial that fit fitting.
MODEL_FLOOR = 10_237
TOOL_FLOOR = 2_045
_MIN_STRING = 64
_NOTE_ROOM = 160  # bytes reserved for the note that counts left-out messages
_PINNED_FLOOR = 16_384  # the history cap never cuts a system prompt or summary below this


@dataclass(frozen=True)
class Level:
    """How much of a trace is sent. None means everything."""

    history: int | None = None  # bytes of history per model call
    content: int | None = None  # bytes of one message, tool result or other content
    floor: int = 0  # 0 for a larger level, else what the floors are divided by
    purpose: str = "fit the upload limit"  # why anything is left out

    def cap(self, floor: int) -> int | None:
        """The byte limit of a content attribute with this floor."""
        if self.floor:
            return floor // self.floor
        return None if self.content is None else max(self.content, floor)

    @property
    def warning(self) -> str | None:
        if self.floor:
            return (
                "trace shortened to its smallest form to fit the upload limit: model inputs hold "
                "only the current turn's user and system messages, model content is cut at "
                f"{self.cap(MODEL_FLOOR)} bytes and tool content at {self.cap(TOOL_FLOOR)}"
            )
        parts = []
        if self.history is not None:
            parts.append(f"model inputs keep the newest {self.history} bytes of history")
        if self.content is not None:
            parts.append(f"single contents over {self.content} bytes are cut in the middle")
        return f"trace shortened to {self.purpose}: " + ", ".join(parts) if parts else None


HISTORY_CAPS = [2**n for n in range(22, 9, -1)]  # 4 MiB down to 1 KiB
CONTENT_CAPS = [2**n for n in range(23, 11, -1)]  # 8 MiB down to 4 KiB
# Smaller floors are only for a trace that would otherwise be refused and stop the whole job.
FLOORS = [2**n for n in range(6)]


def size(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8", "replace"))


# Only media that cannot be anything else: a data URI, or a long base64 value under the "data"
# or "base64" key of an image block. Agents also save such blocks as JSON text, with quotes escaped once or more.
# Every repeat is possessive and ends at a character it cannot match, so matching is linear.
_DATA_URI = re.compile(
    r"data:([\w.+-]++/[\w.+-]++)(?:;[\w.+-]++=[\w.+-]++)*+;base64,([\w+/=-]++)", re.ASCII
)
_DATA_VALUE = re.compile(
    r'("(?:data|base64)\\*+"\s*+:\s*+\\*+")([\w+/=-]{1024,}+)(?=\\*+")', re.ASCII
)


def strip_media(text: str) -> str:
    """Replace inline media bytes with a placeholder. JSON text stays valid JSON."""
    if "base64," in text:
        text = _DATA_URI.sub(lambda m: f"[{m[1]}: {len(m[2])} base64 characters left out]", text)
    return _DATA_VALUE.sub(lambda m: f"{m[1]}[{len(m[2])} base64 characters left out]", text)


def shorten(text: str, cap: int) -> str:
    """Keep the start and the end of a text, with a marker between, in at most ``cap`` bytes."""
    if size(text) <= cap:
        return text
    raw = text.encode("utf-8", "replace")
    marker = f"\n...[shortened from {len(raw)} bytes]...\n"
    keep = max(0, cap - len(marker))
    head, tail = raw[: keep - keep // 2], raw[len(raw) - keep // 2 :]
    return (head.decode("utf-8", "ignore") + marker + tail.decode("utf-8", "ignore"))[:cap]


def shorten_json(text: str, cap: int) -> str:
    """Like ``shorten``, but JSON objects and arrays stay valid JSON: only strings are cut."""
    if size(text) <= cap:
        return text
    try:
        if text[:1] in ("{", "["):
            return _fit(json.loads(text), cap, text)
    except (ValueError, RecursionError):
        pass
    return shorten(text, cap)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _fit(value: Any, cap: int, original: str | None = None) -> str:
    """JSON text of ``value`` in at most ``cap`` bytes, with long strings cut."""
    strings: list[str] = []
    if _smallest_size(value, cap, strings) <= cap:
        text = _dump(value)
        total = size(text)
        # Pick the limit by arithmetic, so that a large value is not cut again for every limit.
        lengths = [(size(s), size(_dump(s))) for s in strings] if total > cap else []
        limit = cap
        while total > cap and limit >= _MIN_STRING:
            saved = sum(dumped - limit * dumped // raw for raw, dumped in lengths if raw > limit)
            if total - saved <= cap:
                text = _dump(_shorten_strings(value, limit))
                if size(text) <= cap:
                    return text
            limit //= 2
        if total <= cap:
            return text
    # Many small entries cannot shrink by their strings. Send them as one cut string.
    text = _dump(value) if original is None else original
    limit = cap
    while size(cut := _dump(shorten(text, limit))) > cap and limit >= _MIN_STRING:
        limit //= 2
    return cut


def _smallest_size(value: Any, cap: int, strings: list[str]) -> int:
    """About the bytes left when every string is cut to the minimum. Stops once over ``cap``,
    so a value of many small entries is recognized early. Collects the strings worth cutting."""
    total = 0
    stack = [value]
    while stack and total <= cap:
        item = stack.pop()
        if isinstance(item, str):
            total += min(len(item), _MIN_STRING) + 2
            if len(item) > _MIN_STRING // 4:  # may be longer in bytes
                strings.append(item)
        elif isinstance(item, list):
            total += 2 * max(1, len(item))
            stack.extend(item)
        elif isinstance(item, dict):
            total += sum(len(k) + 6 for k in item) or 2
            stack.extend(item.values())
        else:
            total += len(repr(item))
    return total


def _shorten_strings(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return shorten(value, limit)
    if isinstance(value, list):
        return [_shorten_strings(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _shorten_strings(v, limit) for k, v in value.items()}
    return value


def _message_text(message: Message, cap: int | None) -> str:
    content, calls = message.content, message.tool_calls
    if cap is not None:
        content = shorten(content, cap)
        if calls and size(_dump(calls)) > cap:
            each = max(cap // len(calls), _MIN_STRING * 2)
            calls = [{**c, "arguments": json.loads(_fit(c["arguments"], each))} for c in calls]
    entry: dict[str, Any] = {"role": message.role}
    if message.tool_call_id is not None:
        entry["tool_call_id"] = message.tool_call_id
    if message.name is not None:
        entry["name"] = message.name
    entry["content"] = content
    if calls:
        entry["tool_calls"] = calls
    return _dump(entry)


@dataclass
class _Lines:
    """One message list, serialized. ``ends[i]`` is the size of the first ``i`` messages."""

    texts: list[str]
    ends: list[int]
    pinned_ends: list[int]
    pinned: list[int]


class InputWriter:
    """Model inputs at one level. Every message is serialized once, a call joins a slice."""

    def __init__(
        self, level: Level, full: InputWriter | None = None, whole: Collection[int] = ()
    ) -> None:
        self._level = level
        self._full = full  # reuses the text of messages that need no cut
        self._whole = whole  # ids of contexts that this level does not shorten
        self._texts: dict[int, tuple[str, int]] = {}
        self._lists: dict[int, _Lines] = {}
        self._turns: dict[tuple[int, int], str] = {}

    def size(self, context: Context) -> int:
        """The exact size of ``text(context)``, or slightly more when messages are left out."""
        if self._full and id(context) in self._whole:
            return self._full.size(context)
        if self._level.floor:
            return size(self._turn_text(context))
        lines, cut = self._lines(context), self._cut(context)
        kept = lines.ends[context.length] - lines.ends[cut] + lines.pinned_ends[cut]
        return kept + (_NOTE_ROOM if cut else 0) + 2

    def text(self, context: Context) -> str:
        """The JSON array of messages the call saw. Pinned and newest messages are kept."""
        if self._full and id(context) in self._whole:
            return self._full.text(context)
        if self._level.floor:
            return self._turn_text(context)
        lines, cut = self._lines(context), self._cut(context)
        kept = [lines.texts[i] for i in lines.pinned if i < cut]
        if left_out := cut - len(kept):
            note = f"{left_out} earlier messages left out to {self._level.purpose}"
            kept.append(_dump({"role": "note", "content": note}))
        return "[" + ", ".join(kept + lines.texts[cut : context.length]) + "]"

    def _cut(self, context: Context) -> int:
        """The first message of the newest run that is kept whole."""
        lines, end, cap = self._lines(context), context.length, self._level.history
        if cap is None or lines.ends[end] <= cap:
            return 0
        # Pinned messages do not count against the cap, or a long system prompt would use it up.
        return min(bisect_left(lines.ends, lines.ends[end] - cap), end - 1)

    def _lines(self, context: Context) -> _Lines:
        lines = self._lists.get(id(context.messages))
        if lines is None:
            lines = self._lists[id(context.messages)] = _Lines([], [0], [0], [])
            for i, message in enumerate(context.messages):
                text, length = self._message(message)
                lines.texts.append(text)
                lines.ends.append(lines.ends[-1] + length)
                lines.pinned_ends.append(lines.pinned_ends[-1] + (length if message.pinned else 0))
                if message.pinned:
                    lines.pinned.append(i)
        return lines

    def _message(self, message: Message) -> tuple[str, int]:
        known = self._texts.get(id(message))
        if known is None:
            cap = self._level.content
            if (history := self._level.history) is not None:
                # One message must not use up the whole cap. Most are complete on their own span.
                share = max(history, _PINNED_FLOOR) if message.pinned else history // 2
                cap = min(share, cap or share)
            known = self._full._message(message) if self._full else None
            if known is None or (cap is not None and known[1] > cap):
                text = _message_text(message, cap)
                known = text, size(text) + 2  # 2 for the separator
            self._texts[id(message)] = known
        return known

    def _turn_text(self, context: Context) -> str:
        key = id(context.turn), context.turn_length
        if key not in self._turns:
            cap = MODEL_FLOOR // self._level.floor
            self._turns[key] = self._fit_turn(context.turn[: context.turn_length], cap)
        return self._turns[key]

    @staticmethod
    def _fit_turn(turn: list[Message], cap: int) -> str:
        """The turn's first message and the newest others, in at most ``cap`` bytes."""
        newest = 256  # more messages than that never fit
        while newest > 1:
            if len(turn) > newest:
                turn = turn[:1] + turn[1 - newest :]
            text = _fit([{"role": m.role, "content": m.content} for m in turn], cap)
            if text.startswith("["):
                return text
            newest //= 2
        return "[]"
