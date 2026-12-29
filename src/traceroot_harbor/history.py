"""The conversation each model call saw, as trajectory readers build it up."""

from __future__ import annotations

from collections.abc import Collection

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
