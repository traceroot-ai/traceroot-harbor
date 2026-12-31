"""Read values from files that agents write. A missing or wrong-typed value reads as absent."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

from .history import strip_media

_MAX_COUNT = 2**63 - 1  # the largest integer a span attribute holds
_ERROR_PREFIXES = (
    "Error executing tool",
    "Error:",
    "ECONNRESET",
    "ETIMEDOUT",
    "ECONNREFUSED",
    "Traceback (most recent call last)",
)


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def as_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def as_number(value: Any) -> Any:
    """A finite number with its recorded type, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def as_count(value: Any) -> int | None:
    number = as_number(value)
    return int(number) if number is not None and 0 <= number <= _MAX_COUNT else None


def parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def json_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def tool_arguments(call: dict[str, Any]) -> Any:
    """The arguments of a tool call without inline media bytes."""
    arguments = call.get("arguments", {})
    if arguments is None or isinstance(arguments, str):
        return strip_media(arguments or "")
    text = json_text(arguments)
    stripped = strip_media(text)
    return arguments if stripped == text else json.loads(stripped)


def tool_error(output: str, failed: bool = False) -> str | None:
    """The error message of a tool call, None when it worked.

    Files that do not record the outcome leave only the output. Only its start counts: a marker
    deep inside a long log is usually quoted text.
    """
    raw = output.encode("utf-8", "replace")
    if len(raw) > 2048:  # the same bytes as before full content, so imported statuses hold
        output = raw[:2034].decode("utf-8", "ignore")
    lines = output.strip().splitlines()
    if failed:
        return (lines or ["tool error"])[0][:300]
    marked = "[error] tool reported failure" in output.lower()
    if marked or output.lstrip().startswith(_ERROR_PREFIXES):
        return lines[0][:300]
    return None
