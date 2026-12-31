"""Read a Harbor ATIF v2 trajectory file.

One NDJSON file holds several trajectories: the main run, its subagents, and branches the agent
threw away. The agent under test writes the file, so nothing in it is trusted: sizes are bounded,
a bad line or field reads as absent, and a uri or path found in it is never opened.
"""

from __future__ import annotations

import json
import os
import stat
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fields import as_dict, as_dicts, as_str

FILE_NAME = "trajectory.atif.jsonl"
EVENTS_FILE_NAME = "trajectory.atif-e.jsonl"
MAX_LINE_BYTES = 16 * 1024 * 1024  # the longest line the spec requires readers to accept
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_RECORDS = 50_000  # trajectories, steps and actions, about one span each
MAX_RUN_DEPTH = 16  # nesting below this depth moves up, so no walk over the tree is deep


@dataclass
class Run:
    """One trajectory record with its steps, in file order."""

    id: str
    session_id: str = ""
    record: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    parent: str | None = None  # None when the file does not hold the parent


@dataclass
class Document:
    schema_version: str
    runs: list[Run]  # parents come before their children

    def extends(self, earlier: Document) -> bool:
        """Whether this file is a later snapshot of the same session."""
        now = {run.id: run.steps for run in self.runs}
        try:
            return all(now.get(r.id, [])[: len(r.steps)] == r.steps for r in earlier.runs)
        except RecursionError:  # equal up to that depth. Reading both could count the usage twice.
            return True


def read_document(agent_dir: Path, warnings: list[str]) -> Document | None:
    """Read an agent directory's v2 trajectory file. Every problem becomes a warning.

    Args:
        agent_dir: the trial's or step's agent log directory.
        warnings: receives what was skipped and why.

    Returns:
        The document, or None when there is no file with at least one step.
    """
    path = agent_dir / FILE_NAME
    if not os.path.lexists(path):
        if os.path.lexists(agent_dir / EVENTS_FILE_NAME):
            warnings.append(
                f"only the event stream {EVENTS_FILE_NAME} was recorded; it is not imported"
            )
        return None
    try:
        document, problems = _parse(_records(path))
    except (OSError, ValueError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) else exc
        warnings.append(f"{FILE_NAME} was not imported: {reason}")
        return None
    warnings.extend(f"{FILE_NAME}: {n} {problem}" for problem, n in problems.items())
    return document


def _records(path: Path) -> Iterator[dict[str, Any] | None]:
    """Yield each line's record, or None for a line that cannot be read."""
    # The agent controls this directory: refuse links, and never block on a pipe.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("it is a symbolic link")
    with os.fdopen(os.open(path, flags), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("it is not a regular file")
        if info.st_size > MAX_FILE_BYTES:
            raise ValueError(f"it is larger than {MAX_FILE_BYTES} bytes")
        left = MAX_FILE_BYTES  # the file may still grow
        while left > 0 and (line := file.readline(MAX_LINE_BYTES + 1)):
            left -= len(line)
            too_long = len(line) > MAX_LINE_BYTES
            while len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
                line = file.readline(MAX_LINE_BYTES + 1)
                left -= len(line)
            if too_long:
                yield None
            elif line.strip():
                yield _record(line)


def _record(line: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(line.decode("utf-8-sig", "replace"))
        if b"\\ud" in line.lower():  # half of a surrogate pair cannot be sent as UTF-8
            value = json.loads(json.dumps(value, ensure_ascii=False).encode("utf-8", "replace"))
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _parse(records: Iterator[dict[str, Any] | None]) -> tuple[Document, Counter[str]]:
    meta = as_dict((next(records, None) or {}).get("meta"))
    version, kind = as_str(meta.get("schema_version")), as_str(meta.get("document_type"))
    if not version.startswith("ATIF-v2.") or kind != "trajectories":
        raise ValueError("its first line is not the header of an ATIF v2 trajectories file")
    runs: dict[str, Run] = {}
    declared: set[str] = set()
    problems: Counter[str] = Counter()
    for record in records:
        if record is None:
            problems["unreadable lines were skipped"] += 1
            continue
        run_id, name = as_str(record.get("trajectory_id")), record.get("type")
        if name not in ("trajectory", "step"):
            continue  # sessions only repeat sums, and the spec asks readers to skip the rest
        body = record.get(name)
        if not run_id or not isinstance(body, dict):
            problems["records without an id or content were skipped"] += 1
            continue
        run = runs.setdefault(run_id, Run(run_id))
        if name == "step":
            run.steps.append(body)
        elif run_id in declared:
            problems["repeated trajectory records were skipped"] += 1
        else:
            declared.add(run_id)
            run.record, run.session_id = body, as_str(record.get("session_id"))
    if undeclared := len(runs) - len(declared):
        problems["trajectories have steps but no trajectory record"] = undeclared
    steps = [step for run in runs.values() for step in run.steps]
    actions = [action for step in steps for action in as_dicts(step.get("actions"))]
    if not steps:
        raise ValueError("it has no readable steps")
    if len(runs) + len(steps) + len(actions) > MAX_RECORDS:
        raise ValueError(f"it has more than {MAX_RECORDS} trajectories, steps and actions")
    return Document(version, _parents_first(runs, problems)), problems


def _parents_first(runs: dict[str, Run], problems: Counter[str]) -> list[Run]:
    """Order the runs so that parents come first. A run in a parent cycle becomes a root."""
    children: dict[str, list[Run]] = {}
    queue: deque[tuple[Run, int]] = deque()
    for run in runs.values():
        parent = as_str(run.record.get("parent_trajectory_id"))
        if parent in runs:
            run.parent = parent
            children.setdefault(parent, []).append(run)
        else:
            queue.append((run, 0))
    ordered: dict[str, Run] = {}
    rest = iter(runs.values())
    while len(ordered) < len(runs):
        if not queue:  # every run that is left is in a cycle or below one
            run = next(r for r in rest if r.id not in ordered)
            run.parent = None
            problems["trajectories are their own ancestor and were moved to the top"] += 1
            queue.append((run, 0))
        run, depth = queue.popleft()
        if run.id in ordered:
            continue
        ordered[run.id] = run
        for child in children.get(run.id, []):
            if child.id in ordered:
                continue
            if depth + 1 >= MAX_RUN_DEPTH:
                child.parent = None
                problems["trajectories are nested too deeply and were moved to the top"] += 1
            queue.append((child, 0 if child.parent is None else depth + 1))
    return list(ordered.values())
