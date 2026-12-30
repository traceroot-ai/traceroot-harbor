"""Read a Harbor ATIF v2 trajectory file into the neutral trace tree.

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

from .fields import (
    as_count,
    as_dict,
    as_dicts,
    as_number,
    as_str,
    json_text,
    parse_time,
    tool_arguments,
    tool_error,
)
from .history import History, strip_media
from .nodes import Context, Kind, Message, Node, Usage

FILE_NAME = "trajectory.atif.jsonl"
EVENTS_FILE_NAME = "trajectory.atif-e.jsonl"
MAX_LINE_BYTES = 16 * 1024 * 1024  # the longest line the spec requires readers to accept
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_RECORDS = 50_000  # trajectories, steps and actions, about one span each
MAX_RUN_DEPTH = 16  # nesting below these depths moves up, so no walk over the tree is deep
MAX_ACTION_DEPTH = 8
MAX_COPIED_MESSAGES = 2_000_000  # history references copied for branches and compactions
DISCARDED = frozenset({"retry", "rewind", "candidate"})
_V1 = "com.harborframework.v1"  # where a file converted from v1 keeps what v2 has no field for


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


# ---------------------------------------------------------------- file -> document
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


# ---------------------------------------------------------------- document -> tree
@dataclass
class _Seen:
    """What a run leaves behind for its branches and subagents."""

    node: Node
    model: str = ""
    before: dict[int, Context] = field(default_factory=dict)  # by step id, before that step
    end: Context | None = None
    messages: dict[int, list[Message]] = field(default_factory=dict)  # by step id
    tools: dict[str, tuple[Node, int]] = field(default_factory=dict)  # by action id, with depth


def read_trajectory(
    document: Document, seed: str, window: tuple[int, int] = (0, 0), model: str = ""
) -> Node:
    """Turn a document into one tree.

    Args:
        document: the parsed file. It is not modified.
        seed: the trial uuid, plus the step index for a multi-step trial.
        window: the recorded trial start and end in nanoseconds, 0 when unknown.
        model: the trial's model, for runs that name none. TraceRoot needs one to count tokens.

    Returns:
        The agent node. Several root trajectories share one parent node.
    """
    return _Reader(document, seed, window, model).read()


class _Reader:
    def __init__(self, document: Document, seed: str, window: tuple[int, int], model: str) -> None:
        self._document, self._seed, self._window = document, seed, window
        self._trial_model = model
        self._summaries: set[int] = set()  # ids of messages that replaced earlier ones
        self._seeds: Counter[str] = Counter()
        self._seen: dict[str, _Seen] = {}
        self._ids = {run.id for run in document.runs}
        self._copies_left = MAX_COPIED_MESSAGES
        # A candidate whose steps were merged back won, so its calls are not discarded work. Maps
        # it to the first run that holds its steps, because later forks can copy them again.
        self._winners: dict[str, str] = {}
        for run in document.runs:
            for step in run.steps:
                if _is_merged(run, step):
                    self._winners.setdefault(_winner_key(step), run.id)
        # When every step is a copy from outside the file, the mark says nothing: read them all.
        # With the parent in the file, "(unknown)" steps are the parent's.
        self._all_copied = {
            run.id
            for run in document.runs
            if run.parent is None
            and all(
                (origin := as_str(s.get("original_trajectory_id"))) and origin not in self._ids
                for s in run.steps
            )
        }

    def read(self) -> Node:
        roots = [run for run in self._document.runs if run.parent is None]
        top: Node | None = None
        if len(roots) > 1:
            top = Node("AGENT", f"{self._seed}:root", _agent_name(roots[0]))
        for run in self._document.runs:
            parent = self._seen.get(run.parent or "")
            model = _model(as_dict(run.record.get("agent")))
            model = model or (parent.model if parent else self._trial_model)
            node = self._run_node(run, model, is_top=top is None)
            seen = self._seen[run.id] = _Seen(node, model)
            if top is None:
                top = node
            elif run.parent is None:
                top.children.append(node)
            else:
                self._place(run, node)
            _RunReader(self, run, seen).read()
        assert top is not None  # a document has at least one run
        if len(roots) > 1:
            nodes = top.children
            top.input, top.output = nodes[0].input, nodes[-1].output
            top.start = min((n.start for n in nodes if n.start), default=0)
            top.end = max(n.end for n in nodes)
        return top

    def _run_node(self, run: Run, model: str, is_top: bool) -> Node:
        record, agent = run.record, as_dict(run.record.get("agent"))
        reason = as_str(record.get("parent_reason"))[:40]
        name = _agent_name(run)
        if run.parent and reason and reason != "subagent":
            name = f"{reason}: {name}"
        node = Node("AGENT", f"{self._seed}:root" if is_top else self.seed(run, "run"), name)
        node.discarded = bool(run.parent) and reason in DISCARDED and run.id not in self._winners
        node.input = node.output = ""
        node.start = self.time(record.get("start_time"))
        node.end = self.time(record.get("end_time"))
        node.attrs = {
            "agent.name": _agent_name(run),
            "agent.version": as_str(agent.get("version")) or None,
            "session.id": run.session_id or None,
            "trajectory.id": run.id,
            "atif.schema_version": self._document.schema_version,
            "llm.model_name": model or None,
            "harbor.parent_trajectory_id": as_str(record.get("parent_trajectory_id")) or None,
            "harbor.parent_reason": reason or None,
            "harbor.trajectory_status": as_str(record.get("status")) or None,
            "harbor.modified_fields": _changes(agent) + _changes(record) or None,
        }
        if isinstance(record.get("error"), dict):
            node.error = _error_text(record["error"], "failed")
        for i, tool in enumerate(as_dicts(agent.get("tools"))):
            node.text_attrs[f"llm.tools.{i}.tool.json_schema"] = json_text(tool)
        # Totals of a native v2 run cover its own steps. Some v1 agents add their subagents, and
        # the upgrade to v2 copies such totals unchanged.
        node.own_usage = not _v1(record)
        if not any(self.is_copied(run, s) for s in run.steps):  # else the totals repeat other calls
            node.usage = _usage(as_dict(record.get("final_metrics")), "total_")
        return node

    def _place(self, run: Run, node: Node) -> None:
        """Put a run under the action that started it, or under its parent run."""
        parent = self._seen[run.parent or ""]
        action = parent.tools.get(as_str(run.record.get("parent_action_id")))
        if action and as_str(run.record.get("parent_reason")) not in DISCARDED:
            action[0].children.append(node)
        else:
            parent.node.children.append(node)

    def inherit(self, run: Run, seen: _Seen, history: History) -> str:
        """Give a branch that leaves out its shared first steps its parent's history.

        Returns:
            A note for the history when the parent's could not be used, else "".
        """
        if run.record.get("parent_steps_excluded") is not True:
            return ""
        parent = self._seen.get(run.parent or "")
        first = _int(run.steps[0].get("step_id")) if run.steps else None
        context = parent.before.get(first or 0, parent.end) if parent else None
        if parent is None or context is None:
            return "earlier steps belong to a trajectory that is not in this file"
        if not self.may_copy(context.length + len(parent.messages)):
            return "earlier steps are left out here; see the parent trajectory"
        for message in context.messages[: context.length]:
            if id(message) in self._summaries:
                history.compact("", ())  # ends the system prompt, which later compactions keep
            history.add(message, in_turn=False)
        seen.messages.update(
            (i, m) for i, m in parent.messages.items() if first is None or i < first
        )
        return ""

    def mark_summary(self, message: Message | None) -> Message | None:
        if message:
            self._summaries.add(id(message))
        return message

    def may_copy(self, messages: int) -> bool:
        """Many branches or compactions of a long run would copy its history without bound."""
        self._copies_left -= messages
        return self._copies_left >= 0

    def is_copied(self, run: Run, step: dict[str, Any]) -> bool:
        """A copied step is history: the trajectory it came from made the call.

        A merged candidate whose own trajectory was left out is the only record of its calls.
        """
        origin = as_str(step.get("original_trajectory_id"))
        only_record = (
            origin not in self._ids
            and _is_merged(run, step)
            and self._winners.get(_winner_key(step)) == run.id
        )
        return bool(origin) and not only_record and run.id not in self._all_copied

    def seed(self, run: Run, suffix: str) -> str:
        """A seed that is unique in this tree, also when the file repeats an id."""
        seed = f"{self._seed}:v2:{run.id}:{suffix}"
        self._seeds[seed] += 1
        while (n := self._seeds[seed]) > 1:
            seed = f"{seed}#{n}"
            self._seeds[seed] += 1
        return seed

    def time(self, value: Any) -> int:
        """Nanoseconds inside the trial window. 0 when the value is not a usable time."""
        parsed = parse_time(value)
        return self.clamp(int(parsed.timestamp() * 1_000_000_000) if parsed else 0)

    def clamp(self, ns: int) -> int:
        if not 0 < ns < 2**63:
            return 0
        first, last = self._window
        return min(max(ns, first), last) if first and last >= first else ns


class _RunReader:
    """Reads the steps of one run into its node."""

    def __init__(self, reader: _Reader, run: Run, seen: _Seen) -> None:
        self._reader, self._run, self._seen, self._root = reader, run, seen, seen.node
        self._history = History()

    def read(self) -> None:
        reader, run, seen, root = self._reader, self._run, self._seen, self._root
        prompt = as_str(as_dict(run.record.get("agent")).get("system_instructions"))
        missing = reader.inherit(run, seen, self._history)
        if prompt and not self._history.context().length:
            self._history.add(Message("system", prompt))
        if missing:
            self._history.note(missing)
        own = [s for s in run.steps if not reader.is_copied(run, s)]
        has_turns, turns = sum(s.get("source") == "user" for s in own) > 1, 0
        turn, seen_user, step_id, clock = root, False, 0, root.start
        for step in run.steps:
            number = _int(step.get("step_id"))
            step_id = step_id + 1 if number is None else number
            seen.before.setdefault(step_id, self._history.context())
            source, text = step.get("source"), _step_text(step)
            if reader.is_copied(run, step):
                if source == "agent" and _is_merged(run, step):
                    root.output = turn.output = text  # the winner's answer is the run's answer
                self._remember(step, step_id, text, in_turn=False)
                continue
            start = reader.time(step.get("start_time")) or clock
            ends = [step, *as_dicts(step.get("actions"))]
            end = max(start, *(reader.time(s.get("end_time")) for s in ends))
            call_end = self._call_end(step, start) or end
            clock = end = max(end, call_end)
            root.start = root.start or start
            if has_turns and (turn is root or (source == "user" and seen_user)):
                if turn is not root:
                    turn.end = start
                turn = self._node("AGENT", f"turn:{turns}", f"turn-{turns}", start, end)
                turns += 1
                root.children.append(turn)
            if source == "user":
                turn.input = text
                if not seen_user:
                    root.input = text
                seen_user = True
            elif source == "agent":
                root.output = turn.output = text
            self._step(turn, step, step_id, text, start, end, call_end)
            root.end, turn.end = max(root.end, end), max(turn.end, end)
            self._remember(step, step_id, text)
        seen.end = self._history.context()

    def _call_end(self, step: dict[str, Any], start: int) -> int:
        """The end of the model call itself, 0 when unknown. The step also covers its tools."""
        duration = as_number(as_dict(step.get("metrics")).get("duration_ms"))
        if not start or duration is None or duration < 0:
            return 0
        return max(start, self._reader.clamp(start + int(min(duration, 1e12) * 1_000_000)))

    def _node(self, kind: Kind, suffix: str, name: str, start: int, end: int) -> Node:
        return Node(kind, self._reader.seed(self._run, suffix), name, start, end)

    def _step(
        self,
        parent: Node,
        step: dict[str, Any],
        step_id: int,
        text: str,
        start: int,
        end: int,
        call_end: int,
    ) -> None:
        source, metrics = step.get("source"), as_dict(step.get("metrics"))
        compaction = as_dict(step.get("compaction"))
        failure = None
        if isinstance(step.get("error"), dict) or step.get("stop_reason") == "errored":
            failure = _error_text(as_dict(step.get("error")), "errored")
        if compaction or (failure and source != "agent"):
            name = "context-management" if compaction else "error"
            node = self._node("CHAIN", f"chain:{step_id}", name, start, end)
            node.output, node.error = _summary(compaction) or text, failure
            facts = {k: v for k, v in compaction.items() if k not in ("summary", "extensions")}
            node.attrs["context_management.action"] = json_text(facts) if facts else None
            parent.children.append(node)
            parent = node
        # A file converted from v1 marks steps that ran tools without a model call.
        calls = _int(_v1(step).get("llm_call_count"))
        if (source == "agent" and calls != 0) or (source != "agent" and metrics):
            model = _model(step) or self._seen.model
            node = self._node("LLM", f"llm:{step_id}", model or "llm", start, call_end)
            node.context = self._history.context()
            node.output, node.error, node.usage = text, failure, _usage(metrics)
            node.attrs = {
                "llm.model_name": model or None,
                "llm.stop_reason": as_str(step.get("stop_reason")) or None,
                "metadata.aggregated_llm_calls": calls if (calls or 0) > 1 else None,
            }
            if reasoning := _reasoning(step):
                node.text_attrs["llm.reasoning"] = reasoning
            if citations := as_dicts(step.get("citations")):
                node.text_attrs["harbor.citations"] = json_text(citations)
            parent.children.append(node)
            parent = node
        for i, action in enumerate(_actions(step)):
            self._action(parent, action, f"{step_id}:{i}", start)

    def _action(self, parent: Node, action: dict[str, Any], suffix: str, step_start: int) -> None:
        start = self._reader.time(action.get("start_time")) or step_start
        end = max(start, self._reader.time(action.get("end_time")))
        node = self._node("TOOL", f"tool:{suffix}", _action_name(action), start, end)
        node.input, node.output = json_text(tool_arguments(action)), _output(action)
        node.error = _action_error(action, node.output)
        node.attrs = {
            "tool.name": node.name,
            "harbor.approval": _approval(action) or None,
            "harbor.modified_fields": _changes(action) or None,
        }
        depth = 0
        enclosing = self._seen.tools.get(as_str(action.get("parent_action_id")))
        if enclosing and enclosing[1] < MAX_ACTION_DEPTH:
            parent, depth = enclosing[0], enclosing[1] + 1
        parent.children.append(node)
        if action_id := as_str(action.get("action_id")):
            self._seen.tools.setdefault(action_id, (node, depth))
        if metrics := as_dict(action.get("metrics")):  # the tool called a model itself
            model = _model(action) or self._seen.model
            call = self._node("LLM", f"tool-llm:{suffix}", model or "llm", start, end)
            call.attrs["llm.model_name"] = model or None
            call.context = Context(
                [Message("note", "called inside this tool; the file holds only its usage")], 1
            )
            call.usage = _usage(metrics)
            node.children.append(call)

    def _remember(
        self, step: dict[str, Any], step_id: int, text: str, in_turn: bool = True
    ) -> None:
        """Add what later model calls see of this step."""
        messages = self._seen.messages.setdefault(step_id, [])
        if compaction := as_dict(step.get("compaction")):
            if message := self._compact(compaction, text):
                messages.append(message)
            return
        # Nested actions talk to the action around them, and the model did not ask for internal
        # ones, so neither is a call it made.
        actions = [a for a in _actions(step) if not a.get("parent_action_id")]
        calls = [
            {"id": as_str(a.get("action_id")), "name": _action_name(a), "arguments": arguments}
            for a in actions
            if a.get("type") not in ("internal", "system", "policy")
            for arguments in [tool_arguments(a)]
        ]
        source = step.get("source")
        # An empty user message still starts a turn.
        if source == "user" or (source in ("system", "agent") and (text or calls)):
            role = "assistant" if source == "agent" else source
            messages.append(self._history.add(Message(role, text, calls), in_turn=in_turn))
        for action in actions:
            if output := _output(action):
                message = Message(
                    "tool",
                    output,
                    tool_call_id=as_str(action.get("action_id")) or None,
                    name=_action_name(action),
                )
                messages.append(self._history.add(message))

    def _compact(self, compaction: dict[str, Any], text: str) -> Message | None:
        history, boundary = self._history, compaction.get("boundary")
        mark = self._reader.mark_summary
        summary = _summary(compaction) or text
        first, last = _int(compaction.get("step_id_start")), _int(compaction.get("step_id_end"))
        if not self._reader.may_copy(history.context().length + len(self._seen.messages)):
            boundary = "append"
            history.note("too many context changes; this one left the earlier messages in place")
        if boundary in ("replace", "truncate") and (first is not None or last is not None):
            kept = summary if boundary == "replace" else ""
            dropped = [
                message
                for step_id, messages in self._seen.messages.items()
                if (first or 0) <= step_id and (last is None or step_id <= last)
                for message in messages
            ]
            return mark(history.compact(kept, dropped))
        if boundary == "replace":
            return mark(history.compact(summary))
        if boundary == "truncate":
            return history.note("an unknown part of the earlier context was trimmed here")
        if boundary != "append":
            history.note(f"unknown context change: {as_str(boundary)[:40] or 'not named'}")
        return history.add(Message("system", summary), in_turn=False) if summary else None


# ---------------------------------------------------------------- fields
def _is_merged(run: Run, step: dict[str, Any]) -> bool:
    """Whether a copied step comes from a candidate that won. A candidate's own copy of its
    parent's first steps has the same reason."""
    origin = as_str(step.get("original_trajectory_id"))
    is_prefix = origin == as_str(run.record.get("parent_trajectory_id"))
    return step.get("original_trajectory_reason") == "candidate" and not is_prefix


def _winner_key(step: dict[str, Any]) -> str:
    """The candidate a merged step came from. Steps of unknown origin are told apart by themselves."""
    origin = as_str(step.get("original_trajectory_id"))
    if origin != "(unknown)":
        return origin
    return f"{origin}:{step.get('step_id')}:{as_str(step.get('start_time'))}"


def _agent_name(run: Run) -> str:
    return as_str(as_dict(run.record.get("agent")).get("name")) or "agent"


def _model(owner: dict[str, Any]) -> str:
    return as_str(as_dict(owner.get("model")).get("name"))


def _v1(owner: dict[str, Any]) -> dict[str, Any]:
    return as_dict(as_dict(owner.get("extensions")).get(_V1))


def _int(value: Any) -> int | None:
    """A count. Some JSON writers send 64-bit integers as strings."""
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) < 20:
        value = int(value)
    return as_count(value)


def _usage(metrics: dict[str, Any], prefix: str = "") -> Usage:
    """Reported usage. Input includes cache reads and writes, output includes reasoning."""
    prompt = _int(metrics.get(f"{prefix}input_tokens"))
    completion = _int(metrics.get(f"{prefix}output_tokens"))
    known = [n for n in (prompt, completion) if n is not None]
    return Usage(
        prompt=prompt,
        completion=completion,
        total=sum(known) if prefix and known else None,
        cache_read=_int(metrics.get(f"{prefix}cache_read_tokens")),
        cache_write=_int(metrics.get(f"{prefix}cache_write_tokens")),
        reasoning=_int(metrics.get(f"{prefix}reasoning_tokens")) or None,
        cost=as_number(metrics.get(f"{prefix}cost_usd")),
    )


def _actions(step: dict[str, Any]) -> list[dict[str, Any]]:
    """The step's actions in the order the model produced them."""
    order: dict[str, int] = {}
    for part in as_dicts(step.get("content")):
        order.setdefault(as_str(part.get("action_id")), len(order))
    actions = as_dicts(step.get("actions"))
    return sorted(actions, key=lambda a: order.get(as_str(a.get("action_id")), len(order)))


def _action_name(action: dict[str, Any]) -> str:
    return as_str(action.get("name")) or "unknown_tool"


def _output(action: dict[str, Any]) -> str:
    text = _parts_text(as_dicts(action.get("output")))
    return text or _error_text(as_dict(action.get("error")), "")


def _action_error(action: dict[str, Any], output: str) -> str | None:
    if action.get("errored") is True or isinstance(action.get("error"), dict):
        first = (output.strip().splitlines() or ["tool error"])[0]
        return _error_text(as_dict(action.get("error")), first)
    if action.get("errored") is False:
        return None
    return tool_error(output)  # not recorded, so read it as v1 does


def _error_text(error: dict[str, Any], default: str) -> str:
    return (as_str(error.get("message")) or as_str(error.get("code")) or default)[:300]


def _approval(action: dict[str, Any]) -> str:
    approval = as_dict(action.get("approval"))
    if not (decision := as_str(approval.get("decision"))):
        return ""
    by, reason = as_str(approval.get("authority")), as_str(approval.get("reason"))
    return decision + (f" by {by}" if by else "") + (f": {reason[:300]}" if reason else "")


def _step_text(step: dict[str, Any]) -> str:
    known = {as_str(a.get("action_id")) for a in as_dicts(step.get("actions"))}
    return _parts_text(as_dicts(step.get("content")), known) + _changes(step)


def _parts_text(parts: list[dict[str, Any]], actions: set[str] | None = None) -> str:
    """Content parts as plain text. Media and stored content become a short note."""
    out: list[str] = []
    gap = False
    for part in parts:
        text = _part_text(part)
        if (action := as_str(part.get("action_id"))) and action not in (actions or ()):
            text += f"[action {action[:100]}: not in the file]"
        text += _changes(part) if not isinstance(part.get("reasoning"), dict) else ""
        if text and gap and out:
            out.append("\n")
        gap = not text or gap and not out
        out += [text] if text else []
    return strip_media("".join(out))


def _summary(compaction: dict[str, Any]) -> str:
    return strip_media(as_str(compaction.get("summary")))


def _part_text(part: dict[str, Any]) -> str:
    if isinstance(text := part.get("text"), str):
        return text
    if isinstance(data := part.get("data"), dict):
        return json_text(data)
    if isinstance(part.get("source"), dict):
        return f"[{as_str(part.get('type'))[:40] or 'media'}: {_where(part['source'])}]"
    return ""


def _reasoning(step: dict[str, Any]) -> str:
    texts = (
        as_str(as_dict(part.get("reasoning")).get("text")) + _changes(part)
        for part in as_dicts(step.get("content"))
        if isinstance(part.get("reasoning"), dict)
    )
    return "\n\n".join(text for text in texts if text.strip())


def _where(blob: dict[str, Any]) -> str:
    """Names a stored blob. It is never opened: the agent chose where it points."""
    where = as_str(blob.get("uri")) or as_str(blob.get("digest")) or "unknown"
    return "inline data left out" if where.startswith("data:") else where[:300]


def _changes(owner: dict[str, Any]) -> str:
    """Notes for fields the writer shortened, stored elsewhere or redacted."""
    notes = ""
    for key, change in list(as_dict(owner.get("modified_fields")).items())[:20]:
        cut, redactions = as_dict(change).get("truncation"), as_dict(change).get("redactions")
        if isinstance(cut, dict):
            size, blob = _int(cut.get("original_bytes")), as_dict(cut.get("blob"))
            notes += f"[{key[:100]} was shortened in the file"
            notes += f" from {size} bytes" if size is not None else ""
            notes += f"; the full content is stored at {_where(blob)}]" if blob else "]"
        if redactions:
            reasons = sorted({as_str(r.get("reason")) for r in as_dicts(redactions)} - {""})
            notes += f"[{key[:100]} was redacted in the file"
            notes += f": {', '.join(reasons)[:100]}]" if reasons else "]"
    return notes
