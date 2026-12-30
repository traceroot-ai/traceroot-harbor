"""Builders for ATIF v2 steps, and a short view of the tree that a file becomes."""

from __future__ import annotations

import json

from traceroot_harbor.atif_v2 import FILE_NAME, read_document, read_trajectory
from traceroot_harbor.history import InputWriter, Level

from .conftest import v2_file

T0 = 1_767_225_600  # 2026-01-01T00:00:00Z, when write_job's first trial starts


def _at(second):
    return f"2026-01-01T00:00:{second:02d}Z"


def _said(source, text, step_id, **extra):
    return {"step_id": step_id, "source": source, "content": [{"text": text}], **extra}


def _call(text, step_id, *actions, cost=0.01, **extra):
    """An agent step of 10 input and 2 output tokens."""
    metrics = {"input_tokens": 10, "output_tokens": 2}
    if cost is not None:
        metrics["cost_usd"] = cost
    return _said("agent", text, step_id, metrics=metrics, actions=list(actions), **extra)


def _action(action_id, output="ok", **extra):
    body = {"action_id": action_id, "name": "bash", "arguments": {"cmd": action_id}}
    return {**body, "output": [{"text": output}], **extra}


def _child(reason, **extra):
    return {"parent_trajectory_id": "main", "parent_reason": reason, **extra}


def _tree(directory, runs):
    """The tree of a file, read as for a trial that ran 30 seconds with the model ``m``."""
    directory.mkdir(exist_ok=True)
    (directory / FILE_NAME).write_text(runs if isinstance(runs, str) else v2_file(runs))
    document = read_document(directory, [])
    return read_trajectory(document, "u", (T0 * 10**9, (T0 + 30) * 10**9), "m")


def _outline(root):
    """``[(depth, name, kind)]`` in upload order."""
    out, seeds, stack = [], set(), [(root, 0)]
    while stack:
        node, depth = stack.pop()
        out.append((depth, node.name, node.kind))
        seeds.add(node.seed)
        stack += [(child, depth + 1) for child in reversed(node.children)]
    assert len(seeds) == len(out)  # no span id twice
    return out


def _nodes(root):
    return [root, *(node for child in root.children for node in _nodes(child))]


def _llm(root, output):
    (node,) = [n for n in _nodes(root) if n.kind == "LLM" and n.output == output]
    return node


def _messages(root, output):
    return json.loads(InputWriter(Level()).text(_llm(root, output).context))


def _input(root, output):
    return [m["content"] for m in _messages(root, output)]


def _tokens(root):
    """The prompt tokens of the model calls, without the branches the agent threw away."""
    if root.discarded:
        return 0
    own = root.usage.prompt or 0 if root.kind == "LLM" else 0
    return own + sum(_tokens(child) for child in root.children)
