"""Builders for ATIF v1 trajectories."""

from __future__ import annotations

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
