"""Tests for LLM and TOOL span enrichments (tool-call output, cache/reasoning, nesting, errors)."""

from __future__ import annotations

from pathlib import Path

from opentelemetry.proto.trace.v1.trace_pb2 import Status

from traceroot_harbor.jobdir import read_job
from traceroot_harbor.spans import (
    TOK_CACHE_WRITE,
    TOK_CACHE_WRITE_1H,
    TOK_REASONING,
    _get,
    build_trace,
)

from .conftest import write_job


def _spans(built):
    return [s for rs in built.request.resource_spans for ss in rs.scope_spans for s in ss.spans]


def test_llm_tool_call_output_metrics_nesting_and_error_detection(tmp_path: Path) -> None:
    rich_traj = {
        "schema_version": "ATIF-v1.7",
        "session_id": "sess-1",
        "agent": {"name": "claude-code", "version": "2.1.0", "model_name": "claude-sonnet-5-5"},
        "steps": [
            {
                "step_id": 1,
                "timestamp": "2026-12-10T15:34:05Z",
                "source": "user",
                "message": "Check inbox and open portal",
            },
            {
                "step_id": 2,
                "timestamp": "2026-12-10T15:34:06Z",
                "source": "agent",
                "model_name": "claude-sonnet-5-5",
                "message": "",
                "reasoning_content": "Let me inspect BayMail and BayRent.",
                "extra": {"stop_reason": "tool_use"},
                "metrics": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 80,
                    "cached_tokens": 500,
                    "cost_usd": 0.02,
                    "extra": {
                        "cache_creation_input_tokens": 320,
                        "cache_creation": {"ephemeral_1h_input_tokens": 120},
                        "output_tokens_details": {"thinking_tokens": 40},
                    },
                },
                "tool_calls": [
                    {
                        "tool_call_id": "tc1",
                        "function_name": "mcp__baymail__read_message",
                        "arguments": {"id": "m_lease"},
                    },
                    {
                        "tool_call_id": "tc2",
                        "function_name": "mcp__browser__browser_navigate",
                        "arguments": {"url": "https://example.com"},
                    },
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "tc1",
                            "content": "Error executing tool read_message: missing message_id",
                        },
                        {
                            "source_call_id": "tc2",
                            "content": (
                                '{"type": "text", "text": "### Page\\n'
                                '- Console: 1 errors\\n- [ERROR] 404 favicon.ico"}'
                            ),
                        },
                    ]
                },
            },
            {
                "step_id": 3,
                "timestamp": "2026-12-10T15:34:10Z",
                "source": "agent",
                "model_name": "claude-sonnet-5-5",
                "message": "Done",
                "extra": {"stop_reason": "end_turn"},
                "metrics": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 20,
                    "cached_tokens": 900,
                    "cost_usd": 0.01,
                },
            },
        ],
        "final_metrics": {
            "total_prompt_tokens": 2200,
            "total_completion_tokens": 100,
            "total_cost_usd": 0.03,
        },
    }

    job_dir = write_job(
        tmp_path,
        [
            {
                "task": "pay-rent",
                "agent": "claude-code",
                "rewards": {"reward": 1},
                "cost": 0.03,
                "traj": rich_traj,
            }
        ],
    )
    built = build_trace(read_job(job_dir).trials[0])
    spans = _spans(built)
    by_name = {s.name: s for s in spans}

    llm_spans = [s for s in spans if _get(s, "openinference.span.kind") == "LLM"]
    assert len(llm_spans) == 2
    first_llm = llm_spans[0]

    # Tool-call-only LLM span gets a populated output.value summary
    out = _get(first_llm, "output.value") or ""
    assert "mcp__baymail__read_message" in out
    assert "mcp__browser__browser_navigate" in out

    # Cache write, reasoning tokens, reasoning text, and stop_reason are mapped
    assert _get(first_llm, TOK_CACHE_WRITE) == 320
    assert _get(first_llm, TOK_CACHE_WRITE_1H) == 120
    assert _get(first_llm, TOK_REASONING) == 40
    assert _get(first_llm, "llm.stop_reason") == "tool_use"
    assert _get(first_llm, "llm.reasoning") == "Let me inspect BayMail and BayRent."

    # Both TOOL spans are nested under the LLM span that emitted them
    err_tool = by_name["mcp__baymail__read_message"]
    ok_tool = by_name["mcp__browser__browser_navigate"]
    assert err_tool.parent_span_id == first_llm.span_id
    assert ok_tool.parent_span_id == first_llm.span_id

    # Genuine tool error is marked ERROR; browser console [ERROR] log is NOT a false positive
    assert err_tool.status.code == Status.STATUS_CODE_ERROR
    assert "Error executing tool read_message" in err_tool.status.message
    assert ok_tool.status.code == Status.STATUS_CODE_OK
