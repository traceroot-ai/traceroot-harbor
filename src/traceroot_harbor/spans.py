"""Build one OTLP trace per trial and make its usage count exactly once.

Harbor's own converter turns a trajectory into spans. It puts totals on agent spans AND
per-step values on LLM spans, and TraceRoot adopts the reported cost of every span that is
not an aggregate, so converter output must be normalized before it is sent.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from harbor_atif2otel.convert import convert_trajectory
from harbor_atif2otel.ids import sha256_span_id, sha256_trace_id, trajectory_span_seed
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from .ids import trace_id_hex
from .jobdir import Trial, log_tail

COST = "llm.cost.total"
TOK_PROMPT = "llm.token_count.prompt"
TOK_COMPLETION = "llm.token_count.completion"
TOK_TOTAL = "llm.token_count.total"
TOK_CACHE = "llm.token_count.prompt_details.cache_read"
TOK_CACHE_WRITE = "llm.token_count.prompt_details.cache_write"
TOK_CACHE_WRITE_1H = "llm.token_count.prompt_details.cache_write_1h"
TOK_REASONING = "llm.token_count.completion_details.reasoning"
KIND = "openinference.span.kind"
OP = "gen_ai.operation.name"
TOKEN_KEYS = (TOK_PROMPT, TOK_COMPLETION, TOK_TOTAL, TOK_CACHE, TOK_CACHE_WRITE)
COST_TOLERANCE = 1e-7
_MAX_ATTR_CHARS = 10240
# Harbor's verifier exceptions whose names do not contain "verifier" (harbor/verifier/verifier.py).
_VERIFIER_EXCEPTION_TYPES = frozenset(
    {"AddTestsDirError", "RewardFileNotFoundError", "RewardFileEmptyError"}
)


def _is_verifier_exception(exception_type: str) -> bool:
    return exception_type in _VERIFIER_EXCEPTION_TYPES or "verifier" in exception_type.lower()


@dataclass
class BuiltTrace:
    request: ExportTraceServiceRequest
    trace_id: str
    span_count: int
    cost_total: float | None
    cost_case: str  # none | A | B | B-residual | B-conflict | fallback
    warnings: list[str] = field(default_factory=list)


def _get(span: Span, key: str) -> Any:
    for kv in span.attributes:
        if kv.key == key:
            which = kv.value.WhichOneof("value")
            return getattr(kv.value, which) if which else None
    return None


def _remove(span: Span, key: str) -> Any:
    value = _get(span, key)
    kept = [kv for kv in span.attributes if kv.key != key]
    del span.attributes[:]
    span.attributes.extend(kept)
    return value


def _set(span: Span, key: str, value: Any) -> None:
    _remove(span, key)
    av = AnyValue()
    if isinstance(value, bool):
        av.bool_value = value
    elif isinstance(value, int):
        av.int_value = value
    elif isinstance(value, float):
        av.double_value = value
    else:
        av.string_value = str(value)
    span.attributes.append(KeyValue(key=key, value=av))


def _sid(*parts: str) -> bytes:
    return hashlib.sha256(":".join(parts).encode()).digest()[:8]


def _dt_to_ns(dt: datetime | None) -> int:
    return int(dt.timestamp() * 1_000_000_000) if dt else 0


def _ns(trial: Trial, which: str) -> int:
    t = trial.started_at if which == "start" else (trial.finished_at or trial.started_at)
    return _dt_to_ns(t)


def _append_lifecycle_spans(rs: ResourceSpans, root: Span, trial: Trial) -> None:
    """Structure Harbor lifecycle phases under root:
    root -> [environment_setup, agent_setup, agent_execution -> agent spans, verifier].
    """
    if not rs.scope_spans:
        return
    pre_spans: list[Span] = []
    for phase in ("environment_setup", "agent_setup"):
        window = trial.phases.get(phase)
        if not window:
            continue
        p_start = _dt_to_ns(window[0]) or root.start_time_unix_nano
        p_end = max(p_start, _dt_to_ns(window[1]) or p_start)
        span = Span(
            trace_id=root.trace_id,
            span_id=_sid(trial.uuid, "phase", phase),
            parent_span_id=root.span_id,
            name=phase,
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=p_start,
            end_time_unix_nano=p_end,
            status=Status(code=Status.STATUS_CODE_OK),
        )
        _set(span, KIND, "CHAIN")
        _set(span, "harbor.phase", phase)
        if phase == "agent_setup":
            _set(span, "agent.name", trial.agent_name)
        pre_spans.append(span)

    exec_window = trial.phases.get("agent_execution")
    exec_span: Span | None = None
    existing_children = [
        s
        for ss in rs.scope_spans
        for s in ss.spans
        if s.span_id != root.span_id and s.parent_span_id == root.span_id
    ]
    if exec_window and existing_children:
        e_start = _dt_to_ns(exec_window[0]) or root.start_time_unix_nano
        e_end = max(e_start, _dt_to_ns(exec_window[1]) or root.end_time_unix_nano)
        exec_span = Span(
            trace_id=root.trace_id,
            span_id=_sid(trial.uuid, "phase", "agent_execution"),
            parent_span_id=root.span_id,
            name="agent_execution",
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=e_start,
            end_time_unix_nano=e_end,
            status=Status(code=Status.STATUS_CODE_OK),
        )
        _set(exec_span, KIND, "CHAIN")
        _set(exec_span, "harbor.phase", "agent_execution")
        _set(exec_span, "agent.name", trial.agent_name)
        for child in existing_children:
            child.parent_span_id = exec_span.span_id

    post_spans: list[Span] = []
    v_window = trial.phases.get("verifier")
    has_verifier_detail = (
        v_window is not None
        or trial.verifier_grade is not None
        or trial.verifier_stdout is not None
        or trial.verifier_stderr is not None
    )
    if has_verifier_detail:
        v_start = _dt_to_ns(v_window[0]) if v_window and v_window[0] else root.end_time_unix_nano
        v_end = max(
            v_start,
            _dt_to_ns(v_window[1]) if v_window and v_window[1] else v_start,
        )
        failed_list = (
            trial.verifier_grade.get("failed")
            if isinstance(trial.verifier_grade, dict)
            else None
        )
        # ERROR means the verifier itself broke, not that the agent failed the task.
        # A graded run with failed checks is a successful verifier run: the outcome lives
        # in the scores and in harbor.verifier.failed below.
        verifier_exceptions = [t for t in trial.exception_types if _is_verifier_exception(t)]
        v_status = Status(code=Status.STATUS_CODE_OK)
        if verifier_exceptions:
            v_status = Status(
                code=Status.STATUS_CODE_ERROR,
                message=", ".join(verifier_exceptions)[:300],
            )
        elif v_window is not None and (trial.rewards is None or trial.rewards_unusable):
            v_status = Status(
                code=Status.STATUS_CODE_ERROR,
                message="verifier produced no usable reward",
            )
        out_parts: list[str] = []
        stderr = ""
        if trial.verifier_stderr:
            stderr = "stderr:\n" + log_tail(trial.verifier_stderr, _MAX_ATTR_CHARS // 4)
        room = _MAX_ATTR_CHARS - len(stderr) - 2
        if trial.verifier_grade is not None:
            grade = json.dumps(trial.verifier_grade, ensure_ascii=False, indent=2)
            out_parts.append(grade[:room])
            room -= len(out_parts[0]) + 2
        if trial.verifier_stdout and (
            trial.verifier_grade is None or trial.verifier_stdout.strip() not in out_parts[0]
        ):
            out_parts.append(log_tail(trial.verifier_stdout, room))
        out_parts.append(stderr)
        v_output = "\n\n".join(p for p in out_parts if p) or (
            json.dumps(trial.rewards, sort_keys=True) if trial.rewards else ""
        )
        v_span = Span(
            trace_id=root.trace_id,
            span_id=_sid(trial.uuid, "phase", "verifier"),
            parent_span_id=root.span_id,
            name="verifier",
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=v_start,
            end_time_unix_nano=v_end,
            status=v_status,
        )
        _set(v_span, "traceroot.span.type", "SCORER")
        _set(v_span, "harbor.phase", "verifier")
        _set(v_span, "input.value", trial.task_name)
        _set(v_span, "output.value", v_output)
        v_meta: dict[str, Any] = {}
        if trial.rewards:
            _set(v_span, "harbor.verifier.rewards", json.dumps(trial.rewards, sort_keys=True))
            v_meta["rewards"] = trial.rewards
        if isinstance(failed_list, list):
            _set(v_span, "harbor.verifier.failed", ", ".join(str(x) for x in failed_list))
            v_meta["failed"] = failed_list
        if v_meta:
            _set(v_span, "traceroot.span.metadata", json.dumps(v_meta, ensure_ascii=False))
        post_spans.append(v_span)

    if pre_spans or exec_span or post_spans:
        first_spans = list(rs.scope_spans[0].spans)
        reordered = [first_spans[0], *pre_spans]
        if exec_span is not None:
            reordered.append(exec_span)
        reordered.extend(first_spans[1:])
        reordered.extend(post_spans)
        del rs.scope_spans[0].spans[:]
        rs.scope_spans[0].spans.extend(reordered)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _pos_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    n = int(value)
    return n if n >= 0 else None


def _build_obs_map(steps: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    obs_map: dict[str, dict[str, Any]] = {}
    for step in steps:
        obs = step.get("observation")
        if not isinstance(obs, dict):
            continue
        for res in obs.get("results") or []:
            if isinstance(res, dict) and isinstance(res.get("source_call_id"), str):
                obs_map[res["source_call_id"]] = res
    return obs_map


def _is_tool_error(obs: dict[str, Any], output_text: str) -> str | None:
    extra = _as_dict(obs.get("extra"))
    if obs.get("is_error") is True or extra.get("is_error") is True:
        first = (output_text.strip().splitlines() or ["tool error"])[0]
        return first[:300]
    low = output_text.lower()
    if "[error] tool reported failure" in low:
        first = (output_text.strip().splitlines() or ["tool reported failure"])[0]
        return first[:300]
    stripped = output_text.lstrip()
    if stripped.startswith(
        (
            "Error executing tool",
            "Error:",
            "ECONNRESET",
            "ETIMEDOUT",
            "ECONNREFUSED",
            "Traceback (most recent call last)",
        )
    ):
        return stripped.splitlines()[0][:300]
    return None


def _summarize_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    items = [
        {"tool": tc.get("function_name", "unknown_tool"), "arguments": tc.get("arguments", {})}
        for tc in tool_calls
        if isinstance(tc, dict)
    ]
    return json.dumps(items, ensure_ascii=False)[:_MAX_ATTR_CHARS]


def _enrich_trajectory_spans(
    rs: ResourceSpans, trajectory: dict[str, Any], trace_seed: str
) -> None:
    """Enrich converted ATIF spans with tool-call LLM outputs, cache_write/reasoning tokens,
    stop_reason, LLM->TOOL nesting, and TOOL error status."""
    steps_raw = trajectory.get("steps")
    if not isinstance(steps_raw, list):
        return
    steps = [s for s in steps_raw if isinstance(s, dict)]
    active_steps = [s for s in steps if not s.get("is_copied_context")] or steps
    obs_map = _build_obs_map(active_steps)

    trace_id_str = sha256_trace_id(trace_seed).hex()
    span_seed_base = trajectory_span_seed(trajectory, trace_id_str)
    by_id: dict[bytes, Span] = {s.span_id: s for ss in rs.scope_spans for s in ss.spans}

    for step_idx, step in enumerate(active_steps):
        if step.get("source") != "agent":
            continue
        tool_calls = [tc for tc in (step.get("tool_calls") or []) if isinstance(tc, dict)]
        llm_span = by_id.get(sha256_span_id(f"{span_seed_base}:llm:{step_idx}"))
        if llm_span is not None:
            # 1. Populate output.value when an LLM step emits only tool calls (no assistant text).
            cur_out = _get(llm_span, "output.value")
            if (cur_out is None or cur_out == "") and tool_calls:
                _set(llm_span, "output.value", _summarize_tool_calls(tool_calls))

            # 2. Extract cache_write / cache_write_1h / reasoning tokens and stop_reason.
            metrics = _as_dict(step.get("metrics"))
            m_extra = _as_dict(metrics.get("extra"))
            cache_write = _pos_int(m_extra.get("cache_creation_input_tokens"))
            if cache_write is not None:
                _set(llm_span, TOK_CACHE_WRITE, cache_write)
            cache_creation = _as_dict(m_extra.get("cache_creation"))
            cache_write_1h = _pos_int(cache_creation.get("ephemeral_1h_input_tokens"))
            if cache_write_1h:
                _set(llm_span, TOK_CACHE_WRITE_1H, cache_write_1h)
            out_details = _as_dict(m_extra.get("output_tokens_details"))
            reasoning_tok = _pos_int(out_details.get("thinking_tokens")) or _pos_int(
                out_details.get("reasoning_tokens")
            )
            if reasoning_tok:
                _set(llm_span, TOK_REASONING, reasoning_tok)

            s_extra = _as_dict(step.get("extra"))
            stop_reason = s_extra.get("stop_reason")
            if isinstance(stop_reason, str) and stop_reason:
                _set(llm_span, "llm.stop_reason", stop_reason)

            reasoning_content = step.get("reasoning_content")
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                _set(llm_span, "llm.reasoning", reasoning_content[:_MAX_ATTR_CHARS])

        # 3. Nest each step's TOOL spans under its LLM span and mark failed TOOL spans.
        for tc_idx, tc in enumerate(tool_calls):
            tool_span = by_id.get(sha256_span_id(f"{span_seed_base}:tool:{step_idx}:{tc_idx}"))
            if tool_span is None:
                continue
            if llm_span is not None:
                tool_span.parent_span_id = llm_span.span_id
            call_id = tc.get("tool_call_id")
            obs = obs_map.get(call_id, {}) if isinstance(call_id, str) else {}
            out_val = _get(tool_span, "output.value")
            out_str = out_val if isinstance(out_val, str) else ""
            if err_msg := _is_tool_error(obs, out_str):
                tool_span.status.code = Status.STATUS_CODE_ERROR
                tool_span.status.message = err_msg


def _descendants(span_id: bytes, children: dict[bytes, list[Span]]) -> list[Span]:
    out: list[Span] = []
    stack = list(children.get(span_id, []))
    while stack:
        s = stack.pop()
        out.append(s)
        stack.extend(children.get(s.span_id, []))
    return out


def _trial_span(trial: Trial) -> Span:
    start, end = _ns(trial, "start"), _ns(trial, "end")
    span = Span(
        trace_id=bytes.fromhex(trace_id_hex(trial.uuid)),
        span_id=_sid(trial.uuid, "root"),
        name=trial.agent_name,
        kind=Span.SPAN_KIND_INTERNAL,
        start_time_unix_nano=start,
        end_time_unix_nano=max(start, end),
        status=Status(code=Status.STATUS_CODE_OK),
    )
    _set(span, KIND, "AGENT")
    if trial.model:
        _set(span, "llm.model_name", trial.model)
    _set(span, "input.value", trial.task_name)
    return span


def _fallback(trial: Trial) -> ResourceSpans:
    span = _trial_span(trial)
    _set(span, "output.value", "no trajectory recorded for this trial")
    if trial.n_input_tokens is not None:
        _set(span, TOK_PROMPT, trial.n_input_tokens)
    if trial.n_output_tokens is not None:
        _set(span, TOK_COMPLETION, trial.n_output_tokens)
    if trial.n_cache_tokens is not None:
        _set(span, TOK_CACHE, trial.n_cache_tokens)
    return ResourceSpans(scope_spans=[ScopeSpans(spans=[span])])


def _convert_trial_steps(trial: Trial) -> ResourceSpans:
    """Place step trajectories under one trial root while preserving each subtree."""
    root = _trial_span(trial)
    resource_spans = ResourceSpans()
    for index, name, trajectory in trial.step_trajectories:
        step_seed = f"{trial.uuid}:step:{index}"
        converted = convert_trajectory(
            trajectory, trace_seed=step_seed, service_name="harbor"
        )
        _enrich_trajectory_spans(converted, trajectory, step_seed)
        if not resource_spans.scope_spans:
            resource_spans.resource.CopyFrom(converted.resource)
            resource_spans.scope_spans.add(scope=converted.scope_spans[0].scope, spans=[root])
        for scope in converted.scope_spans:
            for span in scope.spans:
                span.trace_id = root.trace_id
                if not span.parent_span_id:
                    span.parent_span_id = root.span_id
                    span.name = name
                    _set(span, "harbor.step_index", index)
        resource_spans.scope_spans.extend(converted.scope_spans)
    return resource_spans


def build_trace(trial: Trial) -> BuiltTrace:
    """Build one trial's OTLP trace so its Harbor cost is counted exactly once.

    Args:
        trial: the trial whose trajectory (or recorded usage) becomes the trace.

    Returns:
        The request, trace id, span count, cost total and cost case.
    """
    warnings: list[str] = []
    case = "none"
    if trial.step_trajectories:
        rs = _convert_trial_steps(trial)
    elif trial.trajectory:
        traj = dict(trial.trajectory)
        if trial.subagent_trajectories and not traj.get("subagent_trajectories"):
            traj["subagent_trajectories"] = trial.subagent_trajectories
        rs = convert_trajectory(traj, trace_seed=trial.uuid, service_name="harbor")
        _enrich_trajectory_spans(rs, traj, trial.uuid)
    else:
        rs = _fallback(trial)
        case = "fallback"
        warnings.append("no trajectory: minimal trace carries the trial's recorded usage")
    spans = [s for ss in rs.scope_spans for s in ss.spans]
    start_ns, end_ns = _ns(trial, "start"), _ns(trial, "end")
    for s in spans:  # deterministic times: Harbor's own, never import time
        if s.start_time_unix_nano == 0:
            s.start_time_unix_nano = start_ns
        s.end_time_unix_nano = max(s.end_time_unix_nano, s.start_time_unix_nano)
    children: dict[bytes, list[Span]] = {}
    for s in spans:
        if s.parent_span_id:
            children.setdefault(s.parent_span_id, []).append(s)
    roots = [s for s in spans if not s.parent_span_id]
    root = roots[0]
    # 1. Aggregates (agent, turn, subagent roots) that restate usage their LLM descendants
    #    already carry: keep the numbers as plain metadata and out of the usage attributes.
    for s in spans:
        if _get(s, KIND) == "LLM":
            continue
        desc = [d for d in _descendants(s.span_id, children) if _get(d, KIND) == "LLM"]
        if _get(s, COST) is not None and any(_get(d, COST) is not None for d in desc):
            _set(s, "harbor.reported_cost_total", _remove(s, COST))
            _set(s, OP, "invoke_agent")
        if any(_get(s, k) is not None for k in TOKEN_KEYS) and any(
            _get(d, TOK_PROMPT) is not None or _get(d, TOK_COMPLETION) is not None for d in desc
        ):
            for k in TOKEN_KEYS:
                v = _remove(s, k)
                if v is not None:
                    _set(s, "harbor." + k.rsplit(".", 1)[-1] + "_total", v)
            # The worker ignores cost on invoke_agent spans too. Keep a wrapper's
            # reported cost when its model-call children supply only tokens.
            if _get(s, COST) is None:
                _set(s, OP, "invoke_agent")
    # 2. Make the trial's recorded cost appear exactly once.
    counted = [c for c in (_get(s, COST) for s in spans) if isinstance(c, (int, float))]
    s_total = float(sum(counted)) if counted else None
    t_total = trial.cost_usd
    if t_total is not None:
        if s_total is None:
            _set(root, COST, float(t_total))
            case = "fallback" if case == "fallback" else "A"
            _remove(root, OP)  # sole cost carrier: must not be treated as an aggregate
        elif abs(s_total - t_total) <= COST_TOLERANCE:
            has_breakdown = any(_get(x, KIND) == "LLM" and _get(x, COST) is not None for x in spans)
            if case != "fallback":
                case = "B" if has_breakdown else "A"
            if case == "A":
                _remove(root, OP)
        elif s_total < t_total:
            extra = Span(
                trace_id=root.trace_id,
                span_id=_sid(trial.uuid, "unattributed"),
                parent_span_id=root.span_id,
                name="unattributed usage",
                kind=Span.SPAN_KIND_INTERNAL,
                start_time_unix_nano=root.end_time_unix_nano,
                end_time_unix_nano=root.end_time_unix_nano,
                status=Status(code=Status.STATUS_CODE_OK),
            )
            _set(extra, KIND, "LLM")
            _set(extra, COST, float(t_total - s_total))
            rs.scope_spans[0].spans.append(extra)
            case = "B-residual"
            warnings.append("step costs sum below the trial cost; residual added as one span")
        else:
            case = "B-conflict"
            warnings.append(
                f"cost_conflict: step costs {s_total!r} exceed the trial cost {t_total!r}"
            )
    else:
        case = "none" if case != "fallback" else "fallback"
    # The trial cost is the authority. An LLM span with no reported cost would otherwise get a
    # list price derived from its tokens on top of it, so pin those to an explicit zero.
    if t_total is not None:
        for s in spans:
            if _get(s, KIND) == "LLM" and _get(s, COST) is None:
                _set(s, COST, 0.0)
    # 3. Trace-level facts
    if (start_ns, end_ns) != (0, 0):  # the root spans Harbor's own trial window
        root.start_time_unix_nano = start_ns
        root.end_time_unix_nano = max(end_ns, start_ns)
    _set(root, "harbor.trial_uuid", trial.uuid)
    _set(root, "harbor.task_name", trial.task_name)
    root_meta: dict[str, Any] = {
        "trial_uuid": trial.uuid,
        "task_name": trial.task_name,
    }
    if trial.environment_type:
        _set(root, "harbor.environment.type", trial.environment_type)
        root_meta["environment_type"] = trial.environment_type
    if trial.mcp_servers:
        _set(root, "harbor.mcp_servers", ", ".join(trial.mcp_servers))
        root_meta["mcp_servers"] = list(trial.mcp_servers)
    for link_key, link_val in sorted(trial.external_links.items()):
        attr_key = link_key if "." in link_key else f"harbor.link.{link_key}"
        _set(root, attr_key, link_val)
        root_meta[link_key] = link_val
    if trial.rewards:
        root_meta["rewards"] = trial.rewards
    _set(root, "traceroot.span.metadata", json.dumps(root_meta, ensure_ascii=False))
    _append_lifecycle_spans(rs, root, trial)
    if trial.exceptions:
        root.status.code = Status.STATUS_CODE_ERROR
        root.status.message = ", ".join(trial.exception_types)[:500]
    all_spans = [s for ss in rs.scope_spans for s in ss.spans]
    final = [c for c in (_get(s, COST) for s in all_spans) if isinstance(c, (int, float))]
    request = ExportTraceServiceRequest(resource_spans=[rs])
    return BuiltTrace(
        request,
        trace_id_hex(trial.uuid),
        len(all_spans),
        float(sum(final)) if final else None,
        case,
        warnings,
    )
