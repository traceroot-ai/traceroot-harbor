"""Harbor reward state -> TraceRoot result fields. Never rescales, never maps missing to 0."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .jobdir import MISSING_REWARD_EXCEPTIONS, Trial

SCORER_VERSION = "1"

# Reward states, from Harbor's own validity rule (Trial.reward_valid).
VALID = "valid"
MISSING = "missing"
INVALID = "invalid"
ERRORED = "errored"


@dataclass(frozen=True)
class MappedResult:
    state: str
    status: str  # TraceRoot result status
    task_error: str | None
    scores: list[dict[str, Any]] = field(default_factory=list)


def classify(trial: Trial) -> str:
    """Name the reward state of a trial."""
    if trial.rewards and trial.reward_valid:
        return VALID
    if trial.rewards or trial.rewards_unusable:
        return INVALID  # rewards were written but Harbor's error policy says do not trust them
    if trial.exceptions and not set(trial.exception_types) <= MISSING_REWARD_EXCEPTIONS:
        return ERRORED
    return MISSING


def _error_text(trial: Trial) -> str | None:
    if not trial.exceptions:
        return None
    parts = []
    for exc in trial.exceptions:
        parts.append(
            f"{exc.get('exception_type')}: {str(exc.get('exception_message') or '')[:500]}"
        )
    return "; ".join(parts)[:9000]


def verifier_explanation(trial: Trial, max_chars: int = 4800) -> str | None:
    """Summarize verifier output (grade.json / stdout / stderr) for score explanations."""
    parts: list[str] = []
    if trial.verifier_grade is not None:
        failed = trial.verifier_grade.get("failed")
        if isinstance(failed, list) and failed:
            parts.append("failed: " + ", ".join(str(x) for x in failed))
        elif isinstance(failed, list):
            parts.append("all checks passed")
        parts.append(json.dumps(trial.verifier_grade, ensure_ascii=False, sort_keys=True))
    elif trial.verifier_stdout:
        parts.append(trial.verifier_stdout)
    if trial.verifier_stderr:
        parts.append(f"stderr: {trial.verifier_stderr}")
    if not parts:
        return None
    return "\n".join(parts)[:max_chars]


def map_trial(trial: Trial, scorer_names: list[str]) -> MappedResult:
    """Map a trial to a TraceRoot result status and score rows.

    Args:
        trial: the trial to map.
        scorer_names: scorer names of its partition.

    Returns:
        The mapped status, task error and scores.
    """
    state = classify(trial)
    error = _error_text(trial)
    explanation = verifier_explanation(trial)
    if state == VALID:
        scores = [
            {
                "scorer_name": k,
                "scorer_version": SCORER_VERSION,
                "numeric_value": float(v),
                **({"explanation": explanation} if explanation else {}),
            }
            for k, v in (trial.rewards or {}).items()
        ]
        # A valid reward is a measurement; pass/fail needs a threshold Harbor does not define.
        return MappedResult(state, "not_scored", None, scores)
    if state == INVALID:
        reason = ", ".join(trial.exception_types) or (
            "non-numeric reward" if trial.rewards_unusable else "policy"
        )
        scores = [
            {
                "scorer_name": k,
                "scorer_version": SCORER_VERSION,
                "error": f"invalid_reward: {reason}",
            }
            for k in (trial.rewards or trial.reward_keys or scorer_names)
        ]
        return MappedResult(state, "errored", error, scores)
    if state == ERRORED:
        scores = [
            {
                "scorer_name": k,
                "scorer_version": SCORER_VERSION,
                "error": f"no reward: {error}"[:4900],
            }
            for k in scorer_names
        ]
        return MappedResult(state, "errored", error, scores)
    return MappedResult(state, "not_scored", error, [])
