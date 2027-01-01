"""Read a finished Harbor job directory. JSON only: no Harbor import, so schema drift
becomes a recorded warning instead of a crash."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .atif_v2 import FILE_NAME as V2_FILE_NAME
from .atif_v2 import Document, read_document
from .fields import parse_time

# Exceptions after which Harbor has no reward at all (the verifier produced nothing).
MISSING_REWARD_EXCEPTIONS = frozenset({"RewardFileNotFoundError", "RewardFileEmptyError"})


class JobReadError(Exception):
    """The directory is not a readable Harbor job."""


@dataclass
class Trial:
    dir: Path
    raw: dict[str, Any]
    uuid: str
    name: str
    task_name: str
    task_lock: dict[str, Any] | None
    task_checksum: str
    source: str | None
    agent_name: str
    agent_version: str | None
    model: str | None
    agent_config: dict[str, Any]
    rewards: dict[str, float] | None
    reward_valid: bool
    exceptions: list[dict[str, Any]]
    started_at: datetime | None
    finished_at: datetime | None
    cost_usd: float | None
    n_input_tokens: int | None
    n_cache_tokens: int | None
    n_output_tokens: int | None
    trajectory: dict[str, Any] | Document | None
    subagent_trajectories: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # A reward map was recorded but none of its values is a number.
    rewards_unusable: bool = False
    reward_keys: tuple[str, ...] = ()  # every reward name Harbor wrote, numeric or not
    step_trajectories: list[tuple[int, str, dict[str, Any] | Document]] = field(
        default_factory=list
    )
    # Earlier releases could not read this trajectory and imported a minimal trace. So one that is
    # too large must not refuse the job now, and a posted trace may have to be replaced.
    trajectory_optional: bool = False
    phases: dict[str, tuple[datetime | None, datetime | None]] = field(default_factory=dict)
    verifier_grade: dict[str, Any] | None = None
    verifier_stdout: str | None = None
    verifier_stderr: str | None = None
    environment_type: str | None = None
    mcp_servers: tuple[str, ...] = ()
    external_links: dict[str, str] = field(default_factory=dict)
    # Files next to a step trajectory that already embeds its subagents. They are not read.
    ignored_step_files: int = 0

    @property
    def exception_types(self) -> list[str]:
        return [str(e.get("exception_type")) for e in self.exceptions]

    @property
    def duration_ms(self) -> int | None:
        if self.started_at and self.finished_at:
            return max(0, int((self.finished_at - self.started_at).total_seconds() * 1000))
        return None


@dataclass
class Job:
    dir: Path
    id: str
    name: str
    config: dict[str, Any]
    lock: dict[str, Any] | None
    result: dict[str, Any]
    trials: list[Trial]
    warnings: list[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int | None:
        for key in ("n_samples", "n_attempts"):  # n_attempts is the legacy spelling
            value = self.config.get(key)
            if isinstance(value, int) and value >= 1:
                return value
        return None

    @property
    def stats(self) -> dict[str, Any]:
        return _obj(self.result.get("stats"))

    @property
    def unfinished(self) -> bool:
        """Harbor writes null until completion. Older saves can omit the field."""
        return "finished_at" in self.result and self.result["finished_at"] is None

    @property
    def trial_count_mismatch(self) -> str | None:
        """Describe a mismatch when Harbor recorded a valid completed-trial count."""
        completed = self.stats.get("n_completed_trials")
        if type(completed) is int and completed >= 0 and completed != len(self.trials):
            return (
                f"Trial count mismatch: {len(self.trials)} readable trial results out of "
                f"{completed} completed trials recorded in n_completed_trials."
            )
        return None

    @property
    def n_retries(self) -> int:
        return int(self.stats.get("n_retries") or 0)

    @property
    def cost_usd(self) -> float | None:
        value = self.stats.get("cost_usd")
        return float(value) if isinstance(value, (int, float)) else None


def _encodable(value: Any) -> Any:
    """The value with every lone surrogate in its strings and keys replaced by "?"."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, list):
        return [_encodable(v) for v in value]
    if isinstance(value, dict):
        return {_encodable(k): _encodable(v) for k, v in value.items()}
    return value


def _read_json(path: Path) -> Any:
    """Parse a JSON file into values that can be sent as UTF-8.

    JSON may escape half of a surrogate pair, for example when an agent cut its output
    inside an emoji. json.loads keeps it, but neither protobuf nor an HTTP body can encode
    it, so one such character would fail the import of the whole job.
    """
    text = path.read_text(encoding="utf-8")
    value = json.loads(text)
    return _encodable(value) if "\\ud" in text or "\\uD" in text else value


def _load(path: Path) -> Any:
    try:
        return _read_json(path)
    except (OSError, ValueError, RecursionError) as exc:
        raise JobReadError(f"cannot read {path}: {exc}") from exc


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _obj(value: Any) -> dict[str, Any]:
    """The value when it is a JSON object, else an empty dict (schema drift is tolerated)."""
    return value if isinstance(value, dict) else {}


def _int(value: Any) -> int | None:
    n = _number(value)
    return None if n is None else int(n)


def _agent_totals(raw: dict[str, Any]) -> tuple[float | None, int | None, int | None, int | None]:
    """Mirror Harbor's per-trial totals: the single agent result, else the sum over steps."""
    contexts: list[dict[str, Any]] = []
    if isinstance(raw.get("agent_result"), dict):
        contexts = [raw["agent_result"]]
    else:
        contexts = [
            s["agent_result"]
            for s in raw.get("step_results") or []
            if isinstance(s, dict) and isinstance(s.get("agent_result"), dict)
        ]
    if not contexts:
        return None, None, None, None
    cost: float | None = None
    n_in: int | None = None
    n_cache: int | None = None
    n_out: int | None = None
    for ctx in contexts:
        if (c := _number(ctx.get("cost_usd"))) is not None:
            cost = (cost or 0.0) + c
        if (i := _int(ctx.get("n_input_tokens"))) is not None:
            n_in = (n_in or 0) + i
        if (k := _int(ctx.get("n_cache_tokens"))) is not None:
            n_cache = (n_cache or 0) + k
        if (o := _int(ctx.get("n_output_tokens"))) is not None:
            n_out = (n_out or 0) + o
    return cost, n_in, n_cache, n_out


def _recorded_exceptions(raw: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(raw.get("exception_info"), dict):
        found.append(raw["exception_info"])
    for step in raw.get("step_results") or []:
        if isinstance(step, dict) and isinstance(step.get("exception_info"), dict):
            found.append(step["exception_info"])
    return found


def _read_trajectories(
    agent_dir: Path, warnings: list[str]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    main = agent_dir / "trajectory.json"
    trajectory: dict[str, Any] | None = None
    if not main.is_symlink() and main.is_file():
        try:
            data = _read_json(main)
            trajectory = data if isinstance(data, dict) else None
        except (OSError, ValueError, RecursionError):
            warnings.append("trajectory.json is unreadable; importing without it")
    subs: list[dict[str, Any]] = []
    for path in sorted(agent_dir.glob("trajectory.*.json")):
        if path.is_symlink():
            continue
        try:
            data = _read_json(path)
        except (OSError, ValueError, RecursionError):
            warnings.append(f"{path.name} is unreadable and was skipped")
            continue
        if isinstance(data, dict):
            subs.append(data)
    return trajectory, subs


def _read_v1(agent_dir: Path, warnings: list[str]) -> tuple[dict[str, Any] | None, int]:
    trajectory, subs = _read_trajectories(agent_dir, warnings)
    ignored = count_not_embedded(trajectory, subs) if trajectory else 0
    if trajectory and subs and not trajectory.get("subagent_trajectories"):
        trajectory["subagent_trajectories"] = subs
    return trajectory, ignored


def _read_step_trajectories[T: (dict[str, Any], Document)](
    trial_dir: Path,
    step_results: Any,
    resumes: bool,
    warnings: list[str],
    read: Callable[[Path, list[str]], tuple[T | None, int]],
    extends: Callable[[T, T], bool],
) -> tuple[list[tuple[int, str, T]], int]:
    """The step trajectories, and how many files next to them are ignored."""
    if not isinstance(step_results, list):
        return [], 0
    trajectories: list[tuple[int, str, T]] = []
    ignored: list[int] = []
    for index, step in enumerate(step_results, start=1):
        name = _obj(step).get("step_name")
        if not isinstance(name, str) or name in {"", ".", ".."} or "/" in name or "\\" in name:
            continue
        relative = Path("steps", name, "agent")
        agent_dir = trial_dir / relative
        try:
            if agent_dir.resolve() != trial_dir.resolve() / relative:
                warnings.append(f"step {index}: redirected agent directory was skipped")
                continue
        except (OSError, RuntimeError, ValueError):
            warnings.append(f"step {index}: agent directory was unreadable")
            continue
        trajectory, extra = read(agent_dir, warnings)
        if not trajectory:
            continue
        if resumes and trajectories:
            previous_index, previous_name, previous = trajectories[-1]
            if extends(previous, trajectory):
                # Harbor can save cumulative snapshots of a resumed session.
                # The latest snapshot already contains the previous model calls.
                trajectories[-1] = (previous_index, previous_name, trajectory)
                ignored[-1] = extra
                continue
        trajectories.append((index, name, trajectory))
        ignored.append(extra)
    return trajectories, sum(ignored)


def count_not_embedded(trajectory: dict[str, Any], files: list[dict[str, Any]]) -> int:
    """How many subagent files are ignored because the trajectory embeds others."""
    embedded = trajectory.get("subagent_trajectories")
    if not embedded:
        return 0
    return sum(not isinstance(embedded, list) or f not in embedded for f in files)


def _extends_session(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    session = previous.get("session_id")
    old_steps, new_steps = previous.get("steps"), current.get("steps")
    return bool(
        session
        and current.get("session_id") == session
        and isinstance(old_steps, list)
        and old_steps
        and isinstance(new_steps, list)
        and new_steps[: len(old_steps)] == old_steps
    )


def _read_v2(
    trial_dir: Path, step_results: Any, resumes: bool, warnings: list[str]
) -> tuple[Document | None, list[tuple[int, str, Document]]]:
    found: list[str] = []
    steps, _ = _read_step_trajectories(
        trial_dir,
        step_results,
        resumes,
        found,
        lambda agent_dir, warnings: (read_document(agent_dir, warnings), 0),
        lambda old, new: new.extends(old),
    )
    document = None if steps else read_document(trial_dir / "agent", found)
    warnings.extend(w for w in found if w not in warnings)
    return document, steps


def _task_lock_for(
    trial_dir: Path, task_name: str, job_lock: dict[str, Any] | None, used: set[int]
) -> dict[str, Any] | None:
    own = trial_dir / "lock.json"
    if own.is_file():
        try:
            data = _read_json(own)
            if isinstance(data, dict) and isinstance(data.get("task"), dict):
                return dict(data["task"])
        except (OSError, ValueError, RecursionError):
            pass
    entries = _obj(job_lock).get("trials")
    for idx, entry in enumerate(entries if isinstance(entries, list) else []):
        task = entry.get("task") if isinstance(entry, dict) else None
        if idx not in used and isinstance(task, dict) and task.get("name") == task_name:
            used.add(idx)
            return task
    return None


_CREDENTIAL_MARKERS = ("key", "token", "secret", "password", "credential", "authorization", "cookie")


def _looks_sensitive_key(key: str) -> bool:
    low = key.lower()
    return any(marker in low for marker in _CREDENTIAL_MARKERS)


def _read_plain_text(path: Path, max_bytes: int = 16384) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        text = path.read_bytes()[:max_bytes].decode("utf-8", errors="replace").strip()
        return text or None
    except OSError:
        return None


def _read_plain_json_dict(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = _read_json(path)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def _read_phases(raw: dict[str, Any]) -> dict[str, tuple[datetime | None, datetime | None]]:
    out: dict[str, tuple[datetime | None, datetime | None]] = {}
    for phase in ("environment_setup", "agent_setup", "agent_execution", "verifier"):
        entry = raw.get(phase)
        if not isinstance(entry, dict):
            continue
        start = parse_time(entry.get("started_at"))
        end = parse_time(entry.get("finished_at"))
        if start is not None or end is not None:
            out[phase] = (start, end)
    return out


def _read_mcp_server_names(raw: dict[str, Any], task_lock: dict[str, Any] | None) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    agent_cfg = _obj(_obj(raw.get("config")).get("agent"))
    for entry in agent_cfg.get("mcp_servers") or []:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name and name not in seen:
            names.append(name)
            seen.add(name)
    # Inspect task.toml [[environment.mcp_servers]] names only (never headers/URLs).
    lock_path = (task_lock or {}).get("path")
    if isinstance(lock_path, str) and lock_path:
        task_dir = Path(lock_path)
        toml_path = task_dir / "task.toml"
        try:
            if (
                not task_dir.is_symlink()
                and not toml_path.is_symlink()
                and toml_path.is_file()
                and toml_path.resolve() == task_dir.resolve() / toml_path.name
            ):
                import tomllib

                parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
                env_tbl = parsed.get("environment")
                if isinstance(env_tbl, dict):
                    for srv in env_tbl.get("mcp_servers") or []:
                        sname = srv.get("name") if isinstance(srv, dict) else None
                        if isinstance(sname, str) and sname and sname not in seen:
                            names.append(sname)
                            seen.add(sname)
        except (OSError, RuntimeError, ValueError):
            pass
    return tuple(names)


def _read_external_links(trial_dir: Path, raw: dict[str, Any]) -> dict[str, str]:
    links: dict[str, str] = {}
    for rel in (Path("artifacts", "links.json"), Path("verifier", "links.json")):
        data = _read_plain_json_dict(trial_dir / rel)
        if data:
            for k, v in data.items():
                if (
                    isinstance(k, str)
                    and k
                    and not _looks_sensitive_key(k)
                    and isinstance(v, str)
                    and v
                ):
                    links[k] = v[:2000]
    agent_meta = _obj(_obj(raw.get("agent_result")).get("metadata"))
    for k, v in agent_meta.items():
        if (
            isinstance(k, str)
            and not _looks_sensitive_key(k)
            and isinstance(v, str)
            and v
            and (k.endswith(("_url", "_id")) or k in ("viewer_url", "replay_url", "session_id"))
        ):
            links.setdefault(k, v[:2000])
    return links


def _trial_from(
    trial_dir: Path, raw: dict[str, Any], job_lock: dict[str, Any] | None, used: set[int]
) -> Trial:
    warnings: list[str] = []
    uuid = str(raw.get("id") or "")
    if not uuid:
        raise JobReadError(f"{trial_dir}: trial result has no id")
    for key in ("agent_info", "verifier_result", "config"):
        if raw.get(key) is not None and not isinstance(raw[key], dict):
            warnings.append(f"{key} is not an object and was ignored")
    agent_info = _obj(raw.get("agent_info"))
    model_info = _obj(agent_info.get("model_info"))
    model = model_info.get("name")
    if model and model_info.get("provider"):
        model = f"{model_info['provider']}/{model}"
    verifier = _obj(raw.get("verifier_result"))
    rewards_raw = verifier.get("rewards")
    rewards: dict[str, float] | None = None
    rewards_unusable = False
    reward_keys: tuple[str, ...] = ()
    if isinstance(rewards_raw, dict) and rewards_raw:
        numeric = {k: n for k, v in rewards_raw.items() if (n := _number(v)) is not None}
        if len(numeric) != len(rewards_raw):
            warnings.append("some reward values are not finite numbers and were left out")
        rewards = numeric or None
        reward_keys = tuple(str(k) for k in rewards_raw)
        rewards_unusable = not numeric
    exceptions = _recorded_exceptions(raw)
    if "reward_valid" in raw:
        reward_valid = bool(raw["reward_valid"])
    else:  # older results: Harbor's own rule needs the policy table, so be conservative
        reward_valid = bool(rewards) and not exceptions
        warnings.append("result has no reward_valid; validity inferred from exceptions")
    cost, n_in, n_cache, n_out = _agent_totals(raw)
    trajectory: dict[str, Any] | Document | None
    trajectory, subs = _read_trajectories(trial_dir / "agent", warnings)
    agent_cfg = _obj(_obj(raw.get("config")).get("agent"))
    env_cfg = _obj(_obj(raw.get("config")).get("environment"))
    env_type_raw = env_cfg.get("type")
    environment_type = env_type_raw if isinstance(env_type_raw, str) and env_type_raw else None
    step_results, resumes = raw.get("step_results"), agent_cfg.get("resume_trajectory") is True
    step_trajectories: list[tuple[int, str, dict[str, Any] | Document]] = []
    only_v2: list[str] = []

    def read_v1_step(agent_dir: Path, warnings: list[str]) -> tuple[dict[str, Any] | None, int]:
        found, ignored = _read_v1(agent_dir, warnings)
        if not found and os.path.lexists(agent_dir / V2_FILE_NAME):
            only_v2.append(agent_dir.parent.name)
        return found, ignored

    v1_steps, ignored_step_files = _read_step_trajectories(
        trial_dir, step_results, resumes, warnings, read_v1_step, _extends_session
    )
    step_trajectories += v1_steps
    from_v2 = False
    # Harbor often writes both versions. A trial that has v1 may already be imported from it, and
    # the spans of the two differ, so switching would leave stale spans and count usage twice.
    if not trajectory and not step_trajectories:
        document, step_documents = _read_v2(trial_dir, step_results, resumes, warnings)
        if from_v2 := bool(document or step_documents):
            trajectory, subs = document, []
            step_trajectories += step_documents
    elif only_v2:
        warnings.append(
            f"steps without an ATIF v1 trajectory were left out: {', '.join(only_v2)}. Their "
            "ATIF v2 files are not read because the trial has a v1 trajectory"
        )
    task_name = str(raw.get("task_name") or "")
    verifier_dir = trial_dir / "verifier"
    task_lock = _task_lock_for(trial_dir, task_name, job_lock, used)
    return Trial(
        dir=trial_dir,
        raw=raw,
        uuid=uuid,
        name=str(raw.get("trial_name") or trial_dir.name),
        task_name=task_name,
        task_lock=task_lock,
        task_checksum=str(raw.get("task_checksum") or ""),
        source=raw.get("source"),
        agent_name=str(agent_info.get("name") or "unknown"),
        agent_version=agent_info.get("version"),
        model=model,
        agent_config=agent_cfg,
        rewards=rewards,
        reward_valid=reward_valid,
        exceptions=exceptions,
        started_at=parse_time(raw.get("started_at")),
        finished_at=parse_time(raw.get("finished_at")),
        cost_usd=cost,
        n_input_tokens=n_in,
        n_cache_tokens=n_cache,
        n_output_tokens=n_out,
        trajectory=trajectory,
        subagent_trajectories=subs,
        warnings=warnings,
        rewards_unusable=rewards_unusable,
        reward_keys=reward_keys,
        step_trajectories=step_trajectories,
        trajectory_optional=from_v2,
        phases=_read_phases(raw),
        verifier_grade=_read_plain_json_dict(verifier_dir / "grade.json"),
        verifier_stdout=_read_plain_text(verifier_dir / "test-stdout.txt"),
        verifier_stderr=_read_plain_text(verifier_dir / "test-stderr.txt", max_bytes=8192),
        environment_type=environment_type,
        mcp_servers=_read_mcp_server_names(raw, task_lock),
        external_links=_read_external_links(trial_dir, raw),
        ignored_step_files=ignored_step_files,
    )


def read_job(job_dir: str | Path) -> Job:
    """Read a finished Harbor job directory (JSON files only, no Harbor import).

    Args:
        job_dir: path to the job directory.

    Returns:
        The parsed job and its trials.
    """
    root = Path(job_dir).expanduser().resolve()
    if not root.is_dir():
        raise JobReadError(f"{root} is not a directory")
    result = _load(root / "result.json")
    if not isinstance(result, dict):
        raise JobReadError(f"{root / 'result.json'} is not a JSON object")
    warnings: list[str] = []
    config = _load(root / "config.json") if (root / "config.json").is_file() else {}
    if not isinstance(config, dict):
        warnings.append("config.json is not an object and was ignored")
        config = {}
    lock = _load(root / "lock.json") if (root / "lock.json").is_file() else None
    if lock is not None and not isinstance(lock, dict):
        warnings.append("lock.json is not an object and was ignored")
        lock = None
    if lock is None:
        warnings.append("no lock.json: task identity falls back to name and checksum")
    trials: list[Trial] = []
    used: set[int] = set()
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        path = sub / "result.json"
        if not path.is_file():
            warnings.append(f"{sub.name}: no result.json, skipped")
            continue
        try:
            raw = _read_json(path)
        except (OSError, ValueError, RecursionError):
            warnings.append(f"{sub.name}: unreadable result.json, skipped")
            continue
        if isinstance(raw, dict) and raw.get("id") and raw.get("task_name"):
            trials.append(_trial_from(sub, raw, lock, used))
        else:
            warnings.append(f"{sub.name}: result.json has no id or task_name, skipped")
    if not trials:
        raise JobReadError(f"{root} has no trial results")
    seen: dict[str, str] = {}
    for t in trials:
        if t.uuid in seen:
            raise JobReadError(f"trial id {t.uuid} appears in {seen[t.uuid]} and {t.dir.name}")
        seen[t.uuid] = t.dir.name
    job_id = str(result.get("id") or config.get("job_name") or root.name)
    return Job(
        dir=root,
        id=job_id,
        name=str(config.get("job_name") or root.name),
        config=config,
        lock=lock,
        result=result,
        trials=trials,
        warnings=warnings,
    )
