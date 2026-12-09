"""Resume hint stored outside the job directory.

Result and trace ids are deterministic and checked by readback. The server-assigned run id is
kept here; if the file is lost, ``import`` recovers it through the idempotent run registration
and ``verify`` asks for an import first.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def default_state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "traceroot-harbor"


def _component(text: str) -> str:
    """One safe file-name component: no separators, bounded, collision-resistant."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", text)[:60].strip(".") or "_"
    return f"{safe}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def _valid_partitions(parts: Any) -> bool:
    """The loaded file must have the shape the importer indexes into; otherwise it is ignored."""
    return isinstance(parts, dict) and all(
        isinstance(p, dict)
        and isinstance(p.get("trials", {}), dict)
        and all(isinstance(t, dict) for t in p.get("trials", {}).values())
        for p in parts.values()
    )


class StateBusyError(Exception):
    """Another importer holds this job's local state lock."""


class State:
    def __init__(self, root: Path, host: str, fingerprint: str, job_id: str) -> None:
        base = root.resolve()
        self.path = base / _component(host) / fingerprint / f"{_component(job_id)}.json"
        if not self.path.resolve().is_relative_to(base):  # defence in depth
            raise ValueError("state path escapes the state directory")
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        """Read persisted progress, defaulting to empty state."""
        try:
            loaded = json.loads(self.path.read_text()) if self.path.is_file() else None
        except (OSError, ValueError, RecursionError):
            loaded = None
        if isinstance(loaded, dict) and _valid_partitions(loaded.get("partitions")):
            return loaded
        return {"partitions": {}}

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Reserve the local job state for an import and reload it under the lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the lock file in place so every process locks the same inode. Closing
        # the handle releases the OS lock, including when a process exits unexpectedly.
        with self.path.with_suffix(".lock").open("a+b") as lock:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
                raise StateBusyError(
                    "another import is using this job's state; retry after it exits"
                ) from exc
            self.data = self._load()
            yield

    def partition(self, key: str) -> dict[str, Any]:
        part: dict[str, Any] = self.data["partitions"].setdefault(key, {"trials": {}})
        return part

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(self.data, sort_keys=True, indent=2))
        os.replace(tmp, self.path)
