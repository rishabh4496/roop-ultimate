"""Process-safe admission fence shared by renders and the source updater."""

from __future__ import annotations

import json
import os
import threading
from functools import wraps
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
_THREAD_LOCK = threading.Lock()
_KNOWN_TRANSACTION_PHASES = {
    "PREFLIGHT", "SNAPSHOTTING", "STAGING", "ACTIVATING", "POST_UPDATE_HEALTH",
    "POST_UPDATE_STEPS", "POST_UPDATE_MUTATION", "ROLLING_BACK", "ROLLBACK_FAILED",
    "RECOVERY_REQUIRED", "HEALTHY", "FAILED", "ROLLED_BACK", "ABORTED_PRE_ACTIVATION",
}
_BLOCKED_RUNTIME_PHASES = {
    "PREFLIGHT", "SNAPSHOTTING", "STAGING", "ACTIVATING", "POST_UPDATE_HEALTH",
    "POST_UPDATE_STEPS", "POST_UPDATE_MUTATION", "ROLLING_BACK", "ROLLBACK_FAILED",
    "RECOVERY_REQUIRED",
}


class UpdateLockError(RuntimeError):
    """An exclusive update/runtime lease could not be acquired safely."""


class ActivityLease:
    """An OS file lock whose lifetime fences source activation or a live render."""

    def __init__(self, handle, windows: bool):
        self._handle = handle
        self._windows = windows
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            if self._windows:
                import msvcrt
                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            try:
                self._handle.close()
            finally:
                _THREAD_LOCK.release()

    def __enter__(self) -> "ActivityLease":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def _lock_path(root: Path) -> Path:
    resolved_root = root.resolve(strict=True)
    snapshot_root = root / ".update-snapshots"
    if snapshot_root.is_symlink():
        raise UpdateLockError("updater lock directory is a symlink")
    snapshot_root.mkdir(parents=True, exist_ok=True)
    resolved_snapshot_root = snapshot_root.resolve(strict=True)
    try:
        resolved_snapshot_root.relative_to(resolved_root)
    except ValueError as exc:
        raise UpdateLockError("updater lock directory is outside the repository") from exc
    return resolved_snapshot_root / ".transaction.lock"


def try_acquire_activity_lease(root: Path = ROOT, path: Path | None = None) -> ActivityLease | None:
    """Acquire the common process lock without waiting; return None when busy."""
    lock_path = _lock_path(Path(root)) if path is None else Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not _THREAD_LOCK.acquire(blocking=False):
        return None
    handle = None
    try:
        if lock_path.is_symlink():
            raise UpdateLockError("updater lock file is a symlink")
        handle = lock_path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                handle.close()
                _THREAD_LOCK.release()
                return None
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                _THREAD_LOCK.release()
                return None
        return ActivityLease(handle, os.name == "nt")
    except Exception:
        if handle is not None:
            handle.close()
        _THREAD_LOCK.release()
        raise


def acquire_update_lease(root: Path = ROOT, path: Path | None = None) -> ActivityLease:
    lease = try_acquire_activity_lease(root, path=path)
    if lease is None:
        raise UpdateLockError("another update or render is active")
    return lease


def try_acquire_runtime_lease(root: Path = ROOT) -> ActivityLease | None:
    """Fence a new render against updater work already recorded on disk."""
    root = Path(root)
    lease = try_acquire_activity_lease(root)
    if lease is None:
        return None
    transaction_path = root / ".update-transaction.json"
    if transaction_path.exists():
        try:
            state: Any = json.loads(transaction_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            lease.release()
            return None
        if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
                or state.get("schema_version") != 1
                or not isinstance(state.get("phase"), str)
                or state.get("phase") not in _KNOWN_TRANSACTION_PHASES
                or not isinstance(state.get("updated_at"), str)
                or not state.get("updated_at")
                or state.get("phase") in _BLOCKED_RUNTIME_PHASES):
            lease.release()
            return None
    return lease


class BorrowedLease:
    """A render child's admission: the process that started it holds the lock until every child has ended."""

    def release(self) -> None:
        pass


def render_lease(root: Path = ROOT) -> ActivityLease | BorrowedLease | None:
    """The lock for a headless render, or its parent's when it is one chunk of a split render."""
    lease = try_acquire_runtime_lease(root)
    holder = os.environ.get("ROOP_RUNTIME_LEASE_HOLDER", "")
    if lease is None and holder.isdigit():
        import psutil
        if int(holder) in [parent.pid for parent in psutil.Process().parents()]:
            return BorrowedLease()
    return lease


def runtime_lease_guard(generator):
    """Hold runtime admission for a generator callback's complete lifetime."""
    @wraps(generator)
    def guarded(*args, **kwargs):
        lease = try_acquire_runtime_lease()
        if lease is None:
            raise UpdateLockError("an update transaction is active or awaiting recovery")
        try:
            yield from generator(*args, **kwargs)
        finally:
            lease.release()
    return guarded
