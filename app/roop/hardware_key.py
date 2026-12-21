"""P8A pure hardware/software identity, provider admission and profile cache (stdlib only).

Unknown fields are None and never imply capacity. A route is admitted only when every
probe step is exactly True; anything missing or False falls back and is never claimed.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple

KEY_VERSION = 1
CACHE_SCHEMA = 1
PROBE_STEPS = ("created", "warmed", "numerically_verified", "operators_on_provider")


def _opt_nonneg_int(name: str, value: Optional[int]) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int or None, got {value!r}")


def _canonical_digest(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HardwareKey:
    """Permanent hardware identity. GPU identity is a physical UUID/PCI id, never an index."""

    os: str
    platform: str
    arch: str
    cpu_isa: Optional[str] = None
    cpu_quota: Optional[int] = None
    host_ram_bytes: Optional[int] = None
    gpu_backend: Optional[str] = None
    gpu_uuid: Optional[str] = None
    gpu_pci: Optional[str] = None
    sm: Optional[str] = None
    dedicated_bytes: Optional[int] = None
    integrated: Optional[bool] = None
    codecs: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _opt_nonneg_int("cpu_quota", self.cpu_quota)
        _opt_nonneg_int("host_ram_bytes", self.host_ram_bytes)
        _opt_nonneg_int("dedicated_bytes", self.dedicated_bytes)

    def has_stable_gpu_identity(self) -> bool:
        ident = self.gpu_uuid or self.gpu_pci
        return bool(ident) and not ident.isdigit()

    def digest(self) -> str:
        return _canonical_digest({"kind": "hardware", "v": KEY_VERSION, "fields": _fields(self)})


@dataclass(frozen=True)
class SoftwareKey:
    """Runtime identity: driver, library/build versions, FFmpeg build and app schema."""

    driver: Optional[str]
    runtime: Mapping[str, str]
    ffmpeg_build: Optional[str]
    app_schema: int

    def digest(self) -> str:
        return _canonical_digest(
            {"kind": "software", "v": KEY_VERSION, "fields": _fields(self)}
        )


def _fields(obj: Any) -> dict:
    return {k: getattr(obj, k) for k in obj.__dataclass_fields__}


def profile_key(
    hardware: HardwareKey,
    software: SoftwareKey,
    *,
    policy_version: str,
    model_artifacts: Mapping[str, str],
    shape: Tuple[int, ...],
    provider: str,
    plan: str,
) -> str:
    """Stable cache key over every identity input the playbook lists."""
    return _canonical_digest(
        {
            "v": KEY_VERSION,
            "hardware": hardware.digest(),
            "software": software.digest(),
            "policy": policy_version,
            "artifacts": dict(model_artifacts),
            "shape": list(shape),
            "provider": provider,
            "plan": plan,
        }
    )


@dataclass(frozen=True)
class ProviderStatus:
    """requested / admitted / active / fallback model. `fallback` is None unless a CPU route ran."""

    requested: str
    admitted: bool
    active: bool
    fallback: Optional[str]
    reason: str


def admit_provider(
    hardware: HardwareKey,
    requested: str,
    probe: Mapping[str, Optional[bool]],
    *,
    explicit_gpu: bool,
    cpu_route_qualified: bool = False,
) -> ProviderStatus:
    """Admit a provider only if every probe step is True and the GPU identity is stable."""
    if requested != "cpu" and not hardware.has_stable_gpu_identity():
        reason = "GPU identity unknown (no stable UUID/PCI); not admitted"
    else:
        failed = [step for step in PROBE_STEPS if probe.get(step) is not True]
        if not failed:
            return ProviderStatus(requested, True, False, None, "admitted; not yet active")
        reason = "probe not passed: " + ", ".join(failed)
    if explicit_gpu:
        return ProviderStatus(requested, False, False, None, reason + "; explicit GPU, no CPU substitution")
    fallback = "cpu" if cpu_route_qualified else None
    return ProviderStatus(requested, False, False, fallback, reason)


def confirm_active(status: ProviderStatus, ops_on_requested: int, ops_total: int) -> ProviderStatus:
    """Active only when the real operator assignment covers every op on the admitted provider."""
    if not status.admitted:
        return status
    if ops_total > 0 and 0 <= ops_on_requested == ops_total:
        return replace(status, active=True)
    return replace(status, active=False, fallback="operator_fallback", reason="operators not all on provider")


class ProfileCache:
    """JSON cache with per-entry digest, atomic replace and a lock around build.

    shortcut: in-process threading lock only, no cross-process file lock; multiple processes can race
    on one cache file. Upgrade when two app processes share a profile directory.
    """

    def __init__(self, path: os.PathLike) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA:
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}

    def _write(self, entries: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"schema": CACHE_SCHEMA, "entries": entries}, handle, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def get_or_build(self, key: str, build: Callable[[], Any]) -> Any:
        """Return a digest-valid cached payload, else build, store atomically and return it."""
        with self._lock:
            entries = self._load()
            entry = entries.get(key)
            if isinstance(entry, dict) and entry.get("digest") == _canonical_digest(entry.get("payload")):
                return entry["payload"]
            payload = build()
            if payload is None:
                raise ValueError("build() must return a payload, not None")
            entries[key] = {"payload": payload, "digest": _canonical_digest(payload)}
            self._write(entries)
            return payload

    def invalidate(self, key: str) -> bool:
        """Drop one stale entry; other entries and the file itself are left in place."""
        with self._lock:
            entries = self._load()
            if entries.pop(key, None) is None:
                return False
            self._write(entries)
            return True
