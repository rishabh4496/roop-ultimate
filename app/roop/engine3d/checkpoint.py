"""Atomic, identity-bound persistence for isolated 3DMM temporal state.

Checkpoint payloads contain numerical state and metadata only; image data is not
accepted.  This module is deliberately independent of the active render path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_SCHEMA_VERSION = 1


class CheckpointError(ValueError):
    """Base class for invalid or unusable checkpoint records."""


class CheckpointMismatchError(CheckpointError):
    """The checkpoint belongs to another source, config, track, or schema."""


class CheckpointInvalidatedError(CheckpointError):
    """Temporal continuity rules prohibit resuming this checkpoint."""


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    """All content identities that must agree before state can be resumed."""

    project_hash: str
    input_hash: str
    shot_id: str
    track_id: str
    pts: float
    frame_index: int
    config_hash: str
    schema_hash: str
    model_hash: str
    calibration_hash: str
    source_identity_hash: str
    target_identity_hash: str
    source_cache_key: str
    target_cache_key: str
    rig_hash: str

    def __post_init__(self) -> None:
        for name in ("project_hash", "input_hash", "shot_id", "track_id", "config_hash",
                     "schema_hash", "model_hash", "calibration_hash", "source_identity_hash",
                     "target_identity_hash", "source_cache_key", "target_cache_key", "rig_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not math.isfinite(self.pts):
            raise ValueError("pts must be finite seconds")
        if isinstance(self.frame_index, bool) or not isinstance(self.frame_index, int) or self.frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")

    def key(self) -> str:
        return hashlib.sha256(_encode(_canonical({
            "project_hash": self.project_hash,
            "input_hash": self.input_hash,
            "shot_id": self.shot_id,
            "track_id": self.track_id,
            "pts": self.pts,
            "frame_index": self.frame_index,
            "config_hash": self.config_hash,
            "schema_hash": self.schema_hash,
            "model_hash": self.model_hash,
            "calibration_hash": self.calibration_hash,
            "source_identity_hash": self.source_identity_hash,
            "target_identity_hash": self.target_identity_hash,
            "source_cache_key": self.source_cache_key,
            "target_cache_key": self.target_cache_key,
            "rig_hash": self.rig_hash,
        }))).hexdigest()


@dataclass(frozen=True, slots=True)
class CheckpointState:
    """Complete resumable state; callers must provide every state component."""

    raw_pose: Mapping[str, Any]
    smoothed_pose: Mapping[str, Any]
    raw_pivot_translation: Any
    smoothed_pivot_translation: Any
    pivot_rates: Any
    articulation: Mapping[str, Any]
    gaze: Mapping[str, Any]
    spherical_harmonics: Any
    wrinkle_confidence: Any
    ownership: Mapping[str, Any]
    rng_seed: int
    reset_metadata: Mapping[str, Any]
    previous_pts: float | None
    warmup_frames_remaining: int
    warmup_policy: str
    source_identity_hash: str
    target_identity_hash: str
    source_cache_key: str
    target_cache_key: str
    rig_hash: str
    raw_rate: Any
    filtered_rate: Any
    prior_flow_state: Mapping[str, Any] | None
    last_valid_state: Mapping[str, Any] | None

    def __post_init__(self) -> None:
        if isinstance(self.rng_seed, bool) or not isinstance(self.rng_seed, int) or not 0 <= self.rng_seed < 2**128:
            raise ValueError("rng_seed must be an integer in [0, 2**128)")
        if self.previous_pts is not None and not math.isfinite(self.previous_pts):
            raise ValueError("previous_pts must be finite or None")
        if (isinstance(self.warmup_frames_remaining, bool) or not isinstance(self.warmup_frames_remaining, int)
                or self.warmup_frames_remaining < 0):
            raise ValueError("warmup_frames_remaining must be a non-negative integer")
        if not isinstance(self.warmup_policy, str) or not self.warmup_policy:
            raise ValueError("warmup_policy must be explicit and non-empty")
        for name in ("source_identity_hash", "target_identity_hash", "source_cache_key",
                     "target_cache_key", "rig_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be explicit and non-empty")


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    identity: CheckpointIdentity
    state: CheckpointState
    identity_key: str
    next_pts: float


def _canonical(value: Any, *, field_name: str = "state") -> Any:
    """Convert numerical state into JSON values and reject imagery/unsafe types."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
            raise CheckpointError(f"{field_name} arrays must be finite numeric values")
        return {"__ndarray__": value.tolist(), "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return _canonical(value.item(), field_name=field_name)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise CheckpointError(f"{field_name} keys must be non-empty strings")
            if any(token in key.lower() for token in ("image", "pixels", "frame_rgb", "crop_rgb", "raw_frame")):
                raise CheckpointError("checkpoint metadata must not contain raw imagery")
            result[key] = _canonical(item, field_name=f"{field_name}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_canonical(item, field_name=field_name) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CheckpointError(f"{field_name} contains a non-finite float")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise CheckpointError(f"unsupported value in {field_name}: {type(value).__name__}")


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"__ndarray__", "dtype", "shape"}:
            array = np.asarray(value["__ndarray__"], dtype=np.dtype(value["dtype"]))
            if list(array.shape) != value["shape"] or not np.isfinite(array).all():
                raise CheckpointError("invalid numerical array encoding")
            return array
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def _encode(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def deterministic_rng_seed(identity: CheckpointIdentity) -> int:
    """Return a stable seed from project/shot/track/PTS/frame/config identity."""
    payload = _encode({key: value for key, value in _identity_record(identity).items()
                       if key in {"project_hash", "shot_id", "track_id", "pts", "frame_index", "config_hash"}})
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def _identity_record(identity: CheckpointIdentity) -> dict[str, Any]:
    return {"project_hash": identity.project_hash, "input_hash": identity.input_hash,
            "shot_id": identity.shot_id, "track_id": identity.track_id, "pts": identity.pts,
            "frame_index": identity.frame_index, "config_hash": identity.config_hash, "schema_hash": identity.schema_hash,
            "model_hash": identity.model_hash, "calibration_hash": identity.calibration_hash,
            "source_identity_hash": identity.source_identity_hash,
            "target_identity_hash": identity.target_identity_hash,
            "source_cache_key": identity.source_cache_key,
            "target_cache_key": identity.target_cache_key, "rig_hash": identity.rig_hash}


def _state_record(state: CheckpointState) -> dict[str, Any]:
    return _canonical({"raw_pose": state.raw_pose, "smoothed_pose": state.smoothed_pose,
                       "raw_pivot_translation": state.raw_pivot_translation,
                       "smoothed_pivot_translation": state.smoothed_pivot_translation,
                       "pivot_rates": state.pivot_rates,
                       "articulation": state.articulation, "gaze": state.gaze,
                       "spherical_harmonics": state.spherical_harmonics,
                       "wrinkle_confidence": state.wrinkle_confidence, "ownership": state.ownership,
                       "rng_seed": state.rng_seed, "reset_metadata": state.reset_metadata,
                       "previous_pts": state.previous_pts,
                       "warmup_frames_remaining": state.warmup_frames_remaining,
                       "warmup_policy": state.warmup_policy,
                       "source_identity_hash": state.source_identity_hash,
                       "target_identity_hash": state.target_identity_hash,
                       "source_cache_key": state.source_cache_key,
                       "target_cache_key": state.target_cache_key,
                       "rig_hash": state.rig_hash,
                       "raw_rate": state.raw_rate,
                       "filtered_rate": state.filtered_rate,
                       "prior_flow_state": state.prior_flow_state,
                       "last_valid_state": state.last_valid_state})


def save_checkpoint(path: str | os.PathLike[str], identity: CheckpointIdentity,
                    state: CheckpointState) -> str:
    """Atomically persist one versioned checkpoint and return its identity key."""
    if state.previous_pts is not None and state.previous_pts >= identity.pts:
        raise CheckpointError("previous_pts must precede checkpoint pts")
    for field in ("source_identity_hash", "target_identity_hash", "source_cache_key",
                  "target_cache_key", "rig_hash"):
        if getattr(state, field) != getattr(identity, field):
            raise CheckpointMismatchError(f"checkpoint state {field} does not match identity")
    key = identity.key()
    document = {"format": "roop-engine3d-checkpoint", "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "identity": _identity_record(identity), "identity_key": key, "state": _state_record(state)}
    encoded = _encode(document)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                              dir=str(destination.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        # Persist the directory entry where supported; atomic replace remains the
        # acceptance boundary on platforms that do not permit directory fsync.
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return key


def load_checkpoint(path: str | os.PathLike[str], expected: CheckpointIdentity, *, next_pts: float,
                    cut: bool, max_gap_seconds: float) -> LoadedCheckpoint:
    """Load only exact-identity state with monotonically continuous PTS.

    PTS values are seconds and need not have a constant frame delta, allowing
    valid variable-frame-rate streams. Cuts, non-increasing PTS, and excessive
    gaps invalidate rather than partially restoring temporal state.
    """
    if not math.isfinite(next_pts) or not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError("next_pts must be finite and max_gap_seconds must be positive and finite")
    if cut:
        raise CheckpointInvalidatedError("shot cut invalidates temporal checkpoint")
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointError("checkpoint is missing or incomplete") from exc
    if not isinstance(document, dict) or document.get("format") != "roop-engine3d-checkpoint":
        raise CheckpointError("invalid checkpoint format")
    version = document.get("schema_version")
    if version != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointMismatchError(f"checkpoint schema version mismatch: {version!r}")
    identity_record = document.get("identity")
    if not isinstance(identity_record, dict) or identity_record != _identity_record(expected):
        raise CheckpointMismatchError("checkpoint identity does not match project/input/shot/track/PTS/config/schema/model/calibration")
    if document.get("identity_key") != expected.key():
        raise CheckpointMismatchError("checkpoint identity key mismatch")
    raw_state = document.get("state")
    required = {"raw_pose", "smoothed_pose", "raw_pivot_translation", "smoothed_pivot_translation",
                "pivot_rates", "articulation", "gaze", "spherical_harmonics", "wrinkle_confidence",
                "ownership", "rng_seed", "reset_metadata", "previous_pts", "warmup_frames_remaining",
                "warmup_policy", "source_identity_hash",
                "target_identity_hash", "source_cache_key", "target_cache_key", "rig_hash",
                "raw_rate", "filtered_rate", "prior_flow_state", "last_valid_state"}
    if not isinstance(raw_state, dict) or set(raw_state) != required:
        raise CheckpointError("checkpoint state is incomplete or has unsupported fields")
    state_values = _decode(raw_state)
    _canonical(state_values, field_name="checkpoint state")
    state = CheckpointState(**state_values)
    for field in ("source_identity_hash", "target_identity_hash", "source_cache_key",
                  "target_cache_key", "rig_hash"):
        if getattr(state, field) != getattr(expected, field):
            raise CheckpointMismatchError(f"checkpoint {field} mismatch")
    if state.previous_pts is not None and state.previous_pts >= expected.pts:
        raise CheckpointError("checkpoint contains invalid PTS history")
    if next_pts <= expected.pts:
        raise CheckpointInvalidatedError("resume PTS must follow checkpoint PTS")
    if next_pts - expected.pts > max_gap_seconds:
        raise CheckpointInvalidatedError("PTS gap invalidates temporal checkpoint")
    return LoadedCheckpoint(expected, state, expected.key(), float(next_pts))
