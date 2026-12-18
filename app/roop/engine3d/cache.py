"""Stable cache keys and atomic versioned JSON metadata writes."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import Calibration

CACHE_SCHEMA_VERSION = 1


def calibration_record(calibration: Calibration) -> dict[str, Any]:
    """Return the full per-shot calibration record for versioned cache payloads."""
    return {
        "image_size": list(calibration.image_size),
        "K": np.asarray(calibration.K).tolist(),
        "distortion_model": calibration.distortion_model,
        "distortion": None if calibration.distortion is None else np.asarray(calibration.distortion).tolist(),
        "crop_transform": np.asarray(calibration.crop_transform).tolist(),
        "rectified": calibration.rectified,
        "shot_id": calibration.shot_id,
        "metric_quality": calibration.metric_quality,
    }


def _canonical(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _canonical(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
            "sha256": hashlib.sha256(contiguous.view(np.uint8)).hexdigest(),
        }
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=lambda item: str(item))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("cache metadata cannot contain non-finite floats")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported cache metadata type: {type(value).__name__}")


def cache_key(
    *,
    asset_hash: str,
    input_hashes: Sequence[str],
    calibration: Any,
    crop_transform: Any,
    schema_version: int,
    config: Mapping[str, Any],
    code_version: str,
) -> str:
    if not asset_hash or not code_version or schema_version < 1:
        raise ValueError("asset_hash, code_version and positive schema_version are required")
    payload = _canonical({
        "asset_hash": asset_hash,
        "input_hashes": list(input_hashes),
        "calibration": calibration,
        "crop_transform": crop_transform,
        "schema_version": int(schema_version),
        "config": config,
        "code_version": code_version,
    })
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: str | os.PathLike[str], payload: Mapping[str, Any], *, schema_version: int) -> None:
    """Write versioned metadata to a same-directory temp file, then replace atomically."""
    if schema_version < 1:
        raise ValueError("schema_version must be positive")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = _canonical({"schema_version": schema_version, "payload": payload})
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                              dir=str(destination.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
