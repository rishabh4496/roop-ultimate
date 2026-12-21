"""Data-only evidence contract for a face actually applied to a frame."""

from dataclasses import dataclass
import math
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np


_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA256_REF = re.compile(r"^sha256:[0-9a-f]{64}$")
_STATUSES = frozenset({"applied", "abstain", "not_applied", "fallback"})


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def _valid_matrix(value: Any) -> bool:
    if not isinstance(value, (tuple, list)) or len(value) not in (2, 3):
        return False
    if not all(isinstance(row, (tuple, list)) for row in value):
        return False
    width = len(value[0])
    if width not in (2, 3) or any(len(row) != width for row in value):
        return False
    if len(value) == 3 and width != 3:
        return False
    return all(_finite_number(item) for row in value for item in row)


def _valid_bounds(value: Any) -> bool:
    return (isinstance(value, (tuple, list)) and len(value) == 4
            and all(_finite_number(item) for item in value))


def _validate_transform(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {"matrix"} or not _valid_matrix(value["matrix"]):
        raise ValueError("transform must contain a finite 2x2, 2x3, or 3x3 matrix")


def _validate_support(value: Any) -> None:
    if not isinstance(value, Mapping) or not value or set(value) - {"fraction", "bounds", "mask_sha256"}:
        raise ValueError("support must contain only bounded region evidence")
    if "fraction" in value and (
            not _finite_number(value["fraction"]) or not 0 <= value["fraction"] <= 1):
        raise ValueError("support fraction must be finite and between zero and one")
    if "bounds" in value and not _valid_bounds(value["bounds"]):
        raise ValueError("support bounds must contain four finite coordinates")
    if "mask_sha256" in value and not _SHA256.fullmatch(value["mask_sha256"]):
        raise ValueError("support mask must be identified by SHA-256")
    if not ({"fraction", "bounds", "mask_sha256"} & set(value)):
        raise ValueError("support must identify a bounded region")


def _validate_region(value: Any) -> None:
    if not isinstance(value, Mapping) or not value or set(value) - {"bounds", "mask_sha256"}:
        raise ValueError("applied region must contain bounds or a mask digest")
    if "bounds" in value and not _valid_bounds(value["bounds"]):
        raise ValueError("applied bounds must contain four finite coordinates")
    if "mask_sha256" in value and not _SHA256.fullmatch(value["mask_sha256"]):
        raise ValueError("applied mask must be identified by SHA-256")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class AppliedFace:
    frame_id: str
    pts_num: int
    pts_den: int
    track_id: str
    requested_source_ref: str
    effective_source_ref: str
    active_model: str
    active_model_hash: str
    transform: Any
    support: Any
    output_status: str
    fallback_reason: str | None
    generation: int
    actual_applied_region: Any

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip()
                   for value in (self.frame_id, self.track_id)):
            raise ValueError("frame_id and track_id are required")
        if type(self.pts_num) is not int:
            raise ValueError("PTS numerator must be an integer")
        if type(self.pts_den) is not int or self.pts_den <= 0:
            raise ValueError("PTS denominator must be a positive integer")
        if self.output_status not in _STATUSES:
            raise ValueError("unsupported output status")
        if not isinstance(self.active_model_hash, str) or not _SHA256.fullmatch(self.active_model_hash):
            raise ValueError("active_model_hash must be a SHA-256 hex digest")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        for name in ("requested_source_ref", "effective_source_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256_REF.fullmatch(value):
                raise ValueError(f"{name} must be a SHA-256 reference")
        if not isinstance(self.active_model, str) or not self.active_model.strip():
            raise ValueError("active_model is required")
        if self.output_status == "fallback" and not (
                isinstance(self.fallback_reason, str) and self.fallback_reason.strip()):
            raise ValueError("fallback output requires a reason")
        if self.fallback_reason is not None and not isinstance(self.fallback_reason, str):
            raise ValueError("fallback_reason must be a string or None")
        _validate_transform(self.transform)
        _validate_support(self.support)
        if self.output_status == "applied":
            if self.actual_applied_region is None:
                raise ValueError("applied output requires an applied region")
            _validate_region(self.actual_applied_region)
        elif self.output_status in {"abstain", "not_applied"}:
            if self.actual_applied_region is not None:
                raise ValueError("non-applied output cannot claim an applied region")
        elif self.actual_applied_region is not None:
            _validate_region(self.actual_applied_region)
        for field_name in ("transform", "support", "actual_applied_region"):
            object.__setattr__(self, field_name, _freeze(getattr(self, field_name)))


@dataclass(frozen=True)
class SwapOutputDecision:
    """Paste gate for one swapper output. `paste` False means no paste, with reasons."""

    paste: bool
    reasons: tuple[str, ...]

    @property
    def output_status(self) -> str:
        return "applied" if self.paste else "abstain"

    @property
    def fallback_reason(self) -> str | None:
        return None if self.paste else ",".join(self.reasons)


def validate_swap_output(output: Any, *, expected_shape: Sequence[int], output_generation: int,
                         current_generation: int) -> SwapOutputDecision:
    """Refuse (no paste) unless the output is a finite, non-zero float array of the expected shape
    produced at the current generation."""
    reasons = []
    if not isinstance(output, np.ndarray):
        reasons.append("not_array")
    elif output.shape != tuple(expected_shape):
        reasons.append("shape_mismatch")
    elif output.dtype.kind != "f":
        reasons.append("dtype_not_float")
    elif not np.isfinite(output).all():
        reasons.append("non_finite")
    elif not np.any(output):
        reasons.append("all_zero")
    if output_generation != current_generation:
        reasons.append("stale_generation")
    return SwapOutputDecision(paste=not reasons, reasons=tuple(reasons))
