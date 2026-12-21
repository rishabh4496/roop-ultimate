"""Certified per-pixel ownership for one frame: which pixels may be edited.

Every pixel is one of three states. Only OBSERVED_VISIBLE is editable, so an
uncertain or unknown pixel is hard-protected (fail closed):

    M_allow = observed & ~protected & ~uncertain
    P_h     = ~M_allow   (the immutable original plate is kept there)
"""
import hashlib
from dataclasses import dataclass

import numpy as np

OBSERVED_VISIBLE = 0
CONFIDENTLY_PROTECTED = 1
UNCERTAIN = 2
_STATES = (OBSERVED_VISIBLE, CONFIDENTLY_PROTECTED, UNCERTAIN)


def _flag_map(name, value, shape=None):
    arr = np.asarray(value)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} != {shape}")
    if arr.dtype == bool:
        return arr
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got {arr.dtype}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or inf")
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError(f"{name} must be binary 0/1")
    return arr.astype(bool)


def classify_ownership(observed, protected, uncertain):
    """Tri-state uint8 map from binary observed / confidently-protected / uncertain masks."""
    o = _flag_map("observed", observed)
    p = _flag_map("protected", protected, o.shape)
    u = _flag_map("uncertain", uncertain, o.shape)
    state = np.full(o.shape, UNCERTAIN, dtype=np.uint8)
    state[o & ~p & ~u] = OBSERVED_VISIBLE
    state[p & ~u] = CONFIDENTLY_PROTECTED
    return state


def _validate_state(state):
    arr = np.asarray(state)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("ownership state must be a 2-D integer map")
    if not np.isin(arr, _STATES).all():
        raise ValueError("ownership state has values outside the tri-state set")
    return arr


def allowed_edit_mask(state):
    """M_allow: True only where the pixel is observed and certainly not protected."""
    return _validate_state(state) == OBSERVED_VISIBLE


def _count(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return int(value)


@dataclass(frozen=True)
class OwnershipReceipt:
    frame_id: int
    generation: int
    track_id: int
    observed_count: int
    protected_count: int
    uncertain_count: int
    protected_sha256: str
    reasons: tuple


def build_ownership_receipt(frame_id, generation, track_id, state, reasons=()):
    """Receipt for one frame's ownership map; the hash covers P_h, so it is stable for equal protection."""
    frame_id = _count("frame_id", frame_id)
    generation = _count("generation", generation)
    track_id = _count("track_id", track_id)
    s = _validate_state(state)
    reasons = tuple(reasons)
    if not all(isinstance(r, str) for r in reasons):
        raise ValueError("reasons must be strings")
    hard = np.ascontiguousarray(~allowed_edit_mask(s), dtype=np.uint8)
    digest = hashlib.sha256(repr(hard.shape).encode() + hard.tobytes()).hexdigest()
    return OwnershipReceipt(
        frame_id=frame_id,
        generation=generation,
        track_id=track_id,
        observed_count=int(np.count_nonzero(s == OBSERVED_VISIBLE)),
        protected_count=int(np.count_nonzero(s == CONFIDENTLY_PROTECTED)),
        uncertain_count=int(np.count_nonzero(s == UNCERTAIN)),
        protected_sha256=digest,
        reasons=reasons,
    )
