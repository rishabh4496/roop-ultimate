"""Certified per-pixel ownership for one frame: which pixels may be edited.

Every pixel is one of three states. Only OBSERVED_VISIBLE is editable, so an
uncertain or unknown pixel is hard-protected (fail closed):

    M_allow = observed & ~protected & ~uncertain
    P_h     = ~M_allow   (the immutable original plate is kept there)

The render publishes one receipt per face it did not paint; see docs/PIXEL_OWNERSHIP.md.
"""
import hashlib
from dataclasses import dataclass, field

import cv2
import numpy as np

OBSERVED_VISIBLE = 0
CONFIDENTLY_PROTECTED = 1
UNCERTAIN = 2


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
    if arr.size and not (arr.min() >= OBSERVED_VISIBLE and arr.max() <= UNCERTAIN):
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
    track_id: int | None
    observed_count: int
    protected_count: int
    uncertain_count: int
    protected_sha256: str
    reasons: tuple
    origin: tuple          # (x, y) of hard_mask[0, 0] in the decoded frame
    frame_shape: tuple     # (height, width) of that frame
    hard_mask: np.ndarray = field(compare=False, repr=False)   # P_h, read-only; the hash stands for it

    def full_mask(self):
        """P_h over the whole frame."""
        out = np.zeros(self.frame_shape, dtype=bool)
        out[self.window] = self.hard_mask
        return out

    @property
    def window(self):
        (x, y), (h, w) = self.origin, self.hard_mask.shape
        return slice(y, y + h), slice(x, x + w)


def build_ownership_receipt(frame_id, generation, track_id, state, reasons=(), *,
                            origin=(0, 0), frame_shape=None):
    """Receipt for an ownership map; the hash covers P_h, so it is stable for equal protection.

    `state` may cover only a window of the frame, placed at `origin`. `track_id` is None
    for a face no track was assigned to.
    """
    frame_id = _count("frame_id", frame_id)
    generation = _count("generation", generation)
    track_id = None if track_id is None else _count("track_id", track_id)
    s = _validate_state(state)
    reasons = tuple(reasons)
    if not all(isinstance(r, str) for r in reasons):
        raise ValueError("reasons must be strings")
    origin = (_count("origin x", origin[0]), _count("origin y", origin[1]))
    frame_shape = s.shape if frame_shape is None else (int(frame_shape[0]), int(frame_shape[1]))
    if origin[0] + s.shape[1] > frame_shape[1] or origin[1] + s.shape[0] > frame_shape[0]:
        raise ValueError(f"mask {s.shape} at {origin} reaches outside the frame {frame_shape}")
    hard = np.ascontiguousarray(~allowed_edit_mask(s))
    hard.flags.writeable = False
    digest = hashlib.sha256(repr((origin, frame_shape, hard.shape)).encode())
    digest.update(hard)
    return OwnershipReceipt(
        frame_id=frame_id,
        generation=generation,
        track_id=track_id,
        observed_count=int(np.count_nonzero(s == OBSERVED_VISIBLE)),
        protected_count=int(np.count_nonzero(s == CONFIDENTLY_PROTECTED)),
        uncertain_count=int(np.count_nonzero(s == UNCERTAIN)),
        protected_sha256=digest.hexdigest(),
        reasons=reasons,
        origin=origin,
        frame_shape=frame_shape,
        hard_mask=hard,
    )


def restore_protected(receipt, image, plate, *, frame_id, generation):
    """Put the original pixels back, in place, wherever `receipt` hard-protects them."""
    if (receipt.frame_id, receipt.generation) != (frame_id, generation):
        raise ValueError(f"ownership receipt is for frame {receipt.frame_id} of run {receipt.generation}, "
                         f"not frame {frame_id} of run {generation}")
    if image.shape != plate.shape or image.dtype != plate.dtype or image.shape[:2] != receipt.frame_shape:
        raise ValueError(f"image {image.shape} and plate {plate.shape} do not match "
                         f"the receipt's frame {receipt.frame_shape}")
    target = image[receipt.window]
    # copyTo returns its destination; assigning it back covers a view OpenCV could not write through.
    target[...] = cv2.copyTo(plate[receipt.window], receipt.hard_mask.view(np.uint8), target)
