"""Stage 5B CPU reference for crop-aware forward/backward flow confidence.

Flow fields are defined in their respective crop pixel coordinates. Crop
homographies map full-frame pixels to crop pixels; consistency is measured in
full-frame pixels so different crop transforms cannot masquerade as motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.generic]


@dataclass(frozen=True, slots=True)
class FlowPair:
    """Forward/backward fields and the full-frame-to-crop transforms."""

    forward: NDArray[np.floating]
    backward: NDArray[np.floating]
    crop_prev: NDArray[np.floating]
    crop_cur: NDArray[np.floating]


@dataclass(frozen=True, slots=True)
class FlowConfidence:
    """Confidence on the previous-frame grid; all factors remain inspectable."""

    confidence: NDArray[np.float32]
    valid: NDArray[np.bool_]
    fb_confidence: NDArray[np.float32]
    fb_error: NDArray[np.float32]
    track_confidence: NDArray[np.float32]
    photo_confidence: NDArray[np.float32]
    innovation_confidence: NDArray[np.float32]
    occlusion_confidence: NDArray[np.float32]


def _crop_matrix(value: Array | None, name: str) -> NDArray[np.float64]:
    if value is None:
        return np.eye(3, dtype=np.float64)
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a finite 3x3 homography")
    if abs(float(np.linalg.det(matrix))) <= 1e-12:
        raise ValueError(f"{name} must be invertible")
    return matrix


def _confidence_map(value: Array | float | None, shape: tuple[int, int], name: str) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    if value is None:
        # Unknown evidence is not affirmative evidence: reciprocal flow alone
        # cannot establish ownership, photometric agreement, or innovation.
        return np.zeros(shape, dtype=np.float64), np.ones(shape, dtype=bool)
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(shape, float(array), dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}")
    finite = np.isfinite(array)
    if np.any(finite & ((array < 0.0) | (array > 1.0))):
        raise ValueError(f"{name} values must be in [0,1]")
    return np.where(finite, array, 0.0), finite


def _homogeneous(points: NDArray[np.float64], transform: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    xy1 = np.concatenate((points, np.ones((*points.shape[:-1], 1), dtype=np.float64)), axis=-1)
    mapped = xy1 @ transform.T
    denominator = mapped[..., 2]
    good = np.isfinite(mapped).all(axis=-1) & (np.abs(denominator) > 1e-12)
    result = np.full(points.shape, np.nan, dtype=np.float64)
    result[good] = mapped[good, :2] / denominator[good, None]
    return result, good


def _bilinear(field: NDArray, xy: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Sample HxW[xC] arrays, requiring all contributing mask samples valid."""
    height, width = field.shape[:2]
    x, y = xy[..., 0], xy[..., 1]
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y >= 0.0) & (x <= width - 1) & (y <= height - 1)
    safe_x = np.where(inside, x, 0.0)
    safe_y = np.where(inside, y, 0.0)
    x0 = np.floor(safe_x).astype(np.intp)
    y0 = np.floor(safe_y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = safe_x - x0
    wy = safe_y - y0
    a = np.asarray(field[y0, x0], dtype=np.float64)
    b = np.asarray(field[y0, x1], dtype=np.float64)
    c = np.asarray(field[y1, x0], dtype=np.float64)
    d = np.asarray(field[y1, x1], dtype=np.float64)
    if field.ndim == 3:
        wx, wy = wx[..., None], wy[..., None]
    sampled = (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * c + wx * d)
    finite = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1) & np.isfinite(c).all(axis=-1) & np.isfinite(d).all(axis=-1) if field.ndim == 3 else np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    return sampled, inside & finite


def forward_backward_confidence(
    F_f: Array,
    F_b: Array,
    valid_prev: Array,
    valid_cur: Array,
    *,
    sigma_fb: float,
    crop_prev: Array | None = None,
    crop_cur: Array | None = None,
    track_confidence: Array | float | None = None,
    photo_confidence: Array | float | None = None,
    innovation_confidence: Array | float | None = None,
    occ_prev: Array | float | None = None,
    occ_cur: Array | float | None = None,
    cut: bool = False,
    dt_s: float = 1.0,
) -> FlowConfidence:
    """Compute crop-aware cycle confidence on the previous-flow grid.

    ``F_f[y,x]`` maps a previous-crop pixel to its current-crop endpoint by
    adding a displacement; ``F_b`` is sampled at that endpoint. ``occ_*`` use
    foreground opacity semantics (one means fully occluded). Missing track,
    photometric, or innovation evidence contributes zero and invalidates that
    sample: cycle closure alone is not proof of a correct correspondence.
    Invalid time and cuts produce an all-zero, invalid result.
    """
    ff = np.asarray(F_f, dtype=np.float64)
    fb = np.asarray(F_b, dtype=np.float64)
    if ff.ndim != 3 or ff.shape[-1] != 2 or fb.ndim != 3 or fb.shape[-1] != 2:
        raise ValueError("forward and backward flow must have shape (H,W,2)")
    prev_shape, cur_shape = ff.shape[:2], fb.shape[:2]
    vp_raw = np.asarray(valid_prev)
    vc_raw = np.asarray(valid_cur)
    if vp_raw.shape != prev_shape or vc_raw.shape != cur_shape:
        raise ValueError("validity masks must match their corresponding flow grids")
    vp = (np.isfinite(vp_raw) & (vp_raw != 0)) if np.issubdtype(vp_raw.dtype, np.number) else vp_raw.astype(bool)
    vc = (np.isfinite(vc_raw) & (vc_raw != 0)) if np.issubdtype(vc_raw.dtype, np.number) else vc_raw.astype(bool)
    if not np.isfinite(sigma_fb) or sigma_fb <= 0.0:
        raise ValueError("sigma_fb must be finite and positive")
    A_prev = _crop_matrix(crop_prev, "crop_prev")
    A_cur = _crop_matrix(crop_cur, "crop_cur")
    if not isinstance(cut, (bool, np.bool_)):
        raise ValueError("cut must be boolean")

    def empty() -> FlowConfidence:
        z = np.zeros(prev_shape, dtype=np.float32)
        return FlowConfidence(z, np.zeros(prev_shape, dtype=bool), z, np.full(prev_shape, np.inf, dtype=np.float32), z, z, z, z)

    if cut or not np.isfinite(dt_s) or dt_s <= 0.0:
        return empty()

    track, track_finite = _confidence_map(track_confidence, prev_shape, "track_confidence")
    photo, photo_finite = _confidence_map(photo_confidence, prev_shape, "photo_confidence")
    innovation, innovation_finite = _confidence_map(innovation_confidence, prev_shape, "innovation_confidence")
    op, op_finite = _confidence_map(occ_prev, prev_shape, "occ_prev")
    oc, oc_finite = _confidence_map(occ_cur, cur_shape, "occ_cur")

    grid_y, grid_x = np.indices(prev_shape, dtype=np.float64)
    prev_crop_xy = np.stack((grid_x, grid_y), axis=-1)
    prev_full_xy, prev_transform_valid = _homogeneous(prev_crop_xy, np.linalg.inv(A_prev))
    endpoint_cur_crop = prev_crop_xy + ff
    endpoint_cur_full, endpoint_cur_transform_valid = _homogeneous(endpoint_cur_crop, np.linalg.inv(A_cur))
    sampled_back, sampled_back_valid = _bilinear(fb, endpoint_cur_crop)
    back_prev_crop = endpoint_cur_crop + sampled_back
    back_prev_full, back_prev_transform_valid = _homogeneous(back_prev_crop, np.linalg.inv(A_prev))
    back_prev_inside = (
        np.isfinite(back_prev_crop).all(axis=-1)
        & (back_prev_crop[..., 0] >= 0.0) & (back_prev_crop[..., 0] <= prev_shape[1] - 1)
        & (back_prev_crop[..., 1] >= 0.0) & (back_prev_crop[..., 1] <= prev_shape[0] - 1)
    )
    sampled_valid_cur, sampled_valid_cur_inside = _bilinear(vc.astype(np.float64), endpoint_cur_crop)
    sampled_occ_cur, sampled_occ_valid = _bilinear(oc, endpoint_cur_crop)
    sampled_occ_finite, _ = _bilinear(oc_finite.astype(np.float64), endpoint_cur_crop)

    error = np.linalg.norm(back_prev_full - prev_full_xy, axis=-1)
    flow_finite = np.isfinite(ff).all(axis=-1)
    flow_valid = (
        vp & flow_finite & prev_transform_valid & endpoint_cur_transform_valid & sampled_back_valid
        & back_prev_transform_valid & back_prev_inside
        & sampled_valid_cur_inside & (sampled_valid_cur >= 1.0 - 1e-12)
        & np.isfinite(error)
    )
    valid = (
        flow_valid & (sampled_occ_finite >= 1.0 - 1e-12) & sampled_occ_valid
        & track_finite & photo_finite & innovation_finite & op_finite
        & (track > 0.0) & (photo > 0.0) & (innovation > 0.0)
        & (op < 1.0) & (sampled_occ_cur < 1.0)
    )
    fb_factor = np.exp(-0.5 * np.square(error / sigma_fb))
    occ_factor = (1.0 - op) * (1.0 - sampled_occ_cur)
    combined = fb_factor * track * photo * innovation * occ_factor
    combined = np.where(valid, combined, 0.0).astype(np.float32)
    fb_factor = np.where(flow_valid, fb_factor, 0.0).astype(np.float32)
    error_out = np.where(flow_valid, error, np.inf).astype(np.float32)
    return FlowConfidence(
        confidence=combined,
        valid=valid,
        fb_confidence=fb_factor,
        fb_error=error_out,
        track_confidence=np.where(track_finite, track, 0.0).astype(np.float32),
        photo_confidence=np.where(photo_finite, photo, 0.0).astype(np.float32),
        innovation_confidence=np.where(innovation_finite, innovation, 0.0).astype(np.float32),
        occlusion_confidence=np.where(valid, occ_factor, 0.0).astype(np.float32),
    )
