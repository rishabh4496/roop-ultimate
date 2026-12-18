"""CPU guided occluder refinement and protected linear-light compositing.

These numerical helpers operate on explicit crop arrays only. They do not
resolve track ownership: callers must provide a single-track ``U_final`` after
resolving overlaps with shared calibrated metric depth, or with an explicit
semantic ownership map when metric depth is unavailable.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _box_sum(values: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """Sum square windows, truncated at the image edge, using an integral image."""
    height, width = values.shape
    padded = np.pad(values, ((radius, radius), (radius, radius)), mode="constant")
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    size = 2 * radius + 1
    return (integral[size:, size:] - integral[:-size, size:]
            - integral[size:, :-size] + integral[:-size, :-size])


def refine_occluder_alpha(
    guidance: ArrayLike,
    coarse_alpha: ArrayLike,
    *,
    radius: int,
    epsilon: float,
    valid_mask: ArrayLike | None = None,
    trimap: ArrayLike | None = None,
) -> NDArray[np.float32]:
    """Refine a scalar occluder opacity with a masked scalar guided filter.

    ``guidance`` and ``coarse_alpha`` are matching ``(H, W)`` scalar arrays.
    Local means/covariances use only valid finite samples and normalize by the
    number of samples in each truncated window. Pixels with no usable support
    are conservatively protected (alpha 1). Trimap values exactly 0 and 1 are
    hard background/foreground labels and are restored exactly; intermediate
    and non-finite trimap values are unknown and retain at least their coarse
    opacity. Alpha is foreground opacity, so larger values protect more.
    """
    guide = np.asarray(guidance, dtype=np.float64)
    alpha = np.asarray(coarse_alpha, dtype=np.float64)
    if guide.ndim != 2 or alpha.shape != guide.shape:
        raise ValueError("guidance and coarse_alpha must have the same (H, W) shape")
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("radius must be a non-negative integer")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    valid = np.isfinite(guide) & np.isfinite(alpha)
    if valid_mask is not None:
        supplied_valid = np.asarray(valid_mask)
        if supplied_valid.shape != guide.shape:
            raise ValueError("valid_mask must match guidance shape")
        valid &= np.isfinite(supplied_valid) & (supplied_valid != 0)
    usable = valid.astype(np.float64)
    safe_guide = np.where(valid, guide, 0.0)
    safe_alpha = np.where(valid, np.clip(alpha, 0.0, 1.0), 0.0)

    count = _box_sum(usable, int(radius))
    nonempty = count > 0.0
    denominator = np.where(nonempty, count, 1.0)
    mean_guide = _box_sum(safe_guide * usable, int(radius)) / denominator
    mean_alpha = _box_sum(safe_alpha * usable, int(radius)) / denominator
    mean_guide_sq = _box_sum(safe_guide * safe_guide * usable, int(radius)) / denominator
    mean_guide_alpha = _box_sum(safe_guide * safe_alpha * usable, int(radius)) / denominator
    variance = np.maximum(mean_guide_sq - mean_guide * mean_guide, 0.0)
    covariance = mean_guide_alpha - mean_guide * mean_alpha

    slope = covariance / (variance + float(epsilon))
    intercept = mean_alpha - slope * mean_guide
    slope = np.where(nonempty, slope, 0.0)
    intercept = np.where(nonempty, intercept, 1.0)
    coefficient_count = _box_sum(nonempty.astype(np.float64), int(radius))
    coefficient_denominator = np.where(coefficient_count > 0.0, coefficient_count, 1.0)
    mean_slope = _box_sum(slope * nonempty, int(radius)) / coefficient_denominator
    mean_intercept = _box_sum(intercept * nonempty, int(radius)) / coefficient_denominator

    result = np.clip(mean_slope * safe_guide + mean_intercept, 0.0, 1.0)
    result[~valid | ~np.isfinite(result)] = 1.0
    if trimap is not None:
        labels = np.asarray(trimap, dtype=np.float64)
        if labels.shape != guide.shape:
            raise ValueError("trimap must match guidance shape")
        unknown = ~np.isfinite(labels) | ((labels != 0.0) & (labels != 1.0))
        hard_background = labels == 0.0
        hard_foreground = labels == 1.0
        result[unknown] = np.maximum(result[unknown], safe_alpha[unknown])
        result[hard_background] = 0.0
        result[hard_foreground] = 1.0
    return result.astype(np.float32)


def composite_protected(
    target_linear: ArrayLike,
    candidate_linear: ArrayLike,
    U_final: ArrayLike,
    A_occ: ArrayLike,
) -> NDArray:
    """Composite one already ownership-resolved candidate in linear light.

    The swap contribution is exactly ``U_final * (1 - A_occ)`` and is applied
    once: ``target + contribution * (candidate - target)``. ``U_final`` and
    ``A_occ`` are scalar ``(H, W)`` maps matching the image's first two axes.
    Invalid support/opacity/candidate samples contribute nothing, preserving
    the target exactly there. No gamma encoding, clipping, or track arbitration
    is performed here.
    """
    target = np.asarray(target_linear)
    candidate = np.asarray(candidate_linear)
    if target.dtype.kind != "f" or candidate.dtype.kind != "f":
        raise TypeError("linear-light target and candidate images must use floating-point dtypes")
    support = np.asarray(U_final, dtype=np.float64)
    opacity = np.asarray(A_occ, dtype=np.float64)
    if target.ndim not in (2, 3) or candidate.shape != target.shape:
        raise ValueError("target_linear and candidate_linear must have matching (H,W[,C]) shapes")
    if support.shape != target.shape[:2] or opacity.shape != target.shape[:2]:
        raise ValueError("U_final and A_occ must match the image's (H, W) shape")

    target_work = target.astype(np.result_type(target.dtype, np.float32), copy=False)
    candidate_work = candidate.astype(np.result_type(target.dtype, candidate.dtype, np.float32), copy=False)
    valid = np.isfinite(support) & np.isfinite(opacity) & np.isfinite(target_work).all(axis=-1) if target.ndim == 3 else np.isfinite(support) & np.isfinite(opacity) & np.isfinite(target_work)
    valid_candidate = np.isfinite(candidate_work).all(axis=-1) if target.ndim == 3 else np.isfinite(candidate_work)
    valid &= valid_candidate
    contribution = np.zeros(support.shape, dtype=np.float64)
    contribution[valid] = (np.clip(support[valid], 0.0, 1.0)
                           * (1.0 - np.clip(opacity[valid], 0.0, 1.0)))
    active = contribution > 0.0

    output = target.copy()
    if np.any(active):
        factor = contribution[active].astype(target_work.dtype, copy=False)
        if target.ndim == 3:
            factor = factor[:, None]
        output[active] = (target_work[active] + factor * (candidate_work[active] - target_work[active]))
    return output
