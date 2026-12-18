"""CPU sampler for a warped target inner-mouth layer.

Coordinates use pixel-center units: integer (x, y) addresses that pixel.
This module is a synthetic/reference primitive and does not enable a production
oral-layer path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class OralLayer:
    """A premultiplied linear-RGB layer and its effective alpha/support."""

    premultiplied_rgb: NDArray
    alpha: NDArray
    valid: NDArray


def _numeric_array(name: str, value: object) -> NDArray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"{name} must be a real numeric array")
    return array


def _domain_support(mask: object, shape: tuple[int, int]) -> NDArray:
    domain = np.asarray(mask)
    if domain.shape != shape:
        raise ValueError("target_domain_mask must match the target image dimensions")
    if domain.dtype == np.bool_:
        return domain
    if not np.issubdtype(domain.dtype, np.number) or not np.isfinite(domain).all():
        raise ValueError("target_domain_mask must contain finite booleans or 0/1 values")
    if np.any((domain != 0) & (domain != 1)):
        raise ValueError("target_domain_mask values must be 0 or 1")
    return domain.astype(bool, copy=False)


def sample_oral_layer(
    target_linear_rgb: NDArray,
    output_xy: NDArray,
    warp: object,
    output_alpha: NDArray,
    target_domain_mask: NDArray | None = None,
) -> OralLayer:
    """Backward-warp and bilinearly sample a target's linear-RGB mouth layer.

    ``warp.map_points`` maps flattened output ``(x, y)`` pixel coordinates to
    target input coordinates. A sample is valid only when every nonzero-weight
    bilinear neighbor is in bounds, finite, in the linear-RGB range [0, 1], and
    inside ``target_domain_mask`` when one is supplied. Unsupported samples
    have zero alpha and zero premultiplied color.

    Malformed arrays or invalid alpha/RGB ranges raise ``ValueError``; a
    non-finite or out-of-bounds mapped coordinate is instead unavailable and
    remains transparent.
    """
    target = _numeric_array("target_linear_rgb", target_linear_rgb)
    if target.ndim != 3 or target.shape[2] != 3 or target.shape[0] == 0 or target.shape[1] == 0:
        raise ValueError("target_linear_rgb must have shape [height,width,3]")
    finite_rgb = np.isfinite(target)
    finite_values = target[finite_rgb]
    if np.any((finite_values < 0) | (finite_values > 1)):
        raise ValueError("finite target_linear_rgb values must be in [0,1]")

    grid = _numeric_array("output_xy", output_xy)
    if grid.ndim != 3 or grid.shape[2] != 2 or grid.shape[0] == 0 or grid.shape[1] == 0:
        raise ValueError("output_xy must have shape [height,width,2]")
    if not np.isfinite(grid).all():
        raise ValueError("output_xy must contain only finite coordinates")

    alpha = _numeric_array("output_alpha", output_alpha)
    if alpha.shape != grid.shape[:2] or not np.isfinite(alpha).all():
        raise ValueError("output_alpha must be finite and match output_xy dimensions")
    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("output_alpha values must be in [0,1]")

    height, width = target.shape[:2]
    if target_domain_mask is None:
        domain = None
    else:
        domain = _domain_support(target_domain_mask, (height, width))

    points = np.asarray(warp.map_points(grid.reshape(-1, 2)), dtype=np.float64)
    if points.shape != (grid.shape[0] * grid.shape[1], 2):
        raise ValueError("warp.map_points must return one (x,y) pair per output point")
    points = points.reshape(grid.shape)
    x, y = points[..., 0], points[..., 1]
    inside = np.isfinite(points).all(axis=-1) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    # Substitute safe coordinates before integer conversion; unavailable points
    # must not generate invalid casts or be used for array indexing.
    safe_x = np.where(inside, x, 0)
    safe_y = np.where(inside, y, 0)
    x0 = np.floor(safe_x).astype(np.intp)
    y0 = np.floor(safe_y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = safe_x - x0
    fy = safe_y - y0

    xs = (x0, x1, x0, x1)
    ys = (y0, y0, y1, y1)
    weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
    valid = inside.copy()
    sampled = np.zeros((*grid.shape[:2], 3), dtype=np.float64)
    for xi, yi, weight in zip(xs, ys, weights):
        contributes = weight > 0
        pixels = target[yi, xi]
        supported = np.isfinite(pixels).all(axis=-1)
        if domain is not None:
            supported &= domain[yi, xi]
        valid &= ~contributes | supported
        # Avoid allowing NaN/Inf from unsupported values to contaminate even an
        # ultimately rejected result.
        sampled += np.where(supported[..., None], pixels, 0) * weight[..., None]

    valid &= np.isfinite(sampled).all(axis=-1)
    effective_alpha = np.where(valid, alpha, 0.0).astype(np.float64, copy=False)
    premultiplied = sampled * effective_alpha[..., None]
    premultiplied[~valid] = 0.0
    return OralLayer(premultiplied, effective_alpha, valid)


__all__ = ["OralLayer", "sample_oral_layer"]
