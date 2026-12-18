"""CPU reference thin-plate-spline warp for isolated Stage 3B geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class WarpValidation:
    """Diagnostics for a sampled backward warp; invalid results fail closed."""

    valid: bool
    reason: str | None
    min_determinant: float
    min_singular_value: float
    max_singular_value: float
    out_of_domain_samples: int
    boundary_self_crossing: bool


@dataclass(frozen=True, slots=True)
class TPSWarp:
    """Immutable output-to-input TPS, with all fitting performed in FP64."""

    _source_center: tuple[float, float]
    _source_scale: float
    _target_center: tuple[float, float]
    _target_scale: float
    _controls: tuple[tuple[float, float], ...]
    _weights: tuple[tuple[float, float], ...]
    _affine: tuple[tuple[float, float], ...]

    def _arrays(self) -> tuple[NDArray, NDArray, NDArray]:
        return (np.asarray(self._controls), np.asarray(self._weights), np.asarray(self._affine))

    def map_points(self, points_xy: object) -> NDArray:
        """Map output-image coordinates to corresponding input-image coordinates."""
        points = _xy_array("points_xy", points_xy)
        original_shape = points.shape
        points = points.reshape(-1, 2)
        controls, weights, affine = self._arrays()
        normalized = (points - self._source_center) / self._source_scale
        mapped = _kernel(normalized[:, None, :] - controls[None, :, :]) @ weights
        mapped += np.column_stack((np.ones(len(points)), normalized)) @ affine
        mapped = mapped * self._target_scale + self._target_center
        return mapped.reshape(original_shape)

    def jacobian(self, points_xy: object) -> NDArray:
        """Return analytic d(input_xy)/d(output_xy), shape ``(..., 2, 2)``."""
        points = _xy_array("points_xy", points_xy)
        original_shape = points.shape
        points = points.reshape(-1, 2)
        controls, weights, affine = self._arrays()
        normalized = (points - self._source_center) / self._source_scale
        delta = normalized[:, None, :] - controls[None, :, :]
        radius2 = np.einsum("...i,...i->...", delta, delta)
        radial = np.zeros_like(radius2)
        nonzero = radius2 > 0.0
        radial[nonzero] = np.log(radius2[nonzero]) + 1.0
        kernel_grad = delta * radial[..., None]
        jac = np.einsum("nki,kj->nji", kernel_grad, weights) + affine[1:].T[None, :, :]
        jac *= self._target_scale / self._source_scale
        return jac.reshape(original_shape[:-1] + (2, 2))

    def validate_grid(
        self,
        output_boundary_xy: object,
        target_domain_mask: object | None = None,
        min_det: float = 1e-5,
        min_singular: float = 0.05,
        max_singular: float = 20.0,
    ) -> WarpValidation:
        """Sample the boundary and its interior, rejecting folds and invalid support."""
        boundary = _xy_array("output_boundary_xy", output_boundary_xy)
        if boundary.ndim != 2 or len(boundary) < 3:
            raise ValueError("output_boundary_xy must be an ordered polygon with at least 3 points")
        thresholds = (float(min_det), float(min_singular), float(max_singular))
        if not np.isfinite(thresholds).all() or thresholds[0] <= 0 or thresholds[1] <= 0 or thresholds[2] <= thresholds[1]:
            raise ValueError("grid thresholds must be finite, positive, and ordered")
        _validate_simple_loop(boundary, "output_boundary_xy")
        mask = None if target_domain_mask is None else np.asarray(target_domain_mask)
        if mask is not None and (mask.ndim != 2 or mask.dtype.kind not in "biuf"):
            raise ValueError("target_domain_mask must be a 2D numeric or boolean array")
        if mask is not None and (not np.isfinite(mask).all() or np.any((mask < 0) | (mask > 1))):
            raise ValueError("target_domain_mask must contain finite values in [0,1]")

        # Edge samples expose boundary curvature and self-crossing between vertices.
        edge_lengths = np.linalg.norm(np.roll(boundary, -1, axis=0) - boundary, axis=1)
        edge_count = max(8, min(64, int(np.ceil(float(edge_lengths.max())))))
        edge_t = np.arange(edge_count, dtype=np.float64) / edge_count
        boundary_samples = np.concatenate([
            start[None, :] + edge_t[:, None] * (end - start)[None, :]
            for start, end in zip(boundary, np.roll(boundary, -1, axis=0))
        ])
        mapped_boundary = self.map_points(boundary_samples)
        crossing = _has_self_intersection(mapped_boundary) or np.sign(_signed_area(mapped_boundary)) != np.sign(_signed_area(boundary_samples))

        min_x, min_y = boundary.min(axis=0)
        max_x, max_y = boundary.max(axis=0)
        nx = max(3, min(65, int(np.ceil(max_x - min_x)) + 1))
        ny = max(3, min(65, int(np.ceil(max_y - min_y)) + 1))
        gx, gy = np.meshgrid(np.linspace(min_x, max_x, nx), np.linspace(min_y, max_y, ny))
        grid = np.column_stack((gx.ravel(), gy.ravel()))
        inside = _points_in_polygon(grid, boundary)
        samples = np.concatenate((grid[inside], boundary_samples), axis=0)
        jac = self.jacobian(samples)
        determinants = np.linalg.det(jac)
        singular_values = np.linalg.svd(jac, compute_uv=False)
        mapped = self.map_points(samples)
        if not (np.isfinite(determinants).all() and np.isfinite(singular_values).all() and np.isfinite(mapped).all()):
            return WarpValidation(False, "warp produced non-finite grid samples", float("-inf"), 0.0, float("inf"), len(samples), True)
        min_determinant = float(np.min(determinants))
        min_singular = float(np.min(singular_values))
        max_singular = float(np.max(singular_values))
        out_count = 0
        if mask is not None:
            ix = np.rint(mapped[:, 0]).astype(np.int64)
            iy = np.rint(mapped[:, 1]).astype(np.int64)
            in_bounds = (ix >= 0) & (iy >= 0) & (ix < mask.shape[1]) & (iy < mask.shape[0])
            okay = np.zeros(len(mapped), dtype=bool)
            okay[in_bounds] = mask[iy[in_bounds], ix[in_bounds]] > 0
            out_count = int(np.count_nonzero(~okay))

        reason = None
        if min_determinant < thresholds[0]:
            reason = "jacobian determinant is negative or near zero"
        elif min_singular < thresholds[1] or max_singular > thresholds[2]:
            reason = "jacobian stretch is outside the allowed range"
        elif crossing:
            reason = "mapped boundary self-intersects"
        elif out_count:
            reason = "mapped samples fall outside the target domain"
        return WarpValidation(reason is None, reason, min_determinant, min_singular, max_singular, out_count, crossing)


def fit_tps_backward(
    output_controls_xy: object,
    target_controls_xy: object,
    regularization: float = 1e-6,
    condition_limit: float = 1e12,
    *,
    output_loop_xy: object | None = None,
    target_loop_xy: object | None = None,
) -> TPSWarp:
    """Fit a regularized backward TPS mapping output controls to input controls.

    The exact augmented TPS block system is solved in FP64 after independent
    isotropic normalization of source and target coordinate sets.
    """
    source = _xy_array("output_controls_xy", output_controls_xy)
    target = _xy_array("target_controls_xy", target_controls_xy)
    if source.ndim != 2 or target.ndim != 2 or source.shape != target.shape or source.shape[1] != 2:
        raise ValueError("control sets must have matching shape [N,2]")
    if len(source) < 3:
        raise ValueError("at least three control pairs are required")
    regularization = float(regularization)
    condition_limit = float(condition_limit)
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    if not np.isfinite(condition_limit) or condition_limit <= 1:
        raise ValueError("condition_limit must be finite and greater than one")
    source_center, source_scale = _normalization(source, "output controls")
    target_center, target_scale = _normalization(target, "target controls")
    source_n = (source - source_center) / source_scale
    target_n = (target - target_center) / target_scale
    _validate_controls(source_n, "output controls")
    _validate_controls(target_n, "target controls")

    if (output_loop_xy is None) != (target_loop_xy is None):
        raise ValueError("output_loop_xy and target_loop_xy must be supplied together")
    if output_loop_xy is not None:
        out_loop = _xy_array("output_loop_xy", output_loop_xy)
        in_loop = _xy_array("target_loop_xy", target_loop_xy)
        if out_loop.ndim != 2 or in_loop.ndim != 2 or len(out_loop) != len(in_loop):
            raise ValueError("loop inputs must be matching ordered polygons")
        _validate_simple_loop(out_loop, "output_loop_xy")
        _validate_simple_loop(in_loop, "target_loop_xy")
        if np.sign(_signed_area(out_loop)) != np.sign(_signed_area(in_loop)):
            raise ValueError("loop inputs must have the same vertex order/orientation")

    count = len(source_n)
    delta = source_n[:, None, :] - source_n[None, :, :]
    kernel = _kernel(delta)
    p = np.column_stack((np.ones(count), source_n))
    system = np.zeros((count + 3, count + 3), dtype=np.float64)
    system[:count, :count] = kernel
    system[:count, :count] += np.eye(count, dtype=np.float64) * regularization
    system[:count, count:] = p
    system[count:, :count] = p.T
    rhs = np.zeros((count + 3, 2), dtype=np.float64)
    rhs[:count] = target_n
    rank = int(np.linalg.matrix_rank(system))
    if rank != len(system):
        raise ValueError("TPS augmented system is rank deficient")
    condition = float(np.linalg.cond(system))
    if not np.isfinite(condition) or condition > condition_limit:
        raise ValueError(f"TPS augmented system condition {condition:g} exceeds limit")
    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("TPS augmented system could not be solved") from exc
    residual = np.linalg.norm(_kernel(source_n[:, None, :] - source_n[None, :, :]) @ solution[:count] + p @ solution[count:] - target_n, axis=1)
    if not np.isfinite(solution).all() or float(np.max(residual)) > 1e-3:
        raise ValueError("TPS control residual exceeds tolerance")
    return TPSWarp(
        tuple(source_center), source_scale, tuple(target_center), target_scale,
        tuple(map(tuple, source_n)), tuple(map(tuple, solution[:count])), tuple(map(tuple, solution[count:])),
    )


def _xy_array(name: str, value: object) -> NDArray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim == 0 or result.shape[-1] != 2:
        raise ValueError(f"{name} must end in dimension 2")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _kernel(delta: NDArray) -> NDArray:
    radius2 = np.einsum("...i,...i->...", delta, delta)
    result = np.zeros_like(radius2)
    nonzero = radius2 > 0.0
    result[nonzero] = 0.5 * radius2[nonzero] * np.log(radius2[nonzero])
    return result


def _normalization(points: NDArray, name: str) -> tuple[NDArray, float]:
    center = points.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= np.finfo(np.float64).eps:
        raise ValueError(f"{name} are repeated or have zero extent")
    return center, scale


def _validate_controls(points: NDArray, name: str) -> None:
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    distances += np.eye(len(points)) * 2.0
    if np.any(distances < 1e-10):
        raise ValueError(f"{name} contain repeated controls")
    centered = points - points.mean(axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-10) < 2:
        raise ValueError(f"{name} are collinear")


def _signed_area(loop: NDArray) -> float:
    return float(0.5 * np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - loop[:, 1] * np.roll(loop[:, 0], -1)))


def _validate_simple_loop(loop: NDArray, name: str) -> None:
    if loop.ndim != 2 or loop.shape[1] != 2 or len(loop) < 3 or abs(_signed_area(loop)) <= 1e-12:
        raise ValueError(f"{name} must be a non-degenerate polygon")
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        if np.linalg.norm(b - a) <= 1e-12:
            raise ValueError(f"{name} contains a repeated adjacent vertex")
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or i == (j + 1) % n:
                continue
            c, d = loop[j], loop[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                raise ValueError(f"{name} is not a simple loop")


def _orientation(a: NDArray, b: NDArray, c: NDArray) -> float:
    ab, ac = b - a, c - a
    return float(ab[0] * ac[1] - ab[1] * ac[0])


def _segments_intersect(a: NDArray, b: NDArray, c: NDArray, d: NDArray) -> bool:
    eps = 1e-10
    o1, o2, o3, o4 = _orientation(a, b, c), _orientation(a, b, d), _orientation(c, d, a), _orientation(c, d, b)
    if o1 * o2 < -eps and o3 * o4 < -eps:
        return True
    def on_segment(p: NDArray, q: NDArray, r: NDArray) -> bool:
        return abs(_orientation(p, r, q)) <= eps and np.all(q >= np.minimum(p, r) - eps) and np.all(q <= np.maximum(p, r) + eps)
    return on_segment(a, c, b) or on_segment(a, d, b) or on_segment(c, a, d) or on_segment(c, b, d)


def _has_self_intersection(loop: NDArray) -> bool:
    try:
        _validate_simple_loop(loop, "mapped boundary")
    except ValueError:
        return True
    return False


def _points_in_polygon(points: NDArray, polygon: NDArray) -> NDArray:
    inside = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        dy = b[1] - a[1]
        crosses = (a[1] > y) != (b[1] > y)
        x_cross = (b[0] - a[0]) * (y - a[1]) / (dy if dy != 0.0 else 1.0) + a[0]
        inside ^= crosses & (x < x_cross)
    return inside
