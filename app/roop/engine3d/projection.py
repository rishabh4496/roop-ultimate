"""Frozen camera/head coordinate math and safe triangle interpolation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .contracts import Calibration

CAMERA_FROM_HEAD = np.diag(np.array((1.0, -1.0, -1.0), dtype=np.float64))
CAMERA_FROM_HEAD.setflags(write=False)


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    pixels: NDArray
    valid: NDArray


def _numeric_array(name: str, value: object, last_dim: int | None = None) -> NDArray:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be numeric")
    if array.dtype.kind != "f" or array.dtype.itemsize < 4:
        array = array.astype(np.float64)
    if last_dim is not None and (array.ndim == 0 or array.shape[-1] != last_dim):
        raise ValueError(f"{name} must end in dimension {last_dim}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _positive_z_near(z_near: float) -> float:
    value = float(z_near)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("z_near must be finite and positive")
    return value


def assert_rotation(rotation: object, name: str = "rotation") -> NDArray:
    matrix = _numeric_array(name, rotation)
    if matrix.shape != (3, 3):
        raise ValueError(f"{name} must have shape [3,3]")
    tolerance = 2e-3 if matrix.dtype.itemsize <= 4 else 1e-6
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=tolerance):
        raise ValueError(f"{name} must be orthonormal")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=tolerance):
        raise ValueError(f"{name} must be a proper rotation with determinant +1")
    return matrix


def normalize_vectors(vectors: object) -> NDArray:
    array = _numeric_array("vectors", vectors, 3)
    lengths = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0.0):
        raise ValueError("vectors must have finite, non-zero length")
    return array / lengths


def head_rotation_to_camera(Q: object) -> NDArray:
    """Return R_ch = Q @ C; Q is an additional camera-axis rotation."""
    return assert_rotation(Q, "Q") @ CAMERA_FROM_HEAD


def transform_head_points(vertices_H: object, R_ch: object, t: object) -> NDArray:
    vertices = _numeric_array("vertices_H", vertices_H, 3)
    rotation = assert_rotation(R_ch, "R_ch")
    translation = _numeric_array("t", t)
    if translation.shape != (3,):
        raise ValueError("t must have shape [3]")
    return vertices @ rotation.T + translation


def transform_head_points_about_pivot(
    vertices_H: object, pivot_H: object, R_ch: object, t_p: object
) -> NDArray:
    vertices = _numeric_array("vertices_H", vertices_H, 3)
    pivot = _numeric_array("pivot_H", pivot_H)
    translation = _numeric_array("t_p", t_p)
    rotation = assert_rotation(R_ch, "R_ch")
    if pivot.shape != (3,) or translation.shape != (3,):
        raise ValueError("pivot_H and t_p must have shape [3]")
    return (vertices - pivot) @ rotation.T + translation


def pivot_translation_from_origin(R_ch: object, pivot_H: object, t: object) -> NDArray:
    rotation = assert_rotation(R_ch, "R_ch")
    pivot = _numeric_array("pivot_H", pivot_H)
    translation = _numeric_array("t", t)
    if pivot.shape != (3,) or translation.shape != (3,):
        raise ValueError("pivot_H and t must have shape [3]")
    return rotation @ pivot + translation


def origin_translation_from_pivot(R_ch: object, pivot_H: object, t_p: object) -> NDArray:
    rotation = assert_rotation(R_ch, "R_ch")
    pivot = _numeric_array("pivot_H", pivot_H)
    translation = _numeric_array("t_p", t_p)
    if pivot.shape != (3,) or translation.shape != (3,):
        raise ValueError("pivot_H and t_p must have shape [3]")
    return translation - rotation @ pivot


def transform_normals(normals_H: object, R_ch: object) -> NDArray:
    normals = _numeric_array("normals_H", normals_H, 3)
    rotation = assert_rotation(R_ch, "R_ch")
    return normalize_vectors(normals @ rotation.T)


def view_direction(camera_points: object) -> NDArray:
    points = _numeric_array("camera_points", camera_points, 3)
    return normalize_vectors(-points)


def apply_homography(points: object, H: object) -> NDArray:
    xy = _numeric_array("points", points, 2)
    matrix = _numeric_array("H", H)
    if matrix.shape != (3, 3):
        raise ValueError("H must have shape [3,3]")
    flat = xy.reshape((-1, 2))
    homogeneous = np.empty((flat.shape[0], 3), dtype=np.result_type(xy.dtype, matrix.dtype))
    homogeneous[:, :2] = flat
    homogeneous[:, 2] = 1.0
    projected = (matrix @ homogeneous.T).T
    denominator = projected[:, 2]
    if np.any(~np.isfinite(denominator)) or np.any(np.abs(denominator) <= 1e-15):
        raise ValueError("homography maps a point to an invalid homogeneous denominator")
    result = projected[:, :2] / denominator[:, None]
    return result.reshape(xy.shape)


def _brown_conrady(points: NDArray, coefficients: NDArray) -> NDArray:
    x, y = points[:, 0], points[:, 1]
    k1, k2, p1, p2, k3 = coefficients
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xy = x * y
    distorted = np.empty_like(points)
    distorted[:, 0] = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    distorted[:, 1] = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    return distorted


def project_camera_points(points_C: object, calibration: Calibration, z_near: float) -> ProjectionResult:
    """Project only finite points with camera Z greater than ``z_near``.

    The transform ``A @ K`` is applied homogeneously, so rotated, sheared, and
    projective crop mappings do not lose their off-diagonal terms.
    """
    near = _positive_z_near(z_near)
    xyz = _numeric_array("points_C", points_C, 3)
    single = xyz.ndim == 1
    if xyz.ndim not in (1, 2):
        raise ValueError("points_C must have shape [3] or [N,3]")
    flat = xyz.reshape((-1, 3))
    if not calibration.rectified and calibration.distortion is None:
        raise ValueError("unrectified projection requires a known distortion model")

    valid = flat[:, 2] > near
    dtypes = [flat.dtype, calibration.K.dtype, calibration.crop_transform.dtype]
    if calibration.distortion is not None:
        dtypes.append(calibration.distortion.dtype)
    dtype = np.result_type(*dtypes)
    pixels = np.full((flat.shape[0], 2), np.nan, dtype=dtype)
    if np.any(valid):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            normalized = flat[valid, :2] / flat[valid, 2:3]
            if not calibration.rectified:
                normalized = _brown_conrady(normalized, calibration.distortion)
            finite_normalized = np.isfinite(normalized).all(axis=1)
            valid_indices = np.flatnonzero(valid)
            valid[valid_indices[~finite_normalized]] = False
            normalized = normalized[finite_normalized]
            if normalized.size:
                homogeneous = np.empty((normalized.shape[0], 3), dtype=dtype)
                homogeneous[:, :2] = normalized
                homogeneous[:, 2] = 1.0
                projected = (calibration.crop_transform @ calibration.K @ homogeneous.T).T
                denominator = projected[:, 2]
                projectable = np.isfinite(projected).all(axis=1) & (np.abs(denominator) > 1e-15)
                destination_indices = valid_indices[finite_normalized]
                valid[destination_indices[~projectable]] = False
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    image_xy = projected[projectable, :2] / denominator[projectable, None]
                finite_pixels = np.isfinite(image_xy).all(axis=1)
                projectable_indices = destination_indices[projectable]
                valid[projectable_indices[~finite_pixels]] = False
                pixels[projectable_indices[finite_pixels]] = image_xy[finite_pixels]
    if single:
        return ProjectionResult(pixels[0], valid[0])
    return ProjectionResult(pixels, valid)


def projection_jacobian(points_C: object, calibration: Calibration, z_near: float) -> NDArray:
    """Full pixel-to-camera projection Jacobian; evaluated in FP64 for reference."""
    point = _numeric_array("point_C", points_C).astype(np.float64, copy=False)
    if point.shape != (3,):
        raise ValueError("point_C must have shape [3]")
    near = _positive_z_near(z_near)
    X, Y, Z = point
    if Z <= near:
        raise ValueError("Jacobian is defined only for camera Z > z_near")
    if not calibration.rectified and calibration.distortion is None:
        raise ValueError("unrectified projection requires a known distortion model")

    J_normalized = np.array(
        ((1.0 / Z, 0.0, -X / (Z * Z)),
         (0.0, 1.0 / Z, -Y / (Z * Z))),
        dtype=np.float64,
    )
    normalized = np.array((X / Z, Y / Z), dtype=np.float64)
    J_distortion = np.eye(2, dtype=np.float64)
    if not calibration.rectified:
        k1, k2, p1, p2, k3 = np.asarray(calibration.distortion, dtype=np.float64)
        x, y = normalized
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        radial_slope = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2**2
        dr_dx, dr_dy = 2.0 * x * radial_slope, 2.0 * y * radial_slope
        J_distortion = np.array(
            ((radial + x * dr_dx + 2.0 * p1 * y + 6.0 * p2 * x,
              x * dr_dy + 2.0 * p1 * x + 2.0 * p2 * y),
             (y * dr_dx + 2.0 * p1 * x + 2.0 * p2 * y,
              radial + y * dr_dy + 6.0 * p1 * y + 2.0 * p2 * x)),
            dtype=np.float64,
        )
        normalized = _brown_conrady(normalized.reshape((1, 2)), np.asarray(calibration.distortion, dtype=np.float64))[0]

    P = np.asarray(calibration.crop_transform, dtype=np.float64) @ np.asarray(calibration.K, dtype=np.float64)
    q = P @ np.array((normalized[0], normalized[1], 1.0), dtype=np.float64)
    if not np.isfinite(q).all() or abs(q[2]) <= 1e-15:
        raise ValueError("projection has invalid homogeneous denominator")
    qx, qy, qz = q
    J_homogeneous = np.array(
        (((P[0, 0] * qz - qx * P[2, 0]) / (qz * qz),
          (P[0, 1] * qz - qx * P[2, 1]) / (qz * qz)),
         ((P[1, 0] * qz - qy * P[2, 0]) / (qz * qz),
          (P[1, 1] * qz - qy * P[2, 1]) / (qz * qz))),
        dtype=np.float64,
    )
    return J_homogeneous @ J_distortion @ J_normalized


def clip_triangle_near(triangle_C: object, z_near: float) -> NDArray:
    """Clip a camera-space triangle at Z > z_near; returns 0, 3, or 4 vertices."""
    near = _positive_z_near(z_near)
    triangle = _numeric_array("triangle_C", triangle_C, 3)
    if triangle.shape != (3, 3):
        raise ValueError("triangle_C must have shape [3,3]")
    dtype = triangle.dtype
    clip_z = np.nextafter(np.asarray(near, dtype=dtype), np.asarray(np.inf, dtype=dtype)).item()
    polygon = [point.copy() for point in triangle]
    clipped: list[NDArray] = []
    for index, end in enumerate(polygon):
        start = polygon[index - 1]
        start_inside = start[2] > near
        end_inside = end[2] > near
        if end_inside:
            if not start_inside:
                fraction = (clip_z - start[2]) / (end[2] - start[2])
                intersection = start + fraction * (end - start)
                intersection[2] = clip_z
                clipped.append(intersection)
            clipped.append(end.copy())
        elif start_inside:
            fraction = (clip_z - start[2]) / (end[2] - start[2])
            intersection = start + fraction * (end - start)
            intersection[2] = clip_z
            clipped.append(intersection)
    return np.asarray(clipped, dtype=dtype).reshape((-1, 3))


def camera_depth_order(points_C: object) -> NDArray:
    """Return stable front-to-back indices ordered by camera Z, not Euclidean range."""
    points = _numeric_array("points_C", points_C, 3)
    if points.ndim != 2:
        raise ValueError("points_C must have shape [N,3]")
    return np.argsort(points[:, 2], kind="stable")


def perspective_correct_weights(screen_barycentrics: object, vertex_depths: object) -> tuple[NDArray, float]:
    bary = _numeric_array("screen_barycentrics", screen_barycentrics)
    depths = _numeric_array("vertex_depths", vertex_depths)
    if bary.shape != (3,) or depths.shape != (3,):
        raise ValueError("barycentrics and depths must each have shape [3]")
    if np.any(bary < -1e-7) or not np.isclose(bary.sum(), 1.0, atol=1e-6):
        raise ValueError("screen barycentrics must be inside the triangle and sum to one")
    if np.any(depths <= 0.0):
        raise ValueError("vertex camera depths must be positive")
    inverse_depth = bary / depths
    denominator = float(inverse_depth.sum())
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("perspective interpolation denominator must be positive and finite")
    return inverse_depth / denominator, 1.0 / denominator


def interpolate_perspective(
    screen_barycentrics: object,
    vertex_depths: object,
    attributes: object,
    *,
    normalize: bool = False,
) -> NDArray:
    weights, _ = perspective_correct_weights(screen_barycentrics, vertex_depths)
    values = _numeric_array("attributes", attributes)
    if values.ndim < 1 or values.shape[0] != 3:
        raise ValueError("attributes must have three vertex rows")
    interpolated = np.tensordot(weights, values, axes=(0, 0))
    if normalize:
        return normalize_vectors(interpolated)
    return interpolated


def smoothstep(a: float, b: float, x: object) -> NDArray | np.floating:
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        raise ValueError("smoothstep requires finite thresholds with b > a")
    values = _numeric_array("x", x)
    r = np.clip((values - a) / (b - a), 0.0, 1.0)
    return r * r * (3.0 - 2.0 * r)
