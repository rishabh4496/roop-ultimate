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


def _brown_conrady_jacobian(points: NDArray, coefficients: NDArray) -> NDArray:
    x, y = points[:, 0], points[:, 1]
    k1, k2, p1, p2, k3 = coefficients
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    slope = 2.0 * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2**2)
    off_diagonal = x * y * slope + 2.0 * p1 * x + 2.0 * p2 * y
    jacobian = np.empty((points.shape[0], 2, 2), dtype=np.float64)
    jacobian[:, 0, 0] = radial + x * x * slope + 2.0 * p1 * y + 6.0 * p2 * x
    jacobian[:, 0, 1] = jacobian[:, 1, 0] = off_diagonal
    jacobian[:, 1, 1] = radial + y * y * slope + 6.0 * p1 * y + 2.0 * p2 * x
    return jacobian


def _lens_fold_r2(coefficients: NDArray) -> float:
    """Squared radius where the radial lens map stops being one-to-one; infinity if it never does."""
    k1, k2, _, _, k3 = np.asarray(coefficients, dtype=np.float64)
    roots = np.roots((7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0))  # d(r * radial)/dr as a polynomial in r^2
    folds = roots.real[(np.abs(roots.imag) <= 1e-9 * np.abs(roots)) & (roots.real > 0.0)]
    return float(folds.min(initial=np.inf))


def _inside_lens_domain(points: NDArray, coefficients: NDArray) -> NDArray:
    """True where the lens map is one-to-one; past its fold, far points land back inside the image."""
    # shortcut: the fold ignores tangential terms, so pixels next to it can be misjudged; trace it if p1/p2 are large.
    r2 = np.sum(np.square(points, dtype=np.float64), axis=1)
    jacobian = _brown_conrady_jacobian(np.asarray(points, dtype=np.float64), coefficients)
    return (r2 < _lens_fold_r2(coefficients)) & (np.linalg.det(jacobian) > 0.0)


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
                in_domain = _inside_lens_domain(normalized, calibration.distortion)
                normalized = _brown_conrady(normalized, calibration.distortion)
                normalized[~in_domain] = np.nan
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
        coefficients = np.asarray(calibration.distortion, dtype=np.float64)
        J_distortion = _brown_conrady_jacobian(normalized[None], coefficients)[0]
        normalized = _brown_conrady(normalized[None], coefficients)[0]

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


def pixel_center_rays(calibration: Calibration, image_size: tuple[int, int]) -> NDArray:
    """Rectified ``(X/Z, Y/Z, 1)`` through each pixel centre ``(i+0.5, j+0.5)``; NaN where the lens has no inverse."""
    if not calibration.rectified and calibration.distortion is None:
        raise ValueError("unrectified projection requires a known distortion model")
    width, height = image_size
    yy, xx = np.mgrid[:height, :width]
    pixels = np.stack((xx + 0.5, yy + 0.5, np.ones_like(xx, dtype=np.float64)), axis=-1).reshape((-1, 3))
    K_crop = np.asarray(calibration.crop_transform, dtype=np.float64) @ np.asarray(calibration.K, dtype=np.float64)
    homogeneous = pixels @ np.linalg.inv(K_crop).T
    with np.errstate(all="ignore"):
        observed = homogeneous[:, :2] / homogeneous[:, 2:3]
        points = observed.copy()
        if not calibration.rectified:
            coefficients = np.asarray(calibration.distortion, dtype=np.float64)
            fold = np.sqrt(_lens_fold_r2(coefficients))
            if np.isfinite(fold):  # start inside the fold, or Newton can settle on a root beyond it
                radii = np.stack((np.linspace(0.0, fold, 1024), np.zeros(1024)), axis=-1)
                radial_only = coefficients * (1.0, 1.0, 0.0, 0.0, 1.0)
                observed_radius = np.linalg.norm(observed, axis=1)
                start = np.interp(observed_radius, _brown_conrady(radii, radial_only)[:, 0], radii[:, 0])
                points *= (start / np.maximum(observed_radius, 1e-300))[:, None]
            for _ in range(20):
                residual = _brown_conrady(points, coefficients) - observed
                a, b, c, d = _brown_conrady_jacobian(points, coefficients).reshape((-1, 4)).T
                step = np.stack((d * residual[:, 0] - b * residual[:, 1],
                                 a * residual[:, 1] - c * residual[:, 0]), axis=-1) / (a * d - b * c)[:, None]
                points -= step
                if not np.any(np.abs(step) > 1e-14):
                    break
            points[~(np.linalg.norm(_brown_conrady(points, coefficients) - observed, axis=1) <= 1e-9)] = np.nan
            known = np.isfinite(points).all(axis=1)
            known[known] = _inside_lens_domain(points[known], coefficients)
            points[~known] = np.nan
    rays = np.ones((points.shape[0], 3), dtype=np.float64)
    rays[:, :2] = points
    return rays.reshape((height, width, 3))


def triangle_pixels(
    triangle_C: NDArray, rays: NDArray, calibration: Calibration, z_near: float
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Pixels whose centre ray hits one camera-space triangle beyond ``z_near``.

    Returns ``(rows, columns, camera_z, weights)``. Intersecting rays with the plane is exact for any lens
    and crop; screen-space barycentrics are linear only in the rectified pinhole image.
    """
    empty = (np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0), np.empty((0, 3)))
    vertices = np.asarray(triangle_C, dtype=np.float64)
    polygon = vertices if vertices[:, 2].min() > z_near else clip_triangle_near(vertices, z_near)
    scale = float(np.prod(np.linalg.norm(vertices, axis=1)))
    if polygon.shape[0] < 3 or abs(float(np.linalg.det(vertices))) <= 1e-13 * scale:
        return empty  # behind the camera, degenerate, or edge-on
    height, width = rays.shape[:2]
    outline = polygon
    margin = 0.0
    if not calibration.rectified:
        # shortcut: curved edges are bounded by 8 samples plus 1 px, which misses pixels from about k1=1; raise the count there.
        fraction = np.linspace(0.0, 1.0, 8, endpoint=False)[:, None, None]
        outline = (polygon + fraction * (np.roll(polygon, -1, axis=0) - polygon)).reshape((-1, 3))
        margin = 1.0
    projected = project_camera_points(outline, calibration, z_near)
    x0, x1, y0, y1 = 0, width - 1, 0, height - 1
    if np.all(projected.valid):
        pixels = projected.pixels
        bounded = not np.any(calibration.crop_transform[2, :2])
        if not bounded:  # an outline that wraps through a projective crop's horizon has no bounding box
            horizon = np.linalg.inv(calibration.crop_transform)[2]
            side = pixels @ horizon[:2] + horizon[2]
            bounded = np.all(side > 0.0) or np.all(side < 0.0)
        if bounded:
            low = np.ceil(pixels.min(axis=0) - 0.5 - margin)
            high = np.floor(pixels.max(axis=0) - 0.5 + margin)
            x0, y0 = (int(v) for v in np.clip(low, 0, (width, height)))
            x1, y1 = (int(v) for v in np.clip(high, -1, (width - 1, height - 1)))
    if x0 > x1 or y0 > y1:
        return empty
    scaled = rays[y0:y1 + 1, x0:x1 + 1] @ np.linalg.inv(vertices)
    with np.errstate(all="ignore"):
        depth = 1.0 / scaled.sum(axis=-1)
        weights = scaled * depth[..., None]
        inside = np.all(weights >= -1e-9, axis=-1) & (depth > z_near) & np.isfinite(depth)
    rows, columns = np.nonzero(inside)
    return rows + y0, columns + x0, depth[inside], weights[inside]


def screen_zbuffer(
    vertices_C: NDArray, triangles: NDArray, calibration: Calibration, image_size: tuple[int, int], z_near: float
) -> NDArray:
    """Nearest camera Z at every pixel centre; infinity where no triangle is hit."""
    rays = pixel_center_rays(calibration, image_size)
    zbuffer = np.full(rays.shape[:2], np.inf, dtype=np.float64)
    for face in np.asarray(triangles, dtype=np.int64):
        rows, columns, depth, _ = triangle_pixels(vertices_C[face], rays, calibration, z_near)
        zbuffer[rows, columns] = np.minimum(zbuffer[rows, columns], depth)
    return zbuffer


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
