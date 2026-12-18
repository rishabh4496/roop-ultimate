"""CPU reference optics for the isolated Stage 6B renderer.

All image operations consume explicit arrays. They do not infer camera metadata,
exposure settings, or production calibration from image content.
"""

from __future__ import annotations

from hashlib import blake2b

import numpy as np
from numpy.typing import NDArray

from .contracts import Calibration
from .projection import project_camera_points, projection_jacobian


def _finite_array(name: str, value: object, *, shape: tuple[int, ...] | None = None) -> NDArray:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be numeric")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return array


def projected_motion_jacobian(
    point_C: object, calibration: Calibration, z_near: float
) -> NDArray:
    """Return the full crop-space pixel Jacobian at a camera-space point."""
    return projection_jacobian(point_C, calibration, z_near)


def projected_displacement(
    point_C: object,
    displacement_C: object,
    calibration: Calibration,
    z_near: float,
    *,
    current_calibration: Calibration | None = None,
) -> NDArray:
    """Project both endpoints and return exact pixel displacement.

    Supply ``current_calibration`` when the endpoint uses a different crop or
    warp; both endpoint pixels are then computed in their respective frames.
    """
    point = _finite_array("point_C", point_C, shape=(3,)).astype(np.float64, copy=False)
    displacement = _finite_array("displacement_C", displacement_C, shape=(3,)).astype(np.float64, copy=False)
    endpoint_calibration = calibration if current_calibration is None else current_calibration
    previous = project_camera_points(point, calibration, z_near)
    current = project_camera_points(point + displacement, endpoint_calibration, z_near)
    if not bool(previous.valid) or not bool(current.valid):
        raise ValueError("projected displacement endpoints must both be in front of z_near")
    return current.pixels - previous.pixels


def exposure_from_shutter_angle(dt: float, shutter_angle_degrees: float) -> float:
    """Convert an explicitly supplied shutter angle and frame interval to seconds."""
    interval, angle = float(dt), float(shutter_angle_degrees)
    if not np.isfinite(interval) or interval <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(angle) or angle < 0.0 or angle > 360.0:
        raise ValueError("shutter_angle_degrees must be finite and in [0,360]")
    return interval * angle / 360.0


def linearized_projected_displacement(
    point_C: object,
    displacement_C: object,
    calibration: Calibration,
    z_near: float,
) -> NDArray:
    """Apply the local projection Jacobian to a small camera-space displacement."""
    delta = _finite_array("displacement_C", displacement_C, shape=(3,))
    return projected_motion_jacobian(point_C, calibration, z_near) @ delta


def shutter_kernel(
    velocity_px_per_s: object, exposure_s: float, *, samples: int = 9
) -> tuple[NDArray, NDArray]:
    """Sample a constant-velocity shutter trajectory into offsets and weights.

    Offsets span the centered exposure interval; the uniform weights are the
    box-shutter temporal integral. A zero exposure is represented by one delta.
    """
    velocity = _finite_array("velocity_px_per_s", velocity_px_per_s, shape=(2,)).astype(np.float64, copy=False)
    exposure = float(exposure_s)
    if not np.isfinite(exposure) or exposure < 0.0:
        raise ValueError("exposure_s must be finite and non-negative")
    if not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if exposure == 0.0 or np.all(velocity == 0.0):
        return np.zeros((1, 2), dtype=np.float64), np.ones(1, dtype=np.float64)
    times = np.linspace(-0.5 * exposure, 0.5 * exposure, int(samples), dtype=np.float64)
    return times[:, None] * velocity[None, :], np.full(int(samples), 1.0 / int(samples), dtype=np.float64)


def _validate_layer(premultiplied_rgb: object, alpha: object) -> tuple[NDArray, NDArray]:
    rgb = _finite_array("premultiplied_rgb", premultiplied_rgb)
    coverage = _finite_array("alpha", alpha)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or coverage.shape != rgb.shape[:2]:
        raise ValueError("premultiplied_rgb and alpha must have shapes [H,W,3] and [H,W]")
    if np.any(coverage < 0.0) or np.any(coverage > 1.0):
        raise ValueError("alpha must be in [0,1]")
    return rgb.astype(np.float64, copy=False), coverage.astype(np.float64, copy=False)


def _shift_bilinear(image: NDArray, dx: float, dy: float) -> NDArray:
    """Sample image at (x-dx,y-dy), with transparent/zero outside the image."""
    height, width = image.shape[:2]
    y, x = np.indices((height, width), dtype=np.float64)
    sx, sy = x - dx, y - dy
    x0, y0 = np.floor(sx).astype(np.intp), np.floor(sy).astype(np.intp)
    fx, fy = sx - x0, sy - y0
    result = np.zeros_like(image, dtype=np.float64)
    for ox, oy, weight in (
        (0, 0, (1.0 - fx) * (1.0 - fy)),
        (1, 0, fx * (1.0 - fy)),
        (0, 1, (1.0 - fx) * fy),
        (1, 1, fx * fy),
    ):
        ix, iy = x0 + ox, y0 + oy
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        result[valid] += image[iy[valid], ix[valid]] * weight[valid, None] if image.ndim == 3 else image[iy[valid], ix[valid]] * weight[valid]
    return result


def _shutter_blur(image: NDArray, offsets: NDArray, weights: NDArray) -> NDArray:
    output = np.zeros_like(image, dtype=np.float64)
    for (dx, dy), weight in zip(offsets, weights):
        output += weight * _shift_bilinear(image, float(dx), float(dy))
    return output


def exposure_blur(
    premultiplied_rgb: object,
    alpha: object,
    velocity_px_per_s: object,
    exposure_s: float,
    *,
    samples: int = 9,
    dt: float | None = None,
    cut: bool = False,
    occlusion_intersects: bool = False,
    acceleration_px_per_s2: object | None = None,
    max_acceleration_displacement_px: float = 0.25,
    swap_blur_variance_px2: float = 0.0,
) -> tuple[NDArray, NDArray]:
    """Blur a premultiplied RGBA layer over its exposure trajectory.

    Motion blur is skipped conservatively across cuts, motion-adjacent
    occlusion, excessive exposure-time acceleration, or when the swap layer is
    already at least as blurred (in the velocity direction).
    """
    rgb, coverage = _validate_layer(premultiplied_rgb, alpha)
    velocity = _finite_array("velocity_px_per_s", velocity_px_per_s, shape=(2,)).astype(np.float64, copy=False)
    exposure = float(exposure_s)
    if not np.isfinite(exposure) or exposure < 0.0:
        raise ValueError("exposure_s must be finite and non-negative")
    if dt is not None and (not np.isfinite(dt) or dt <= 0.0):
        raise ValueError("dt must be finite and positive")
    existing = float(swap_blur_variance_px2)
    if not np.isfinite(existing) or existing < 0.0:
        raise ValueError("swap_blur_variance_px2 must be finite and non-negative")
    acceleration_limit = float(max_acceleration_displacement_px)
    if not np.isfinite(acceleration_limit) or acceleration_limit < 0.0:
        raise ValueError("max_acceleration_displacement_px must be finite and non-negative")
    if acceleration_px_per_s2 is not None:
        acceleration = _finite_array("acceleration_px_per_s2", acceleration_px_per_s2, shape=(2,))
        if np.linalg.norm(acceleration) * exposure * exposure / 8.0 > acceleration_limit:
            return rgb.copy(), coverage.copy()
    if cut or occlusion_intersects or exposure == 0.0:
        return rgb.copy(), coverage.copy()
    target_variance = float(velocity @ velocity) * exposure * exposure / 12.0
    if target_variance <= existing or target_variance == 0.0:
        return rgb.copy(), coverage.copy()
    offsets, weights = shutter_kernel(velocity, exposure, samples=samples)
    return _shutter_blur(rgb, offsets, weights), _shutter_blur(coverage, offsets, weights)


def _covariance(name: str, value: object) -> NDArray:
    covariance = _finite_array(name, value, shape=(2, 2)).astype(np.float64, copy=False)
    if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-10):
        raise ValueError(f"{name} must be symmetric")
    covariance = 0.5 * (covariance + covariance.T)
    if np.linalg.eigvalsh(covariance).min() < -1e-9:
        raise ValueError(f"{name} must be positive semidefinite")
    return covariance


def _gaussian_kernel(covariance: NDArray) -> NDArray:
    eigenvalues = np.linalg.eigvalsh(covariance)
    radius = max(1, int(np.ceil(3.0 * np.sqrt(max(0.0, float(eigenvalues[-1]))))))
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    coordinates = np.stack((x, y), axis=-1).astype(np.float64)
    values, vectors = np.linalg.eigh(covariance)
    if values[-1] <= 1e-10:
        kernel = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.float64)
        kernel[radius, radius] = 1.0
        return kernel
    # The small floor is a subpixel regularizer for rank-one PSFs; it avoids
    # lattice-alignment artifacts without materially broadening the major axis.
    inv = vectors @ np.diag(1.0 / np.maximum(values, 0.04)) @ vectors.T
    mahalanobis = np.einsum("...i,ij,...j->...", coordinates, inv, coordinates)
    kernel = np.exp(-0.5 * mahalanobis)
    total = kernel.sum()
    if total <= 0.0:
        kernel[radius, radius] = 1.0
        total = 1.0
    return kernel / total


def _convolve(image: NDArray, kernel: NDArray) -> NDArray:
    radius_y, radius_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(image, ((radius_y, radius_y), (radius_x, radius_x)) + (((0, 0),) if image.ndim == 3 else ()), mode="constant")
    result = np.zeros_like(image, dtype=np.float64)
    for ky in range(kernel.shape[0]):
        for kx in range(kernel.shape[1]):
            weight = kernel[ky, kx]
            if weight:
                result += weight * padded[ky : ky + image.shape[0], kx : kx + image.shape[1]]
    return result


def gaussian_defocus(
    premultiplied_rgb: object,
    alpha: object,
    target_covariance_px2: object,
    swap_covariance_px2: object | None = None,
) -> tuple[NDArray, NDArray]:
    """Add only the PSD Gaussian PSF covariance missing from the swap layer."""
    rgb, coverage = _validate_layer(premultiplied_rgb, alpha)
    target = _covariance("target_covariance_px2", target_covariance_px2)
    existing = np.zeros((2, 2), dtype=np.float64) if swap_covariance_px2 is None else _covariance("swap_covariance_px2", swap_covariance_px2)
    difference = 0.5 * ((target - existing) + (target - existing).T)
    # A target PSF narrower in any direction cannot be reached by adding blur.
    if np.linalg.eigvalsh(difference).min() < -1e-9:
        return rgb.copy(), coverage.copy()
    eigenvalues, eigenvectors = np.linalg.eigh(difference)
    difference = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
    if np.max(np.abs(difference)) <= 1e-12:
        return rgb.copy(), coverage.copy()
    kernel = _gaussian_kernel(difference)
    return _convolve(rgb, kernel), _convolve(coverage, kernel)


def _noise_variance(image: NDArray, model: object, name: str) -> NDArray:
    parameters = _finite_array(name, model)
    if parameters.shape != (2,) or np.any(parameters < 0.0):
        raise ValueError(f"{name} must be non-negative [read_variance, shot_variance]")
    intensity = np.maximum(image, 0.0)
    luminance = intensity @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float64)
    return parameters[0] + parameters[1] * luminance


def intensity_noise_variance_difference(
    image: object, target_model: object, swap_model: object
) -> NDArray:
    """Return non-negative per-pixel target-minus-swap read/shot variance."""
    values = _finite_array("image", image)
    if values.ndim != 3 or values.shape[-1] != 3:
        raise ValueError("image must have shape [H,W,3]")
    target = _noise_variance(values, target_model, "target_model")
    existing = _noise_variance(values, swap_model, "swap_model")
    return np.maximum(target - existing, 0.0)


def add_intensity_noise_difference(
    image: object,
    target_model: object,
    swap_model: object,
    *,
    rng_seed: int,
) -> NDArray:
    """Add missing noise with an explicit identity-derived deterministic seed."""
    values = _finite_array("image", image)
    if values.ndim != 3 or values.shape[-1] != 3:
        raise ValueError("image must have shape [H,W,3]")
    if isinstance(rng_seed, (bool, np.bool_)) or not isinstance(rng_seed, (int, np.integer)) or rng_seed < 0:
        raise ValueError("rng_seed must be a non-negative integer")
    variance = intensity_noise_variance_difference(values, target_model, swap_model)
    if not np.any(variance > 0.0):
        return values.copy()
    seed_bytes = blake2b(str(int(rng_seed)).encode("ascii"), digest_size=8, person=b"stage6b").digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
    noise = rng.standard_normal(values.shape) * np.sqrt(variance)[..., None]
    return values + noise
