"""Stage 2B CPU reference: identity fitting and observed-only UV atlas baking.

This module is deliberately isolated from the active swap engine.  It consumes
caller-authorized images plus calibrated landmark observations; it does not run
a detector, infer consent, load a production model, or edit a FaceSet archive.
Every atlas carries observed and inferred support separately.  A missing texel
is not a black identity sample and a frontal view is not evidence about the
rear of a head.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .cache import CACHE_SCHEMA_VERSION, cache_key as make_cache_key, calibration_record
from ..degrade import swallowed as _swallowed
from .contracts import Calibration, IdentityState, ModelAsset
from .kinematics import articulate, so3_exp, so3_log, so3_update
from .projection import (
    CAMERA_FROM_HEAD,
    head_rotation_to_camera,
    project_camera_points,
    transform_head_points,
)
from .topology import analyze_topology, barycentric_landmarks

_SRGB_Y0 = 0.282094792
_SH_EPS = 1e-10
_CODE_VERSION = "stage2b-uv-baker-v4.3"


@dataclass(frozen=True, slots=True)
class UVBakeConfig:
    """Numerical policy.  PCA coefficients are raw; each prior is scaled once."""

    atlas_size: tuple[int, int] = (256, 256)  # width, height
    coverage_threshold: float = 0.05
    minimum_observations: int = 1
    front_power: float = 3.5
    shading_floor: float = 0.03
    shading_smoothstep: tuple[float, float] = (0.05, 0.20)
    sh_lambda_l1: float = 1e-3
    sh_lambda_l2: float = 1e-2
    sh_max_condition: float = 1e9
    lambda_beta: float = 1e-3
    lambda_theta: float = 1e-2
    lambda_psi: float = 1e-2
    lambda_silhouette: float = 0.2
    theta_stddev: float = 0.35
    sigma_schedule: tuple[float, ...] = (0.05, 0.025, 0.015)
    bundle_iterations: int = 3
    max_nfev: int = 24
    max_beta_sigma: float = 3.0
    max_reprojection_face_fraction: float = 0.08
    minimum_view_confidence: float = 0.05
    z_near: float = 1e-4
    minimum_linear_signal: float = 0.003
    saturation_code: float = 0.985
    shadow_weight: float = 0.25
    gutter_pixels: int = 2
    allow_inferred: bool = False
    symmetry_confidence: float = 0.20
    prior_confidence: float = 0.10

    def __post_init__(self) -> None:
        width, height = self.atlas_size
        if width < 8 or height < 8:
            raise ValueError("atlas_size must be at least 8x8")
        if not 0.0 < self.coverage_threshold <= 1.0:
            raise ValueError("coverage_threshold must be in (0,1]")
        if self.minimum_observations < 1 or self.front_power <= 0.0:
            raise ValueError("minimum_observations and front_power must be positive")
        if self.shading_floor <= 0.0 or self.sh_max_condition <= 1.0:
            raise ValueError("shading_floor and sh_max_condition must be positive")
        if not (0.0 <= self.shading_smoothstep[0] < self.shading_smoothstep[1]):
            raise ValueError("shading_smoothstep must be an increasing positive interval")
        if min(self.sh_lambda_l1, self.sh_lambda_l2, self.lambda_beta,
               self.lambda_theta, self.lambda_psi, self.lambda_silhouette) < 0.0:
            raise ValueError("regularization weights must be non-negative")
        if self.theta_stddev <= 0.0 or not self.sigma_schedule or any(s <= 0.0 for s in self.sigma_schedule):
            raise ValueError("pose standard deviation and robust sigmas must be positive")
        if self.bundle_iterations < 1 or self.max_nfev < 1 or self.max_beta_sigma <= 0.0:
            raise ValueError("fit iteration limits must be positive")
        if self.max_reprojection_face_fraction <= 0.0 or not 0.0 <= self.minimum_view_confidence <= 1.0:
            raise ValueError("invalid reprojection or view-confidence threshold")
        if self.z_near <= 0.0 or self.minimum_linear_signal < 0.0:
            raise ValueError("z_near and minimum_linear_signal are invalid")
        if not 0.0 < self.saturation_code <= 1.0 or not 0.0 <= self.shadow_weight <= 1.0:
            raise ValueError("invalid saturation or shadow confidence")
        if self.gutter_pixels < 0 or not 0.0 <= self.symmetry_confidence <= 1.0:
            raise ValueError("invalid gutter or symmetry confidence")
        if not 0.0 <= self.prior_confidence <= 1.0:
            raise ValueError("prior_confidence must be in [0,1]")
        scalars = (self.coverage_threshold, self.front_power, self.shading_floor,
                   self.sh_max_condition, self.sh_lambda_l1, self.sh_lambda_l2,
                   self.lambda_beta, self.lambda_theta, self.lambda_psi,
                   self.lambda_silhouette, self.theta_stddev,
                   self.max_beta_sigma, self.max_reprojection_face_fraction,
                   self.minimum_view_confidence, self.z_near, self.minimum_linear_signal,
                   self.saturation_code, self.shadow_weight, self.symmetry_confidence,
                   self.prior_confidence)
        if (not np.isfinite(scalars).all() or not np.isfinite(self.sigma_schedule).all()
                or not np.isfinite(self.shading_smoothstep).all()):
            raise ValueError("UV bake configuration values must be finite")
        if any(following >= previous for previous, following in zip(self.sigma_schedule, self.sigma_schedule[1:])):
            raise ValueError("sigma_schedule must anneal strictly downward")


@dataclass(slots=True)
class _PreparedView:
    index: int
    image: NDArray
    encoded_rgb: NDArray
    calibration: Calibration
    model_landmarks: NDArray
    image_landmarks: NDArray
    confidence: NDArray
    train: NDArray
    rigid: NDArray
    Q: NDArray
    t: NDArray
    joints: NDArray
    psi: NDArray
    d_face: float
    uncertainty: list[str] = field(default_factory=list)
    status: str = "ready"
    fit_confidence: float = 1.0
    train_error: float = float("inf")
    heldout_error: float = float("inf")
    _vertex_ids: NDArray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    _bary_faces: NDArray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    _bary_weights: NDArray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    _pnp_error: float = float("inf")
    _observation: Mapping[str, Any] = field(default_factory=dict)
    jaw_joint_index: int | None = None
    jaw_axis: NDArray | None = None


@dataclass(slots=True)
class _AtlasSamples:
    rgb: NDArray
    normal: NDArray
    point: NDArray
    visible: NDArray
    occlusion_keep: NDArray
    photo: NDArray
    footprint: NDArray
    front: NDArray
    saturation: NDArray
    dark: NDArray
    shadow: NDArray


def srgb_to_linear(code_values: object) -> NDArray:
    """Apply the exact sRGB EOTF to code values in [0,1]."""
    x = np.asarray(code_values, dtype=np.float64)
    if not np.isfinite(x).all() or np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("sRGB values must be finite and in [0,1]")
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _transfer_to_linear(code: NDArray, transfer: str) -> NDArray:
    if transfer == "linear":
        return code.astype(np.float64, copy=False)
    if transfer == "srgb":
        return srgb_to_linear(code)
    if transfer in ("rec709", "bt709"):
        return np.where(code < 0.081, code / 4.5, ((code + 0.099) / 1.099) ** (1.0 / 0.45))
    if transfer == "bt1886":
        return np.maximum(code, 0.0) ** 2.4
    raise ValueError(f"unsupported or unspecified transfer function: {transfer!r}")


def perspective_correct_weights(screen_barycentric: object, camera_z: object) -> NDArray:
    """Convert screen barycentrics to camera-space surface weights."""
    bary = np.asarray(screen_barycentric, dtype=np.float64)
    depth = np.asarray(camera_z, dtype=np.float64)
    if bary.shape[-1:] != (3,) or depth.shape[-1:] != (3,):
        raise ValueError("screen barycentrics and camera_z must end in dimension 3")
    if bary.shape != depth.shape or not np.isfinite(bary).all() or not np.isfinite(depth).all():
        raise ValueError("screen barycentrics and camera_z must be finite matching arrays")
    if np.any(depth <= 0.0):
        raise ValueError("camera_z must be positive")
    scaled = bary / depth
    denominator = np.sum(scaled, axis=-1, keepdims=True)
    if np.any(denominator <= 0.0):
        raise ValueError("perspective interpolation has a non-positive denominator")
    return scaled / denominator


def _robust_landmark_terms(errors_normalized: NDArray, confidence: NDArray,
                           sigma: float) -> tuple[NDArray, NDArray]:
    errors = np.asarray(errors_normalized, dtype=np.float64)
    weights = np.asarray(confidence, dtype=np.float64)
    if errors.ndim != 2 or errors.shape[1] != 2 or weights.shape != (errors.shape[0],):
        raise ValueError("landmark errors and confidence must have shapes [N,2] and [N]")
    if (not np.isfinite(errors).all() or not np.isfinite(weights).all()
            or np.any(weights < 0.0) or not np.isfinite(sigma) or sigma <= 0.0):
        raise ValueError("landmark data and robust sigma must be finite and non-negative")
    valid_sum = float(np.sum(weights))
    if valid_sum <= 0.0:
        return np.zeros(errors.shape[0]), np.zeros(errors.shape[0])
    squared = np.sum(errors * errors, axis=1)
    rho = squared / (squared + sigma * sigma)
    normalized_confidence = weights / valid_sum
    irls = normalized_confidence * sigma * sigma / ((squared + sigma * sigma) ** 2)
    return normalized_confidence * rho, irls


def real_sh_basis(normals: object) -> NDArray:
    """Nine real SH basis functions, l=0..2, in the specified coefficient order."""
    n = np.asarray(normals, dtype=np.float64)
    if n.ndim < 1 or n.shape[-1] != 3 or not np.isfinite(n).all():
        raise ValueError("normals must be finite and end in dimension 3")
    length = np.linalg.norm(n, axis=-1)
    if np.any(length <= 0.0):
        raise ValueError("normals must be non-zero")
    x, y, z = np.moveaxis(n / length[..., None], -1, 0)
    return np.stack((
        np.full_like(x, _SRGB_Y0),
        0.488602512 * y, 0.488602512 * z, 0.488602512 * x,
        1.092548431 * x * y, 1.092548431 * y * z,
        0.315391565 * (3.0 * z * z - 1.0),
        1.092548431 * x * z,
        0.546274215 * (x * x - y * y),
    ), axis=-1)


def _linearize_observation(observation: Mapping[str, Any]) -> tuple[NDArray, NDArray, list[str]]:
    """Decode RGB/YUV samples into one documented effective linear plate space."""
    uncertainty: list[str] = []
    if "linear_rgb" in observation:
        encoded = np.asarray(observation["linear_rgb"])
        if encoded.ndim != 3 or encoded.shape[2] != 3 or encoded.dtype.kind != "f" or not np.isfinite(encoded).all():
            raise ValueError("linear_rgb must be a finite floating [H,W,3] array")
        if np.any(encoded < 0.0):
            raise ValueError("linear_rgb cannot contain negative radiance")
        linear = encoded.astype(np.float64, copy=False)
        matrix = observation.get("rgb_to_working_matrix")
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=np.float64)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError("rgb_to_working_matrix must be finite [3,3]")
            linear = linear @ matrix.T
        if np.any(linear < 0.0) or not np.isfinite(linear).all():
            raise ValueError("linear RGB transform produced invalid scene-linear values")
        exposure = np.asarray(observation.get("exposure_rgb", observation.get("exposure", (1.0, 1.0, 1.0))),
                              dtype=np.float64)
        if exposure.ndim == 0:
            exposure = np.repeat(exposure, 3)
        if exposure.shape != (3,) or not np.isfinite(exposure).all() or np.any(exposure <= 0.0):
            raise ValueError("exposure must be positive scalar or RGB triple")
        if "exposure" not in observation and "exposure_rgb" not in observation:
            uncertainty.append("relative_exposure_gauge")
        return linear / exposure, linear, uncertainty

    raw = observation.get("image_rgb", observation.get("image"))
    if raw is None:
        raise ValueError("each observation needs image_rgb, image, or linear_rgb")
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype.kind not in "fiu":
        raise ValueError("image input must be a numeric [H,W,3] array")
    if not np.isfinite(raw).all():
        raise ValueError("image input contains non-finite values")
    is_video = bool(observation.get("is_video", False))
    pixel_format = str(observation.get("pixel_format", "rgb")).lower()
    if raw.dtype.kind in "ui":
        if np.any(raw < 0):
            raise ValueError("encoded integer samples cannot be negative")
        bit_depth = observation.get("bit_depth")
        if bit_depth is None:
            if is_video and raw.dtype.itemsize > 1:
                raise ValueError("high-bit-depth video requires explicit bit_depth metadata")
            max_code = float(np.iinfo(raw.dtype).max)
        else:
            if isinstance(bit_depth, bool) or not isinstance(bit_depth, (int, np.integer)):
                raise ValueError("bit_depth must be an integer")
            if bit_depth < 1 or bit_depth > raw.dtype.itemsize * 8:
                raise ValueError("bit_depth is outside the integer sample container")
            max_code = float(2 ** int(bit_depth) - 1)
            if np.any(raw > max_code):
                raise ValueError("integer samples exceed their declared bit_depth")
        code = raw.astype(np.float64) / max_code
    else:
        code = raw.astype(np.float64, copy=False)
        if np.any((code < 0.0) | (code > 1.0)):
            raise ValueError("encoded RGB/YUV samples must be in [0,1]; use linear_rgb for scene-linear values")
        max_code = 1.0
    if observation.get("channel_order", "rgb").lower() == "bgr" and pixel_format == "rgb":
        code = code[..., ::-1]
    elif observation.get("channel_order", "rgb").lower() not in ("rgb", "bgr"):
        raise ValueError("channel_order must be 'rgb' or 'bgr'")

    if pixel_format in ("yuv", "ycbcr"):
        matrix = str(observation.get("color_matrix", "")).lower().replace("bt.", "bt")
        matrix_parameters = {
            "bt601": (0.2990, 0.1140),
            "bt709": (0.2126, 0.0722),
            "bt2020": (0.2627, 0.0593),
        }
        if matrix not in matrix_parameters:
            raise ValueError("YUV video requires color_matrix 'bt601', 'bt709', or 'bt2020'")
        color_range = str(observation.get("color_range", "")).lower()
        if color_range not in ("full", "limited"):
            raise ValueError("YUV video requires color_range 'full' or 'limited'")
        if raw.dtype.kind in "ui":
            y_code, cb_code, cr_code = np.moveaxis(raw.astype(np.float64), -1, 0)
            if color_range == "limited":
                scale = max_code / 255.0
                y = (y_code - 16.0 * scale) / (219.0 * scale)
                cb = (cb_code - 128.0 * scale) / (224.0 * scale)
                cr = (cr_code - 128.0 * scale) / (224.0 * scale)
            else:
                y = y_code / max_code
                cb = (cb_code / max_code - 0.5)
                cr = (cr_code / max_code - 0.5)
        else:
            y, cb, cr = np.moveaxis(code, -1, 0)
            if color_range == "limited":
                y = (y - 16.0 / 255.0) * (255.0 / 219.0)
                cb = (cb - 128.0 / 255.0) * (255.0 / 224.0)
                cr = (cr - 128.0 / 255.0) * (255.0 / 224.0)
            else:
                cb = cb - 0.5
                cr = cr - 0.5
        kr, kb = matrix_parameters[matrix]
        r = y + 2.0 * (1.0 - kr) * cr
        b = y + 2.0 * (1.0 - kb) * cb
        g = (y - kr * r - kb * b) / (1.0 - kr - kb)
        code = np.stack((r, g, b), axis=-1)
        code = np.clip(code, 0.0, 1.0)
    elif pixel_format == "rgb" and is_video:
        color_range = str(observation.get("color_range", "")).lower()
        if color_range not in ("full", "limited"):
            raise ValueError("video observations require explicit color_range metadata")
        if color_range == "limited":
            code = (code - 16.0 / 255.0) * (255.0 / 219.0)
            code = np.clip(code, 0.0, 1.0)
    elif pixel_format != "rgb":
        raise ValueError("pixel_format must be 'rgb' or 'yuv'")

    transfer = observation.get("transfer")
    if transfer is None:
        if is_video or pixel_format in ("yuv", "ycbcr"):
            raise ValueError("video and YUV observations require explicit transfer metadata")
        transfer = "srgb"
        uncertainty.append("assumed_srgb_transfer")
    transfer = str(transfer).lower()
    linear = _transfer_to_linear(code, transfer)
    matrix = observation.get("rgb_to_working_matrix")
    if matrix is not None:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("rgb_to_working_matrix must be finite [3,3]")
        linear = linear @ matrix.T
    elif is_video:
        if (pixel_format not in ("yuv", "ycbcr")
                and str(observation.get("color_matrix", "")).lower() not in ("rgb", "identity")):
            raise ValueError("decoded RGB video must declare color_matrix='rgb' or an rgb_to_working_matrix")
        if str(observation.get("color_range", "")).lower() not in ("full", "limited"):
            raise ValueError("video observations require explicit color_range metadata")
    if np.any(linear < 0.0) or not np.isfinite(linear).all():
        raise ValueError("color conversion produced invalid scene-linear RGB")
    exposure = np.asarray(observation.get("exposure_rgb", observation.get("exposure", (1.0, 1.0, 1.0))),
                          dtype=np.float64)
    if exposure.ndim == 0:
        exposure = np.repeat(exposure, 3)
    if exposure.shape != (3,) or not np.isfinite(exposure).all() or np.any(exposure <= 0.0):
        raise ValueError("exposure must be positive scalar or RGB triple")
    linear = linear / exposure
    if "exposure" not in observation and "exposure_rgb" not in observation:
        uncertainty.append("relative_exposure_gauge")
    return linear, code, uncertainty


def _image_mask(observation: Mapping[str, Any], key: str, shape: tuple[int, int], default: float) -> NDArray:
    value = observation.get(key)
    if value is None:
        return np.full(shape, default, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all() or np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{key} must match image dimensions and be in [0,1]")
    return array


def _interpolate_image(image: NDArray, pixels: NDArray) -> tuple[NDArray, NDArray]:
    height, width = image.shape[:2]
    x, y = pixels[:, 0], pixels[:, 1]
    valid = np.isfinite(pixels).all(axis=1) & (x >= 0.0) & (x <= width - 1) & (y >= 0.0) & (y <= height - 1)
    output = np.zeros((pixels.shape[0], image.shape[2]), dtype=np.float64)
    if np.any(valid):
        xv, yv = x[valid], y[valid]
        x0, y0 = np.floor(xv).astype(np.int64), np.floor(yv).astype(np.int64)
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
        dx, dy = xv - x0, yv - y0
        output[valid] = (
            image[y0, x0] * ((1.0 - dx) * (1.0 - dy))[:, None]
            + image[y0, x1] * (dx * (1.0 - dy))[:, None]
            + image[y1, x0] * ((1.0 - dx) * dy)[:, None]
            + image[y1, x1] * (dx * dy)[:, None]
        )
    return output, valid


def _nearest_image(image: NDArray, pixels: NDArray) -> NDArray:
    height, width = image.shape[:2]
    x = np.clip(np.rint(pixels[:, 0]).astype(np.int64), 0, width - 1)
    y = np.clip(np.rint(pixels[:, 1]).astype(np.int64), 0, height - 1)
    return image[y, x]


def _barycentric(points: NDArray, triangle: NDArray) -> tuple[NDArray, NDArray]:
    a, b, c = triangle
    v0, v1 = b - a, c - a
    determinant = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(float(determinant)) <= 1e-12:
        return np.zeros((points.shape[0], 3), dtype=np.float64), np.zeros(points.shape[0], dtype=bool)
    delta = points - a
    beta = (delta[:, 0] * v1[1] - v1[0] * delta[:, 1]) / determinant
    gamma = (v0[0] * delta[:, 1] - delta[:, 0] * v0[1]) / determinant
    alpha = 1.0 - beta - gamma
    weights = np.stack((alpha, beta, gamma), axis=-1)
    return weights, np.all(weights >= -1e-8, axis=1)


def _uv_to_atlas(uv: NDArray, width: int, height: int) -> NDArray:
    return np.stack((uv[..., 0] * (width - 1), (1.0 - uv[..., 1]) * (height - 1)), axis=-1)


def _triangle_grid(triangle: NDArray, width: int, height: int) -> tuple[NDArray, NDArray, NDArray]:
    xmin = max(0, int(np.ceil(np.min(triangle[:, 0]) - 0.5)))
    xmax = min(width - 1, int(np.floor(np.max(triangle[:, 0]) - 0.5)))
    ymin = max(0, int(np.ceil(np.min(triangle[:, 1]) - 0.5)))
    ymax = min(height - 1, int(np.floor(np.max(triangle[:, 1]) - 0.5)))
    if xmin > xmax or ymin > ymax:
        return np.empty(0, dtype=np.int64), np.empty((0, 2)), np.empty((0, 3))
    yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
    points = np.stack((xx.ravel() + 0.5, yy.ravel() + 0.5), axis=-1)
    bary, inside = _barycentric(points, triangle)
    flat = (yy.ravel()[inside] * width + xx.ravel()[inside]).astype(np.int64)
    return flat, points[inside], bary[inside]


def _face_charts(asset: ModelAsset) -> NDArray:
    face_count = asset.triangles.shape[0]
    parent = np.arange(face_count, dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    edges: dict[tuple[int, int], int] = {}
    for face_index, uv_face in enumerate(asset.uv_faces):
        for edge in ((uv_face[0], uv_face[1]), (uv_face[1], uv_face[2]), (uv_face[2], uv_face[0])):
            key = tuple(sorted((int(edge[0]), int(edge[1]))))
            previous = edges.get(key)
            if previous is None:
                edges[key] = face_index
            else:
                union(face_index, previous)
    roots: dict[int, int] = {}
    labels = np.empty(face_count, dtype=np.int32)
    for face_index in range(face_count):
        root = find(face_index)
        labels[face_index] = roots.setdefault(root, len(roots))
    return labels


def _build_chart_map(asset: ModelAsset, size: tuple[int, int], gutter: int) -> tuple[NDArray, NDArray]:
    width, height = size
    uv = np.asarray(asset.uv, dtype=np.float64)
    if np.any((uv < 0.0) | (uv > 1.0)):
        raise ValueError("UV coordinates must be in [0,1]")
    face_charts = _face_charts(asset)
    atlas = np.full((height, width), -2, dtype=np.int32)  # -2 empty, -1 overlapping/ambiguous
    for face_index, uv_indices in enumerate(asset.uv_faces):
        triangle = _uv_to_atlas(uv[uv_indices], width, height)
        flat, _, _ = _triangle_grid(triangle, width, height)
        if flat.size == 0:
            continue
        rows, cols = np.unravel_index(flat, atlas.shape)
        old = atlas[rows, cols]
        label = face_charts[face_index]
        atlas[rows, cols] = np.where((old == -2) | (old == label), label, -1)
    if gutter:
        try:
            from scipy.ndimage import distance_transform_edt
        except ImportError as exc:  # topology already requires SciPy; fail clearly if the install is incomplete
            raise RuntimeError("UV chart gutters require scipy") from exc
        empty = atlas == -2
        labels = np.unique(face_charts)
        claims = np.zeros(atlas.shape, dtype=np.int32)
        for label in labels:
            chart = atlas == label
            if not np.any(chart):
                continue
            distance, indices = distance_transform_edt(~chart, return_indices=True)
            claim = empty & (distance <= gutter)
            claims[claim] += 1
            atlas[claim & (claims == 1)] = label
        atlas[empty & (claims > 1)] = -1
    return atlas, face_charts


def _clip_camera_triangle(points: NDArray, near: float) -> list[NDArray]:
    polygon = [np.asarray(point, dtype=np.float64) for point in points]
    clipped: list[NDArray] = []
    for current, following in zip(polygon, polygon[1:] + polygon[:1]):
        in_current, in_following = current[2] > near, following[2] > near
        if in_current:
            clipped.append(current)
        if in_current != in_following:
            fraction = (near - current[2]) / (following[2] - current[2])
            clipped.append(current + fraction * (following - current))
    return clipped


def _raster_screen_zbuffer(vertices_camera: NDArray, triangles: NDArray, calibration: Calibration,
                           image_shape: tuple[int, int], near: float) -> NDArray:
    height, width = image_shape
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)
    for triangle_indices in triangles:
        clipped = _clip_camera_triangle(vertices_camera[triangle_indices], near)
        if len(clipped) < 3:
            continue
        polygon = np.asarray(clipped)
        projected = project_camera_points(polygon, calibration, near)
        if not np.all(projected.valid):
            continue
        for index in range(1, len(polygon) - 1):
            tri_xyz = polygon[[0, index, index + 1]]
            tri_xy = projected.pixels[[0, index, index + 1]]
            flat, points_xy, bary = _triangle_grid(tri_xy, width, height)
            if flat.size == 0:
                continue
            reciprocal_z = np.sum(bary / tri_xyz[:, 2][None, :], axis=1)
            valid = reciprocal_z > 0.0
            flat, reciprocal_z, bary = flat[valid], reciprocal_z[valid], bary[valid]
            if flat.size == 0:
                continue
            depth = 1.0 / reciprocal_z
            old = zbuffer.ravel()[flat]
            update = depth < old
            zbuffer.ravel()[flat[update]] = depth[update]
    return zbuffer


def _chart_surface_samples(asset: ModelAsset, vertices_camera: NDArray, normals_camera: NDArray,
                           image: NDArray, encoded: NDArray, calibration: Calibration,
                           chart_map: NDArray, face_charts: NDArray, zbuffer: NDArray,
                           observation: Mapping[str, Any], fit_confidence: float,
                           config: UVBakeConfig) -> _AtlasSamples:
    height, width = chart_map.shape
    count = height * width
    rgb = np.zeros((count, 3), dtype=np.float64)
    normal = np.zeros((count, 3), dtype=np.float64)
    point = np.zeros((count, 3), dtype=np.float64)
    visible = np.zeros(count, dtype=bool)
    occ_keep = np.zeros(count, dtype=np.float64)
    photo = np.zeros(count, dtype=np.float64)
    footprint = np.zeros(count, dtype=np.float64)
    front = np.zeros(count, dtype=np.float64)
    saturation = np.ones(count, dtype=bool)
    dark = np.ones(count, dtype=bool)
    shadow = np.zeros(count, dtype=np.float64)
    occupied = np.zeros(count, dtype=bool)
    image_h, image_w = image.shape[:2]
    occluder = _image_mask(observation, "occluder_mask", (image_h, image_w), 0.0)
    face_mask = _image_mask(observation, "face_mask", (image_h, image_w), 1.0)
    specular = _image_mask(observation, "specular_mask", (image_h, image_w), 0.0)
    shadow_mask = _image_mask(observation, "shadow_mask", (image_h, image_w), 0.0)
    photo_conf = _image_mask(observation, "photo_confidence", (image_h, image_w), 1.0)
    linear_mean = np.mean(image, axis=2)
    if "linear_rgb" in observation:
        encoded_saturation = _image_mask(observation, "saturation_mask", (image_h, image_w), 0.0) > 0.5
    else:
        encoded_saturation = np.any(encoded >= config.saturation_code, axis=2)

    for face_index, (geometry_face, uv_face) in enumerate(zip(asset.triangles, asset.uv_faces)):
        label = int(face_charts[face_index])
        xyz = vertices_camera[geometry_face]
        uv_triangle = _uv_to_atlas(np.asarray(asset.uv)[uv_face], width, height)
        flat, _, bary = _triangle_grid(uv_triangle, width, height)
        if flat.size == 0:
            continue
        atlas_labels = chart_map.ravel()[flat]
        keep_chart = atlas_labels == label
        flat, bary = flat[keep_chart], bary[keep_chart]
        if flat.size == 0:
            continue
        xyz_samples = bary @ xyz
        valid_z = xyz_samples[:, 2] > config.z_near
        flat, bary, xyz_samples = flat[valid_z], bary[valid_z], xyz_samples[valid_z]
        if flat.size == 0:
            continue
        projection = project_camera_points(xyz_samples, calibration, config.z_near)
        flat, bary, xyz_samples = flat[projection.valid], bary[projection.valid], xyz_samples[projection.valid]
        pixels = projection.pixels[projection.valid]
        if flat.size == 0:
            continue
        ix = np.clip(np.rint(pixels[:, 0]).astype(np.int64), 0, image_w - 1)
        iy = np.clip(np.rint(pixels[:, 1]).astype(np.int64), 0, image_h - 1)
        px_depth = zbuffer[iy, ix]
        is_visible = np.isfinite(px_depth) & (xyz_samples[:, 2] <= px_depth + np.maximum(1e-5, px_depth * 1e-4))
        is_visible &= (pixels[:, 0] >= 0.0) & (pixels[:, 0] <= image_w - 1)
        is_visible &= (pixels[:, 1] >= 0.0) & (pixels[:, 1] <= image_h - 1)
        new = is_visible & ~occupied[flat]
        if not np.any(new):
            continue
        flat, bary, xyz_samples, pixels = flat[new], bary[new], xyz_samples[new], pixels[new]
        occupied[flat] = True
        colors, inside = _interpolate_image(image, pixels)
        if not np.all(inside):
            occupied[flat[~inside]] = False
        flat, bary, xyz_samples, pixels, colors = flat[inside], bary[inside], xyz_samples[inside], pixels[inside], colors[inside]
        if flat.size == 0:
            continue
        normals = bary @ normals_camera[geometry_face]
        lengths = np.linalg.norm(normals, axis=1)
        normals = normals / np.maximum(lengths[:, None], _SH_EPS)
        view = -xyz_samples / np.maximum(np.linalg.norm(xyz_samples, axis=1)[:, None], _SH_EPS)
        facing = np.clip(np.sum(normals * view, axis=1), 0.0, 1.0)
        occ = 1.0 - _nearest_image(occluder, pixels)
        face = _nearest_image(face_mask, pixels)
        photo_value = _nearest_image(photo_conf, pixels) * face * fit_confidence
        spec = _nearest_image(specular, pixels)
        shadow_value = _nearest_image(shadow_mask, pixels)
        sat = _nearest_image(encoded_saturation.astype(np.float64), pixels) > 0.5
        dim = np.mean(colors, axis=1) <= config.minimum_linear_signal
        photo_value *= (spec < 0.5) * (~sat) * (~dim)
        shadow_value = np.where(shadow_value >= 0.5, config.shadow_weight, 1.0)
        photo_value *= shadow_value

        # Projected texel density: screen area / atlas area, normalized within this view.
        projected_face = project_camera_points(xyz, calibration, config.z_near)
        uv_pixels = uv_triangle
        if np.all(projected_face.valid):
            p = projected_face.pixels
            screen_area = abs(float(np.cross(p[1] - p[0], p[2] - p[0]))) * 0.5
            atlas_area = abs(float(np.cross(uv_pixels[1] - uv_pixels[0], uv_pixels[2] - uv_pixels[0]))) * 0.5
            density = np.sqrt(screen_area / max(atlas_area, 1.0))
        else:
            density = 0.0
        footprint[flat] = density
        rgb[flat], normal[flat], point[flat] = colors, normals, xyz_samples
        visible[flat] = True
        occ_keep[flat], photo[flat], front[flat] = occ, photo_value, facing
        saturation[flat], dark[flat] = sat, dim
        shadow[flat] = shadow_value

    valid_density = footprint[visible & (footprint > 0.0)]
    if valid_density.size:
        density_scale = float(np.median(valid_density))
        footprint[visible] = np.clip(footprint[visible] / max(density_scale, _SH_EPS), 0.0, 1.0)
    return _AtlasSamples(rgb, normal, point, visible, occ_keep, photo, footprint, front,
                         saturation, dark, shadow)


def _parse_landmarks(asset: ModelAsset, observation: Mapping[str, Any]) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    if "landmark_vertices" in observation:
        vertex_indices = np.asarray(observation["landmark_vertices"])
        points = np.asarray(observation.get("landmarks_2d"))
        if vertex_indices.dtype.kind not in "iu" or vertex_indices.ndim != 1:
            raise ValueError("landmark_vertices must be an integer vector")
        if points.shape != (vertex_indices.size, 2) or not np.isfinite(points).all():
            raise ValueError("landmarks_2d must have shape [N,2] and be finite")
        if np.any(vertex_indices < 0) or np.any(vertex_indices >= asset.T_bar.shape[0]):
            raise ValueError("landmark_vertices address vertices outside the mesh")
        model = np.asarray(asset.T_bar)[vertex_indices]
        bary_faces = np.full(vertex_indices.size, -1, dtype=np.int64)
        bary_weights = np.zeros((vertex_indices.size, 3), dtype=np.float64)
        if "landmark_confidence" in observation:
            confidence = np.asarray(observation["landmark_confidence"], dtype=np.float64)
        else:
            confidence = np.ones(vertex_indices.size, dtype=np.float64)
        rigid = np.asarray(observation.get("rigid_mask", np.ones(vertex_indices.size, dtype=bool)), dtype=bool)
    else:
        landmarks = observation.get("landmarks")
        if not isinstance(landmarks, Mapping):
            raise ValueError("observations need direct landmark_vertices/landmarks_2d or a named landmarks mapping")
        names = [name for name in landmarks if name in asset.landmark_maps]
        if not names:
            raise ValueError("no observed landmarks match the validated asset landmark_maps")
        names.sort()
        image_points = np.asarray([landmarks[name] for name in names], dtype=np.float64)
        if image_points.shape != (len(names), 2) or not np.isfinite(image_points).all():
            raise ValueError("named landmarks must contain finite pixel [x,y] pairs")
        maps = [asset.landmark_maps[name] for name in names]
        faces = np.asarray([int(mapping.face_indices[0]) for mapping in maps], dtype=np.int64)
        weights = np.asarray([mapping.barycentric[0] for mapping in maps], dtype=np.float64)
        if any(mapping.face_indices.size != 1 for mapping in maps):
            raise ValueError("each named landmark map must resolve to exactly one point")
        model = barycentric_landmarks(asset.T_bar, asset.triangles, type(maps[0])(faces, weights))
        bary_faces, bary_weights = faces, weights
        if "landmark_confidence" in observation:
            raw_confidence = observation["landmark_confidence"]
            confidence = np.asarray([raw_confidence.get(name, 1.0) for name in names], dtype=np.float64) if isinstance(raw_confidence, Mapping) else np.asarray(raw_confidence, dtype=np.float64)
        else:
            confidence = np.ones(len(names), dtype=np.float64)
        if "rigid_landmarks" in observation:
            rigid_names = set(observation["rigid_landmarks"])
            rigid = np.asarray([name in rigid_names for name in names], dtype=bool)
        else:
            rigid = np.ones(len(names), dtype=bool)
        points = image_points
    if confidence.shape != (model.shape[0],) or not np.isfinite(confidence).all() or np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("landmark_confidence must be a finite [N] vector in [0,1]")
    if rigid.shape != (model.shape[0],):
        raise ValueError("rigid_mask must match the landmark count")
    return model.astype(np.float64), np.asarray(points, dtype=np.float64), confidence, rigid


def _model_landmark_indices(asset: ModelAsset, observation: Mapping[str, Any], count: int) -> tuple[NDArray, NDArray]:
    if "landmark_vertices" in observation:
        return np.asarray(observation["landmark_vertices"], dtype=np.int64), np.full(count, -1, dtype=np.int64)
    landmarks = observation["landmarks"]
    names = sorted(name for name in landmarks if name in asset.landmark_maps)
    faces = np.asarray([asset.landmark_maps[name].face_indices[0] for name in names], dtype=np.int64)
    # Store all three barycentric corners as packed face-vertex ids only when needed.
    # The true face/barycentric maps are attached by _prepare_observation below.
    return np.full(count, -1, dtype=np.int64), faces


def _camera_landmark_points(asset: ModelAsset, view: _PreparedView, vertices: NDArray) -> NDArray:
    out = np.empty_like(view.model_landmarks)
    direct = view._vertex_ids >= 0
    if np.any(direct):
        out[direct] = vertices[view._vertex_ids[direct]]
    mapped = ~direct
    if np.any(mapped):
        tri = np.asarray(asset.triangles)[view._bary_faces[mapped]]
        out[mapped] = np.einsum("ni,nij->nj", view._bary_weights[mapped], vertices[tri])
    return out


def _set_landmark_maps(view: _PreparedView, observation: Mapping[str, Any], asset: ModelAsset) -> None:
    n = view.image_landmarks.shape[0]
    vertex_ids, bary_faces = _model_landmark_indices(asset, observation, n)
    bary_weights = np.zeros((n, 3), dtype=np.float64)
    if np.all(vertex_ids < 0):
        names = sorted(name for name in observation["landmarks"] if name in asset.landmark_maps)
        for index, name in enumerate(names):
            mapping = asset.landmark_maps[name]
            bary_faces[index] = int(mapping.face_indices[0])
            bary_weights[index] = np.asarray(mapping.barycentric[0], dtype=np.float64)
    view._vertex_ids = vertex_ids
    view._bary_faces = bary_faces
    view._bary_weights = bary_weights


def _calibration_for(calibration: Calibration | Sequence[Calibration] | None,
                     observation: Mapping[str, Any], index: int) -> Calibration:
    candidate = observation.get("calibration")
    if candidate is None:
        if calibration is None:
            raise ValueError("a Calibration is required globally or per observation")
        candidate = calibration[index] if isinstance(calibration, Sequence) else calibration
    if not isinstance(candidate, Calibration):
        raise TypeError("each observation calibration must be a validated Calibration")
    return candidate


def _estimate_pose_pnp(asset: ModelAsset, view: _PreparedView, beta: NDArray,
                       near: float) -> tuple[NDArray, NDArray, float]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("PnP pose initialization requires OpenCV") from exc
    rigid = view.train & view.rigid & (view.confidence > 0.0)
    articulated = articulate(asset, beta, view.psi, view.joints)
    points3 = _camera_landmark_points(asset, view, articulated.vertices)[rigid]
    points2 = view.image_landmarks[rigid]
    if points3.shape[0] < 6:
        raise ValueError("PnP needs at least six rigid training landmarks")
    centered = points3 - np.mean(points3, axis=0)
    rank = int(np.linalg.matrix_rank(centered, tol=max(float(np.linalg.norm(centered, ord=2)), 1.0) * 1e-8))
    if rank < 2:
        raise ValueError("rigid PnP landmarks are rank deficient")
    full_points = points2.reshape((-1, 1, 2)).astype(np.float64)
    crop_inverse = np.linalg.inv(np.asarray(view.calibration.crop_transform, dtype=np.float64))
    homogeneous = np.concatenate((full_points[:, 0], np.ones((full_points.shape[0], 1))), axis=1)
    unwarped = (crop_inverse @ homogeneous.T).T
    if np.any(np.abs(unwarped[:, 2]) <= 1e-12):
        raise ValueError("crop inverse maps landmarks to invalid homogeneous coordinates")
    full_xy = unwarped[:, :2] / unwarped[:, 2:3]
    distortion = None if view.calibration.rectified else np.asarray(view.calibration.distortion, dtype=np.float64)
    flags = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(points3.astype(np.float64), full_xy.astype(np.float64),
                                  np.asarray(view.calibration.K, dtype=np.float64), distortion,
                                  flags=flags)
    if not ok:
        raise ValueError("rigid-landmark PnP did not converge")
    rotation, _ = cv2.Rodrigues(rvec)
    # OpenCV estimates R_ch.  The contract parameter is Q with R_ch = Q @ C.
    Q = rotation @ CAMERA_FROM_HEAD.T
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    camera = points3 @ rotation.T + t
    if np.count_nonzero(camera[:, 2] > near) < points3.shape[0] - 1:
        raise ValueError("PnP failed the landmark cheirality gate")
    projection = project_camera_points(camera, view.calibration, near)
    errors = np.linalg.norm(projection.pixels - points2, axis=1)
    errors = errors[projection.valid]
    if errors.size < 5:
        raise ValueError("PnP produced too few positive-depth landmarks")
    return Q, t, float(np.median(errors))


def _project_model(asset: ModelAsset, beta: NDArray, psi: NDArray, joints: NDArray,
                   Q: NDArray, t: NDArray, calibration: Calibration,
                   points: NDArray | None = None, near: float = 1e-4) -> tuple[NDArray, NDArray, NDArray]:
    result = articulate(asset, beta, psi, joints)
    vertices = result.vertices
    if points is None:
        points = vertices
    camera = transform_head_points(points, head_rotation_to_camera(Q), t)
    projection = project_camera_points(camera, calibration, near)
    return projection.pixels, projection.valid, camera


def _frontal_face_width(asset: ModelAsset, beta: NDArray, psi: NDArray, joints: NDArray,
                        t: NDArray, calibration: Calibration, near: float) -> float:
    result = articulate(asset, beta, psi, joints)
    camera = transform_head_points(result.vertices, head_rotation_to_camera(np.eye(3)), t)
    projected = project_camera_points(camera, calibration, near)
    valid_x = projected.pixels[projected.valid, 0]
    if valid_x.size < 4:
        return 0.0
    return float(np.percentile(valid_x, 95.0) - np.percentile(valid_x, 5.0))


def _prepare_observation(asset: ModelAsset, calibration: Calibration | Sequence[Calibration] | None,
                         observation: Mapping[str, Any], index: int, config: UVBakeConfig) -> _PreparedView:
    if observation.get("authorized") is not True:
        raise PermissionError("each input image requires an explicit authorized=True assertion")
    image, encoded, uncertainty = _linearize_observation(observation)
    view_calibration = _calibration_for(calibration, observation, index)
    if not view_calibration.rectified and view_calibration.distortion is None:
        raise ValueError("unrectified observations require calibrated distortion coefficients")
    model, pixels, confidence, rigid = _parse_landmarks(asset, observation)
    count = pixels.shape[0]
    supplied_holdout = observation.get("holdout_mask")
    if supplied_holdout is None:
        holdout = np.zeros(count, dtype=bool)
        if count >= 6:
            holdout[::5] = True
    else:
        holdout = np.asarray(supplied_holdout, dtype=bool)
        if holdout.shape != (count,):
            raise ValueError("holdout_mask must match the landmark count")
    train = ~holdout & (confidence > 0.0)
    if np.count_nonzero(train & rigid) < 6 and not ("Q" in observation and "t" in observation):
        raise ValueError("at least six rigid training landmarks are required for PnP")
    if "Q" in observation or "t" in observation:
        if "Q" not in observation or "t" not in observation:
            raise ValueError("Q and t must be supplied together")
        Q = np.asarray(observation["Q"], dtype=np.float64)
        t = np.asarray(observation["t"], dtype=np.float64)
        head_rotation_to_camera(Q)  # validates the proper rotation
        if t.shape != (3,) or not np.isfinite(t).all():
            raise ValueError("t must be a finite camera translation [3]")
        pnp_error = 0.0
    else:
        Q = np.eye(3, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        pnp_error = float("inf")
    joints = np.asarray(observation.get("joint_rotations", np.broadcast_to(
        np.eye(3, dtype=np.float64), (asset.parents.size, 3, 3))), dtype=np.float64)
    psi = np.asarray(observation.get("psi", np.zeros(asset.E.shape[1])), dtype=np.float64)
    if joints.shape != (asset.parents.size, 3, 3) or psi.shape != (asset.E.shape[1],):
        raise ValueError("joint_rotations or psi do not match the validated asset")
    if not np.isfinite(psi).all():
        raise ValueError("psi must be finite")
    _ = so3_log(joints)  # validates SO(3), including the root convention in articulate()
    jaw_joint = observation.get("jaw_joint_index")
    jaw_axis = observation.get("jaw_axis")
    if jaw_joint is not None:
        if isinstance(jaw_joint, bool) or not isinstance(jaw_joint, (int, np.integer)):
            raise ValueError("jaw_joint_index must be an integer rig index")
        jaw_joint = int(jaw_joint)
        root = int(np.flatnonzero(np.asarray(asset.parents) == -1)[0])
        if jaw_joint < 0 or jaw_joint >= asset.parents.size or jaw_joint == root:
            raise ValueError("jaw_joint_index must address a non-root rig joint")
        if jaw_axis is None:
            raise ValueError("jaw_joint_index requires an asset-validated jaw_axis")
        jaw_axis = np.asarray(jaw_axis, dtype=np.float64)
        if jaw_axis.shape != (3,) or not np.isfinite(jaw_axis).all() or np.linalg.norm(jaw_axis) <= 1e-8:
            raise ValueError("jaw_axis must be a finite non-zero vector")
        jaw_axis = jaw_axis / np.linalg.norm(jaw_axis)
    elif jaw_axis is not None:
        raise ValueError("jaw_axis requires jaw_joint_index")
    view = _PreparedView(index, image, encoded, view_calibration, model, pixels, confidence,
                         train, rigid, Q, t, joints, psi, 0.0, uncertainty,
                         jaw_joint_index=jaw_joint, jaw_axis=jaw_axis)
    _set_landmark_maps(view, observation, asset)
    view._pnp_error = pnp_error
    view._observation = observation
    return view


def _pose_landmarks(asset: ModelAsset, view: _PreparedView, beta: NDArray,
                    Q: NDArray | None = None, t: NDArray | None = None,
                    joints: NDArray | None = None, psi: NDArray | None = None,
                    near: float = 1e-4) -> tuple[NDArray, NDArray, NDArray]:
    Q = view.Q if Q is None else Q
    t = view.t if t is None else t
    joints = view.joints if joints is None else joints
    psi = view.psi if psi is None else psi
    result = articulate(asset, beta, psi, joints)
    points = _camera_landmark_points(asset, view, result.vertices)
    camera = transform_head_points(points, head_rotation_to_camera(Q), t)
    projected = project_camera_points(camera, view.calibration, near)
    return projected.pixels, projected.valid, camera


def _view_loss(asset: ModelAsset, view: _PreparedView, beta: NDArray, sigma: float,
               config: UVBakeConfig) -> float:
    pixels, valid, _ = _pose_landmarks(asset, view, beta, near=config.z_near)
    selected = view.train
    valid_selected = selected & valid
    error = np.zeros((int(np.count_nonzero(selected)), 2), dtype=np.float64)
    selected_indices = np.flatnonzero(selected)
    local_valid = valid[selected_indices]
    error[~local_valid, 0] = 1e3
    error[local_valid] = (pixels[selected_indices[local_valid]] - view.image_landmarks[selected_indices[local_valid]]) / view.d_face
    confidences = view.confidence[selected]
    point_loss, _ = _robust_landmark_terms(error, confidences, sigma)
    if confidences.size == 0 or float(np.sum(confidences)) <= 0.0:
        return float("inf")
    reprojection = float(np.sum(point_loss))
    theta = _view_joint_prior(asset, view, config)
    psi_prior = view.psi / np.asarray(asset.expression_stddev, dtype=np.float64)
    return reprojection + config.lambda_theta * float(theta @ theta) + config.lambda_psi * float(psi_prior @ psi_prior)


def _bundle_loss(asset: ModelAsset, views: Sequence[_PreparedView], beta: NDArray,
                 sigma: float, config: UVBakeConfig, sil_snapshots: Mapping[int, Any] | None = None) -> float:
    total = 0.0
    for view in views:
        loss = _view_loss(asset, view, beta, sigma, config)
        if not np.isfinite(loss):
            return float("inf")
        total += loss
        snapshot = None if sil_snapshots is None else sil_snapshots.get(view.index)
        if snapshot is not None:
            total += config.lambda_silhouette * _silhouette_loss(asset, view, beta, snapshot, sigma, config)
    beta_prior = beta / np.asarray(asset.shape_stddev, dtype=np.float64)
    total += config.lambda_beta * float(beta_prior @ beta_prior)
    return total


def _silhouette_points(mask: NDArray | None) -> NDArray | None:
    if mask is None:
        return None
    value = np.asarray(mask)
    if value.ndim == 2:
        binary = value > 0.5
        try:
            from scipy.ndimage import binary_erosion
        except ImportError as exc:
            raise RuntimeError("silhouette mask contours require scipy.ndimage") from exc
        boundary = binary & ~binary_erosion(binary)
        y, x = np.nonzero(boundary)
        if x.size:
            return np.stack((x + 0.5, y + 0.5), axis=-1).astype(np.float64)
        return None
    points = np.asarray(mask, dtype=np.float64)
    if points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all() and points.shape[0] >= 2:
        return points
    raise ValueError("silhouette must be a mask or finite [N,2] contour points")


def _silhouette_snapshot(asset: ModelAsset, view: _PreparedView, beta: NDArray,
                         config: UVBakeConfig) -> Any | None:
    observation = view._observation
    observed = _silhouette_points(observation.get("silhouette"))
    if observed is None or config.lambda_silhouette == 0.0:
        return None
    result = articulate(asset, beta, view.psi, view.joints)
    vertices = result.vertices
    camera_vertices = transform_head_points(vertices, head_rotation_to_camera(view.Q), view.t)
    face_normals = result.face_normals @ head_rotation_to_camera(view.Q).T
    face_centers = np.mean(camera_vertices[np.asarray(asset.triangles)], axis=1)
    view_dirs = -face_centers / np.maximum(np.linalg.norm(face_centers, axis=1)[:, None], _SH_EPS)
    facing = np.sum(face_normals * view_dirs, axis=1) > 0.0
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, face in enumerate(asset.triangles):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(fi)
    allowed = observation.get("silhouette_vertices")
    if allowed is None:
        allowed_vertices = None
    else:
        allowed_array = np.asarray(allowed)
        if (allowed_array.dtype.kind not in "iu" or allowed_array.ndim != 1
                or np.any(allowed_array < 0) or np.any(allowed_array >= vertices.shape[0])):
            raise ValueError("silhouette_vertices must be valid geometry vertex indices")
        allowed_vertices = set(allowed_array.tolist())
    edges: list[tuple[int, int]] = []
    for (a, b), adjacent in edge_faces.items():
        is_silhouette = len(adjacent) == 1 or (len(adjacent) == 2 and facing[adjacent[0]] != facing[adjacent[1]])
        if is_silhouette and (allowed_vertices is None or (a in allowed_vertices and b in allowed_vertices)):
            edges.append((a, b))
    if not edges:
        return None
    edges_array = np.asarray(edges, dtype=np.int64)

    # Freeze closest-point correspondences per GN iteration, but re-evaluate points for candidate beta.
    vertex_pairs = np.concatenate((edges_array, edges_array, edges_array), axis=0)
    vertex_weights = np.concatenate((np.tile((1.0, 0.0), (edges_array.shape[0], 1)),
                                     np.tile((0.5, 0.5), (edges_array.shape[0], 1)),
                                     np.tile((0.0, 1.0), (edges_array.shape[0], 1))), axis=0)
    object_samples = np.sum(vertices[vertex_pairs] * vertex_weights[:, :, None], axis=1)
    camera_samples = transform_head_points(object_samples, head_rotation_to_camera(view.Q), view.t)
    projected = project_camera_points(camera_samples, view.calibration, config.z_near)
    image_height, image_width = view.image.shape[:2]
    xy = projected.pixels
    inside = (projected.valid & (xy[:, 0] >= 0.0) & (xy[:, 0] <= image_width - 1)
              & (xy[:, 1] >= 0.0) & (xy[:, 1] <= image_height - 1))
    visible = np.zeros(projected.valid.shape, dtype=bool)
    if np.any(inside):
        ix = np.rint(xy[inside, 0]).astype(np.int64)
        iy = np.rint(xy[inside, 1]).astype(np.int64)
        zbuffer = _raster_screen_zbuffer(camera_vertices, asset.triangles, view.calibration,
                                         view.image.shape[:2], config.z_near)
        depth = zbuffer[iy, ix]
        visible[inside] = (np.isfinite(depth)
                           & (camera_samples[inside, 2] <= depth + np.maximum(1e-5, depth * 1e-4)))
    valid = visible
    rendered = projected.pixels[valid]
    if rendered.shape[0] < 2:
        return None
    from scipy.spatial import cKDTree
    render_tree = cKDTree(rendered)
    obs_tree = cKDTree(observed)
    forward_target = observed[obs_tree.query(rendered)[1]]
    reverse_source_index = render_tree.query(observed)[1]
    return {
        "vertex_pairs": vertex_pairs[valid],
        "vertex_weights": vertex_weights[valid],
        "forward_target": forward_target,
        "reverse_observed": observed,
        "reverse_source_index": reverse_source_index,
        "valid_count": int(np.count_nonzero(valid)),
    }


def _silhouette_residual(asset: ModelAsset, view: _PreparedView, beta: NDArray, snapshot: Any,
                         sigma: float, config: UVBakeConfig) -> NDArray:
    vertices = articulate(asset, beta, view.psi, view.joints).vertices
    object_samples = np.sum(vertices[snapshot["vertex_pairs"]] * snapshot["vertex_weights"][:, :, None], axis=1)
    camera = transform_head_points(object_samples, head_rotation_to_camera(view.Q), view.t)
    projected = project_camera_points(camera, view.calibration, config.z_near)
    xy = projected.pixels
    valid = projected.valid
    forward_delta = np.where(valid[:, None], xy - snapshot["forward_target"], 1e3) / view.d_face
    reverse_xy = xy[snapshot["reverse_source_index"]]
    reverse_valid = valid[snapshot["reverse_source_index"]]
    reverse_delta = np.where(reverse_valid[:, None],
                             reverse_xy - snapshot["reverse_observed"], 1e3) / view.d_face
    magnitude = np.concatenate((np.linalg.norm(forward_delta, axis=1),
                                np.linalg.norm(reverse_delta, axis=1)))
    robust = magnitude / np.sqrt(magnitude * magnitude + sigma * sigma)
    return robust


def _silhouette_loss(asset: ModelAsset, view: _PreparedView, beta: NDArray,
                     snapshot: Any, sigma: float, config: UVBakeConfig) -> float:
    residual = _silhouette_residual(asset, view, beta, snapshot, sigma, config)
    if residual.size == 0:
        return 0.0
    return float(np.mean(residual * residual))


def _view_landmark_irls_weights(asset: ModelAsset, view: _PreparedView, beta: NDArray,
                                sigma: float, config: UVBakeConfig) -> NDArray:
    pixels, valid, _ = _pose_landmarks(asset, view, beta, near=config.z_near)
    indices = np.flatnonzero(view.train)
    errors = np.zeros((indices.size, 2), dtype=np.float64)
    local_valid = valid[indices]
    errors[~local_valid, 0] = 1e3
    errors[local_valid] = (pixels[indices[local_valid]] - view.image_landmarks[indices[local_valid]]) / view.d_face
    _, weights = _robust_landmark_terms(errors, view.confidence[indices], sigma)
    return weights


def _view_landmark_residual(asset: ModelAsset, view: _PreparedView, beta: NDArray,
                            sigma: float, config: UVBakeConfig,
                            irls_weights: NDArray) -> NDArray:
    pixels, valid, _ = _pose_landmarks(asset, view, beta, near=config.z_near)
    indices = np.flatnonzero(view.train)
    if indices.size == 0:
        return np.empty(0, dtype=np.float64)
    if irls_weights.shape != (indices.size,):
        raise ValueError("frozen landmark IRLS weights do not match training observations")
    errors = np.zeros((indices.size, 2), dtype=np.float64)
    local_valid = valid[indices]
    errors[~local_valid, 0] = 1e3
    errors[local_valid] = (pixels[indices[local_valid]] - view.image_landmarks[indices[local_valid]]) / view.d_face
    return (np.sqrt(irls_weights[:, None]) * errors).reshape(-1)


def _view_joint_prior(asset: ModelAsset, view: _PreparedView, config: UVBakeConfig) -> NDArray:
    vectors = [so3_log(view.joints[joint]) / config.theta_stddev
               for joint in range(asset.parents.size) if asset.parents[joint] != -1]
    return np.concatenate(vectors) if vectors else np.empty(0, dtype=np.float64)


def _shape_step(asset: ModelAsset, views: Sequence[_PreparedView], beta: NDArray,
                sigma: float, config: UVBakeConfig,
                sil_snapshots: Mapping[int, Any]) -> tuple[NDArray, Any | None]:
    if asset.S.shape[1] == 0:
        return beta, None
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("identity fitting requires scipy.optimize") from exc
    std = np.asarray(asset.shape_stddev, dtype=np.float64)
    x0 = beta / std
    irls_weights = {
        view.index: _view_landmark_irls_weights(asset, view, beta, sigma, config)
        for view in views
    }
    limit = config.max_beta_sigma

    def residual(x: NDArray) -> NDArray:
        candidate = x * std
        parts: list[NDArray] = []
        for view in views:
            parts.append(_view_landmark_residual(
                asset, view, candidate, sigma, config, irls_weights[view.index]))
            snapshot = sil_snapshots.get(view.index)
            if snapshot is not None:
                sil = _silhouette_residual(asset, view, candidate, snapshot, sigma, config)
                parts.append(np.sqrt(config.lambda_silhouette / max(sil.size, 1)) * sil)
        if config.lambda_beta:
            parts.append(np.sqrt(config.lambda_beta) * x)
        return np.concatenate(parts) if parts else np.empty(0)

    initial = residual(x0)
    if initial.size >= x0.size:
        result = least_squares(residual, x0, method="lm", max_nfev=config.max_nfev,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
        result.x = np.clip(result.x, -limit, limit)
    else:
        result = least_squares(residual, x0, bounds=(-limit, limit), method="trf",
                               max_nfev=config.max_nfev, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    return result.x * std, result


def _pose_step(asset: ModelAsset, view: _PreparedView, beta: NDArray,
               sigma: float, config: UVBakeConfig, silhouette: Any | None) -> tuple[Any, ...]:
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("pose fitting requires scipy.optimize") from exc
    root = int(np.flatnonzero(np.asarray(asset.parents) == -1)[0])
    moving_joints = [j for j in range(asset.parents.size) if j != root]
    joint_dofs = {joint: (1 if joint == view.jaw_joint_index else 3) for joint in moving_joints}
    jaw_axis = view.jaw_axis
    std_psi = np.asarray(asset.expression_stddev, dtype=np.float64)
    base_Q, base_t, base_joints, base_psi = view.Q.copy(), view.t.copy(), view.joints.copy(), view.psi.copy()
    scale = max(view.d_face * float(base_t[2]) / max(float(np.asarray(view.calibration.K)[0, 0]), 1.0), 1e-3)
    x0 = np.zeros(6 + sum(joint_dofs.values()) + std_psi.size, dtype=np.float64)
    irls_weights = _view_landmark_irls_weights(asset, view, beta, sigma, config)

    def unpack(x: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        Q = so3_update(base_Q, x[:3], side="left")
        t = base_t + x[3:6] * scale
        joints = base_joints.copy()
        offset = 6
        for joint in moving_joints:
            dofs = joint_dofs[joint]
            increment = x[offset:offset + dofs]
            if dofs == 1:
                joints[joint] = so3_exp(jaw_axis * increment[0]) @ base_joints[joint]
            else:
                joints[joint] = so3_update(base_joints[joint], increment, side="left")
            offset += dofs
        psi = base_psi + x[offset:] * std_psi
        return Q, t, joints, psi

    def residual(x: NDArray) -> NDArray:
        Q, t, joints, psi = unpack(x)
        old = view.Q, view.t, view.joints, view.psi
        view.Q, view.t, view.joints, view.psi = Q, t, joints, psi
        try:
            landmark = _view_landmark_residual(asset, view, beta, sigma, config, irls_weights)
            theta = _view_joint_prior(asset, view, config)
            expression = psi / std_psi if std_psi.size else np.empty(0)
            parts = [landmark]
            if theta.size and config.lambda_theta:
                parts.append(np.sqrt(config.lambda_theta) * theta)
            if expression.size and config.lambda_psi:
                parts.append(np.sqrt(config.lambda_psi) * expression)
            if silhouette is not None:
                sil = _silhouette_residual(asset, view, beta, silhouette, sigma, config)
                parts.append(np.sqrt(config.lambda_silhouette / max(sil.size, 1)) * sil)
            return np.concatenate(parts)
        finally:
            view.Q, view.t, view.joints, view.psi = old

    initial = residual(x0)
    if initial.size >= x0.size:
        result = least_squares(residual, x0, method="lm", max_nfev=config.max_nfev,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
    else:
        result = least_squares(residual, x0, method="trf", max_nfev=config.max_nfev,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
    return (*unpack(result.x), result)


def _interpolate_pose(view: _PreparedView, candidate: tuple[NDArray, NDArray, NDArray, NDArray], alpha: float) -> None:
    Q, t, joints, psi = candidate
    delta_q = so3_log(Q @ view.Q.T)
    view.Q = so3_update(view.Q, alpha * delta_q, side="left")
    view.t = view.t + alpha * (t - view.t)
    for joint in range(view.joints.shape[0]):
        delta = so3_log(joints[joint] @ view.joints[joint].T)
        view.joints[joint] = so3_update(view.joints[joint], alpha * delta, side="left")
    view.psi = view.psi + alpha * (psi - view.psi)


def _initialise_views(asset: ModelAsset, views: list[_PreparedView], beta: NDArray,
                      config: UVBakeConfig) -> list[_PreparedView]:
    accepted: list[_PreparedView] = []
    for view in views:
        try:
            if not np.isfinite(view._pnp_error):
                view.Q, view.t, view._pnp_error = _estimate_pose_pnp(
                    asset, view, beta, config.z_near)
            width = _frontal_face_width(asset, beta, view.psi, view.joints, view.t,
                                        view.calibration, config.z_near)
            if "d_face_px" in view._observation:
                supplied = float(view._observation["d_face_px"])
                if not np.isfinite(supplied) or supplied <= 0.0:
                    raise ValueError("d_face_px must be finite and positive")
                width = supplied
            if width <= 1.0:
                raise ValueError("could not establish a positive frontal-equivalent face width")
            view.d_face = width
            predicted, valid, camera = _pose_landmarks(asset, view, beta, near=config.z_near)
            train = view.train & valid
            minimum_train = 5 if np.isfinite(view._pnp_error) and view._pnp_error == 0.0 else 6
            if np.count_nonzero(train) < minimum_train:
                raise ValueError("pose fails the landmark cheirality gate")
            rigid_points = view.model_landmarks[view.train & view.rigid & (view.confidence > 0.0)]
            centered = rigid_points - np.mean(rigid_points, axis=0)
            if rigid_points.shape[0] < 5 or np.linalg.matrix_rank(centered) < 2:
                raise ValueError("rigid landmark observations fail the rank gate")
            view.train_error = float(np.median(np.linalg.norm(
                predicted[train] - view.image_landmarks[train], axis=1)))
            holdout = ~view.train & (view.confidence > 0.0)
            if not np.any(holdout):
                raise ValueError("independent held-out landmarks are required for view validation")
            use = holdout & valid
            if not np.any(use):
                raise ValueError("held-out landmarks fail the positive-depth gate")
            view.heldout_error = float(np.median(np.linalg.norm(
                predicted[use] - view.image_landmarks[use], axis=1)))
            if not np.all(np.isfinite(camera[train])) or np.any(camera[train, 2] <= config.z_near):
                raise ValueError("pose fails the positive-depth gate")
            view.fit_confidence = float(np.exp(-0.5 * (view.heldout_error /
                max(config.max_reprojection_face_fraction * width, 1e-6)) ** 2))
            if view.heldout_error > config.max_reprojection_face_fraction * width:
                raise ValueError("held-out reprojection exceeds the face-normalized gate")
            if view.fit_confidence < config.minimum_view_confidence:
                raise ValueError("reprojection confidence is below the view gate")
            if view.calibration.metric_quality != "calibrated":
                view.uncertainty.append("camera_scale_or_intrinsics_assumed")
            accepted.append(view)
        except (ValueError, np.linalg.LinAlgError) as exc:
            view.status = "rejected"
            view.uncertainty.append(str(exc))
    if not accepted:
        reasons = "; ".join(reason for view in views for reason in view.uncertainty)
        raise ValueError(f"no view passed rank, cheirality, and reprojection gates: {reasons}")
    return accepted


def _fit_geometry(asset: ModelAsset, views: list[_PreparedView], beta: NDArray,
                  fit_shape: bool, config: UVBakeConfig) -> tuple[NDArray, list[_PreparedView], Any | None, dict[str, Any]]:
    beta_result = None
    starting_beta = beta.copy()
    accepted = _initialise_views(asset, views, beta, config)
    shape_fit_requested = bool(fit_shape)
    fit_shape = bool(fit_shape and len(accepted) >= 2 and asset.S.shape[1] > 0)
    if shape_fit_requested and not fit_shape:
        for view in accepted:
            view.uncertainty.append("shape_fit_not_run_fewer_than_two_accepted_views")
    for sigma in config.sigma_schedule:
        for _ in range(config.bundle_iterations):
            snapshots = {view.index: _silhouette_snapshot(asset, view, beta, config) for view in accepted}
            snapshots = {index: value for index, value in snapshots.items() if value is not None}
            old_cost = _bundle_loss(asset, accepted, beta, sigma, config, snapshots)
            changed = False
            if fit_shape and asset.S.shape[1] and asset.provenance.asset_hash:
                candidate_beta, result = _shape_step(asset, accepted, beta, sigma, config, snapshots)
                candidate_cost = _bundle_loss(asset, accepted, candidate_beta, sigma, config, snapshots)
                if candidate_cost < old_cost:
                    beta, beta_result, old_cost, changed = candidate_beta, result, candidate_cost, True
                else:
                    for fraction in (0.5, 0.25, 0.125, 0.0625):
                        trial = beta + fraction * (candidate_beta - beta)
                        trial_cost = _bundle_loss(asset, accepted, trial, sigma, config, snapshots)
                        if trial_cost < old_cost:
                            beta, beta_result, old_cost, changed = trial, result, trial_cost, True
                            break
            for view in accepted:
                silhouette = snapshots.get(view.index)
                candidate = _pose_step(asset, view, beta, sigma, config, silhouette)
                pose_candidate = candidate[:4]
                old_pose = (view.Q.copy(), view.t.copy(), view.joints.copy(), view.psi.copy())
                old_cost = _bundle_loss(asset, accepted, beta, sigma, config, snapshots)
                _interpolate_pose(view, pose_candidate, 1.0)
                candidate_cost = _bundle_loss(asset, accepted, beta, sigma, config, snapshots)
                if candidate_cost < old_cost:
                    changed = True
                    continue
                view.Q, view.t, view.joints, view.psi = old_pose
                for fraction in (0.5, 0.25, 0.125, 0.0625):
                    _interpolate_pose(view, pose_candidate, fraction)
                    candidate_cost = _bundle_loss(asset, accepted, beta, sigma, config, snapshots)
                    if candidate_cost < old_cost:
                        changed = True
                        break
                    view.Q, view.t, view.joints, view.psi = (old_pose[0].copy(), old_pose[1].copy(),
                                                               old_pose[2].copy(), old_pose[3].copy())
            if not changed:
                break
    # Recompute held-out error after fitting; drop the view instead of letting a poor pose smear the atlas.
    kept: list[_PreparedView] = []
    for view in accepted:
        predicted, valid, _ = _pose_landmarks(asset, view, beta, near=config.z_near)
        holdout = ~view.train & (view.confidence > 0.0) & valid
        if np.any(holdout):
            view.heldout_error = float(np.median(np.linalg.norm(
                predicted[holdout] - view.image_landmarks[holdout], axis=1)))
        else:
            view.heldout_error = float("inf")
        train = view.train & valid
        view.train_error = float(np.median(np.linalg.norm(
            predicted[train] - view.image_landmarks[train], axis=1))) if np.any(train) else float("inf")
        if not np.isfinite(view.heldout_error) or view.heldout_error > config.max_reprojection_face_fraction * view.d_face:
            view.status = "rejected_after_fit"
            view.uncertainty.append("postfit_heldout_reprojection_gate")
        else:
            view.fit_confidence = float(np.exp(-0.5 * (view.heldout_error /
                max(config.max_reprojection_face_fraction * view.d_face, 1e-6)) ** 2))
            kept.append(view)
    if not kept:
        raise ValueError("all views failed post-fit held-out reprojection validation")
    if len(kept) != len(accepted):
        accepted = kept
        if fit_shape and len(accepted) < 2:
            # A post-fit rejection must not leave a shape estimate supported by only one view.
            beta = starting_beta.copy()
            beta_result = None
            fit_shape = False
        elif fit_shape and asset.S.shape[1]:
            sigma = config.sigma_schedule[-1]
            snapshots = {view.index: _silhouette_snapshot(asset, view, beta, config) for view in accepted}
            snapshots = {index: value for index, value in snapshots.items() if value is not None}
            old_cost = _bundle_loss(asset, accepted, beta, sigma, config, snapshots)
            candidate_beta, result = _shape_step(asset, accepted, beta, sigma, config, snapshots)
            if _bundle_loss(asset, accepted, candidate_beta, sigma, config, snapshots) < old_cost:
                beta, beta_result = candidate_beta, result
            else:
                beta_result = None
        snapshots = {view.index: _silhouette_snapshot(asset, view, beta, config) for view in accepted}
        snapshots = {index: value for index, value in snapshots.items() if value is not None}
        for view in accepted:
            candidate = _pose_step(asset, view, beta, config.sigma_schedule[-1], config,
                                   snapshots.get(view.index))
            pose_candidate = candidate[:4]
            old_pose = (view.Q.copy(), view.t.copy(), view.joints.copy(), view.psi.copy())
            old_cost = _bundle_loss(asset, accepted, beta, config.sigma_schedule[-1], config, snapshots)
            _interpolate_pose(view, pose_candidate, 1.0)
            if _bundle_loss(asset, accepted, beta, config.sigma_schedule[-1], config, snapshots) >= old_cost:
                view.Q, view.t, view.joints, view.psi = old_pose
                for fraction in (0.5, 0.25, 0.125, 0.0625):
                    _interpolate_pose(view, pose_candidate, fraction)
                    if _bundle_loss(asset, accepted, beta, config.sigma_schedule[-1], config, snapshots) < old_cost:
                        break
                    view.Q, view.t, view.joints, view.psi = (
                        old_pose[0].copy(), old_pose[1].copy(), old_pose[2].copy(), old_pose[3].copy())
        for view in accepted:
            predicted, valid, _ = _pose_landmarks(asset, view, beta, near=config.z_near)
            holdout = ~view.train & (view.confidence > 0.0) & valid
            if not np.any(holdout):
                raise ValueError("remaining view has no valid held-out landmarks after post-fit rejection")
            view.heldout_error = float(np.median(np.linalg.norm(
                predicted[holdout] - view.image_landmarks[holdout], axis=1)))
            if view.heldout_error > config.max_reprojection_face_fraction * view.d_face:
                raise ValueError("remaining view failed held-out validation after post-fit rejection")
            view.fit_confidence = float(np.exp(-0.5 * (view.heldout_error /
                max(config.max_reprojection_face_fraction * view.d_face, 1e-6)) ** 2))
    shape_rank = 0
    shape_condition = 1.0
    beta_uncertainty = np.asarray(asset.shape_stddev, dtype=np.float64).copy()
    if beta_result is not None:
        jac = np.asarray(beta_result.jac, dtype=np.float64)
        data_jac = jac[:-asset.S.shape[1]] if config.lambda_beta > 0.0 else jac
        singular = np.linalg.svd(data_jac, compute_uv=False)
        tolerance = max(jac.shape) * np.finfo(np.float64).eps * (singular[0] if singular.size else 1.0)
        shape_rank = int(np.count_nonzero(singular > tolerance))
        shape_condition = float(singular[0] / singular[-1]) if singular.size and singular[-1] > tolerance else 1e12
        covariance = np.linalg.pinv(jac.T @ jac, rcond=1e-10)
        beta_uncertainty = np.sqrt(np.maximum(np.diag(covariance), 0.0)) * np.asarray(asset.shape_stddev, dtype=np.float64)
    info = {
        "shape_fitted": bool(fit_shape),
        "shape_rank": shape_rank,
        "shape_condition": min(shape_condition, 1e12),
        "beta_uncertainty": beta_uncertainty.tolist(),
        "shape_data_identifiable": bool(shape_rank >= asset.S.shape[1] and fit_shape),
        "views": [{"index": v.index, "status": v.status,
                   "pnp_reprojection_px": float(v._pnp_error) if np.isfinite(v._pnp_error) else None,
                   "train_reprojection_px": float(v.train_error) if np.isfinite(v.train_error) else None,
                   "heldout_reprojection_px": float(v.heldout_error) if np.isfinite(v.heldout_error) else None,
                   "d_face_px": float(v.d_face) if np.isfinite(v.d_face) else None,
                   "confidence": float(v.fit_confidence),
                   "uncertainty": list(v.uncertainty)} for v in views],
    }
    return beta, accepted, beta_result, info


def _fit_sh_coefficients(normals: NDArray, albedo: NDArray, intensity: NDArray, weights: NDArray,
                         *, lambda_l1: float, lambda_l2: float, condition_limit: float,
                         fixed_mean: float | None, e_min: float) -> tuple[NDArray, float]:
    valid = (weights > 0.0) & np.isfinite(weights) & np.isfinite(intensity).all(axis=1)
    if np.count_nonzero(valid) < 24:
        raise ValueError("too few valid UV samples for SH lighting")
    Y = real_sh_basis(normals[valid])
    A = albedo[valid]
    target = intensity[valid]
    w = weights[valid]
    coefficients = np.empty((3, 9), dtype=np.float64)
    worst_condition = 1.0
    for channel in range(3):
        B = A[:, channel, None] * Y
        sqrt_w = np.sqrt(w)
        D = np.array((0.0, lambda_l1, lambda_l1, lambda_l1,
                      lambda_l2, lambda_l2, lambda_l2, lambda_l2, lambda_l2), dtype=np.float64)
        if fixed_mean is None:
            columns = np.arange(9)
            rhs_base = target[:, channel]
        else:
            # Fix the first view's diffuse mean to one.  This is the explicit
            # per-channel gauge reference, not a universal complexion prior.
            coefficients[channel, 0] = fixed_mean
            columns = np.arange(1, 9)
            rhs_base = target[:, channel] - B[:, 0] * fixed_mean
        matrix = B[:, columns] * sqrt_w[:, None]
        rhs = rhs_base * sqrt_w
        reg = np.diag(np.sqrt(D[columns]))
        augmented = np.concatenate((matrix, reg), axis=0)
        augmented_rhs = np.concatenate((rhs, np.zeros(columns.size)))
        solution, _, rank, singular = np.linalg.lstsq(augmented, augmented_rhs, rcond=None)
        condition = float(singular[0] / singular[-1]) if singular.size and singular[-1] > _SH_EPS else 1e12
        worst_condition = max(worst_condition, condition)
        data_singular = np.linalg.svd(matrix, compute_uv=False)
        data_tolerance = max(matrix.shape) * np.finfo(np.float64).eps * (data_singular[0] if data_singular.size else 1.0)
        data_rank = int(np.count_nonzero(data_singular > data_tolerance))
        data_condition = float(data_singular[0] / data_singular[-1]) if data_singular.size and data_singular[-1] > data_tolerance else 1e12
        if rank < columns.size or data_rank < columns.size or condition > condition_limit or data_condition > condition_limit:
            raise ValueError(f"SH design is ill-conditioned (rank={data_rank}, condition={data_condition:.3g})")
        coefficients[channel, columns] = solution
    shade = real_sh_basis(normals) @ coefficients.T
    representative = shade[np.all(np.isfinite(shade), axis=1)]
    if representative.size == 0 or np.any(~np.isfinite(representative)):
        raise ValueError("SH fit produced non-finite irradiance")
    percentiles = np.percentile(representative, (5.0, 50.0), axis=0)
    if np.any(percentiles[0] < e_min) or np.any(percentiles[1] <= e_min):
        raise ValueError("SH fit violates the positive effective-irradiance floor")
    return coefficients, worst_condition


def _initial_atlas_prior(chart_map: NDArray, prior: NDArray | None) -> NDArray:
    height, width = chart_map.shape
    if prior is None:
        atlas = np.full((height, width, 3), 0.5, dtype=np.float64)
    else:
        atlas = np.asarray(prior, dtype=np.float64)
        if atlas.shape != (height, width, 3) or not np.isfinite(atlas).all() or np.any(atlas < 0.0):
            raise ValueError("model_prior must be finite non-negative [H,W,3]")
        atlas = atlas.copy()
    atlas[chart_map < 0] = 0.5
    atlas[chart_map == -2] = 0.5
    return atlas


def _fit_atlas(asset: ModelAsset, views: list[_PreparedView], beta: NDArray,
               chart_map: NDArray, face_charts: NDArray, model_prior: NDArray | None,
               config: UVBakeConfig) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, list[NDArray], dict[str, Any]]:
    width, height = config.atlas_size
    samples: list[_AtlasSamples] = []
    for view in views:
        articulated = articulate(asset, beta, view.psi, view.joints)
        camera_rotation = head_rotation_to_camera(view.Q)
        camera_vertices = transform_head_points(articulated.vertices, camera_rotation, view.t)
        camera_normals = articulated.vertex_normals @ camera_rotation.T
        normals_length = np.linalg.norm(camera_normals, axis=1)
        camera_normals = camera_normals / np.maximum(normals_length[:, None], _SH_EPS)
        zbuffer = _raster_screen_zbuffer(camera_vertices, asset.triangles, view.calibration,
                                         view.image.shape[:2], config.z_near)
        samples.append(_chart_surface_samples(asset, camera_vertices, camera_normals,
                                               view.image, view.encoded_rgb, view.calibration,
                                               chart_map, face_charts, zbuffer, view._observation,
                                               view.fit_confidence, config))

    texel_count = height * width
    prior = _initial_atlas_prior(chart_map, model_prior).reshape((texel_count, 3))
    current = prior.copy()
    gamma: list[NDArray] = [np.tile(np.array((1.0 / _SRGB_Y0, 0, 0, 0, 0, 0, 0, 0, 0), dtype=np.float64), (3, 1))
                            for _ in views]
    reference_sample = samples[0]
    reference_support = (reference_sample.visible & (reference_sample.photo > 0.0)
                         & (reference_sample.occlusion_keep > 0.0)
                         & (reference_sample.footprint > 0.0) & (reference_sample.front > 0.0))
    current_support = reference_support.copy()
    lighting_valid = np.ones(len(views), dtype=bool)
    condition_max = 1.0
    best_objective = float("inf")
    best: tuple[NDArray, list[NDArray], list[NDArray], NDArray, NDArray, NDArray] | None = None
    robust_weights = [np.zeros((texel_count, 3), dtype=np.float64) for _ in views]
    albedo_estimates = [np.zeros((texel_count, 3), dtype=np.float64) for _ in views]
    shading_arrays = [np.ones((texel_count, 3), dtype=np.float64) for _ in views]

    for _ in range(1 if len(views) == 1 else min(8, max(3, config.bundle_iterations + 1))):
        for view_index, sample in enumerate(samples):
            valid = (sample.visible & (sample.photo > 0.0) & (sample.occlusion_keep > 0.0)
                     & (sample.footprint > 0.0) & (sample.front > 0.0))
            if len(views) == 1:
                gamma[view_index] = np.tile(np.array((1.0 / _SRGB_Y0, 0, 0, 0, 0, 0, 0, 0, 0), dtype=np.float64), (3, 1))
                shading_arrays[view_index] = np.ones((texel_count, 3), dtype=np.float64)
                lighting_valid[view_index] = True
                continue
            overlap = valid & current_support
            normals = sample.normal[overlap]
            if normals.shape[0] < 24:
                lighting_valid[view_index] = False
                continue
            target = sample.rgb[overlap]
            A = current[overlap]
            base_weight = (sample.photo[overlap] * sample.occlusion_keep[overlap]
                           * sample.footprint[overlap] * sample.front[overlap] ** config.front_power)
            fixed_mean = (1.0 / _SRGB_Y0) if view_index == 0 else None
            try:
                coeff, cond = _fit_sh_coefficients(
                    normals, A, target, base_weight,
                    lambda_l1=config.sh_lambda_l1, lambda_l2=config.sh_lambda_l2,
                    condition_limit=config.sh_max_condition,
                    fixed_mean=fixed_mean, e_min=config.shading_floor)
            except ValueError:
                lighting_valid[view_index] = False
                continue
            gamma[view_index] = coeff
            condition_max = max(condition_max, cond)
            normal_valid = sample.visible & (np.linalg.norm(sample.normal, axis=1) > _SH_EPS)
            E = np.zeros((texel_count, 3), dtype=np.float64)
            E[normal_valid] = real_sh_basis(sample.normal[normal_valid]) @ coeff.T
            shading_arrays[view_index] = E
            lighting_valid[view_index] = True

        if len(views) > 1 and not lighting_valid[0]:
            lighting_valid[:] = False

        for view_index, sample in enumerate(samples):
            E = shading_arrays[view_index]
            valid_E = E >= config.shading_floor
            valid = sample.visible & lighting_valid[view_index]
            # Highlights are rejected rather than divided into the diffuse atlas.
            A_hat = np.zeros((texel_count, 3), dtype=np.float64)
            channel_valid = valid[:, None] & valid_E
            A_hat[channel_valid] = np.maximum(sample.rgb[channel_valid], 0.0) / E[channel_valid]
            robust_photo = np.ones(texel_count, dtype=np.float64)
            if best is not None and len(views) > 1:
                residual = np.linalg.norm(sample.rgb - current * E, axis=1)
                robust_photo[residual > 0.05] = 0.05 / residual[residual > 0.05]
            usable = valid & (sample.photo > 0.0)
            scalar_weight = (sample.visible.astype(np.float64) * sample.occlusion_keep * sample.photo
                             * robust_photo * sample.footprint * sample.front ** config.front_power)
            shade_mean = np.maximum(np.mean(np.maximum(E, 0.0), axis=1), config.shading_floor)
            Ebar = shade_mean / max(float(np.median(shade_mean[usable])) if np.any(usable) else 1.0,
                                    config.shading_floor)
            e0, e1 = config.shading_smoothstep
            t = np.clip((Ebar - e0) / (e1 - e0), 0.0, 1.0)
            scalar_weight *= t * t * (3.0 - 2.0 * t)
            scalar_weight[~usable] = 0.0
            albedo_estimates[view_index] = A_hat
            robust_weights[view_index] = scalar_weight[:, None] * valid_E

        candidate, total_weight, count, dispersion = _robust_fuse(albedo_estimates, robust_weights,
                                                                   config.coverage_threshold,
                                                                   config.minimum_observations)
        objective = _photometric_objective(samples, candidate, shading_arrays,
                                           robust_weights, lighting_valid)
        if objective <= best_objective + 1e-12:
            best_objective = objective
            current = candidate.copy()
            best = (current.copy(), [g.copy() for g in gamma],
                    [w.copy() for w in robust_weights], total_weight.copy(),
                    count.copy(), dispersion.copy())
            current_support = np.all(total_weight >= config.coverage_threshold, axis=1)
        else:
            break
        if len(views) == 1:
            break
    if best is not None:
        current, gamma, robust_weights, total_weight, count, dispersion = best
    else:
        total_weight = np.zeros((texel_count, 3), dtype=np.float64)
        count = np.zeros((texel_count, 3), dtype=np.int32)
        dispersion = np.zeros((texel_count, 3), dtype=np.float64)
    measured_channels = ((total_weight >= config.coverage_threshold)
                         & (count >= config.minimum_observations))
    measured = np.all(measured_channels, axis=1)
    current[~measured] = 0.0  # values outside observed support are explicitly masked, never interpreted as identity
    coverage = np.clip(np.min(total_weight, axis=1), 0.0, 1.0)
    channel_confidence = np.zeros((texel_count, 3), dtype=np.float64)
    channel_confidence[measured_channels] = np.clip(
        np.exp(-np.sqrt(np.maximum(dispersion[measured_channels], 0.0)) / 0.05)
        * np.minimum(1.0, total_weight[measured_channels]), 0.0, 1.0)
    reliability = np.mean(channel_confidence, axis=1)
    fit = {
        "sh_coefficients": [g.tolist() for g in gamma],
        "reference_view_index": 0 if len(views) > 1 else None,
        "sh_condition_max": min(condition_max, 1e12),
        "sh_valid_views": np.flatnonzero(lighting_valid).tolist(),
        "sh_rejected_views": np.flatnonzero(~lighting_valid).tolist(),
        "photometric_objective": float(best_objective if np.isfinite(best_objective) else 0.0),
        "gauge": "first view DC shading fixed to one; per-channel exposure and white balance remain ambiguous without a calibrated reference",
        "single_view_albedo_status": "effective observed texture; albedo and illumination are not separately identified",
        "lighting_claim": "effective low-order SH only; cast shadows and sharp specular are not reconstructed",
    }
    return (current.reshape((height, width, 3)), measured.reshape((height, width)).astype(np.float64),
            coverage.reshape((height, width)), reliability.reshape((height, width)),
            np.min(count, axis=1).reshape((height, width)).astype(np.float64),
            dispersion.reshape((height, width, 3)), channel_confidence.reshape((height, width, 3)),
            robust_weights, fit)


def _robust_fuse(values: Sequence[NDArray], weights: Sequence[NDArray], threshold: float,
                 minimum_count: int) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    if not values:
        raise ValueError("UV fusion needs at least one view")
    stack = np.stack(values, axis=0)
    w = np.stack(weights, axis=0)
    if stack.ndim != 3 or stack.shape[2] != 3 or w.shape != stack.shape:
        raise ValueError("UV fusion arrays have incompatible shapes")
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    count = np.count_nonzero(w > 0.0, axis=0)
    total = np.sum(w, axis=0)
    out = np.zeros((stack.shape[1], 3), dtype=np.float64)
    dispersion = np.zeros((stack.shape[1], 3), dtype=np.float64)
    for channel in range(3):
        channel_weight = w[:, :, channel]
        channel_total = total[:, channel]
        channel_count = count[:, channel]
        order = np.argsort(stack[:, :, channel], axis=0)
        sorted_values = np.take_along_axis(stack[:, :, channel], order, axis=0)
        sorted_weights = np.take_along_axis(channel_weight, order, axis=0)
        cumulative = np.cumsum(sorted_weights, axis=0)
        median_idx = np.argmax(cumulative >= (0.5 * channel_total)[None, :], axis=0)
        median = sorted_values[median_idx, np.arange(stack.shape[1])]
        deviations = np.abs(stack[:, :, channel] - median[None, :])
        weighted_deviation = np.sum(channel_weight * deviations, axis=0) / np.maximum(channel_total, _SH_EPS)
        huber_delta = np.maximum(1.345 * 1.4826 * weighted_deviation, 0.01)
        robust = channel_weight * np.minimum(1.0, huber_delta[None, :] / np.maximum(deviations, _SH_EPS))
        robust_total = np.sum(robust, axis=0)
        valid = (channel_total >= threshold) & (channel_count >= minimum_count) & (robust_total > 0.0)
        out[valid, channel] = np.sum(robust[:, valid] * stack[:, valid, channel], axis=0) / robust_total[valid]
        dispersion[valid, channel] = np.sum(
            robust[:, valid] * (stack[:, valid, channel] - out[valid, channel]) ** 2,
            axis=0) / robust_total[valid]
    return out, total, count, dispersion


def _photometric_objective(samples: Sequence[_AtlasSamples], albedo: NDArray,
                           shading: Sequence[NDArray], weights: Sequence[NDArray],
                           lighting_valid: NDArray) -> float:
    total = 0.0
    weight_sum = 0.0
    for index, sample in enumerate(samples):
        if not lighting_valid[index]:
            continue
        w = weights[index]
        valid = np.any(w > 0.0, axis=1)
        if not np.any(valid):
            continue
        residual = sample.rgb[valid] - albedo[valid] * shading[index][valid]
        # Cauchy robust cost in the effective linear plate space.
        loss = 0.05**2 * np.log1p((residual / 0.05) ** 2)
        total += float(np.sum(w[valid] * loss))
        weight_sum += float(np.sum(w[valid]))
    return total / max(weight_sum, _SH_EPS)


def _harmonic_complete(observed_albedo: NDArray, observed_mask: NDArray,
                       chart_map: NDArray, prior: NDArray | None,
                       symmetry_map: NDArray | None, symmetry_validated: bool,
                       config: UVBakeConfig) -> tuple[NDArray, NDArray]:
    height, width = observed_mask.shape
    inferred = np.zeros_like(observed_albedo, dtype=np.float64)
    inferred_confidence = np.zeros((height, width), dtype=np.float64)
    mapping = None
    if symmetry_map is not None:
        if not symmetry_validated:
            raise ValueError("a symmetry map requires explicit symmetry_validated=True")
        mapping = np.asarray(symmetry_map)
        if mapping.shape != (height * width,) or mapping.dtype.kind not in "iu":
            raise ValueError("symmetry_map must be an integer atlas-flat-index vector")
        mapping = mapping.astype(np.int64, copy=False)
        if np.any(mapping < 0) or np.any(mapping >= mapping.size) or not np.array_equal(mapping[mapping], np.arange(mapping.size)):
            raise ValueError("symmetry_map must be a validated involution over atlas texels")
    if not config.allow_inferred:
        return inferred, inferred_confidence
    flat_observed = observed_mask.reshape(-1) > 0.5
    flat_atlas = observed_albedo.reshape((-1, 3))
    flat_chart = chart_map.reshape(-1)
    flat_inferred = inferred.reshape((-1, 3))
    flat_confidence = inferred_confidence.reshape(-1)
    flat_anchor = flat_observed.copy()
    if mapping is not None:
        source = mapping
        seed = ~flat_observed & flat_observed[source] & (flat_chart >= 0)
        flat_inferred[seed] = flat_atlas[source[seed]]
        flat_confidence[seed] = config.symmetry_confidence
        flat_anchor[seed] = True

    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse.linalg import spsolve
    except ImportError as exc:
        raise RuntimeError("harmonic atlas completion requires scipy.sparse") from exc
    prior_flat = None if prior is None else np.asarray(prior, dtype=np.float64).reshape((-1, 3))
    for chart_id in np.unique(flat_chart[flat_chart >= 0]):
        pixels = np.flatnonzero(flat_chart == chart_id)
        if pixels.size == 0:
            continue
        pixel_set = np.zeros(height * width, dtype=bool)
        pixel_set[pixels] = True
        edges_a: list[int] = []
        edges_b: list[int] = []
        for index in pixels:
            y, x = divmod(int(index), width)
            for neighbor in ((index + 1) if x + 1 < width else -1,
                             (index + width) if y + 1 < height else -1):
                if neighbor >= 0 and pixel_set[neighbor]:
                    edges_a.append(int(index))
                    edges_b.append(int(neighbor))
        if not edges_a:
            continue
        all_edges = np.asarray((edges_a, edges_b), dtype=np.int64).T
        graph_rows = np.concatenate((all_edges[:, 0], all_edges[:, 1]))
        graph_cols = np.concatenate((all_edges[:, 1], all_edges[:, 0]))
        graph = coo_matrix((np.ones(graph_rows.size), (graph_rows, graph_cols)),
                           shape=(height * width, height * width)).tocsr()
        component_count, labels = connected_components(graph[pixels][:, pixels], directed=False)
        for component in range(component_count):
            component_pixels = pixels[labels == component]
            fixed = component_pixels[flat_anchor[component_pixels]]
            free = component_pixels[~flat_anchor[component_pixels]]
            if free.size == 0:
                continue
            if fixed.size == 0:
                if prior_flat is not None:
                    flat_inferred[free] = prior_flat[free]
                    flat_confidence[free] = config.prior_confidence
                continue
            local = {int(pixel): i for i, pixel in enumerate(component_pixels)}
            component_edges = np.asarray([(local[a], local[b]) for a, b in all_edges
                                          if a in local and b in local], dtype=np.int64)
            n = component_pixels.size
            rr = np.concatenate((component_edges[:, 0], component_edges[:, 1]))
            cc = np.concatenate((component_edges[:, 1], component_edges[:, 0]))
            vals = -np.ones(rr.size, dtype=np.float64)
            degree = np.bincount(rr, minlength=n).astype(np.float64)
            lap = coo_matrix((np.concatenate((vals, degree)),
                              (np.concatenate((rr, np.arange(n)), axis=0),
                               np.concatenate((cc, np.arange(n)), axis=0))), shape=(n, n)).tocsr()
            free_local = np.asarray([local[int(p)] for p in free], dtype=np.int64)
            fixed_local = np.asarray([local[int(p)] for p in fixed], dtype=np.int64)
            lhs = lap[free_local][:, free_local].tocsc()
            boundary_values = flat_atlas[fixed].copy()
            mirrored_boundary = ~flat_observed[fixed]
            boundary_values[mirrored_boundary] = flat_inferred[fixed[mirrored_boundary]]
            rhs = -lap[free_local][:, fixed_local] @ boundary_values
            solution = np.column_stack([spsolve(lhs, rhs[:, channel]) for channel in range(3)])
            if not np.isfinite(solution).all():
                raise ValueError("harmonic completion produced non-finite albedo")
            flat_inferred[free] = np.maximum(solution, 0.0)
            adjacency: list[list[int]] = [[] for _ in range(n)]
            for left, right in component_edges:
                adjacency[int(left)].append(int(right))
                adjacency[int(right)].append(int(left))
            from collections import deque
            distance = np.full(n, np.inf, dtype=np.float64)
            queue = deque()
            for fixed_index in fixed_local:
                distance[fixed_index] = 0.0
                queue.append(int(fixed_index))
            while queue:
                current_index = queue.popleft()
                for neighbor in adjacency[current_index]:
                    if distance[neighbor] > distance[current_index] + 1.0:
                        distance[neighbor] = distance[current_index] + 1.0
                        queue.append(neighbor)
            flat_confidence[free] = config.prior_confidence + (1.0 - config.prior_confidence) * np.exp(
                -distance[free_local] / max(1.0, 0.2 * max(width, height)))
    flat_inferred[flat_observed] = 0.0
    flat_confidence[flat_observed] = 0.0
    return inferred, inferred_confidence


def _update_digest_value(digest: Any, value: Any) -> None:
    if value is None:
        digest.update(b"N")
    elif isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            _update_digest_value(digest, value.tolist())
        else:
            digest.update(b"A")
            digest.update(_array_digest(value).encode("ascii"))
    elif isinstance(value, np.generic):
        _update_digest_value(digest, value.item())
    elif isinstance(value, Mapping):
        digest.update(b"M{")
        for key in sorted(value, key=str):
            _update_digest_value(digest, str(key))
            _update_digest_value(digest, value[key])
        digest.update(b"}")
    elif isinstance(value, (list, tuple)):
        digest.update(b"L[")
        for item in value:
            _update_digest_value(digest, item)
        digest.update(b"]")
    elif isinstance(value, (set, frozenset)):
        digest.update(b"S[")
        for item in sorted(value, key=str):
            _update_digest_value(digest, item)
        digest.update(b"]")
    else:
        digest.update(b"J")
        digest.update(json.dumps(value, sort_keys=True, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8"))


def _observation_metadata_digest(observation: Mapping[str, Any]) -> str:
    keys = (
        "transfer", "is_video", "pixel_format", "bit_depth", "color_range", "color_matrix",
        "channel_order", "exposure", "exposure_rgb", "authorized", "shot_id", "holdout_mask",
        "landmarks_2d", "landmark_vertices", "landmarks", "landmark_confidence",
        "rigid_mask", "rigid_landmarks", "Q", "t", "psi", "joint_rotations",
        "jaw_joint_index", "jaw_axis", "occluder_mask", "face_mask", "specular_mask",
        "shadow_mask", "photo_confidence", "saturation_mask", "rgb_to_working_matrix",
        "silhouette", "silhouette_vertices", "d_face_px",
    )
    digest = hashlib.sha256()
    for key in keys:
        digest.update(key.encode("utf-8"))
        _update_digest_value(digest, observation.get(key))
    return digest.hexdigest()


def _model_digest(asset: ModelAsset) -> str:
    digest = hashlib.sha256()
    digest.update(b"roop.engine3d.model-asset.v1\0")
    digest.update(asset.provenance.asset_hash.encode("utf-8"))
    digest.update(str(asset.model_units).encode("utf-8"))
    for name in ("T_bar", "triangles", "uv", "uv_faces", "S", "E", "P", "shape_stddev",
                 "expression_stddev", "J_reg", "parents", "weights", "local_frames"):
        value = getattr(asset, name)
        if value is None:
            digest.update(f"{name}:none".encode("ascii"))
        else:
            digest.update(name.encode("ascii"))
            digest.update(_array_digest(np.asarray(value)).encode("ascii"))
    for name in sorted(asset.landmark_maps):
        mapping = asset.landmark_maps[name]
        digest.update(name.encode("utf-8"))
        digest.update(_array_digest(np.asarray(mapping.face_indices)).encode("ascii"))
        digest.update(_array_digest(np.asarray(mapping.barycentric)).encode("ascii"))
    for name in sorted(asset.regions):
        digest.update(name.encode("utf-8"))
        digest.update(_array_digest(np.asarray(asset.regions[name])).encode("ascii"))
    return digest.hexdigest()


def _array_digest(value: NDArray) -> str:
    array = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.size == 0:
        return digest.hexdigest()
    if array.flags.c_contiguous:
        digest.update(memoryview(array).cast("B"))
    else:
        for chunk in np.nditer(array, flags=("external_loop", "buffered"), order="C"):
            digest.update(np.asarray(chunk).tobytes())
    return digest.hexdigest()


def read_fsz_images(path: str | os.PathLike[str]) -> tuple[tuple[str, NDArray], ...]:
    """Read RGB reference images through the existing validated V1/V2 .fsz reader.

    The archive is never opened for writing.  Landmark and camera metadata are
    not fabricated; callers still attach calibrated observations to each image.
    """
    from roop.faceset_v2 import read_faceset_reference_images
    return tuple(read_faceset_reference_images(path))


class UVBaker:
    """Bake one identity from an authorized keyframe set; never a per-frame cache."""

    def __init__(self, cache_dir: str | os.PathLike[str] | None = None,
                 config: UVBakeConfig | None = None) -> None:
        self.config = config or UVBakeConfig()
        app_dir = Path(__file__).resolve().parents[2]
        self.cache_dir = Path(cache_dir) if cache_dir is not None else app_dir / "temp" / "engine3d" / "uv_baker"

    def bake(self, asset: ModelAsset, calibration: Calibration | Sequence[Calibration] | None,
             observations: Sequence[Mapping[str, Any]], *, identity_id: str = "identity",
             identity_role: str = "source", qualified_keyframe: bool = False,
             keyframe_id: str | None = None, previous_state: IdentityState | None = None,
             model_prior: NDArray | None = None, symmetry_map: NDArray | None = None,
             symmetry_validated: bool = False) -> IdentityState:
        """Fit and bake one source identity or one qualified target identity keyframe.

        Source observations need ``authorized=True``, decoded RGB/linear images,
        landmarks, and per-view calibration. Unqualified target observations are
        authorized but ignored: they return the frozen prior/keyframe state without
        making a per-frame cache. Only explicit qualified target keyframes update
        target albedo or beta.
        """
        if identity_role not in ("source", "target") or not identity_id:
            raise ValueError("identity_role must be source or target and identity_id must be non-empty")
        if identity_role == "target" and qualified_keyframe and not keyframe_id:
            raise ValueError("qualified target shape updates require an explicit keyframe_id")
        if not observations:
            raise ValueError("at least one authorized still or keyframe observation is required")
        if asset.model_units != "m":
            raise ValueError("UV identity fitting requires a scale-fixed asset declared in metres")
        analyze_topology(asset)
        model_hash = _model_digest(asset)

        if identity_role == "target":
            if previous_state is not None and (
                    previous_state.asset_hash != model_hash
                    or previous_state.identity_role != "target"
                    or previous_state.identity_id != identity_id):
                raise ValueError("previous target state must match this asset and target identity")
            if not qualified_keyframe:
                if any(not isinstance(item, Mapping) or item.get("authorized") is not True
                       for item in observations):
                    raise ValueError("every target observation must be explicitly authorized")
                if previous_state is not None:
                    return previous_state
                return self._unqualified_target_prior(asset, model_hash, identity_id, model_prior)

        started = time.perf_counter()
        prepared = [_prepare_observation(asset, calibration, item, i, self.config)
                    for i, item in enumerate(observations)]
        shot_intrinsics: dict[str, tuple[NDArray, NDArray | None, bool]] = {}
        for view in prepared:
            shot_id = str(view.calibration.shot_id)
            supplied_shot_id = view._observation.get("shot_id")
            if supplied_shot_id is not None and str(supplied_shot_id) != shot_id:
                raise ValueError("observation shot_id must match its validated calibration")
            record = (np.asarray(view.calibration.K), view.calibration.distortion, view.calibration.rectified)
            previous = shot_intrinsics.get(shot_id)
            if previous is not None:
                same_distortion = ((previous[1] is None and record[1] is None)
                                   or (previous[1] is not None and record[1] is not None
                                       and np.array_equal(previous[1], record[1])))
                if not (np.array_equal(previous[0], record[0]) and same_distortion
                        and previous[2] == record[2]):
                    raise ValueError(f"shot {shot_id!r} must use fixed intrinsics and distortion")
            else:
                shot_intrinsics[shot_id] = record

        if identity_role == "target" and previous_state is not None:
            if previous_state.asset_hash != model_hash or previous_state.identity_role != "target" or previous_state.identity_id != identity_id:
                raise ValueError("previous target state must match this asset and target identity")
            beta = np.asarray(previous_state.beta, dtype=np.float64).copy()
            fit_shape = bool(qualified_keyframe and len(observations) >= 2)
            previous_status = previous_state.fit_metadata.get("target_shape_status")
            previous_qualified = previous_status in (
                "qualified_target_keyframe_fit",
                "qualified_target_keyframe_update",
                "frozen_previous_target_keyframe",
            )
            if fit_shape:
                target_shape_status = "qualified_target_keyframe_update"
            elif previous_qualified:
                target_shape_status = "frozen_previous_target_keyframe"
            else:
                target_shape_status = "uncertain_model_prior"
        elif identity_role == "target":
            beta = np.zeros(asset.S.shape[1], dtype=np.float64)
            fit_shape = bool(qualified_keyframe and len(observations) >= 2)
            target_shape_status = ("qualified_target_keyframe_fit" if fit_shape else
                                   "uncertain_model_prior")
        else:
            beta = np.zeros(asset.S.shape[1], dtype=np.float64)
            fit_shape = len(observations) >= 2
            target_shape_status = ("source_bundle_fit" if fit_shape
                                   else "single_view_shape_uncertain_model_prior")
        if not fit_shape:
            for view in prepared:
                view.uncertainty.append(target_shape_status)

        # Use each shot's own K, crop, distortion and color metadata in the cache key.
        input_hashes: list[str] = []
        calibration_records: list[dict[str, Any]] = []
        for raw_observation, view in zip(observations, prepared):
            image_value = raw_observation.get("linear_rgb", raw_observation.get("image_rgb", raw_observation.get("image")))
            if image_value is None:
                raise ValueError("observation image is missing")
            input_hashes.append(hashlib.sha256(
                (_array_digest(np.asarray(image_value)) + _observation_metadata_digest(raw_observation)).encode("ascii")
            ).hexdigest())
            calibration_records.append(calibration_record(view.calibration))
        prior_hash = None if model_prior is None else _array_digest(np.asarray(model_prior))
        symmetry_hash = None if symmetry_map is None else _array_digest(np.asarray(symmetry_map))
        config_record = asdict(self.config) | {
            "identity_role": identity_role,
            "identity_id": identity_id,
            "qualified_keyframe": bool(qualified_keyframe),
            "keyframe_id": keyframe_id,
            "previous_cache_key": None if previous_state is None else previous_state.cache_key,
            "model_prior_hash": prior_hash,
            "symmetry_map_hash": symmetry_hash,
            "symmetry_validated": bool(symmetry_validated),
            "code_version": _CODE_VERSION,
        }
        key = make_cache_key(
            asset_hash=model_hash,
            input_hashes=input_hashes,
            calibration=calibration_records,
            crop_transform=[record["crop_transform"] for record in calibration_records],
            schema_version=CACHE_SCHEMA_VERSION + 1,
            config=config_record,
            code_version=_CODE_VERSION,
        )
        cached = self._load_cache(key, model_hash, identity_id, identity_role)
        if cached is not None:
            return cached

        beta, fitted_views, beta_result, geometry_info = _fit_geometry(
            asset, prepared, beta, fit_shape, self.config)
        if identity_role == "target" and qualified_keyframe and not geometry_info["shape_fitted"]:
            target_shape_status = ("frozen_previous_target_keyframe_insufficient_views" if previous_state is not None
                                   else "uncertain_model_prior_insufficient_views")
        elif identity_role == "source" and fit_shape and not geometry_info["shape_fitted"]:
            target_shape_status = "source_shape_fit_not_run_after_view_gates"
        chart_map, face_charts = _build_chart_map(asset, self.config.atlas_size, self.config.gutter_pixels)
        observed_albedo, observed_mask, coverage, reliability, count, dispersion, channel_confidence, weights, photo_info = _fit_atlas(
            asset, fitted_views, beta, chart_map, face_charts, model_prior, self.config)
        inferred_albedo, inferred_mask = _harmonic_complete(
            observed_albedo, observed_mask, chart_map, model_prior,
            symmetry_map, symmetry_validated, self.config)
        neutral = np.asarray(asset.T_bar, dtype=np.float64) + (
            np.asarray(asset.S, dtype=np.float64) @ beta).reshape(np.asarray(asset.T_bar).shape)
        beta_uncertainty = np.asarray(geometry_info["beta_uncertainty"], dtype=np.float64)
        if not geometry_info["shape_fitted"]:
            if identity_role == "target" and previous_state is not None and previous_state.beta_uncertainty is not None:
                beta_uncertainty = np.asarray(previous_state.beta_uncertainty, dtype=np.float64).copy()
            else:
                beta_uncertainty = np.asarray(asset.shape_stddev, dtype=np.float64).copy()
        try:
            import onnxruntime as ort
            available_providers = list(ort.get_available_providers())
        except Exception as _exc:
            _swallowed("roop/engine3d/uv_baker.py:2094", _exc, "onnxruntime providers unavailable")
            available_providers = []
        runtime = {
            "provider_used": "numpy-cpu",
            "available_runtime_providers": available_providers,
            "gpu_execution": False,
        }
        elapsed = time.perf_counter() - started
        fit_metadata = {
            "cache_schema_version": CACHE_SCHEMA_VERSION + 1,
            "code_version": _CODE_VERSION,
            "model_hash": model_hash,
            "asset_provenance_hash": asset.provenance.asset_hash,
            "identity_id": identity_id,
            "identity_role": identity_role,
            "keyframe_id": keyframe_id,
            "target_shape_status": target_shape_status,
            "qualified_keyframe": bool(qualified_keyframe),
            "beta_frozen": identity_role == "target" and not geometry_info["shape_fitted"],
            "shape_fitted": bool(geometry_info["shape_fitted"]),
            "beta_uncertainty": beta_uncertainty.tolist(),
            "source_target_isolated": True,
            "input_uncertainty": sorted({u for view in fitted_views for u in view.uncertainty}),
            "observed_coverage": float(np.mean(observed_mask)),
            "observed_texels": int(np.count_nonzero(observed_mask)),
            "inferred_texels": int(np.count_nonzero(inferred_mask)),
            "observation_count_max": float(np.max(count)) if count.size else 0.0,
            "weighted_dispersion_median": float(np.median(dispersion[observed_mask > 0.5])) if np.any(observed_mask > 0.5) else None,
            "condition": geometry_info["shape_condition"],
            "geometry": geometry_info,
            "photometric": photo_info,
            "runtime": runtime,
            "elapsed_s": elapsed,
            "asset_synthetic": bool(asset.provenance.synthetic),
            "rear_appearance_status": "unknown unless measured by visible compatible observations",
            "inferred_texture_policy": ("enabled as a separately labeled layer" if self.config.allow_inferred
                                        else "disabled; unobserved texels remain unknown"),
            "metric_scale_status": "calibrated" if all(v.calibration.metric_quality == "calibrated" for v in fitted_views) else "assumed_or_uncertain",
        }
        state = IdentityState(
            beta=beta.astype(np.float32), neutral_vertices=neutral.astype(np.float32),
            uv_albedo=observed_albedo.astype(np.float32), observed_mask=observed_mask.astype(np.float32),
            coverage=coverage.astype(np.float32), reliability=reliability.astype(np.float32),
            asset_hash=model_hash, cache_key=key,
            inferred_albedo=inferred_albedo.astype(np.float32),
            inferred_mask=inferred_mask.astype(np.float32),
            observation_count=count.astype(np.float32),
            weighted_dispersion=dispersion.astype(np.float32),
            channel_confidence=channel_confidence.astype(np.float32),
            beta_uncertainty=beta_uncertainty.astype(np.float32),
            identity_id=identity_id, identity_role=identity_role,
            fit_metadata=fit_metadata, chart_ids=chart_map.astype(np.int32),
        )
        self._write_cache(state)
        return state

    def _unqualified_target_prior(self, asset: ModelAsset, model_hash: str, identity_id: str,
                                  model_prior: NDArray | None) -> IdentityState:
        chart_map, _ = _build_chart_map(asset, self.config.atlas_size, self.config.gutter_pixels)
        prior_hash = None if model_prior is None else _array_digest(np.asarray(model_prior))
        key = make_cache_key(
            asset_hash=model_hash,
            input_hashes=(),
            calibration=(),
            crop_transform=(),
            schema_version=CACHE_SCHEMA_VERSION + 1,
            config={
                **asdict(self.config),
                "identity_role": "target",
                "identity_id": identity_id,
                "qualified_keyframe": False,
                "model_prior_hash": prior_hash,
                "code_version": _CODE_VERSION,
            },
            code_version=_CODE_VERSION,
        )
        cached = self._load_cache(key, model_hash, identity_id, "target")
        if cached is not None:
            return cached

        height, width = chart_map.shape
        beta = np.zeros(asset.S.shape[1], dtype=np.float64)
        observed = np.zeros((height, width, 3), dtype=np.float32)
        empty_mask = np.zeros((height, width), dtype=np.float32)
        prior = None if model_prior is None else _initial_atlas_prior(chart_map, model_prior)
        if prior is not None and not self.config.allow_inferred:
            inferred = prior.copy()
            inferred_confidence = np.zeros((height, width), dtype=np.float64)
        else:
            inferred, inferred_confidence = _harmonic_complete(
                observed, empty_mask, chart_map, prior, None, False, self.config)
        state = IdentityState(
            beta=beta.astype(np.float32),
            neutral_vertices=(np.asarray(asset.T_bar, dtype=np.float64)
                              + (np.asarray(asset.S, dtype=np.float64) @ beta).reshape(asset.T_bar.shape)).astype(np.float32),
            uv_albedo=observed,
            observed_mask=empty_mask.copy(),
            coverage=empty_mask.copy(),
            reliability=empty_mask.copy(),
            asset_hash=model_hash,
            cache_key=key,
            inferred_albedo=inferred.astype(np.float32),
            inferred_mask=inferred_confidence.astype(np.float32),
            observation_count=empty_mask.copy(),
            weighted_dispersion=np.zeros((height, width, 3), dtype=np.float32),
            channel_confidence=np.zeros((height, width, 3), dtype=np.float32),
            beta_uncertainty=np.asarray(asset.shape_stddev, dtype=np.float32),
            identity_id=identity_id,
            identity_role="target",
            fit_metadata={
                "cache_schema_version": CACHE_SCHEMA_VERSION + 1,
                "code_version": _CODE_VERSION,
                "model_hash": model_hash,
                "asset_provenance_hash": asset.provenance.asset_hash,
                "identity_id": identity_id,
                "identity_role": "target",
                "target_shape_status": "uncertain_model_prior",
                "qualified_keyframe": False,
                "beta_frozen": True,
                "shape_fitted": False,
                "beta_uncertainty": np.asarray(asset.shape_stddev, dtype=np.float64).tolist(),
                "observed_texel_fraction": 0.0,
                "observed_texel_count": 0,
                "inferred_texel_count": int(np.count_nonzero(inferred_confidence)),
                "input_uncertainty": [
                    "target_keyframe_not_qualified",
                    "target_albedo_is_model_prior_or_unknown",
                    "single-view metric shape and unseen appearance remain unknown",
                ],
                "source_target_isolated": True,
                "provider_used": "numpy-cpu",
                "gpu_execution": False,
            },
            chart_ids=chart_map.astype(np.int32),
        )
        self._write_cache(state)
        return state

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"uv_identity_{key}.npz"

    def _load_cache(self, key: str, model_hash: str, identity_id: str,
                    identity_role: str) -> IdentityState | None:
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["fit_metadata_json"].item()))
                if (str(data["cache_key"].item()) != key or str(data["asset_hash"].item()) != model_hash
                        or str(data["identity_id"].item()) != identity_id
                        or str(data["identity_role"].item()) != identity_role):
                    return None
                return IdentityState(
                    beta=data["beta"], neutral_vertices=data["neutral_vertices"],
                    uv_albedo=data["uv_albedo"], observed_mask=data["observed_mask"],
                    coverage=data["coverage"], reliability=data["reliability"],
                    asset_hash=model_hash, cache_key=key,
                    inferred_albedo=data["inferred_albedo"], inferred_mask=data["inferred_mask"],
                    observation_count=data["observation_count"], weighted_dispersion=data["weighted_dispersion"],
                    channel_confidence=data["channel_confidence"], beta_uncertainty=data["beta_uncertainty"],
                    identity_id=identity_id, identity_role=identity_role,
                    fit_metadata=metadata, chart_ids=data["chart_ids"],
                )
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None

    def _write_cache(self, state: IdentityState) -> None:
        destination = self._cache_path(state.cache_key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                                  dir=str(destination.parent))
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.savez_compressed(
                    handle,
                    beta=state.beta,
                    neutral_vertices=state.neutral_vertices,
                    uv_albedo=state.uv_albedo,
                    observed_mask=state.observed_mask,
                    coverage=state.coverage,
                    reliability=state.reliability,
                    inferred_albedo=state.inferred_albedo,
                    inferred_mask=state.inferred_mask,
                    observation_count=state.observation_count,
                    weighted_dispersion=state.weighted_dispersion,
                    channel_confidence=state.channel_confidence,
                    beta_uncertainty=state.beta_uncertainty,
                    chart_ids=state.chart_ids,
                    cache_key=np.asarray(state.cache_key),
                    asset_hash=np.asarray(state.asset_hash),
                    identity_id=np.asarray(state.identity_id),
                    identity_role=np.asarray(state.identity_role),
                    fit_metadata_json=np.asarray(json.dumps(state.fit_metadata, sort_keys=True,
                                                             separators=(",", ":"), allow_nan=False)),
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise


__all__ = [
    "UVBakeConfig",
    "UVBaker",
    "read_fsz_images",
    "perspective_correct_weights",
    "real_sh_basis",
    "srgb_to_linear",
    "_robust_landmark_terms",
]
