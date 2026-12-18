"""Stage 3B CPU reference for lip contact and target oral-cavity transfer.

All geometry is explicit and synthetic fixtures are not production assets.
The cavity layer samples target imagery only; it does not reconstruct source
teeth or claim true interior depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .mesh_collision import CollisionReport, check_triangle_mesh_collision
from .oral_warp import TPSWarp, WarpValidation, fit_tps_backward
from .oral_layer import sample_oral_layer


@dataclass(frozen=True, slots=True)
class LipContactFrame:
    """Explicit asset vertex pairs and detector evidence for one target frame."""

    upper_vertex_indices: NDArray
    lower_vertex_indices: NDArray
    upper_pixels: NDArray
    lower_pixels: NDArray
    confidence: NDArray
    d_face_px: float
    lip_triangles: NDArray | None = None
    teeth_triangles: NDArray | None = None

    def __post_init__(self) -> None:
        upper_indices = np.asarray(self.upper_vertex_indices)
        lower_indices = np.asarray(self.lower_vertex_indices)
        upper_pixels = np.asarray(self.upper_pixels, dtype=np.float64)
        lower_pixels = np.asarray(self.lower_pixels, dtype=np.float64)
        confidence = np.asarray(self.confidence, dtype=np.float64)
        count = upper_indices.size
        if (upper_indices.ndim != 1 or lower_indices.shape != (count,) or count == 0
                or upper_indices.dtype.kind not in "iu" or lower_indices.dtype.kind not in "iu"
                or np.any(upper_indices < 0) or np.any(lower_indices < 0)
                or upper_pixels.shape != (count, 2) or lower_pixels.shape != upper_pixels.shape
                or confidence.shape != (count,)
                or not np.isfinite(upper_pixels).all() or not np.isfinite(lower_pixels).all()
                or not np.isfinite(confidence).all()
                or np.any((confidence < 0.0) | (confidence > 1.0))
                or not np.isfinite(self.d_face_px) or self.d_face_px <= 0):
            raise ValueError("lip contact needs paired asset indices, finite detector pixels, confidence, and positive d_face_px")
        arrays = [x.copy() for x in
                  (upper_indices, lower_indices, upper_pixels, lower_pixels, confidence)]
        for value in arrays:
            value.setflags(write=False)
        for name, value in zip(("upper_vertex_indices", "lower_vertex_indices",
                                "upper_pixels", "lower_pixels", "confidence"), arrays):
            object.__setattr__(self, name, value)
        for name in ("lip_triangles", "teeth_triangles"):
            raw = getattr(self, name)
            if raw is None:
                continue
            triangles = np.asarray(raw)
            if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0
                    or triangles.dtype.kind not in "iu" or np.any(triangles < 0)):
                raise ValueError(f"{name} must be a non-empty non-negative integer [F,3] index array")
            triangles = triangles.astype(np.int64, copy=True)
            triangles.setflags(write=False)
            object.__setattr__(self, name, triangles)


@dataclass(frozen=True, slots=True)
class LipContactResult:
    valid: NDArray
    normalized_aperture: NDArray
    seal: NDArray
    signed_gap_m: NDArray
    loss: float
    status: str


@dataclass(frozen=True, slots=True)
class OralTransferResult:
    status: str
    mode: Literal["target_dentition", "target_mouth_passthrough"]
    warp: TPSWarp | None
    validation: WarpValidation | None
    alpha: NDArray | None
    premultiplied_rgb: NDArray | None
    reason: str | None = None


def _binary_mask(name: str, value: NDArray) -> NDArray:
    array = np.asarray(value)
    if array.dtype == np.bool_:
        return array
    if (not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)
            or not np.isfinite(array).all()
            or np.any((array != 0) & (array != 1))):
        raise ValueError(f"{name} must contain only finite boolean or 0/1 values")
    return array.astype(bool, copy=False)


def _finite_rows(name: str, value: NDArray, width: int) -> NDArray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != width or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite [N,{width}] array")
    return result


def evaluate_lip_contact(
    upper_vertices_H: NDArray,
    lower_vertices_H: NDArray,
    upper_pixels: NDArray,
    lower_pixels: NDArray,
    gap_directions_H: NDArray,
    confidence: NDArray,
    d_face_px: float,
    *,
    tau0: float = 0.02,
    tau1: float = 0.05,
    contact_gap_m: float = 0.0003,
    residual_scale_m: float = 0.001,
    lambda_seal: float = 1.0,
    lambda_penetration: float = 1.0,
) -> LipContactResult:
    """Compute normalized aperture and a confidence-weighted closure loss.

    ``gap_directions_H`` points lower-to-upper in the neutral target head
    frame. A shared rigid transform leaves the signed gap unchanged. Confidence
    must already exclude occluded, unassociated, or unsafe foreshortened pairs.
    """
    upper = _finite_rows("upper_vertices_H", upper_vertices_H, 3)
    lower = _finite_rows("lower_vertices_H", lower_vertices_H, 3)
    upper_xy = _finite_rows("upper_pixels", upper_pixels, 2)
    lower_xy = _finite_rows("lower_pixels", lower_pixels, 2)
    directions = _finite_rows("gap_directions_H", gap_directions_H, 3)
    count = upper.shape[0]
    if any(array.shape[0] != count for array in (lower, upper_xy, lower_xy, directions)):
        raise ValueError("paired lip input arrays must have identical pair counts")
    confidence = np.asarray(confidence, dtype=np.float64)
    if confidence.shape != (count,) or not np.isfinite(confidence).all():
        raise ValueError("confidence must be a finite vector with one value per pair")
    if np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("confidence must be in [0,1]")
    scalars = (d_face_px, tau0, tau1, contact_gap_m, residual_scale_m,
               lambda_seal, lambda_penetration)
    if not np.isfinite(scalars).all() or d_face_px <= 0 or tau1 <= tau0 or residual_scale_m <= 0:
        raise ValueError("invalid aperture/contact scale or loss weight")
    if lambda_seal < 0 or lambda_penetration < 0 or contact_gap_m < 0:
        raise ValueError("contact gap and loss weights must be non-negative")

    direction_norm = np.linalg.norm(directions, axis=1)
    valid = (confidence > 0.0) & (direction_norm > 1e-12)
    unit_direction = np.zeros_like(directions)
    unit_direction[valid] = directions[valid] / direction_norm[valid, None]
    aperture = np.linalg.norm(upper_xy - lower_xy, axis=1) / d_face_px
    ramp = np.clip((aperture - tau0) / (tau1 - tau0), 0.0, 1.0)
    seal = 1.0 - ramp * ramp * (3.0 - 2.0 * ramp)
    signed_gap = np.einsum("ij,ij->i", upper - lower, unit_direction)
    weights = np.where(valid, confidence, 0.0)
    total_weight = float(weights.sum())
    if total_weight == 0.0:
        return LipContactResult(valid, aperture, seal, signed_gap, 0.0,
                                "unknown_no_visible_pairs")

    normalized_gap = (signed_gap - contact_gap_m) / residual_scale_m
    seal_loss = float(np.sum(weights * seal * normalized_gap**2) / total_weight)
    penetration = np.maximum(0.0, -signed_gap / residual_scale_m)
    penetration_loss = float(np.sum(weights * penetration**2) / total_weight)
    return LipContactResult(valid, aperture, seal, signed_gap,
                            lambda_seal * seal_loss + lambda_penetration * penetration_loss,
                            "valid")


def check_oral_mesh_collision(
    vertices_xyz: NDArray,
    lip_triangles: NDArray,
    teeth_triangles: NDArray | None = None,
    *,
    clearance_m: float = 0.0,
) -> CollisionReport:
    """Run the shared triangle-level collision test on supplied oral geometry."""
    return check_triangle_mesh_collision(
        vertices_xyz, lip_triangles, teeth_triangles, clearance=clearance_m,
        exclude_shared_vertices=True)


def _inside_polygon(points: NDArray, polygon: NDArray) -> NDArray:
    inside = np.zeros(len(points), dtype=bool)
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % len(polygon)]
        y_crosses = (a[1] > points[:, 1]) != (b[1] > points[:, 1])
        x_intersection = (b[0] - a[0]) * (points[:, 1] - a[1]) / (b[1] - a[1] + 1e-300) + a[0]
        inside ^= y_crosses & (points[:, 0] < x_intersection)
    return inside


def transfer_target_oral_layer(
    target_linear_rgb: NDArray,
    output_grid_xy: NDArray,
    output_lip_loop_xy: NDArray,
    target_lip_loop_xy: NDArray,
    valid_inside_projected_inner_lip: NDArray,
    target_sample_valid: NDArray,
    own_visible: NDArray,
    target_domain_mask: NDArray,
    *,
    regularization: float = 1e-6,
    condition_limit: float = 1e12,
) -> OralTransferResult:
    """Build a fail-safe output-to-target oral layer from target dentition.

    All coordinates are image-space ``(x,y)``. On any invalid loop, TPS, or
    domain check, ``target_mouth_passthrough`` carries no generated layer.
    """
    empty = lambda status, reason: OralTransferResult(
        status, "target_mouth_passthrough", None, None, None, None, reason)
    try:
        image = np.asarray(target_linear_rgb, dtype=np.float64)
        grid = np.asarray(output_grid_xy, dtype=np.float64)
        output_loop = _finite_rows("output_lip_loop_xy", output_lip_loop_xy, 2)
        target_loop = _finite_rows("target_lip_loop_xy", target_lip_loop_xy, 2)
    except (TypeError, ValueError, OverflowError) as exc:
        return empty("invalid_transfer_input", str(exc))
    if grid.ndim != 3 or grid.shape[2] != 2 or not np.isfinite(grid).all():
        return empty("invalid_transfer_grid", "output_grid_xy must be finite [height,width,2]")
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all():
        return empty("invalid_target_image", "target linear RGB must be finite [H,W,3]")
    try:
        masks = [_binary_mask(name, value) for name, value in (
            ("valid_inside_projected_inner_lip", valid_inside_projected_inner_lip),
            ("target_sample_valid", target_sample_valid),
            ("own_visible", own_visible))]
    except (TypeError, ValueError) as exc:
        return empty("invalid_transfer_masks", str(exc))
    if any(mask.shape != grid.shape[:2] for mask in masks):
        return empty("invalid_transfer_masks", "transfer masks must match output grid dimensions")
    if not np.any(masks[0] & masks[1] & masks[2]):
        return OralTransferResult("unknown_oral_support", "target_mouth_passthrough",
                                  None, None, None, None, "mouth is sealed, hidden, or has no valid samples")
    domain = np.asarray(target_domain_mask)
    if domain.shape != image.shape[:2] or domain.dtype.kind not in "biuf":
        return empty("invalid_target_domain", "target_domain_mask must match target image dimensions")
    if (not np.isfinite(domain).all() or not np.all((domain == 0) | (domain == 1))
            or len(output_loop) != len(target_loop)):
        return empty("invalid_target_domain", "target domain must be a 0/1 mask with paired lip loops")
    try:
        warp = fit_tps_backward(
            output_loop, target_loop, regularization, condition_limit,
            output_loop_xy=output_loop, target_loop_xy=target_loop)
        validation = warp.validate_grid(output_loop, target_domain_mask=domain)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return empty("unsafe_warp", str(exc))
    if not validation.valid:
        return OralTransferResult("unsafe_warp", "target_mouth_passthrough", warp,
                                  validation, None, None, validation.reason)

    domain_output = _inside_polygon(grid.reshape(-1, 2), output_loop).reshape(grid.shape[:2])
    active = masks[0] & domain_output & masks[1] & masks[2]
    if not np.any(active):
        return OralTransferResult("unknown_oral_support", "target_mouth_passthrough",
                                  warp, validation, None, None, "no visible valid mouth samples")
    try:
        layer = sample_oral_layer(image, grid, warp, active.astype(np.float64), domain)
    except ValueError as exc:
        return OralTransferResult("unsafe_target_sampling", "target_mouth_passthrough",
                                  warp, validation, None, None, str(exc))
    if not np.any(layer.valid):
        return OralTransferResult("unknown_oral_support", "target_mouth_passthrough",
                                  warp, validation, None, None, "all mapped samples are outside valid target mouth support")
    return OralTransferResult("valid", "target_dentition", warp, validation,
                              layer.alpha, layer.premultiplied_rgb, None)


__all__ = [
    "LipContactFrame", "LipContactResult", "OralTransferResult", "TPSWarp", "WarpValidation",
    "check_oral_mesh_collision", "evaluate_lip_contact", "fit_tps_backward",
    "transfer_target_oral_layer",
]
