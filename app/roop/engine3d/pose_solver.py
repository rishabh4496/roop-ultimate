"""Stage 3 CPU reference: target-only rigid pose and separately locked articulation.

No detector, source identity, swap render, or active application route is used here.
Asset-specific landmark partitions and jaw frames must be supplied explicitly.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .contracts import Calibration, Diagnostics, IdentityState, ModelAsset, TrackState
from .kinematics import articulate, so3_exp, so3_left_jacobian, so3_log, so3_update
from .oral_sync import LipContactFrame, check_oral_mesh_collision, evaluate_lip_contact
from .projection import (
    CAMERA_FROM_HEAD,
    apply_homography,
    assert_rotation,
    clip_triangle_near,
    head_rotation_to_camera,
    project_camera_points,
    projection_jacobian,
    transform_head_points,
)
from .topology import analyze_topology, barycentric_landmarks


@dataclass(frozen=True, slots=True)
class LandmarkObservation:
    """One detector point with all confidence factors kept distinct."""

    xy: NDArray
    detector_confidence: float
    map_confidence: float
    visibility: float
    occlusion_opacity: float
    track_confidence: float


@dataclass(frozen=True, slots=True)
class ContourObservation:
    """A point on a named semantic contour chain and its image-space normal."""

    xy: NDArray
    normal: NDArray
    detector_confidence: float
    map_confidence: float
    visibility: float
    occlusion_opacity: float
    track_confidence: float


@dataclass(frozen=True, slots=True)
class PoseFrame:
    track_id: str
    frame_id: int
    pts: float
    image_size: tuple[int, int]  # width, height in the calibrated crop coordinates
    landmarks: Mapping[str, LandmarkObservation | Mapping[str, Any]] = field(default_factory=dict)
    contours: Mapping[str, Sequence[ContourObservation | Mapping[str, Any]]] = field(default_factory=dict)
    d_face_px: float | None = None
    cut: bool = False
    identity_association_confidence: float = 0.0
    rigid_contours: Mapping[str, Sequence[ContourObservation | Mapping[str, Any]]] = field(default_factory=dict)
    lip_contact: LipContactFrame | None = None

    def __post_init__(self) -> None:
        width, height = self.image_size
        if not self.track_id or self.frame_id < 0 or not np.isfinite(self.pts):
            raise ValueError("PoseFrame requires track_id, non-negative frame_id, and finite PTS")
        if width <= 0 or height <= 0:
            raise ValueError("PoseFrame image_size must be positive width,height")
        if not 0.0 <= self.identity_association_confidence <= 1.0:
            raise ValueError("identity_association_confidence must be in [0,1]")
        if self.d_face_px is not None and (not np.isfinite(self.d_face_px) or self.d_face_px <= 0.0):
            raise ValueError("d_face_px must be finite and positive")


@dataclass(frozen=True, slots=True)
class PoseSolverConfig:
    """Asset-specific mapping and numerical policy; no detector indices are assumed."""

    rigid_anchor_names: tuple[str, ...]
    articulated_landmark_names: tuple[str, ...]
    articulated_joints: tuple[int, ...]
    jaw_joint_index: int
    jaw_basis_head: NDArray
    contour_edge_chains: Mapping[str, NDArray] = field(default_factory=dict)
    allow_open_boundary_chains: frozenset[str] = frozenset()
    jaw_model_qualified: bool = False
    jaw_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, -0.08, -0.02), (0.45, 0.08, 0.02))
    jaw_prior_std: tuple[float, float, float] = (0.15, 0.04, 0.01)
    jaw_slide_m_per_rad: tuple[float, float] = (0.005, 0.010)  # head-frame down, forward
    sigma_schedule: tuple[float, ...] = (0.05, 0.025, 0.01)
    lambda_Q: float = 0.05
    lambda_t: float = 0.05
    lambda_TMJ: float = 1.0
    lambda_psi: float = 0.01
    lambda_contour: float = 0.5
    lambda_lm_initial: float = 1e-3
    theta_stddev: float = 0.35
    max_expression_sigma: float = 3.0
    max_pose_condition: float = 1e8
    rank_relative_tolerance: float = 1e-8
    minimum_rigid_points: int = 4
    minimum_confidence_sum: float = 0.05
    minimum_inlier_ratio: float = 0.5
    max_reprojection_face_fraction: float = 0.08
    pnp_reprojection_threshold_px: float = 4.0
    planar_ambiguity_px: float = 0.25
    z_near: float = 0.05
    rigid_skinning_tolerance: float = 1e-7
    rigid_displacement_tolerance_m: float = 1e-4
    max_blind_gap_s: float = 0.25
    tau_lost_s: float = 0.25
    minimum_track_confidence: float = 0.05
    reacquisition_confidence: float = 0.8
    max_temporal_rotation_rad: float = 0.5
    max_translation_predict_m: float = 0.05
    max_translation_speed_m_s: float = 0.5
    contour_z_tolerance_m: float = 0.005
    contour_grazing_tolerance: float = 0.05
    contour_normal_compatibility: float = 0.5
    contour_hysteresis_px: float = 1.0
    contour_max_distance_face_fraction: float = 0.1
    contour_outer_iterations: int = 3
    max_lm_retries: int = 8
    rigid_contour_edge_chains: Mapping[str, NDArray] = field(default_factory=dict)
    lambda_rigid_contour: float = 0.5
    lip_tau0: float = 0.02
    lip_tau1: float = 0.05
    lip_contact_gap_m: float = 0.0003
    lip_residual_scale_m: float = 0.001
    lambda_lip_seal: float = 1.0
    lambda_lip_penetration: float = 1.0

    def __post_init__(self) -> None:
        for field_name in ("contour_edge_chains", "rigid_contour_edge_chains"):
            frozen_chains = {}
            for name, raw_edges in getattr(self, field_name).items():
                edges = np.array(raw_edges, copy=True)
                if (not isinstance(name, str) or not name or edges.ndim != 2
                        or edges.shape[1] != 2 or edges.shape[0] == 0 or edges.dtype.kind not in "iu"):
                    raise ValueError(f"{field_name} entries must be named non-empty integer edge arrays [E,2]")
                edges.setflags(write=False)
                frozen_chains[name] = edges
            object.__setattr__(self, field_name, frozen_chains)
        object.__setattr__(self, "allow_open_boundary_chains", frozenset(self.allow_open_boundary_chains))
        lip_scalars = (self.lip_tau0, self.lip_tau1, self.lip_contact_gap_m,
                       self.lip_residual_scale_m, self.lambda_lip_seal, self.lambda_lip_penetration)
        if (not np.isfinite(lip_scalars).all() or self.lip_tau0 < 0
                or self.lip_tau1 <= self.lip_tau0 or self.lip_contact_gap_m < 0
                or self.lip_residual_scale_m <= 0
                or min(self.lambda_lip_seal, self.lambda_lip_penetration) < 0):
            raise ValueError("invalid lip contact thresholds or weights")
        if len(set(self.rigid_anchor_names)) != len(self.rigid_anchor_names):
            raise ValueError("rigid_anchor_names must be unique")
        if len(self.rigid_anchor_names) < 4:
            raise ValueError("at least four explicit rigid anchor names are required")
        if len(set(self.articulated_landmark_names)) != len(self.articulated_landmark_names):
            raise ValueError("articulated_landmark_names must be unique")
        if set(self.rigid_anchor_names) & set(self.articulated_landmark_names):
            raise ValueError("rigid and articulated landmark sets must be disjoint")
        if set(self.contour_edge_chains) & (set(self.rigid_anchor_names) | set(self.articulated_landmark_names)):
            raise ValueError("rigid, articulated, and contour semantic sets must be disjoint")
        if set(self.rigid_contour_edge_chains) & (
                set(self.rigid_anchor_names) | set(self.articulated_landmark_names)
                | set(self.contour_edge_chains)):
            raise ValueError("rigid contour labels must be disjoint from landmark and articulated contour labels")
        if len(set(self.articulated_joints)) != len(self.articulated_joints):
            raise ValueError("articulated_joints must be unique")
        if self.jaw_joint_index not in self.articulated_joints:
            raise ValueError("jaw_joint_index must be declared among articulated_joints")
        basis = assert_rotation(self.jaw_basis_head, "jaw_basis_head").astype(np.float64, copy=True)
        basis.setflags(write=False)
        object.__setattr__(self, "jaw_basis_head", basis)
        if len(self.jaw_bounds) != 2:
            raise ValueError("jaw_bounds needs lower and upper three-vectors")
        lower, upper = (np.asarray(x, dtype=np.float64) for x in self.jaw_bounds)
        if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite(lower).all()
                or not np.isfinite(upper).all() or np.any(lower >= upper)):
            raise ValueError("jaw_bounds must be increasing [3] limits")
        if np.any(lower < np.array((0.0, -0.08, -0.02)) - 1e-12) or np.any(upper > np.array((0.45, 0.08, 0.02)) + 1e-12):
            raise ValueError("jaw bounds exceed the initial engineering limits")
        jaw_std = np.asarray(self.jaw_prior_std, dtype=np.float64)
        jaw_slide = np.asarray(self.jaw_slide_m_per_rad, dtype=np.float64)
        if jaw_std.shape != (3,) or not np.isfinite(jaw_std).all() or np.any(jaw_std <= 0.0):
            raise ValueError("jaw_prior_std must contain three finite positive scales")
        if jaw_slide.shape != (2,) or not np.isfinite(jaw_slide).all() or np.any(jaw_slide < 0.0):
            raise ValueError("jaw slide coefficients must be two finite non-negative values")
        if not self.sigma_schedule or any(x <= 0.0 for x in self.sigma_schedule):
            raise ValueError("sigma_schedule must contain positive normalized sigmas")
        if any(b >= a for a, b in zip(self.sigma_schedule, self.sigma_schedule[1:])):
            raise ValueError("sigma_schedule must anneal strictly downward")
        scalars = (self.lambda_Q, self.lambda_t, self.lambda_TMJ, self.lambda_psi,
                   self.lambda_contour, self.lambda_rigid_contour,
                   self.lambda_lm_initial, self.theta_stddev,
                   self.max_expression_sigma, self.max_pose_condition,
                   self.rank_relative_tolerance, self.minimum_confidence_sum,
                   self.minimum_inlier_ratio, self.max_reprojection_face_fraction,
                   self.pnp_reprojection_threshold_px, self.planar_ambiguity_px,
                   self.z_near, self.rigid_skinning_tolerance,
                   self.rigid_displacement_tolerance_m, self.max_blind_gap_s,
                   self.tau_lost_s, self.minimum_track_confidence,
                   self.reacquisition_confidence, self.max_temporal_rotation_rad,
                   self.max_translation_predict_m, self.max_translation_speed_m_s,
                   self.contour_z_tolerance_m, self.contour_grazing_tolerance,
                   self.contour_normal_compatibility, self.contour_hysteresis_px,
                   self.contour_max_distance_face_fraction)
        if not np.isfinite(scalars).all() or not np.isfinite(self.sigma_schedule).all():
            raise ValueError("pose solver settings must be finite")
        if min(self.lambda_Q, self.lambda_t, self.lambda_TMJ, self.lambda_psi,
               self.lambda_contour, self.lambda_rigid_contour) < 0.0 or self.lambda_lm_initial <= 0.0:
            raise ValueError("pose regularizers must be non-negative and LM damping positive")
        if (self.theta_stddev <= 0.0 or self.max_expression_sigma <= 0.0
                or self.max_pose_condition <= 1.0 or self.rank_relative_tolerance <= 0.0):
            raise ValueError("invalid pose scaling or observability limits")
        if self.minimum_rigid_points < 4 or not 0.0 < self.minimum_inlier_ratio <= 1.0:
            raise ValueError("invalid rigid observation count or inlier ratio")
        if (self.minimum_confidence_sum <= 0.0 or self.max_reprojection_face_fraction <= 0.0
                or self.pnp_reprojection_threshold_px <= 0.0 or self.planar_ambiguity_px < 0.0
                or self.z_near <= 0.0 or self.max_blind_gap_s <= 0.0 or self.tau_lost_s <= 0.0
                or self.max_temporal_rotation_rad <= 0.0 or self.max_translation_predict_m < 0.0
                or self.max_translation_speed_m_s < 0.0):
            raise ValueError("invalid pose thresholds or temporal prediction bounds")
        if not 0.0 <= self.minimum_track_confidence <= 1.0 or not 0.0 <= self.reacquisition_confidence <= 1.0:
            raise ValueError("track confidence gates must be in [0,1]")
        if self.contour_outer_iterations < 1 or self.max_lm_retries < 1:
            raise ValueError("solver iteration limits must be positive")


@dataclass(frozen=True, slots=True)
class _Samples:
    names: tuple[str, ...]
    points_H: NDArray
    xy: NDArray
    confidence: NDArray
    excluded: int


@dataclass(frozen=True, slots=True)
class _TemporalPrediction:
    Q: NDArray
    t: NDArray
    confidence: float
    dt: float
    last_valid: TrackState
    expired_same_track: bool
    reset_reason: str | None


@dataclass(frozen=True, slots=True)
class _PoseFit:
    Q: NDArray
    t: NDArray
    valid: bool
    rank: int
    condition: float
    confidence: float
    median_error: float
    covariance: NDArray
    inlier_count: int
    reason: str | None
    lm_iterations: int
    lm_rejected_trials: int = 0


@dataclass(frozen=True, slots=True)
class _ContourMatch:
    chain: str
    point_index: int
    edge: tuple[int, int]
    edge_fraction: float
    xy: NDArray
    normal: NDArray
    confidence: float


@dataclass(frozen=True, slots=True)
class _ContourCandidate:
    edge: tuple[int, int]
    screen_a: NDArray
    screen_b: NDArray
    screen_mid: NDArray
    tangent: NDArray
    depth: float


def _skew(vector: NDArray) -> NDArray:
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=np.float64)


def _asset_root_order(asset: ModelAsset) -> tuple[int, list[int]]:
    parents = np.asarray(asset.parents, dtype=np.int64)
    roots = np.flatnonzero(parents == -1)
    if roots.size != 1:
        raise ValueError("asset must have exactly one root joint")
    root = int(roots[0])
    order = [root]
    for joint in order:
        order.extend(int(child) for child in np.flatnonzero(parents == joint) if int(child) not in order)
    if len(order) != parents.size:
        raise ValueError("asset joint hierarchy is not connected")
    return root, order


def _head_from_joint_frames(asset: ModelAsset) -> NDArray:
    root, order = _asset_root_order(asset)
    result = np.tile(np.eye(3, dtype=np.float64), (asset.parents.size, 1, 1))
    frames = np.asarray(asset.local_frames, dtype=np.float64)
    for joint in order:
        if joint != root:
            result[joint] = result[int(asset.parents[joint])] @ frames[joint]
    return result


def _model_neutral(asset: ModelAsset, beta: NDArray) -> NDArray:
    return np.asarray(asset.T_bar, dtype=np.float64) + (
        np.asarray(asset.S, dtype=np.float64) @ np.asarray(beta, dtype=np.float64)
    ).reshape(np.asarray(asset.T_bar).shape)


def _validate_target_identity(asset: ModelAsset, identity: IdentityState) -> NDArray:
    if identity.identity_role != "target" or not identity.identity_id:
        raise ValueError("pose fitting requires an explicit target IdentityState, never a source cache")
    beta = np.asarray(identity.beta, dtype=np.float64)
    if beta.shape != (asset.S.shape[1],) or not np.isfinite(beta).all():
        raise ValueError("target beta_tgt does not match the validated asset shape basis")
    provenance_hash = identity.fit_metadata.get("asset_provenance_hash")
    if (provenance_hash != asset.provenance.asset_hash
            or identity.fit_metadata.get("model_hash") != identity.asset_hash):
        raise ValueError("target IdentityState asset/model provenance does not match this ModelAsset")
    if identity.fit_metadata.get("identity_role") != "target":
        raise ValueError("target identity metadata is not role-qualified")
    shape_status = identity.fit_metadata.get("target_shape_status")
    allowed_shape_status = {
        "qualified_target_keyframe_fit",
        "qualified_target_keyframe_update",
        "frozen_previous_target_keyframe",
        "uncertain_model_prior",
    }
    if shape_status not in allowed_shape_status:
        raise ValueError("target beta must come from a qualified keyframe or explicit uncertain model prior")
    if identity.beta_uncertainty is None or identity.beta_uncertainty.shape != beta.shape:
        raise ValueError("target beta requires an explicit uncertainty vector")
    expected = _model_neutral(asset, beta)
    if not np.allclose(expected, np.asarray(identity.neutral_vertices), rtol=2e-5, atol=2e-6):
        raise ValueError("target neutral mesh does not equal T_bar + S @ beta_tgt")
    return beta


def _rigid_certification(asset: ModelAsset, config: PoseSolverConfig) -> dict[str, float]:
    root, _ = _asset_root_order(asset)
    joint_count = asset.parents.size
    moving = set(int(j) for j in config.articulated_joints)
    if any(j < 0 or j >= joint_count or j == root for j in moving):
        raise ValueError("articulated_joints must address non-root asset joints")
    # Certify against every non-root influence, including omitted eye/jaw descendants.
    moving = set(range(joint_count)) - {root}
    if config.jaw_joint_index not in moving:
        raise ValueError("jaw joint must be an articulated joint")
    expression = np.asarray(asset.E, dtype=np.float64).reshape((asset.T_bar.shape[0], 3, -1))
    shape_std = np.asarray(asset.expression_stddev, dtype=np.float64)
    pose = None if asset.P is None else np.asarray(asset.P, dtype=np.float64).reshape(
        (asset.T_bar.shape[0], 3, 9 * (joint_count - 1)))
    nonroot = [j for j in range(joint_count) if j != root]
    pose_max = 0.0
    expr_max = 0.0
    influence_max = 0.0
    for name in config.rigid_anchor_names:
        mapping = asset.landmark_maps.get(name)
        if mapping is None or mapping.face_indices.size != 1:
            raise ValueError(f"rigid anchor {name!r} needs exactly one validated barycentric map")
        face = np.asarray(asset.triangles, dtype=np.int64)[int(mapping.face_indices[0])]
        bary = np.asarray(mapping.barycentric[0], dtype=np.float64)
        effective_weights = bary @ np.asarray(asset.weights, dtype=np.float64)[face]
        influence = float(np.sum(effective_weights[list(moving)]))
        influence_max = max(influence_max, influence)
        expr_point = np.einsum("i,ice->ce", bary, expression[face])
        expr_bound = (float(config.max_expression_sigma
                            * np.linalg.norm(np.sum(np.abs(expr_point) * shape_std[None, :], axis=1)))
                      if shape_std.size else 0.0)
        expr_max = max(expr_max, expr_bound)
        pc_bound = 0.0
        if pose is not None:
            for joint in moving:
                block = nonroot.index(joint)
                local = np.einsum("i,icm->cm", bary, pose[face, :, 9 * block:9 * (block + 1)])
                upper = (max(float(np.linalg.norm(config.jaw_bounds[0])),
                             float(np.linalg.norm(config.jaw_bounds[1])))
                         if joint == config.jaw_joint_index else 0.25)
                pc_bound += float(np.linalg.norm(local, ord=2) * 2.0 * math.sqrt(2.0) * math.sin(upper * 0.5))
        pose_max = max(pose_max, pc_bound)
        if influence > config.rigid_skinning_tolerance:
            raise ValueError(f"rigid anchor {name!r} has articulated skinning influence {influence:.3g}")
        if max(expr_bound, pc_bound) > config.rigid_displacement_tolerance_m:
            raise ValueError(f"rigid anchor {name!r} is not invariant under expression/pose correctives")
    return {"max_articulated_skin_weight": influence_max,
            "max_expression_displacement_m": expr_max,
            "max_pose_corrective_displacement_m": pose_max,
            "certified_anchor_count": float(len(config.rigid_anchor_names))}


def _mapped_points(asset: ModelAsset, vertices: NDArray, names: Sequence[str]) -> NDArray:
    if not names:
        return np.empty((0, 3), dtype=np.float64)
    results = []
    for name in names:
        mapping = asset.landmark_maps.get(name)
        if mapping is None or mapping.face_indices.size != 1:
            raise ValueError(f"landmark {name!r} needs exactly one validated barycentric map")
        results.append(barycentric_landmarks(vertices, asset.triangles, mapping)[0])
    return np.asarray(results, dtype=np.float64)


def _measurement(value: Any, *, contour: bool = False) -> tuple[NDArray, NDArray | None, float] | None:
    if isinstance(value, Mapping):
        try:
            xy = value.get("xy", value.get("pixel"))
            normal = value.get("normal") if contour else None
            factors = (value["detector_confidence"], value["map_confidence"],
                       value["visibility"], value["occlusion_opacity"], value["track_confidence"])
        except (KeyError, TypeError):
            return None
    elif isinstance(value, LandmarkObservation) and not contour:
        xy, normal = value.xy, None
        factors = (value.detector_confidence, value.map_confidence, value.visibility,
                   value.occlusion_opacity, value.track_confidence)
    elif isinstance(value, ContourObservation) and contour:
        xy, normal = value.xy, value.normal
        factors = (value.detector_confidence, value.map_confidence, value.visibility,
                   value.occlusion_opacity, value.track_confidence)
    else:
        return None
    point = np.asarray(xy, dtype=np.float64)
    confidence_factors = np.asarray(factors, dtype=np.float64)
    if (point.shape != (2,) or not np.isfinite(point).all() or confidence_factors.shape != (5,)
            or not np.isfinite(confidence_factors).all()
            or np.any((confidence_factors < 0.0) | (confidence_factors > 1.0))):
        return None
    line_normal = None
    if contour:
        line_normal = np.asarray(normal, dtype=np.float64)
        if line_normal.shape != (2,) or not np.isfinite(line_normal).all() or np.linalg.norm(line_normal) <= 1e-12:
            return None
        line_normal = line_normal / np.linalg.norm(line_normal)
    confidence = float(confidence_factors[0] * confidence_factors[1] * confidence_factors[2]
                       * (1.0 - confidence_factors[3]) * confidence_factors[4])
    return point, line_normal, confidence


def _collect_samples(asset: ModelAsset, vertices: NDArray, names: Sequence[str],
                     observations: Mapping[str, Any], config: PoseSolverConfig) -> _Samples:
    model_points = _mapped_points(asset, vertices, names)
    points, pixels, confidence, accepted = [], [], [], []
    excluded = 0
    for index, name in enumerate(names):
        parsed = _measurement(observations.get(name))
        if parsed is None or parsed[2] <= 0.0:
            excluded += 1
            continue
        pixel, _, factor = parsed
        points.append(model_points[index])
        pixels.append(pixel)
        confidence.append(factor)
        accepted.append(name)
    return _Samples(tuple(accepted), np.asarray(points, dtype=np.float64).reshape((-1, 3)),
                    np.asarray(pixels, dtype=np.float64).reshape((-1, 2)),
                    np.asarray(confidence, dtype=np.float64), excluded)


def _camera_projection(points_H: NDArray, Q: NDArray, t: NDArray,
                       calibration: Calibration, z_near: float) -> tuple[NDArray, NDArray, NDArray]:
    R_ch = head_rotation_to_camera(Q)
    camera = transform_head_points(points_H, R_ch, t)
    projection = project_camera_points(camera, calibration, z_near)
    return projection.pixels, projection.valid, camera


def _frontal_face_width(asset: ModelAsset, beta: NDArray, t: NDArray,
                        calibration: Calibration, z_near: float) -> float:
    neutral = _model_neutral(asset, beta)
    pixels, valid, _ = _camera_projection(neutral, np.eye(3), t, calibration, z_near)
    x = pixels[valid, 0]
    if x.size < 4:
        return 0.0
    return float(np.percentile(x, 95.0) - np.percentile(x, 5.0))


def _head_width_m(asset: ModelAsset, beta: NDArray) -> float:
    x = _model_neutral(asset, beta)[:, 0]
    return float(np.percentile(x, 95.0) - np.percentile(x, 5.0))


def _robust_terms(errors: NDArray, confidence: NDArray, sigma: float) -> tuple[float, NDArray]:
    if errors.ndim == 1:
        squared = errors * errors
    else:
        squared = np.sum(errors * errors, axis=1)
    valid = np.isfinite(squared) & np.isfinite(confidence) & (confidence > 0.0)
    weights = np.zeros(confidence.shape, dtype=np.float64)
    total = float(np.sum(confidence[valid]))
    if total <= 0.0:
        return float("inf"), weights
    normalized = confidence[valid] / total
    rho = squared[valid] / (squared[valid] + sigma * sigma)
    weights[valid] = normalized * sigma * sigma / ((squared[valid] + sigma * sigma) ** 2)
    return float(np.sum(normalized * rho)), weights


def _pose_jacobian(points_H: NDArray, Q: NDArray, t: NDArray, calibration: Calibration,
                   z_near: float, d_face: float, translation_scale: float) -> tuple[NDArray, NDArray, NDArray]:
    R_ch = head_rotation_to_camera(Q)
    rotated = np.asarray(points_H, dtype=np.float64) @ R_ch.T
    camera = rotated + np.asarray(t, dtype=np.float64)
    projection = project_camera_points(camera, calibration, z_near)
    Jpi = np.zeros((camera.shape[0], 2, 3), dtype=np.float64)
    for index in np.flatnonzero(projection.valid):
        Jpi[index] = projection_jacobian(camera[index], calibration, z_near)
    Jcam = np.zeros((camera.shape[0], 3, 6), dtype=np.float64)
    for i, point in enumerate(rotated):
        Jcam[i, :, :3] = -_skew(point)
        Jcam[i, :, 3:] = np.eye(3) * translation_scale
    jacobian = np.einsum("nij,njk->nik", Jpi, Jcam) / d_face
    return projection.pixels, projection.valid, jacobian


def _rigid_contour_data(vertices_H: NDArray, matches: Sequence[_ContourMatch], Q: NDArray,
                        t: NDArray, calibration: Calibration, z_near: float,
                        d_face: float, translation_scale: float
                        ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    if not matches:
        return (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
                np.empty((0, 6), dtype=np.float64), np.empty(0, dtype=bool))
    edge_points = np.asarray([
        (1.0 - match.edge_fraction) * vertices_H[match.edge[0]]
        + match.edge_fraction * vertices_H[match.edge[1]]
        for match in matches
    ], dtype=np.float64)
    pixels, valid, point_jacobian = _pose_jacobian(
        edge_points, Q, t, calibration, z_near, d_face, translation_scale)
    normals = np.asarray([match.normal for match in matches], dtype=np.float64)
    observations = np.asarray([match.xy for match in matches], dtype=np.float64)
    errors = np.full(len(matches), 1e3, dtype=np.float64)
    jacobian = np.zeros((len(matches), 6), dtype=np.float64)
    if np.any(valid):
        errors[valid] = np.einsum(
            "ni,ni->n", normals[valid], (pixels[valid] - observations[valid]) / d_face)
        jacobian[valid] = np.einsum("ni,nij->nj", normals[valid], point_jacobian[valid])
    confidence = np.asarray([match.confidence for match in matches], dtype=np.float64)
    return errors, confidence, jacobian, valid


def _prior_pose_residual_jacobian(Q: NDArray, t: NDArray, Qp: NDArray | None,
                                  tp: NDArray | None, scale: float,
                                  config: PoseSolverConfig,
                                  confidence: float = 1.0) -> tuple[NDArray, NDArray]:
    rows, residuals = [], []
    confidence = float(np.clip(confidence, 0.0, 1.0))
    if Qp is not None and config.lambda_Q > 0.0 and confidence > 0.0:
        error = so3_log(Qp.T @ Q)
        root_weight = math.sqrt(config.lambda_Q * confidence)
        Jrotation = np.linalg.solve(so3_left_jacobian(error), Qp.T)
        block = np.zeros((3, 6), dtype=np.float64)
        block[:, :3] = root_weight * Jrotation
        rows.append(block)
        residuals.append(root_weight * error)
    if tp is not None and config.lambda_t > 0.0 and confidence > 0.0:
        root_weight = math.sqrt(config.lambda_t * confidence)
        block = np.zeros((3, 6), dtype=np.float64)
        block[:, 3:] = root_weight * np.eye(3)
        rows.append(block)
        residuals.append(root_weight * (t - tp) / scale)
    if not rows:
        return np.empty((0, 6), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(rows, axis=0), np.concatenate(residuals)


def _scaled_jacobian_rank(jacobian: NDArray, relative_tolerance: float,
                          condition_limit: float) -> tuple[int, float, NDArray]:
    if jacobian.size == 0:
        return 0, float("inf"), np.empty(0, dtype=np.float64)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    tolerance = max(jacobian.shape) * np.finfo(np.float64).eps * max(float(singular[0]), 1.0)
    tolerance = max(tolerance, relative_tolerance * float(singular[0]))
    rank = int(np.count_nonzero(singular > tolerance))
    condition = float(singular[0] / singular[-1]) if singular.size and singular[-1] > tolerance else float("inf")
    return rank, condition, singular


def _pose_covariance(weighted_jacobian: NDArray, translation_scale: float,
                     residual_variance: float) -> NDArray:
    _, singular, vt = np.linalg.svd(weighted_jacobian, full_matrices=False)
    inverse_square = np.zeros_like(singular)
    valid = singular > max(float(singular[0]) * 1e-12, 1e-12) if singular.size else np.zeros(0, bool)
    inverse_square[valid] = 1.0 / (singular[valid] * singular[valid])
    normalized = (vt.T * inverse_square) @ vt if singular.size else np.eye(6) * 1e6
    scale = np.diag((1.0, 1.0, 1.0, translation_scale, translation_scale, translation_scale))
    return scale @ normalized @ scale.T * max(float(residual_variance), 1e-10)


def _candidate_to_pose(rvec: NDArray, tvec: NDArray) -> tuple[NDArray, NDArray]:
    import cv2
    R_ch, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    Q = R_ch @ CAMERA_FROM_HEAD.T
    return Q, np.asarray(tvec, dtype=np.float64).reshape(3)


def _pnp_initialize(points_H: NDArray, xy: NDArray, confidence: NDArray,
                    calibration: Calibration, config: PoseSolverConfig,
                    temporal: _TemporalPrediction | None) -> tuple[NDArray, NDArray, NDArray, dict[str, Any]]:
    if points_H.shape[0] < config.minimum_rigid_points:
        raise ValueError("PnP needs at least four mapped rigid observations")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("pose initialization without a temporal state requires OpenCV PnP") from exc
    use = confidence > 0.0
    points3 = points_H[use].astype(np.float64)
    pixels = xy[use].astype(np.float64)
    center = np.mean(points3, axis=0)
    singular = np.linalg.svd(points3 - center, compute_uv=False)
    tolerance = max(float(singular[0]), 1.0) * config.rank_relative_tolerance
    rank = int(np.count_nonzero(singular > tolerance))
    if rank < 2 or singular[1] / max(singular[0], 1e-12) < 1e-5:
        raise ValueError("rigid PnP points are collinear or spatially ill-conditioned")
    full_xy = apply_homography(pixels, np.linalg.inv(np.asarray(calibration.crop_transform, dtype=np.float64)))
    distortion = None if calibration.rectified else np.asarray(calibration.distortion, dtype=np.float64)
    camera = np.asarray(calibration.K, dtype=np.float64)
    candidates: list[tuple[NDArray, NDArray, int, float]] = []
    planar = rank == 2 or singular[-1] <= max(singular[0], 1.0) * 1e-4
    if planar and hasattr(cv2, "SOLVEPNP_IPPE"):
        try:
            generic = cv2.solvePnPGeneric(points3, full_xy, camera, distortion,
                                          flags=cv2.SOLVEPNP_IPPE)
            if generic and bool(generic[0]):
                for rv, tv in zip(generic[1], generic[2]):
                    Q, t = _candidate_to_pose(rv, tv)
                    pix, valid, cam_points = _camera_projection(points3, Q, t, calibration, config.z_near)
                    err = np.linalg.norm(pix - pixels, axis=1)
                    inliers = valid & (err <= config.pnp_reprojection_threshold_px)
                    if np.count_nonzero(inliers) >= config.minimum_rigid_points:
                        candidates.append((Q, t, int(np.count_nonzero(inliers)), float(np.median(err[inliers]))))
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            candidates.clear()
    if not candidates:
        flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
        try:
            result = cv2.solvePnPRansac(
                points3, full_xy, camera, distortion, iterationsCount=150,
                reprojectionError=config.pnp_reprojection_threshold_px, confidence=0.999,
                flags=flag)
        except cv2.error as exc:
            raise ValueError("robust PnP failed on the supplied rigid observations") from exc
        ok, rvec, tvec, inliers = result
        if not ok or inliers is None:
            raise ValueError("robust PnP found no valid rigid-pose inliers")
        Q, t = _candidate_to_pose(rvec, tvec)
        pix, valid, cam_points = _camera_projection(points3, Q, t, calibration, config.z_near)
        err = np.linalg.norm(pix - pixels, axis=1)
        mask = valid & (err <= config.pnp_reprojection_threshold_px)
        if np.count_nonzero(mask) >= config.minimum_rigid_points:
            candidates.append((Q, t, int(np.count_nonzero(mask)), float(np.median(err[mask]))))
    if not candidates:
        raise ValueError("PnP candidates failed inlier, positive-depth, or reprojection validation")
    candidates.sort(key=lambda item: (item[3], -item[2]))
    if len(candidates) > 1:
        first, second = candidates[:2]
        angle_gap = float(np.linalg.norm(so3_log(first[0].T @ second[0])))
        if (temporal is None and angle_gap > 0.05
                and abs(second[3] - first[3]) <= config.planar_ambiguity_px):
            raise ValueError("planar PnP has unresolved alternative poses without a temporal prior")
        if temporal is not None:
            def score(item: tuple[NDArray, NDArray, int, float]) -> float:
                angle = np.linalg.norm(so3_log(temporal.Q.T @ item[0]))
                shift = np.linalg.norm(item[1] - temporal.t) / max(_point_cloud_width(points3), 1e-3)
                return item[3] + config.pnp_reprojection_threshold_px * (0.2 * angle + 0.05 * shift)
            candidates.sort(key=score)
    Q, t, inlier_count, error = candidates[0]
    projected, valid, camera_points = _camera_projection(points3, Q, t, calibration, config.z_near)
    inlier_mask = valid & (np.linalg.norm(projected - pixels, axis=1) <= config.pnp_reprojection_threshold_px)
    if np.count_nonzero(camera_points[inlier_mask, 2] <= config.z_near):
        raise ValueError("PnP candidate failed positive-depth validation")
    full_mask = np.zeros(points_H.shape[0], dtype=bool)
    full_mask[np.flatnonzero(use)] = inlier_mask
    return Q, t, full_mask, {"pnp_rank": rank, "pnp_planar": bool(planar),
                             "pnp_inliers": int(np.count_nonzero(full_mask)),
                             "pnp_reprojection_px": float(error), "pnp_alternatives": len(candidates)}


def _point_cloud_width(points: NDArray) -> float:
    return float(np.percentile(points[:, 0], 95.0) - np.percentile(points[:, 0], 5.0))


def _pose_loss(points_H: NDArray, xy: NDArray, confidence: NDArray, Q: NDArray, t: NDArray,
               calibration: Calibration, config: PoseSolverConfig, sigma: float,
               d_face: float, scale: float, Qp: NDArray | None,
               tp: NDArray | None, prior_confidence: float,
               contour_vertices_H: NDArray | None = None,
               contour_matches: Sequence[_ContourMatch] = ()) -> tuple[float, NDArray, NDArray, NDArray, NDArray]:
    pixels, valid, camera = _camera_projection(points_H, Q, t, calibration, config.z_near)
    valid &= confidence > 0.0
    if np.count_nonzero(valid) < config.minimum_rigid_points:
        return float("inf"), valid, np.empty((0, 2)), camera, pixels
    errors = np.zeros((points_H.shape[0], 2), dtype=np.float64)
    errors[valid] = (pixels[valid] - xy[valid]) / d_face
    loss, _ = _robust_terms(errors, np.where(valid, confidence, 0.0), sigma)
    if contour_matches:
        if contour_vertices_H is None:
            raise ValueError("rigid contour matches require neutral target vertices")
        contour_error, contour_confidence, _, contour_valid = _rigid_contour_data(
            contour_vertices_H, contour_matches, Q, t, calibration, config.z_near, d_face, scale)
        if not np.all(contour_valid):
            return float("inf"), valid, errors, camera, pixels
        contour_loss, _ = _robust_terms(contour_error, contour_confidence, sigma)
        loss += config.lambda_rigid_contour * contour_loss
    _, prior_residual = _prior_pose_residual_jacobian(Q, t, Qp, tp, scale, config, prior_confidence)
    return loss + float(prior_residual @ prior_residual), valid, errors, camera, pixels


def _fit_rigid_pose(points_H: NDArray, xy: NDArray, confidence: NDArray,
                    Q0: NDArray, t0: NDArray, calibration: Calibration,
                    config: PoseSolverConfig, d_face: float,
                    temporal: _TemporalPrediction | None,
                    contour_vertices_H: NDArray | None = None,
                    contour_matches: Sequence[_ContourMatch] = ()) -> _PoseFit:
    Q, t = np.asarray(Q0, dtype=np.float64).copy(), np.asarray(t0, dtype=np.float64).copy()
    scale = max(_point_cloud_width(points_H), 1e-3)
    Qp = None if temporal is None else temporal.Q
    tp = None if temporal is None else temporal.t
    prior_confidence = 0.0 if temporal is None else temporal.confidence
    damping = config.lambda_lm_initial
    total_iterations = 0
    rejected_trials = 0
    last_reason: str | None = None
    final_design = np.empty((0, 6), dtype=np.float64)
    final_rank, final_condition = 0, float("inf")
    for sigma in config.sigma_schedule:
        for _ in range(12):
            total_iterations += 1
            pixels, valid, J = _pose_jacobian(points_H, Q, t, calibration, config.z_near,
                                              d_face, scale)
            valid &= (confidence > 0.0) & np.isfinite(xy).all(axis=1)
            if np.count_nonzero(valid) < config.minimum_rigid_points:
                last_reason = "too_few_positive-depth rigid anchors"
                break
            errors = np.zeros((points_H.shape[0], 2), dtype=np.float64)
            errors[valid] = (pixels[valid] - xy[valid]) / d_face
            robust_loss, weights = _robust_terms(errors, np.where(valid, confidence, 0.0), sigma)
            design_parts = [(np.sqrt(weights[valid, None, None]) * J[valid]).reshape((-1, 6))]
            residual_parts = [(np.sqrt(weights[valid, None]) * errors[valid]).reshape(-1)]
            silhouette_loss = 0.0
            if contour_matches:
                if contour_vertices_H is None:
                    raise ValueError("rigid contour matches require neutral target vertices")
                c_error, c_confidence, c_jacobian, c_valid = _rigid_contour_data(
                    contour_vertices_H, contour_matches, Q, t, calibration, config.z_near,
                    d_face, scale)
                if not np.all(c_valid):
                    last_reason = "rigid contour correspondence crossed the near plane"
                    break
                silhouette_loss, c_weights = _robust_terms(c_error, c_confidence, sigma)
                c_weights *= config.lambda_rigid_contour
                design_parts.append(np.sqrt(c_weights[:, None]) * c_jacobian)
                residual_parts.append(np.sqrt(c_weights) * c_error)
            design = np.concatenate(design_parts, axis=0)
            final_rank, final_condition, _ = _scaled_jacobian_rank(
                design, config.rank_relative_tolerance, config.max_pose_condition)
            final_design = design
            if final_rank < 6 or final_condition > config.max_pose_condition:
                last_reason = f"rigid pose unobservable (rank={final_rank}, condition={final_condition:.3g})"
                break
            prior_J, prior_r = _prior_pose_residual_jacobian(Q, t, Qp, tp, scale, config,
                                                              prior_confidence)
            base_cost = robust_loss + config.lambda_rigid_contour * silhouette_loss + float(prior_r @ prior_r)
            accepted = False
            for _retry in range(config.max_lm_retries):
                augmented = [design]
                residual = [np.concatenate(residual_parts)]
                if prior_J.size:
                    augmented.append(prior_J)
                    residual.append(prior_r)
                augmented.append(math.sqrt(damping) * np.eye(6, dtype=np.float64))
                residual.append(np.zeros(6, dtype=np.float64))
                A = np.concatenate(augmented, axis=0)
                b = np.concatenate(residual)
                delta = np.linalg.lstsq(A, -b, rcond=config.rank_relative_tolerance)[0]
                if not np.isfinite(delta).all():
                    damping *= 10.0
                    continue
                for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    trial_Q = so3_update(Q, fraction * delta[:3], side="left")
                    trial_t = t + scale * fraction * delta[3:]
                    candidate = _pose_loss(points_H, xy, confidence, trial_Q, trial_t,
                                           calibration, config, sigma, d_face, scale, Qp, tp,
                                           prior_confidence, contour_vertices_H, contour_matches)
                    trial_cost, trial_valid = candidate[0], candidate[1]
                    if (np.count_nonzero(trial_valid) >= config.minimum_rigid_points
                            and np.all(trial_valid[valid]) and trial_cost < base_cost - 1e-12):
                        Q, t = trial_Q, trial_t
                        damping = max(damping / 3.0, 1e-12)
                        accepted = True
                        break
                    rejected_trials += 1
                if accepted:
                    break
                damping *= 10.0
            if not accepted:
                break
            if np.linalg.norm(delta) < 1e-8:
                break
        if last_reason and final_rank < 6:
            break
    final = _pose_loss(points_H, xy, confidence, Q, t, calibration, config,
                       config.sigma_schedule[-1], d_face, scale, Qp, tp, prior_confidence,
                       contour_vertices_H, contour_matches)
    _, valid, errors, camera, pixels = final
    if np.count_nonzero(valid) < config.minimum_rigid_points:
        return _PoseFit(Q, t, False, final_rank, final_condition, 0.0, float("inf"),
                        np.eye(6) * 1e6, int(np.count_nonzero(valid)), last_reason, total_iterations)
    _, valid, J = _pose_jacobian(points_H, Q, t, calibration, config.z_near, d_face, scale)
    valid &= confidence > 0.0
    _, final_weights = _robust_terms(errors, np.where(valid, confidence, 0.0), config.sigma_schedule[-1])
    final_design_parts = [
        (np.sqrt(final_weights[valid, None, None]) * J[valid]).reshape((-1, 6))]
    silhouette_median = 0.0
    if contour_matches:
        c_error, c_confidence, c_jacobian, c_valid = _rigid_contour_data(
            contour_vertices_H, contour_matches, Q, t, calibration, config.z_near,
            d_face, scale)
        if not np.all(c_valid):
            return _PoseFit(Q, t, False, final_rank, final_condition, 0.0, float("inf"),
                            np.eye(6) * 1e6, int(np.count_nonzero(valid)),
                            "rigid contour correspondence crossed the near plane", total_iterations)
        silhouette_median = float(np.median(np.abs(c_error))) if c_error.size else 0.0
        _, final_c_weights = _robust_terms(c_error, c_confidence, config.sigma_schedule[-1])
        final_design_parts.append(
            np.sqrt((config.lambda_rigid_contour * final_c_weights)[:, None]) * c_jacobian)
    final_design = np.concatenate(final_design_parts, axis=0)
    final_rank, final_condition, _ = _scaled_jacobian_rank(
        final_design, config.rank_relative_tolerance, config.max_pose_condition)
    residual_norm = np.linalg.norm(errors[valid], axis=1)
    median = float(np.median(residual_norm)) if residual_norm.size else float("inf")
    inlier_threshold = max(3.0 * config.sigma_schedule[-1], config.max_reprojection_face_fraction)
    inlier_local = residual_norm <= inlier_threshold
    inlier_count = int(np.count_nonzero(inlier_local))
    mean_confidence = float(np.mean(confidence[valid][inlier_local])) if inlier_count else 0.0
    ratio = float(inlier_count / max(points_H.shape[0], 1))
    confidence_out = mean_confidence * ratio * math.exp(-0.5 * (median / max(config.sigma_schedule[-1], 1e-9)) ** 2)
    okay = (final_rank == 6 and final_condition <= config.max_pose_condition
            and median <= config.max_reprojection_face_fraction
            and inlier_count >= config.minimum_rigid_points
            and ratio >= config.minimum_inlier_ratio
            and (not contour_matches or silhouette_median <= config.max_reprojection_face_fraction))
    if not okay:
        last_reason = last_reason or "final rigid fit failed rank, condition, inlier, or normalized residual gate"
    covariance = _pose_covariance(final_design, scale, float(np.mean(residual_norm ** 2)) if residual_norm.size else 1.0)
    return _PoseFit(Q, t, okay, final_rank, final_condition,
                    float(np.clip(confidence_out, 0.0, 1.0)), median, covariance,
                    inlier_count, last_reason, total_iterations, rejected_trials)


def _joint_rotations_and_offsets(asset: ModelAsset, config: PoseSolverConfig,
                                 theta: NDArray) -> tuple[NDArray, NDArray]:
    root, _ = _asset_root_order(asset)
    jaw = config.jaw_joint_index
    parent = int(asset.parents[jaw])
    head_from_joint = _head_from_joint_frames(asset)
    head_from_parent = head_from_joint[parent]
    rotation_head = config.jaw_basis_head @ so3_exp(theta) @ config.jaw_basis_head.T
    rotation_parent = head_from_parent.T @ rotation_head @ head_from_parent
    frame = np.asarray(asset.local_frames[jaw], dtype=np.float64)
    rotation_local = frame.T @ rotation_parent @ frame
    rotations = np.tile(np.eye(3, dtype=np.float64), (asset.parents.size, 1, 1))
    rotations[root] = np.eye(3)
    rotations[jaw] = rotation_local
    offsets = np.zeros((asset.parents.size, 3), dtype=np.float64)
    ay, az = config.jaw_slide_m_per_rad
    slide_head = np.array((0.0, -ay * theta[0], az * theta[0]), dtype=np.float64)
    offsets[jaw] = head_from_parent.T @ slide_head
    return rotations, offsets


def _articulated_points(asset: ModelAsset, beta: NDArray, psi: NDArray,
                        theta: NDArray, config: PoseSolverConfig,
                        names: Sequence[str]) -> tuple[NDArray, Any]:
    rotations, offsets = _joint_rotations_and_offsets(asset, config, theta)
    result = articulate(asset, beta, psi, rotations, joint_offsets=offsets)
    return _mapped_points(asset, result.vertices, names), result


def _raster_zbuffer(vertices_C: NDArray, triangles: NDArray, calibration: Calibration,
                    image_size: tuple[int, int], z_near: float) -> NDArray:
    width, height = image_size
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)
    faces = np.asarray(triangles, dtype=np.int64)
    for face in faces:
        polygon = clip_triangle_near(vertices_C[face], z_near)
        if polygon.shape[0] < 3:
            continue
        for corner in range(1, polygon.shape[0] - 1):
            tri = polygon[[0, corner, corner + 1]]
            projected = project_camera_points(tri, calibration, z_near)
            if not np.all(projected.valid):
                continue
            screen = np.asarray(projected.pixels, dtype=np.float64)
            x0 = max(int(np.floor(np.min(screen[:, 0]))), 0)
            x1 = min(int(np.ceil(np.max(screen[:, 0]))), width - 1)
            y0 = max(int(np.floor(np.min(screen[:, 1]))), 0)
            y1 = min(int(np.ceil(np.max(screen[:, 1]))), height - 1)
            if x1 < x0 or y1 < y0:
                continue
            p0, p1, p2 = screen
            denominator = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(denominator) <= 1e-12:
                continue
            yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            px, py = xx + 0.5, yy + 0.5
            b0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) / denominator
            b1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) / denominator
            b2 = 1.0 - b0 - b1
            inside = (b0 >= -1e-8) & (b1 >= -1e-8) & (b2 >= -1e-8)
            if not np.any(inside):
                continue
            reciprocal = b0 / tri[0, 2] + b1 / tri[1, 2] + b2 / tri[2, 2]
            depth = 1.0 / np.maximum(reciprocal, 1e-12)
            roi = zbuffer[y0:y1 + 1, x0:x1 + 1]
            roi[inside] = np.minimum(roi[inside], depth[inside])
    return zbuffer


def _mesh_edges(asset: ModelAsset) -> dict[tuple[int, int], list[int]]:
    adjacency: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(np.asarray(asset.triangles, dtype=np.int64)):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            adjacency.setdefault(tuple(sorted((int(a), int(b)))), []).append(face_index)
    return adjacency


def _parse_contour_measurement(value: Any) -> tuple[NDArray, NDArray, float] | None:
    parsed = _measurement(value, contour=True)
    if parsed is None:
        return None
    xy, normal, confidence = parsed
    assert normal is not None
    return xy, normal, confidence


def _select_contour_matches(asset: ModelAsset, vertices_H: NDArray, face_normals_H: NDArray,
                            Q: NDArray, t: NDArray, calibration: Calibration, frame: PoseFrame,
                            config: PoseSolverConfig, chains: Mapping[str, NDArray], d_face: float,
                            previous: Mapping[tuple[str, int], tuple[int, int]] | None = None,
                            observations: Mapping[str, Sequence[Any]] | None = None
                            ) -> tuple[list[_ContourMatch], int]:
    observations = frame.contours if observations is None else observations
    if not observations or not chains:
        return [], 0
    R_ch = head_rotation_to_camera(Q)
    vertices_C = transform_head_points(vertices_H, R_ch, t)
    normals_C = np.asarray(face_normals_H, dtype=np.float64) @ R_ch.T
    zbuffer = _raster_zbuffer(vertices_C, asset.triangles, calibration, frame.image_size, config.z_near)
    adjacency = _mesh_edges(asset)
    candidates: dict[str, list[_ContourCandidate]] = {}
    for chain, raw_edges in chains.items():
        edges = np.asarray(raw_edges, dtype=np.int64)
        found: list[_ContourCandidate] = []
        for edge_values in edges:
            a, b = int(edge_values[0]), int(edge_values[1])
            edge = tuple(sorted((a, b)))
            adjacent = adjacency.get(edge, [])
            if len(adjacent) == 1 and chain not in config.allow_open_boundary_chains:
                continue
            if len(adjacent) not in (1, 2):
                continue
            midpoint = 0.5 * (vertices_C[a] + vertices_C[b])
            view = -midpoint / max(float(np.linalg.norm(midpoint)), 1e-12)
            if len(adjacent) == 2:
                facing = [float(normals_C[index] @ view) for index in adjacent]
                if facing[0] * facing[1] > 0.0 and min(abs(facing[0]), abs(facing[1])) > config.contour_grazing_tolerance:
                    continue
            projection = project_camera_points(midpoint, calibration, config.z_near)
            if not bool(projection.valid):
                continue
            screen_mid = np.asarray(projection.pixels, dtype=np.float64)
            px, py = int(round(screen_mid[0])), int(round(screen_mid[1]))
            width, height = frame.image_size
            if not (0 <= px < width and 0 <= py < height):
                continue
            visible_depth = zbuffer[py, px]
            if not np.isfinite(visible_depth) or abs(float(midpoint[2]) - visible_depth) > max(
                    config.contour_z_tolerance_m, config.contour_z_tolerance_m * float(midpoint[2])):
                continue
            endpoints = project_camera_points(vertices_C[[a, b]], calibration, config.z_near)
            if not np.all(endpoints.valid):
                continue
            screen_a, screen_b = np.asarray(endpoints.pixels[0]), np.asarray(endpoints.pixels[1])
            tangent = screen_b - screen_a
            tangent_length = float(np.linalg.norm(tangent))
            if tangent_length <= 1e-8:
                continue
            found.append(_ContourCandidate(edge, screen_a, screen_b, screen_mid,
                                           tangent / tangent_length, float(midpoint[2])))
        candidates[chain] = found

    matches: list[_ContourMatch] = []
    switches = 0
    prev = previous or {}
    for chain, chain_observations in observations.items():
        if chain not in candidates:
            continue
        for point_index, raw in enumerate(chain_observations):
            parsed = _parse_contour_measurement(raw)
            if parsed is None:
                continue
            xy, normal, confidence = parsed
            if confidence <= 0.0:
                continue
            options: list[tuple[float, _ContourCandidate, float]] = []
            for candidate in candidates[chain]:
                if abs(float(normal @ candidate.tangent)) > config.contour_normal_compatibility:
                    continue
                segment = candidate.screen_b - candidate.screen_a
                length2 = float(segment @ segment)
                fraction = float(np.clip((xy - candidate.screen_a) @ segment / max(length2, 1e-12), 0.0, 1.0))
                nearest = candidate.screen_a + fraction * segment
                distance = float(np.linalg.norm(nearest - xy))
                if distance <= config.contour_max_distance_face_fraction * d_face:
                    options.append((distance, candidate, fraction))
            if not options:
                continue
            options.sort(key=lambda row: row[0])
            best = options[0]
            old_edge = prev.get((chain, point_index))
            chosen = best
            if old_edge is not None:
                stable = next((row for row in options if row[1].edge == old_edge), None)
                if stable is not None and stable[0] <= best[0] + config.contour_hysteresis_px:
                    chosen = stable
            distance, candidate, fraction = chosen
            if old_edge is not None and old_edge != candidate.edge:
                switches += 1
            matches.append(_ContourMatch(chain, point_index, candidate.edge, fraction, xy, normal, confidence))
    return matches, switches


def _contour_errors(asset: ModelAsset, theta: NDArray, psi: NDArray, beta: NDArray,
                    Q: NDArray, t: NDArray, matches: Sequence[_ContourMatch],
                    config: PoseSolverConfig, calibration: Calibration) -> tuple[NDArray, NDArray]:
    if not matches:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    rotations, offsets = _joint_rotations_and_offsets(asset, config, theta)
    mesh = articulate(asset, beta, psi, rotations, joint_offsets=offsets)
    R_ch = head_rotation_to_camera(Q)
    values, confidence = [], []
    for match in matches:
        a, b = match.edge
        point_H = (1.0 - match.edge_fraction) * mesh.vertices[a] + match.edge_fraction * mesh.vertices[b]
        camera = transform_head_points(point_H, R_ch, t)
        projected = project_camera_points(camera, calibration, config.z_near)
        if not bool(projected.valid):
            values.append(1e3)
        else:
            values.append(float(match.normal @ (projected.pixels - match.xy)))
        confidence.append(match.confidence)
    return np.asarray(values, dtype=np.float64), np.asarray(confidence, dtype=np.float64)


def _check_final_oral_geometry(asset: ModelAsset, beta: NDArray, theta: NDArray, psi: NDArray,
                               config: PoseSolverConfig, contact: LipContactFrame | None
                               ) -> tuple[dict[str, float], str, str | None]:
    if contact is None:
        return {}, "unchecked", None
    lip, teeth = contact.lip_triangles, contact.teeth_triangles
    if lip is None and teeth is None:
        return {"lip_collision_checked": 0.0, "lip_collision_valid": 0.0,
                "lip_collision_intersections": 0.0, "lip_triangle_inversions": 0.0}, \
               "unchecked", "oral collision unchecked: no explicit lip/teeth triangle geometry supplied"

    _, mesh = _articulated_points(asset, beta, psi, theta, config, ())
    triangle_sets = [tri for tri in (lip, teeth) if tri is not None]
    reports = []
    if lip is not None:
        reports.append(check_oral_mesh_collision(mesh.vertices, lip))
    if teeth is not None:
        reports.append(check_oral_mesh_collision(mesh.vertices, teeth))
    if lip is not None and teeth is not None:
        reports.append(check_oral_mesh_collision(mesh.vertices, lip, teeth))

    in_range = all(np.all(tri < len(mesh.vertices)) for tri in triangle_sets)
    inversions = 0
    if in_range:
        neutral = _model_neutral(asset, beta)
        for triangles in triangle_sets:
            reference = neutral[triangles]
            final = np.asarray(mesh.vertices, dtype=np.float64)[triangles]
            rest_normal = np.cross(reference[:, 1] - reference[:, 0],
                                   reference[:, 2] - reference[:, 0])
            posed_normal = np.cross(final[:, 1] - final[:, 0], final[:, 2] - final[:, 0])
            rest_area = np.linalg.norm(rest_normal, axis=1)
            posed_area = np.linalg.norm(posed_normal, axis=1)
            inversions += int(np.count_nonzero(
                (rest_area <= 1e-14) | (posed_area <= 1e-14)
                | (np.einsum("ij,ij->i", rest_normal, posed_normal) <= 0.0)))
    valid_inputs = all(report.valid for report in reports)
    intersection_count = sum(len(report.intersections) for report in reports)
    rejected = not valid_inputs or intersection_count > 0 or inversions > 0
    status = ("invalid" if not valid_inputs else "collision" if rejected else "clear")
    reason = None
    if not valid_inputs:
        reason = next((report.reason for report in reports if not report.valid), "invalid oral mesh")
    elif rejected:
        reason = "final oral mesh intersects or contains an inverted triangle"
    diagnostics = {
        "lip_collision_checked": 1.0,
        "lip_collision_valid": 0.0 if rejected else 1.0,
        "lip_collision_intersections": float(intersection_count),
        "lip_triangle_inversions": float(inversions),
    }
    return diagnostics, status, reason


def _prepare_lip_contact(asset: ModelAsset, beta: NDArray,
                         observation: LipContactFrame | None,
                         config: PoseSolverConfig) -> tuple[LipContactFrame | None, NDArray | None]:
    if observation is None:
        return None, None
    upper = np.asarray(observation.upper_vertex_indices, dtype=np.int64)
    lower = np.asarray(observation.lower_vertex_indices, dtype=np.int64)
    if np.any(upper >= len(asset.T_bar)) or np.any(lower >= len(asset.T_bar)):
        raise ValueError("lip contact pair references an invalid asset vertex")
    neutral = _model_neutral(asset, beta)
    direction = neutral[upper] - neutral[lower]
    norm = np.linalg.norm(direction, axis=1)
    valid = norm > 1e-12
    confidence = np.asarray(observation.confidence, dtype=np.float64) * valid
    if not np.any(confidence > 0.0):
        return None, None
    direction[valid] /= norm[valid, None]
    direction[~valid] = 0.0
    active = LipContactFrame(upper, lower, observation.upper_pixels, observation.lower_pixels,
                             confidence, observation.d_face_px)
    return active, direction


def _lip_contact_terms(asset: ModelAsset, beta: NDArray, theta: NDArray, psi: NDArray,
                       frame: PoseFrame, config: PoseSolverConfig,
                       gap_directions_H: NDArray | None) -> tuple[float, NDArray]:
    contact = frame.lip_contact
    if contact is None or gap_directions_H is None:
        return 0.0, np.empty(0, dtype=np.float64)
    _, mesh = _articulated_points(asset, beta, psi, theta, config, ())
    upper = np.asarray(contact.upper_vertex_indices, dtype=np.int64)
    lower = np.asarray(contact.lower_vertex_indices, dtype=np.int64)
    result = evaluate_lip_contact(
        mesh.vertices[upper], mesh.vertices[lower], contact.upper_pixels, contact.lower_pixels,
        gap_directions_H, contact.confidence, contact.d_face_px,
        tau0=config.lip_tau0, tau1=config.lip_tau1,
        contact_gap_m=config.lip_contact_gap_m,
        residual_scale_m=config.lip_residual_scale_m,
        lambda_seal=config.lambda_lip_seal,
        lambda_penetration=config.lambda_lip_penetration)
    active = result.valid
    total = float(np.sum(contact.confidence[active]))
    if total <= 0.0:
        return 0.0, np.empty(0, dtype=np.float64)
    weights = contact.confidence[active] / total
    seal_residual = (np.sqrt(config.lambda_lip_seal * weights * result.seal[active])
                     * (result.signed_gap_m[active] - config.lip_contact_gap_m)
                     / config.lip_residual_scale_m)
    penetration_residual = (np.sqrt(config.lambda_lip_penetration * weights)
                            * np.maximum(0.0, -result.signed_gap_m[active])
                            / config.lip_residual_scale_m)
    return result.loss, np.concatenate((seal_residual, penetration_residual))


def _articulation_objective(asset: ModelAsset, beta: NDArray, theta: NDArray, psi: NDArray,
                            Q: NDArray, t: NDArray, calibration: Calibration, d_face: float,
                            A: _Samples, matches: Sequence[_ContourMatch], config: PoseSolverConfig,
                            sigma: float, frame: PoseFrame,
                            lip_gap_directions_H: NDArray | None = None) -> float:
    points, _ = _articulated_points(asset, beta, psi, theta, config, A.names)
    pixels, valid, _ = _camera_projection(points, Q, t, calibration, config.z_near)
    valid &= A.confidence > 0.0
    errors = (pixels[valid] - A.xy[valid]) / d_face if np.any(valid) else np.empty((0, 2))
    loss, _ = _robust_terms(errors, A.confidence[valid], sigma)
    if not np.isfinite(loss):
        loss = 0.0 if not A.names else float("inf")
    contour, contour_conf = _contour_errors(asset, theta, psi, beta, Q, t, matches, config, calibration)
    contour_loss, _ = _robust_terms(contour / d_face, contour_conf, sigma)
    if not np.isfinite(contour_loss):
        contour_loss = 0.0 if not matches else float("inf")
    prior = config.lambda_TMJ * ((theta[1] / config.jaw_prior_std[1]) ** 2
                                  + (theta[2] / config.jaw_prior_std[2]) ** 2)
    standardized = np.asarray(psi, dtype=np.float64) / np.asarray(asset.expression_stddev, dtype=np.float64)
    prior += config.lambda_psi * float(standardized @ standardized)
    lip_loss, _ = _lip_contact_terms(asset, beta, theta, psi, frame, config, lip_gap_directions_H)
    return loss + config.lambda_contour * contour_loss + lip_loss + prior


def _fit_articulation(asset: ModelAsset, beta: NDArray, Q_lock: NDArray, t_lock: NDArray,
                      calibration: Calibration, frame: PoseFrame, A: _Samples,
                      theta0: NDArray, psi0: NDArray, d_face: float,
                      config: PoseSolverConfig, chains: Mapping[str, NDArray],
                      previous_edges: Mapping[tuple[str, int], tuple[int, int]],
                      lip_gap_directions_H: NDArray | None = None) -> tuple[NDArray, NDArray, dict[str, Any]]:
    if not A.names and not (frame.contours and chains) and frame.lip_contact is None:
        return theta0.copy(), psi0.copy(), {"articulation_fitted": False, "articulation_observable": False,
                                            "contour_matches": 0, "contour_switches": 0,
                                            "articulation_rank": 0, "contour_edges": {}}
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("articulation fitting requires scipy.optimize") from exc
    theta = theta0.copy()
    psi = psi0.copy()
    jaw_active = bool(config.jaw_model_qualified)
    std_psi = np.asarray(asset.expression_stddev, dtype=np.float64)
    active_count = (3 if jaw_active else 0) + std_psi.size
    if active_count == 0:
        return theta, psi, {"articulation_fitted": False, "articulation_observable": False,
                            "contour_matches": 0, "contour_switches": 0,
                            "articulation_rank": 0, "contour_edges": {},
                            "jaw_frozen_reason": "TMJ coefficients/bounds not asset-qualified"}
    jaw_lower, jaw_upper = (np.asarray(x, dtype=np.float64) for x in config.jaw_bounds)
    theta_initial, psi_initial = theta.copy(), psi.copy()
    total_matches, total_switches = 0, 0
    rank, condition, iterations = 0, float("inf"), 0
    accepted_any = False
    final_matches: list[_ContourMatch] = []
    active_previous = dict(previous_edges)
    for sigma in config.sigma_schedule:
        for _ in range(config.contour_outer_iterations):
            _, mesh = _articulated_points(asset, beta, psi, theta, config, ())
            matches, switches = _select_contour_matches(
                asset, mesh.vertices, mesh.face_normals, Q_lock, t_lock, calibration, frame,
                config, chains, d_face, active_previous)
            active_previous.update({(match.chain, match.point_index): match.edge for match in matches})
            total_matches = len(matches)
            total_switches += switches
            final_matches = matches
            points, _ = _articulated_points(asset, beta, psi, theta, config, A.names)
            pixels, valid, _ = _camera_projection(points, Q_lock, t_lock, calibration, config.z_near)
            valid &= A.confidence > 0.0
            if A.names and np.count_nonzero(valid) < 1:
                break
            errors = (pixels[valid] - A.xy[valid]) / d_face if np.any(valid) else np.empty((0, 2))
            _, landmark_weights = _robust_terms(errors, A.confidence[valid], sigma)
            contour, contour_conf = _contour_errors(asset, theta, psi, beta, Q_lock, t_lock,
                                                     matches, config, calibration)
            _, contour_weights = _robust_terms(contour / d_face, contour_conf, sigma)
            if (not A.names or not np.any(landmark_weights)) and not matches and frame.lip_contact is None:
                break
            x0 = np.concatenate((theta / np.asarray(config.jaw_prior_std) if jaw_active else np.empty(0),
                                 psi / np.maximum(std_psi, 1e-12)))
            lower = np.concatenate((jaw_lower / np.asarray(config.jaw_prior_std) if jaw_active else np.empty(0),
                                    np.full(std_psi.size, -config.max_expression_sigma)))
            upper = np.concatenate((jaw_upper / np.asarray(config.jaw_prior_std) if jaw_active else np.empty(0),
                                    np.full(std_psi.size, config.max_expression_sigma)))
            margin = 1e-6 * (upper - lower)
            x0 = np.minimum(np.maximum(x0, lower + margin), upper - margin)

            def unpack(x: NDArray) -> tuple[NDArray, NDArray]:
                offset = 0
                theta_candidate = theta.copy()
                if jaw_active:
                    theta_candidate = x[:3] * np.asarray(config.jaw_prior_std)
                    offset = 3
                psi_candidate = x[offset:] * std_psi
                return theta_candidate, psi_candidate

            def data_residual(x: NDArray) -> NDArray:
                theta_candidate, psi_candidate = unpack(x)
                point_candidate, _ = _articulated_points(asset, beta, psi_candidate, theta_candidate,
                                                         config, A.names)
                pixel_candidate, valid_candidate, _ = _camera_projection(
                    point_candidate, Q_lock, t_lock, calibration, config.z_near)
                if A.names:
                    if not np.all(valid_candidate[valid]):
                        return np.full(2 * int(np.count_nonzero(valid)) + len(matches), 1e3)
                    err = (pixel_candidate[valid] - A.xy[valid]) / d_face
                    landmark_res = (np.sqrt(landmark_weights[:, None]) * err).reshape(-1)
                else:
                    landmark_res = np.empty(0, dtype=np.float64)
                contour_value, _ = _contour_errors(asset, theta_candidate, psi_candidate, beta,
                                                    Q_lock, t_lock, matches, config, calibration)
                contour_res = np.sqrt(contour_weights) * (contour_value / d_face)
                _, lip_res = _lip_contact_terms(
                    asset, beta, theta_candidate, psi_candidate, frame, config, lip_gap_directions_H)
                return np.concatenate((landmark_res, math.sqrt(config.lambda_contour) * contour_res, lip_res))

            def residual(x: NDArray) -> NDArray:
                theta_candidate, psi_candidate = unpack(x)
                values = [data_residual(x)]
                if jaw_active and config.lambda_TMJ:
                    values.append(np.sqrt(config.lambda_TMJ) * np.array((
                        theta_candidate[1] / config.jaw_prior_std[1],
                        theta_candidate[2] / config.jaw_prior_std[2])))
                if psi_candidate.size and config.lambda_psi:
                    values.append(np.sqrt(config.lambda_psi) * (psi_candidate / std_psi))
                return np.concatenate(values)

            initial_cost = _articulation_objective(asset, beta, theta, psi, Q_lock, t_lock,
                                                    calibration, d_face, A, matches, config, sigma, frame,
                                                    lip_gap_directions_H)
            result = least_squares(residual, x0, bounds=(lower, upper), method="trf",
                                   max_nfev=32, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            iterations += int(result.nfev)
            data_size = data_residual(result.x).size
            data_jac = np.asarray(result.jac[:data_size], dtype=np.float64)
            rank, condition, _ = _scaled_jacobian_rank(data_jac, config.rank_relative_tolerance,
                                                        config.max_pose_condition)
            if rank < active_count or condition > config.max_pose_condition:
                return theta_initial, psi_initial, {
                    "articulation_fitted": False, "articulation_observable": False,
                    "contour_matches": total_matches, "contour_switches": total_switches,
                    "articulation_rank": rank, "articulation_condition": condition,
                    "articulation_function_evaluations": iterations,
                    "contour_edges": {(match.chain, match.point_index): match.edge for match in final_matches},
                    "jaw_frozen_reason": "articulation data Jacobian is rank-deficient or ill-conditioned",
                }
            candidate_theta, candidate_psi = unpack(result.x)
            # Project the trial onto the calibrated active set; projection is outside the residual.
            if jaw_active:
                candidate_theta = np.clip(candidate_theta, jaw_lower, jaw_upper)
            candidate_cost = _articulation_objective(asset, beta, candidate_theta, candidate_psi,
                                                       Q_lock, t_lock, calibration, d_face,
                                                       A, matches, config, sigma, frame, lip_gap_directions_H)
            if candidate_cost < initial_cost - 1e-12:
                theta, psi = candidate_theta, candidate_psi
                accepted_any = True
            else:
                break
            if np.linalg.norm(result.x - x0) < 1e-7:
                break
    observable = rank >= active_count and condition <= config.max_pose_condition
    return theta, psi, {"articulation_fitted": accepted_any, "articulation_observable": observable,
                        "contour_matches": total_matches, "contour_switches": total_switches,
                        "articulation_rank": rank, "articulation_condition": condition,
                        "articulation_function_evaluations": iterations,
                        "contour_edges": {(match.chain, match.point_index): match.edge for match in final_matches},
                        "jaw_model_qualified": config.jaw_model_qualified,
                        "jaw_slide_m_per_rad": list(config.jaw_slide_m_per_rad),
                        "jaw_limits_rad": [list(jaw_lower), list(jaw_upper)],
                        "jaw_calibration_note": "engineering approximation; asset and collision/closure validation required"}


def _temporal_prediction(frame: PoseFrame, prior: TrackState | None,
                         history: Sequence[TrackState], config: PoseSolverConfig) -> _TemporalPrediction | None:
    states = list(history)
    if prior is not None:
        if not any(s.track_id == prior.track_id and s.frame_id == prior.frame_id for s in states):
            states.append(prior)
    matching = [state for state in states if state.track_id == frame.track_id
                and state.status == "valid" and state.confidence >= config.minimum_track_confidence]
    if not matching:
        return None
    matching.sort(key=lambda state: (state.PTS, state.frame_id))
    latest = matching[-1]
    dt = frame.pts - latest.PTS
    if frame.cut or dt <= 0.0:
        return _TemporalPrediction(latest.Q.copy(), latest.t.copy(), 0.0, dt, latest, True,
                                   "cut_or_nonpositive_dt_reset")
    if dt > config.max_blind_gap_s:
        return _TemporalPrediction(latest.Q.copy(), latest.t.copy(), 0.0, dt, latest, True,
                                   "blind_gap_exceeded")
    Q_pred, t_pred = latest.Q.copy(), latest.t.copy()
    previous = matching[-2] if len(matching) >= 2 else None
    if previous is not None:
        dt_previous = latest.PTS - previous.PTS
        relative = so3_log(previous.Q.T @ latest.Q)
        angle = float(np.linalg.norm(relative))
        if dt_previous > 0.0 and angle < math.pi - 1e-6:
            omega = relative / dt_previous
            step = dt * omega
            step_norm = float(np.linalg.norm(step))
            if step_norm > config.max_temporal_rotation_rad:
                step *= config.max_temporal_rotation_rad / step_norm
            Q_pred = latest.Q @ so3_exp(step)
            velocity = (latest.t - previous.t) / dt_previous
            speed = float(np.linalg.norm(velocity))
            if speed > config.max_translation_speed_m_s:
                velocity *= config.max_translation_speed_m_s / speed
            translation_step = dt * velocity
            distance = float(np.linalg.norm(translation_step))
            if distance > config.max_translation_predict_m:
                translation_step *= config.max_translation_predict_m / distance
            t_pred = latest.t + translation_step
        elif angle >= math.pi - 1e-6:
            return _TemporalPrediction(latest.Q.copy(), latest.t.copy(), 0.0, dt, latest, True,
                                       "relative_rotation_near_pi_reset")
    confidence = float(latest.confidence * math.exp(-dt / config.tau_lost_s))
    if confidence < config.minimum_track_confidence:
        return _TemporalPrediction(latest.Q.copy(), latest.t.copy(), confidence, dt, latest, True,
                                   "temporal_prediction_below_confidence_gate")
    return _TemporalPrediction(Q_pred, t_pred, confidence, dt, latest, False, None)


def _fallback_state(asset: ModelAsset, identity: IdentityState, frame: PoseFrame,
                    prior: TrackState | None, temporal: _TemporalPrediction | None,
                    status: str, reason: str, visibility: NDArray | None = None) -> tuple[TrackState, Diagnostics]:
    if temporal is not None and not temporal.expired_same_track:
        Q, t = temporal.Q, temporal.t
        confidence = temporal.confidence
        state_status = "pass_through" if confidence >= 1e-3 else "lost"
    elif prior is not None and prior.track_id == frame.track_id:
        Q, t = prior.Q, prior.t
        confidence = 0.0
        state_status = "lost"
    else:
        Q, t = np.eye(3), np.zeros(3)
        confidence = 0.0
        state_status = "lost"
    beta = np.asarray(identity.beta, dtype=np.float64)
    psi = np.zeros(asset.E.shape[1], dtype=np.float64)
    jaw_components = np.zeros(3, dtype=np.float64)
    if prior is not None and prior.track_id == frame.track_id:
        if prior.psi.shape == psi.shape:
            psi = np.asarray(prior.psi, dtype=np.float64).copy()
        jaw_components = (np.asarray(prior.jaw_components, dtype=np.float64).copy()
                          if prior.jaw_components is not None else np.array((prior.jaw, 0.0, 0.0)))
    visibility = np.zeros(3, dtype=np.float64) if visibility is None else visibility
    state = _make_track_state(asset, identity, frame, prior, Q, t, jaw_components, psi,
                              np.eye(6) * 1e6, visibility, confidence, state_status)
    diagnostics = Diagnostics(
        status=status, reason=reason,
        residuals={"valid_rigid_count": 0.0, "normalized_reprojection_median": 0.0,
                   "pose_condition": 1e12, "pose_confidence": float(confidence),
                   "temporal_dt_s": float(temporal.dt) if temporal is not None and np.isfinite(temporal.dt) else 0.0},
        rank=0, coverage=0.0, timings_s={}, provider="numpy-cpu", memory_bytes={},
        dtype="float64", device="cpu")
    return state, diagnostics


def _make_track_state(asset: ModelAsset, identity: IdentityState, frame: PoseFrame,
                      prior: TrackState | None, Q: NDArray, t: NDArray,
                      theta: NDArray, psi: NDArray, covariance: NDArray,
                      visibility: NDArray, confidence: float, status: str) -> TrackState:
    same_track = prior is not None and prior.track_id == frame.track_id
    gaze = np.asarray(prior.gaze, dtype=np.float64).copy() if same_track else np.zeros(2, dtype=np.float64)
    light = np.asarray(prior.light, dtype=np.float64).copy() if same_track else np.zeros(9, dtype=np.float64)
    pivot = np.asarray(prior.pivot_H, dtype=np.float64).copy() if same_track else np.zeros(3, dtype=np.float64)
    return TrackState(
        track_id=frame.track_id, frame_id=frame.frame_id, PTS=frame.pts,
        Q=np.asarray(Q, dtype=np.float64), t=np.asarray(t, dtype=np.float64), pivot_H=pivot,
        beta_tgt=np.asarray(identity.beta, dtype=np.float64).copy(), jaw=float(theta[0]),
        psi=np.asarray(psi, dtype=np.float64), gaze=gaze, light=light,
        covariance=np.asarray(covariance, dtype=np.float64), visibility=np.asarray(visibility, dtype=np.float64),
        confidence=float(np.clip(confidence, 0.0, 1.0)), status=status,
        jaw_components=np.asarray(theta, dtype=np.float64).copy())


class PoseSolver:
    """Two-solve target solver: rigid Q,t first, then articulation with that pose locked."""

    def __init__(self, config: PoseSolverConfig) -> None:
        self.config = config
        self._contour_edges: dict[tuple[str, str, int], tuple[int, int]] = {}
        self._rigid_contour_edges: dict[tuple[str, str, int], tuple[int, int]] = {}
        self._asset_certificates: dict[str, dict[str, float]] = {}
        self._lock = threading.RLock()

    def solve(self, asset: ModelAsset, target_identity: IdentityState,
              calibration: Calibration, frame: PoseFrame,
              prior: TrackState | None = None,
              history: Sequence[TrackState] = ()) -> tuple[TrackState, Diagnostics]:
        started = time.perf_counter()
        beta = _validate_target_identity(asset, target_identity)
        if asset.model_units != "m":
            raise ValueError("metric pose fitting requires ModelAsset.model_units='m'")
        if frame.image_size != calibration.image_size:
            raise ValueError("PoseFrame image_size must match the calibrated image coordinates")
        if set(frame.rigid_contours) - set(self.config.rigid_contour_edge_chains):
            raise ValueError("rigid contour observations require an explicitly mapped rigid edge chain")
        with self._lock:
            rigid_certificate = self._asset_certificates.get(target_identity.asset_hash)
            if rigid_certificate is None:
                analyze_topology(asset)
                rigid_certificate = _rigid_certification(asset, self.config)
                for name in (*self.config.rigid_anchor_names, *self.config.articulated_landmark_names):
                    mapping = asset.landmark_maps.get(name)
                    if mapping is None or mapping.face_indices.size != 1:
                        raise ValueError(f"configured landmark {name!r} needs one validated named barycentric map")
                _validate_contour_chains(asset, self.config)
                _validate_contour_chains(asset, self.config, self.config.rigid_contour_edge_chains)
                rigid_certificate.update(_validate_rigid_contour_mobility(asset, self.config))
                self._asset_certificates[target_identity.asset_hash] = rigid_certificate
        if prior is not None:
            if prior.beta_tgt.shape != beta.shape or not np.allclose(prior.beta_tgt, beta, rtol=0.0, atol=1e-7):
                raise ValueError("TrackState beta_tgt differs from the verified target IdentityState beta")
        temporal = _temporal_prediction(frame, prior, history, self.config)
        neutral_result = articulate(asset, beta, np.zeros(asset.E.shape[1]),
                                    np.tile(np.eye(3), (asset.parents.size, 1, 1)))
        rigid_samples = _collect_samples(asset, neutral_result.vertices, self.config.rigid_anchor_names,
                                         frame.landmarks, self.config)
        articulated_samples = _collect_samples(asset, neutral_result.vertices,
                                               self.config.articulated_landmark_names,
                                               frame.landmarks, self.config)
        if (rigid_samples.points_H.shape[0] < self.config.minimum_rigid_points
                or float(np.sum(rigid_samples.confidence)) < self.config.minimum_confidence_sum):
            return _fallback_state(asset, target_identity, frame, prior, temporal, "degraded",
                                   "insufficient confidence-weighted rigid anchors; articulated observations cannot move Q,t")
        if temporal is not None and temporal.expired_same_track and (
                frame.identity_association_confidence < self.config.reacquisition_confidence):
            return _fallback_state(asset, target_identity, frame, prior, temporal, "lost",
                                   "same-track reacquisition lacks reliable identity association")
        pnp_info: dict[str, Any] = {}
        pnp_pose: tuple[NDArray, NDArray] | None = None
        pnp_inliers: NDArray | None = None
        try:
            Qpnp, tpnp, pnp_inliers, pnp_info = _pnp_initialize(
                rigid_samples.points_H, rigid_samples.xy, rigid_samples.confidence,
                calibration, self.config, temporal)
            pnp_pose = Qpnp, tpnp
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            pnp_info = {"pnp_failure": str(exc)}
        if pnp_pose is not None:
            Q0, t0 = pnp_pose
        elif temporal is not None and not temporal.expired_same_track:
            Q0, t0 = temporal.Q.copy(), temporal.t.copy()
        else:
            return _fallback_state(asset, target_identity, frame, prior, temporal, "degraded",
                                   pnp_info.get("pnp_failure", "no rigid pose initializer passed PnP gates"))
        d_face = frame.d_face_px or _frontal_face_width(asset, beta, t0, calibration, self.config.z_near)
        if not np.isfinite(d_face) or d_face <= 1.0:
            return _fallback_state(asset, target_identity, frame, prior, temporal, "degraded",
                                   "could not establish a positive frontal-equivalent face scale")
        fit_confidence = rigid_samples.confidence.copy()
        if pnp_inliers is not None:
            fit_confidence *= pnp_inliers.astype(np.float64)
        with self._lock:
            if frame.cut:
                for cache in (self._rigid_contour_edges, self._contour_edges):
                    for key in [key for key in cache if key[0] == frame.track_id]:
                        cache.pop(key, None)
            previous_rigid_edges = {
                (chain, point): edge for (track, chain, point), edge in self._rigid_contour_edges.items()
                if track == frame.track_id}
        rigid_matches: list[_ContourMatch] = []
        rigid_switches = 0
        fit = None
        fit_Q, fit_t = Q0, t0
        outer_iterations = (self.config.contour_outer_iterations
                            if frame.rigid_contours and self.config.rigid_contour_edge_chains else 1)
        for _ in range(outer_iterations):
            rigid_matches, switches = _select_contour_matches(
                asset, neutral_result.vertices, neutral_result.face_normals, fit_Q, fit_t,
                calibration, frame, self.config, self.config.rigid_contour_edge_chains,
                d_face, previous_rigid_edges, observations=frame.rigid_contours)
            rigid_switches += switches
            candidate_fit = _fit_rigid_pose(
                rigid_samples.points_H, rigid_samples.xy, fit_confidence,
                fit_Q, fit_t, calibration, self.config, d_face, temporal,
                neutral_result.vertices, rigid_matches)
            fit = candidate_fit
            if not candidate_fit.valid or not rigid_matches:
                break
            selected_edges = {(match.chain, match.point_index): match.edge for match in rigid_matches}
            fit_Q, fit_t = candidate_fit.Q, candidate_fit.t
            if selected_edges == previous_rigid_edges:
                break
            previous_rigid_edges = selected_edges
        assert fit is not None
        if not fit.valid:
            return _fallback_state(asset, target_identity, frame, prior, temporal, "degraded",
                                   fit.reason or "rigid-only pose fit failed observability gate")
        with self._lock:
            for chain, observations in frame.rigid_contours.items():
                for point_index in range(len(observations)):
                    self._rigid_contour_edges.pop((frame.track_id, chain, point_index), None)
            for match in rigid_matches:
                self._rigid_contour_edges[(frame.track_id, match.chain, match.point_index)] = match.edge
        # Stage A pose lock: Stage B receives immutable copies and has no pose variables.
        Q_lock, t_lock = fit.Q.copy(), fit.t.copy()
        theta0 = (np.asarray(prior.jaw_components, dtype=np.float64).copy()
                  if prior is not None and prior.track_id == frame.track_id and prior.jaw_components is not None
                  else np.array((prior.jaw, 0.0, 0.0), dtype=np.float64) if prior is not None and prior.track_id == frame.track_id
                  else np.zeros(3, dtype=np.float64))
        lower, upper = (np.asarray(x, dtype=np.float64) for x in self.config.jaw_bounds)
        theta0 = np.clip(theta0, lower, upper)
        psi0 = (np.asarray(prior.psi, dtype=np.float64).copy()
                if prior is not None and prior.track_id == frame.track_id and prior.psi.shape == (asset.E.shape[1],)
                else np.zeros(asset.E.shape[1], dtype=np.float64))
        with self._lock:
            previous_edges = {(chain, point): edge for (track, chain, point), edge in self._contour_edges.items()
                              if track == frame.track_id}
            stage_b_frame = frame
            lip_gap_directions_H = None
            if frame.lip_contact is not None:
                stage_b_contact, lip_gap_directions_H = _prepare_lip_contact(
                    asset, beta, frame.lip_contact, self.config)
                stage_b_frame = replace(frame, lip_contact=stage_b_contact)
            theta, psi, articulation_info = _fit_articulation(
                asset, beta, Q_lock, t_lock, calibration, stage_b_frame, articulated_samples,
                theta0, psi0, d_face, self.config, self.config.contour_edge_chains,
                previous_edges, lip_gap_directions_H)
            for chain, observations in frame.contours.items():
                for point_index in range(len(observations)):
                    self._contour_edges.pop((frame.track_id, chain, point_index), None)
            for (chain, point_index), edge in articulation_info.get("contour_edges", {}).items():
                self._contour_edges[(frame.track_id, chain, point_index)] = edge
        theta = np.clip(theta, lower, upper)
        psi = np.clip(psi, -self.config.max_expression_sigma * np.asarray(asset.expression_stddev),
                      self.config.max_expression_sigma * np.asarray(asset.expression_stddev))
        collision_diagnostics, collision_status, collision_reason = (
            _check_final_oral_geometry(asset, beta, theta, psi, self.config, frame.lip_contact)
            if frame.lip_contact is not None else ({}, "unchecked", None))
        if collision_status in ("invalid", "collision"):
            # Stage B candidates are discarded atomically; theta0/psi0 are the previous valid state or neutral.
            theta = theta0.copy()
            psi = psi0.copy()
        # Stage B is forbidden to alter the rigid pose or target shape.
        if not np.array_equal(Q_lock, fit.Q) or not np.array_equal(t_lock, fit.t):
            raise RuntimeError("pose lock invariant was violated")
        visibility = np.array((
            float(rigid_samples.points_H.shape[0]) / max(len(self.config.rigid_anchor_names), 1),
            float(articulated_samples.points_H.shape[0]) / max(len(self.config.articulated_landmark_names), 1)
                if self.config.articulated_landmark_names else 0.0,
            float(len(rigid_matches) + articulation_info.get("contour_matches", 0)) /
                max(sum(len(v) for v in frame.rigid_contours.values())
                    + sum(len(v) for v in frame.contours.values()), 1)), dtype=np.float64)
        target_shape_qualified = target_identity.fit_metadata.get("target_shape_status") != "uncertain_model_prior"
        status = ("valid" if calibration.metric_quality == "calibrated" and target_shape_qualified
                  else "degraded")
        if collision_status != "unchecked":
            status = "degraded" if collision_status in ("invalid", "collision") else status
        elif frame.lip_contact is not None and frame.lip_contact.confidence.sum() > 0.0:
            status = "degraded"
        confidence = fit.confidence
        if temporal is not None and temporal.confidence > 0.0:
            confidence = min(1.0, 0.5 * confidence + 0.5 * temporal.confidence)
        if status != "valid":
            confidence *= 0.5
        state = _make_track_state(asset, target_identity, frame, prior, Q_lock, t_lock,
                                  theta, psi, fit.covariance, visibility, confidence, status)
        elapsed = time.perf_counter() - started
        reason = (collision_reason if collision_reason is not None else
                  None if status == "valid" else
                  "target beta or camera scale/intrinsics are uncertain")
        diagnostics = Diagnostics(
            status=status, reason=reason,
            residuals={
                "normalized_reprojection_median": float(fit.median_error),
                "rigid_confidence_mean": float(np.mean(rigid_samples.confidence)),
                "target_shape_qualified": float(target_shape_qualified),
                "target_beta_uncertainty_max": float(np.max(target_identity.beta_uncertainty))
                    if target_identity.beta_uncertainty is not None and target_identity.beta_uncertainty.size else 0.0,
                "rigid_valid_count": float(rigid_samples.points_H.shape[0]),
                "rigid_inlier_count": float(fit.inlier_count),
                "rigid_excluded_count": float(rigid_samples.excluded),
                "pose_condition": float(min(fit.condition, 1e12)),
                "temporal_dt_s": float(temporal.dt) if temporal is not None and temporal.dt > 0.0 else 0.0,
                "temporal_confidence": float(temporal.confidence) if temporal is not None else 0.0,
                "pnp_inlier_count": float(pnp_info.get("pnp_inliers", 0)),
                "pnp_geometry_rank": float(pnp_info.get("pnp_rank", 0)),
                "pnp_planar": float(bool(pnp_info.get("pnp_planar", False))),
                "rigid_lm_iterations": float(fit.lm_iterations),
                "rigid_lm_rejected_trials": float(fit.lm_rejected_trials),
                "rigid_contour_matches": float(len(rigid_matches)),
                "rigid_contour_switches": float(rigid_switches),
                "jaw_theta_x_rad": float(theta[0]),
                "jaw_theta_y_rad": float(theta[1]),
                "jaw_theta_z_rad": float(theta[2]),
                "contour_matches": float(articulation_info.get("contour_matches", 0)),
                "contour_switches": float(articulation_info.get("contour_switches", 0)),
                "articulation_rank": float(articulation_info.get("articulation_rank", 0)),
                "articulation_fitted": float(bool(articulation_info.get("articulation_fitted", False))),
                "articulation_observable": float(bool(articulation_info.get("articulation_observable", False))),
                "articulation_condition": float(min(articulation_info.get("articulation_condition", 1e12), 1e12)),
                "rigid_articulated_skin_weight": rigid_certificate["max_articulated_skin_weight"],
                **collision_diagnostics,
            },
            rank=fit.rank, coverage=float(np.mean(visibility)),
            timings_s={"pose_solve": float(elapsed)}, provider="numpy-cpu",
            memory_bytes={"rigid_points": int(rigid_samples.points_H.nbytes),
                          "articulated_points": int(articulated_samples.points_H.nbytes)},
            dtype="float64", device="cpu")
        return state, diagnostics


def _validate_contour_chains(asset: ModelAsset, config: PoseSolverConfig,
                             chains: Mapping[str, NDArray] | None = None) -> None:
    adjacency = _mesh_edges(asset)
    for chain, value in (config.contour_edge_chains if chains is None else chains).items():
        edges = np.asarray(value)
        if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu" or edges.shape[0] == 0:
            raise ValueError(f"contour chain {chain!r} must be non-empty integer geometry edges [E,2]")
        if np.any(edges < 0) or np.any(edges >= asset.T_bar.shape[0]):
            raise ValueError(f"contour chain {chain!r} references invalid geometry vertices")
        for row in edges:
            edge = tuple(sorted(map(int, row)))
            adjacent = adjacency.get(edge, [])
            if len(adjacent) == 1 and chain not in config.allow_open_boundary_chains:
                raise ValueError(f"open contour edge {edge} requires explicit compatible-boundary qualification")
            if len(adjacent) not in (1, 2):
                raise ValueError(f"contour edge {edge} is not a manifold mesh edge")


def _validate_rigid_contour_mobility(asset: ModelAsset, config: PoseSolverConfig) -> dict[str, float]:
    edges = config.rigid_contour_edge_chains
    if not edges:
        return {"rigid_contour_skin_weight": 0.0, "rigid_contour_expression_bound_m": 0.0,
                "rigid_contour_pose_corrective_bound_m": 0.0}
    adjacency = _mesh_edges(asset)
    triangles = np.asarray(asset.triangles, dtype=np.int64)
    rigid_face_vertices: set[int] = set()
    for chain_edges in edges.values():
        for edge_values in np.asarray(chain_edges, dtype=np.int64):
            edge = tuple(sorted(map(int, edge_values)))
            for face_index in adjacency[edge]:
                rigid_face_vertices.update(map(int, triangles[face_index]))
    vertices = np.asarray(sorted(rigid_face_vertices), dtype=np.int64)
    root, _ = _asset_root_order(asset)
    moving = [joint for joint in range(asset.parents.size) if joint != root]
    weights = np.asarray(asset.weights, dtype=np.float64)[vertices]
    influence = float(np.max(np.sum(weights[:, moving], axis=1))) if moving else 0.0
    expression = np.asarray(asset.E, dtype=np.float64).reshape((asset.T_bar.shape[0], 3, -1))
    expr_std = np.asarray(asset.expression_stddev, dtype=np.float64)
    if expr_std.size:
        expr_bound = config.max_expression_sigma * np.linalg.norm(
            np.sum(np.abs(expression[vertices]) * expr_std[None, None, :], axis=2), axis=1)
        expression_bound = float(np.max(expr_bound))
    else:
        expression_bound = 0.0
    corrective_bound = 0.0
    if asset.P is not None and moving:
        corrective = np.asarray(asset.P, dtype=np.float64).reshape(
            (asset.T_bar.shape[0], 3, 9 * (asset.parents.size - 1)))
        nonroot = [joint for joint in range(asset.parents.size) if joint != root]
        for joint in moving:
            block = nonroot.index(joint)
            local = corrective[vertices, :, 9 * block:9 * (block + 1)]
            upper = (max(float(np.linalg.norm(config.jaw_bounds[0])),
                         float(np.linalg.norm(config.jaw_bounds[1])))
                     if joint == config.jaw_joint_index else 0.25)
            corrective_bound = max(
                corrective_bound,
                float(np.max(np.linalg.norm(local, ord=2, axis=(1, 2))
                             * 2.0 * math.sqrt(2.0) * math.sin(upper * 0.5))))
    if influence > config.rigid_skinning_tolerance:
        raise ValueError(f"rigid contour chain has articulated skinning influence {influence:.3g}")
    if max(expression_bound, corrective_bound) > config.rigid_displacement_tolerance_m:
        raise ValueError("rigid contour chain moves under configured expression or pose correctives")
    return {"rigid_contour_skin_weight": influence,
            "rigid_contour_expression_bound_m": expression_bound,
            "rigid_contour_pose_corrective_bound_m": corrective_bound}


__all__ = [
    "ContourObservation",
    "LandmarkObservation",
    "LipContactFrame",
    "PoseFrame",
    "PoseSolver",
    "PoseSolverConfig",
]
