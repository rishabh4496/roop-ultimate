"""Stage 4 CPU eye kinematics reference.

The solver consumes explicit eye geometry and observations. It is isolated from
runtime routes; synthetic/caller-supplied geometry is not production-qualified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from .contracts import Calibration
from .kinematics import so3_exp
from .projection import head_rotation_to_camera, project_camera_points


@dataclass(frozen=True, slots=True)
class EyeRig:
    """Explicit two-eye geometry in one aligned canonical head frame.

    ``local_primary_frames[e]`` has columns ``x_e, y_e, z0_e``. Socket
    positions and eye anchors are supplied by the caller after any required
    asset morph/neck transforms. Eye radii and pupil offsets are metric priors.
    """

    socket_centers: NDArray
    local_primary_frames: NDArray
    eye_radii: NDArray = field(default_factory=lambda: np.full(2, 0.012, dtype=np.float32))
    pupil_offsets: NDArray = field(default_factory=lambda: np.full(2, 0.010, dtype=np.float32))
    source_socket_centers: NDArray | None = None
    vertices_H: NDArray | None = None
    lid_vertex_indices: tuple[NDArray, NDArray] | None = None
    lid_triangles: tuple[NDArray, NDArray] | None = None
    corneal_radii: NDArray | None = None

    def __post_init__(self) -> None:
        centers = _float_array("socket_centers", self.socket_centers, (2, 3))
        frames = _float_array("local_primary_frames", self.local_primary_frames, (2, 3, 3))
        radii = _float_array("eye_radii", self.eye_radii, (2,))
        offsets = _float_array("pupil_offsets", self.pupil_offsets, (2,))
        corneal = None if self.corneal_radii is None else _float_array(
            "corneal_radii", self.corneal_radii, (2, 3)
        )
        sources = None if self.source_socket_centers is None else _float_array(
            "source_socket_centers", self.source_socket_centers, (2, 3)
        )
        if np.any(radii <= 0.0) or np.any(offsets <= 0.0):
            raise ValueError("eye_radii and pupil_offsets must be positive")
        if corneal is not None and np.any(corneal <= 0.0):
            raise ValueError("corneal_radii must be positive local ellipsoid semi-axes")
        for frame in frames:
            if (not np.allclose(frame.T @ frame, np.eye(3), atol=2e-4)
                    or not np.isclose(np.linalg.det(frame), 1.0, atol=2e-4)):
                raise ValueError("local_primary_frames must be right-handed proper rotations")
        vertices = None if self.vertices_H is None else np.asarray(self.vertices_H, dtype=np.float64)
        if vertices is not None and (vertices.ndim != 2 or vertices.shape[1] != 3
                                     or not np.isfinite(vertices).all()):
            raise ValueError("vertices_H must be finite [N,3]")
        lid_indices = self.lid_vertex_indices
        lid_triangles = self.lid_triangles
        if (lid_indices is None) != (lid_triangles is None):
            raise ValueError("lid_vertex_indices and lid_triangles must be supplied together")
        if lid_indices is not None:
            if vertices is None or len(lid_indices) != 2 or len(lid_triangles) != 2:
                raise ValueError("eyelid collision geometry requires vertices and two eye mappings")
            frozen_indices = []
            frozen_triangles = []
            for indices, triangles in zip(lid_indices, lid_triangles):
                idx = np.asarray(indices)
                tri = np.asarray(triangles)
                if (idx.ndim != 1 or idx.dtype.kind not in "iu" or np.any(idx < 0)
                        or np.any(idx >= len(vertices)) or tri.ndim != 2 or tri.shape[1] != 3
                        or tri.dtype.kind not in "iu" or np.any(tri < 0) or np.any(tri >= len(vertices))):
                    raise ValueError("invalid eyelid vertex indices or triangles")
                frozen_indices.append(_freeze(idx.copy()))
                frozen_triangles.append(_freeze(tri.copy()))
            object.__setattr__(self, "lid_vertex_indices", tuple(frozen_indices))
            object.__setattr__(self, "lid_triangles", tuple(frozen_triangles))
        for name, value in (("socket_centers", centers), ("local_primary_frames", frames),
                            ("eye_radii", radii), ("pupil_offsets", offsets),
                            ("source_socket_centers", sources), ("vertices_H", vertices),
                            ("corneal_radii", corneal)):
            if value is not None:
                object.__setattr__(self, name, _freeze(value))


@dataclass(frozen=True, slots=True)
class GazeObservations:
    """Per-eye pupil pixels and confidence; hidden pupils may be nonfinite."""

    pupil_xy: NDArray
    confidence: NDArray
    visibility: NDArray = field(default_factory=lambda: np.ones(2, dtype=np.float32))

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pupil_xy, dtype=np.float64)
        confidence = _float_array("confidence", self.confidence, (2,))
        visibility = _float_array("visibility", self.visibility, (2,))
        if pixels.shape != (2, 2):
            raise ValueError("pupil_xy must have shape [2,2]")
        if (np.any((confidence < 0.0) | (confidence > 1.0))
                or np.any((visibility < 0.0) | (visibility > 1.0))):
            raise ValueError("confidence and visibility must be in [0,1]")
        if np.any(~np.isfinite(pixels[visibility > 0.0])):
            raise ValueError("visible pupil observations must be finite")
        object.__setattr__(self, "pupil_xy", _freeze(pixels.copy()))
        object.__setattr__(self, "confidence", _freeze(confidence))
        object.__setattr__(self, "visibility", _freeze(visibility))

    @property
    def weights(self) -> NDArray:
        return self.confidence * self.visibility


@dataclass(frozen=True, slots=True)
class EyeKinematicsConfig:
    z_near: float = 0.05
    robust_sigma_face_fraction: float = 0.01
    minimum_observation_confidence: float = 0.05
    minimum_fixation_confidence: float = 0.2
    minimum_fixation_angle_rad: float = 1e-3
    maximum_alpha_rad: float = 0.50
    maximum_phi_rad: float = 0.65
    gamma_max_rad: float = 0.30
    gamma_prior_rad: float = 0.0
    unknown_gaze_decay: float = 0.95
    lambda_coplanar: float = 0.05
    lambda_divergence: float = 1.0
    lambda_gamma_max: float = 0.2
    lambda_vertical: float = 0.1
    lambda_gamma_prior: float = 0.02
    max_fixation_gap_m: float = 0.005
    clearance_m: float = 0.0007
    max_iterations: int = 30
    damping: float = 1e-5
    finite_difference_step: float = 1e-4
    rank_relative_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        values = np.asarray((
            self.z_near, self.robust_sigma_face_fraction, self.minimum_observation_confidence,
            self.minimum_fixation_confidence, self.minimum_fixation_angle_rad,
            self.maximum_alpha_rad, self.maximum_phi_rad, self.gamma_max_rad,
            self.gamma_prior_rad, self.unknown_gaze_decay,
            self.lambda_coplanar, self.lambda_divergence,
            self.lambda_gamma_max, self.lambda_vertical, self.lambda_gamma_prior,
            self.max_fixation_gap_m, self.clearance_m, self.damping,
            self.finite_difference_step, self.rank_relative_tolerance,
        ), dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("eye solver config must be finite")
        if min(self.z_near, self.robust_sigma_face_fraction, self.maximum_alpha_rad,
               self.maximum_phi_rad, self.max_fixation_gap_m, self.clearance_m, self.damping,
               self.finite_difference_step) <= 0.0:
            raise ValueError("eye solver scales and bounds must be positive")
        if not (0 <= self.minimum_observation_confidence <= 1
                and 0 <= self.minimum_fixation_confidence <= 1):
            raise ValueError("confidence thresholds must be in [0,1]")
        if self.gamma_max_rad <= 0 or self.max_iterations < 1 or self.rank_relative_tolerance <= 0:
            raise ValueError("invalid eye solver bounds or rank threshold")
        if not 0.0 <= self.unknown_gaze_decay <= 1.0:
            raise ValueError("unknown_gaze_decay must be in [0,1]")
        if min(self.lambda_coplanar, self.lambda_divergence, self.lambda_gamma_max,
               self.lambda_vertical, self.lambda_gamma_prior) < 0:
            raise ValueError("gaze prior weights cannot be negative")


@dataclass(frozen=True, slots=True)
class EyeKinematicsResult:
    rotations: NDArray
    pupil_camera: NDArray
    reprojections: NDArray
    residuals_px: NDArray
    robust_loss: float
    convergence_error_rad: float | None
    fixation_point_camera: NDArray | None
    confidence: float
    status: str
    fixation_status: str
    diagnostics: Mapping[str, object]
    corrected_vertices_H: NDArray | None = None
    clearance_valid: tuple[bool, bool] | None = None


def _freeze(array: NDArray) -> NDArray:
    array.setflags(write=False)
    return array


def _float_array(name: str, value: object, shape: tuple[int, ...]) -> NDArray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array.copy()


def _wrap_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _eye_state(frame: NDArray, angles: NDArray) -> tuple[NDArray, NDArray]:
    alpha, phi = angles
    axis = alpha * frame[:, 0] + phi * frame[:, 1]
    rotation = so3_exp(axis)
    direction = rotation @ frame[:, 2]
    return rotation, direction


def _common_frame(frames: NDArray, baseline: NDArray) -> NDArray:
    x_axis = baseline / np.linalg.norm(baseline)
    z_candidate = frames[0, :, 2] + frames[1, :, 2]
    z_axis = z_candidate - np.dot(z_candidate, x_axis) * x_axis
    norm = np.linalg.norm(z_axis)
    if norm <= 1e-8:
        raise ValueError("primary axes cannot define a binocular frame with the socket baseline")
    z_axis /= norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _observed_loss(residuals: NDArray, weights: NDArray, active: NDArray,
                   d_face_px: float, sigma: float) -> float:
    if not np.any(active):
        return 0.0
    normalized = residuals[active] / d_face_px
    norms2 = np.sum(normalized * normalized, axis=1)
    losses = norms2 / (norms2 + sigma * sigma)
    return float(np.average(losses, weights=weights[active]))


def _closest_approach(
    origins: NDArray, directions: NDArray, confidence: float, config: EyeKinematicsConfig
) -> tuple[float | None, float | None, NDArray | None, str, float]:
    d0, d1 = directions
    if (not np.isfinite(origins).all() or not np.isfinite(directions).all()
            or np.linalg.norm(d0) <= 0.0 or np.linalg.norm(d1) <= 0.0):
        return None, None, None, "unknown", float("inf")
    d0 = d0 / np.linalg.norm(d0)
    d1 = d1 / np.linalg.norm(d1)
    cross_norm = np.linalg.norm(np.cross(d0, d1))
    a = float(np.clip(np.dot(d0, d1), -1.0, 1.0))
    theta = float(np.arctan2(cross_norm, a))
    D = 1.0 - a * a
    if D <= config.minimum_fixation_angle_rad ** 2:
        if confidence < config.minimum_fixation_confidence:
            return None, None, None, "low_confidence", theta
        status = "near_parallel_distant_or_indeterminate" if a > 0.0 else "divergent_or_backward"
        return None, None, None, status, theta

    w = origins[0] - origins[1]
    s = (a * float(np.dot(d1, w)) - float(np.dot(d0, w))) / D
    t = (float(np.dot(d1, w)) - a * float(np.dot(d0, w))) / D
    if not np.isfinite((s, t)).all():
        return None, None, None, "unknown", theta
    if s < 0.0 or t < 0.0:
        return None, None, None, "divergent_or_backward", theta
    p0 = origins[0] + s * d0
    p1 = origins[1] + t * d1
    if p0[2] <= config.z_near or p1[2] <= config.z_near:
        return None, None, None, "non_forward_rays", theta
    if confidence < config.minimum_fixation_confidence:
        return None, None, None, "low_confidence", theta
    gap = float(np.linalg.norm(p0 - p1))
    if gap > config.max_fixation_gap_m:
        return None, gap, None, "skew_rays", theta
    return 0.5 * (s + t), gap, 0.5 * (p0 + p1), "valid", theta


def solve_binocular_gaze(
    rig: EyeRig,
    observations: GazeObservations,
    calibration: Calibration,
    Q: object,
    t: object,
    d_face_px: float,
    *,
    eta: float = 0.0,
    config: EyeKinematicsConfig | None = None,
    previous: EyeKinematicsResult | None = None,
) -> EyeKinematicsResult:
    """Fit pupil reprojection and binocular direction priors on the CPU.

    ``eta`` blends explicit source socket centers into target centers, with
    ``eta`` limited to [0,.25]. No missing mesh geometry is synthesized.
    """
    if not isinstance(rig, EyeRig) or not isinstance(observations, GazeObservations):
        raise TypeError("rig and observations must be EyeRig and GazeObservations")
    if not isinstance(calibration, Calibration):
        raise TypeError("calibration must be a validated Calibration")
    cfg = config or EyeKinematicsConfig()
    if previous is not None and not isinstance(previous, EyeKinematicsResult):
        raise TypeError("previous must be an EyeKinematicsResult or None")
    rotation_q = _float_array("Q", Q, (3, 3))
    if (not np.allclose(rotation_q.T @ rotation_q, np.eye(3), atol=2e-4)
            or not np.isclose(np.linalg.det(rotation_q), 1.0, atol=2e-4)):
        raise ValueError("Q must be a proper rotation")
    translation = _float_array("t", t, (3,))
    face_scale = float(d_face_px)
    blend = float(eta)
    if not np.isfinite(face_scale) or face_scale <= 0:
        raise ValueError("d_face_px must be finite and positive")
    if not np.isfinite(blend) or not 0.0 <= blend <= 0.25:
        raise ValueError("eta must be in [0,.25]")
    if blend and rig.source_socket_centers is None:
        raise ValueError("nonzero eta requires explicit source_socket_centers")
    centers = rig.socket_centers.copy()
    if rig.source_socket_centers is not None:
        centers = (1.0 - blend) * centers + blend * rig.source_socket_centers
    baseline = centers[0] - centers[1]
    ipd = float(np.linalg.norm(baseline))
    if not np.isfinite(ipd) or ipd <= 1e-8:
        raise ValueError("socket baseline/IPD must be finite and positive")
    weights = observations.weights.astype(np.float64)
    active = (weights > 0.0) & (weights >= cfg.minimum_observation_confidence)
    confidence = float(np.mean(weights[active])) if np.any(active) else 0.0
    R_ch = head_rotation_to_camera(rotation_q)
    identity = np.broadcast_to(np.eye(3), (2, 3, 3)).copy()
    nan3 = np.full((2, 3), np.nan)
    nan2 = np.full((2, 2), np.nan)
    if not np.any(active):
        prior_angles = np.zeros((2, 2), dtype=np.float64)
        prior_used = False
        if previous is not None and (
                previous.status in {"solved", "degraded_one_eye"}
                or previous.diagnostics.get("prior_used")):
            previous_angles = np.asarray(
                previous.diagnostics.get("per_eye_angles_rad"), dtype=np.float64
            )
            if previous_angles.shape != (2, 2) or not np.isfinite(previous_angles).all():
                raise ValueError("previous result lacks finite per_eye_angles_rad")
            prior_angles = previous_angles * cfg.unknown_gaze_decay
            prior_used = True
        prior_rotations = identity.copy()
        prior_pupils = nan3.copy()
        for eye in range(2):
            prior_rotations[eye], direction = _eye_state(
                rig.local_primary_frames[eye], prior_angles[eye]
            )
            pupil_h = centers[eye] + rig.pupil_offsets[eye] * direction
            prior_pupils[eye] = R_ch @ pupil_h + translation
        missing_status = ("requires_two_observed_eyes"
                          if not np.any(observations.visibility > 0.0) else "low_confidence")
        return EyeKinematicsResult(
            prior_rotations, prior_pupils, nan2, nan2.copy(), 0.0, None, None,
            0.0, "unknown", missing_status,
            {"reason": "both_eyes_hidden_or_low_confidence", "inferred_eyes": (),
             "dtype": "float64", "device": "cpu", "ipd_m": ipd,
             "per_eye_angles_rad": tuple(tuple(float(x) for x in row) for row in prior_angles),
             "prior_used": prior_used, "prior_decay": cfg.unknown_gaze_decay,
             "fixation_status": missing_status},
        )


    binocular = _common_frame(rig.local_primary_frames, baseline)
    angles = np.zeros((2, 2), dtype=np.float64)
    sigma = cfg.robust_sigma_face_fraction
    rank_by_eye = [0, 0]
    eps = cfg.finite_difference_step

    def evaluate(values: NDArray, include_priors: bool = True) -> tuple[float, NDArray, NDArray, NDArray, NDArray, NDArray]:
        rotations = np.empty((2, 3, 3), dtype=np.float64)
        directions = np.empty((2, 3), dtype=np.float64)
        pupils = np.empty((2, 3), dtype=np.float64)
        pixels = np.full((2, 2), np.nan, dtype=np.float64)
        residuals = np.full((2, 2), np.nan, dtype=np.float64)
        valid = True
        for eye in range(2):
            rotations[eye], directions[eye] = _eye_state(rig.local_primary_frames[eye], values[eye])
            pupil_h = centers[eye] + rig.pupil_offsets[eye] * directions[eye]
            pupils[eye] = R_ch @ pupil_h + translation
            projection = project_camera_points(pupils[eye][None, :], calibration, cfg.z_near)
            if active[eye]:
                if not projection.valid[0]:
                    valid = False
                    break
                pixels[eye] = projection.pixels[0]
                residuals[eye] = pixels[eye] - observations.pupil_xy[eye]
                if not np.isfinite(residuals[eye]).all():
                    valid = False
                    break
        if not valid:
            return float("inf"), rotations, directions, pupils, pixels, residuals
        loss = _observed_loss(residuals, weights, active, face_scale, sigma)
        if include_priors:
            dirs_b = directions @ binocular
            dirs_b /= np.linalg.norm(dirs_b, axis=1, keepdims=True)
            horizontal = np.arctan2(dirs_b[:, 0], dirs_b[:, 2])
            elevation = np.arctan2(dirs_b[:, 1], np.hypot(dirs_b[:, 0], dirs_b[:, 2]))
            gamma = _wrap_pi(float(horizontal[1] - horizontal[0]))
            coplanar = float(np.dot(baseline / ipd, np.cross(directions[0], directions[1])))
            mean_confidence = float(np.mean(weights[active]))
            prior_scale = max(0.0, 1.0 - mean_confidence)
            loss += prior_scale * cfg.lambda_coplanar * coplanar * coplanar
            loss += prior_scale * cfg.lambda_divergence * max(0.0, -gamma) ** 2
            loss += prior_scale * cfg.lambda_gamma_max * max(0.0, gamma - cfg.gamma_max_rad) ** 2
            loss += prior_scale * cfg.lambda_vertical * float(elevation[0] - elevation[1]) ** 2
            loss += prior_scale * cfg.lambda_gamma_prior * (gamma - cfg.gamma_prior_rad) ** 2
            if np.count_nonzero(active) == 1:
                hidden = 1 - int(np.flatnonzero(active)[0])
                visible = 1 - hidden
                loss += 0.05 * float(np.sum((values[hidden] - values[visible]) ** 2))
        return float(loss), rotations, directions, pupils, pixels, residuals

    def prior_residuals(values: NDArray) -> NDArray:
        directions = np.stack([
            _eye_state(rig.local_primary_frames[e], values[e])[1] for e in range(2)
        ])
        dirs_b = directions @ binocular
        dirs_b /= np.linalg.norm(dirs_b, axis=1, keepdims=True)
        horizontal = np.arctan2(dirs_b[:, 0], dirs_b[:, 2])
        elevation = np.arctan2(dirs_b[:, 1], np.hypot(dirs_b[:, 0], dirs_b[:, 2]))
        gamma = _wrap_pi(float(horizontal[1] - horizontal[0]))
        mean_confidence = float(np.mean(weights[active]))
        prior_scale = max(0.0, 1.0 - mean_confidence)
        terms = [
            np.sqrt(prior_scale * cfg.lambda_coplanar)
            * float(np.dot(baseline / ipd, np.cross(directions[0], directions[1]))),
            np.sqrt(prior_scale * cfg.lambda_divergence) * max(0.0, -gamma),
            np.sqrt(prior_scale * cfg.lambda_gamma_max) * max(0.0, gamma - cfg.gamma_max_rad),
            np.sqrt(prior_scale * cfg.lambda_vertical) * float(elevation[0] - elevation[1]),
            np.sqrt(prior_scale * cfg.lambda_gamma_prior) * (gamma - cfg.gamma_prior_rad),
        ]
        if np.count_nonzero(active) == 1:
            visible = int(np.flatnonzero(active)[0])
            hidden = 1 - visible
            terms.extend(np.sqrt(0.05) * (values[hidden] - values[visible]))
        return np.asarray(terms, dtype=np.float64)

    # Robust IRLS/Gauss-Newton in pupil reprojection space avoids the flat,
    # nearly singular curvature of a saturated scalar robust loss at bad starts.
    previous_loss = evaluate(angles)[0]
    active_weight_sum = float(np.sum(weights[active]))
    for _ in range(cfg.max_iterations):
        base_eval = evaluate(angles)
        previous_loss = base_eval[0]
        if not np.isfinite(previous_loss):
            break
        flat = angles.reshape(4)
        H = np.zeros((4, 4), dtype=np.float64)
        g = np.zeros(4, dtype=np.float64)
        for eye in np.flatnonzero(active):
            residual = base_eval[5][eye] / face_scale
            norm2 = float(np.dot(residual, residual))
            robust_weight = (weights[eye] * sigma * sigma
                             / ((norm2 + sigma * sigma) ** 2 * active_weight_sum))
            jacobian = np.zeros((2, 4), dtype=np.float64)
            for axis in range(2):
                shifted = angles.copy()
                shifted[eye, axis] += eps
                pred = evaluate(shifted)[4][eye]
                jacobian[:, 2 * eye + axis] = (
                    pred - base_eval[4][eye]
                ) / (eps * face_scale)
            H += robust_weight * (jacobian.T @ jacobian)
            g += robust_weight * (jacobian.T @ residual)

        priors = prior_residuals(angles)
        prior_jacobian = np.empty((priors.size, 4), dtype=np.float64)
        for axis in range(4):
            shifted = angles.copy().reshape(4)
            shifted[axis] += eps
            prior_jacobian[:, axis] = (prior_residuals(shifted.reshape(2, 2)) - priors) / eps
        H += prior_jacobian.T @ prior_jacobian
        g += prior_jacobian.T @ priors
        diagonal = np.maximum(np.diag(H), 1e-10)
        H += np.diag(cfg.damping * diagonal + 1e-10)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(step).all():
            break
        accepted = False
        accepted_step_norm = 0.0
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate = (flat + scale * step).reshape((2, 2))
            candidate[0, 0] = np.clip(candidate[0, 0], -cfg.maximum_alpha_rad, cfg.maximum_alpha_rad)
            candidate[1, 0] = np.clip(candidate[1, 0], -cfg.maximum_alpha_rad, cfg.maximum_alpha_rad)
            candidate[:, 1] = np.clip(candidate[:, 1], -cfg.maximum_phi_rad, cfg.maximum_phi_rad)
            candidate_loss = evaluate(candidate)[0]
            if np.isfinite(candidate_loss) and candidate_loss < previous_loss:
                angles = candidate
                accepted = True
                accepted_step_norm = float(np.linalg.norm(scale * step))
                break
        if not accepted or accepted_step_norm < 1e-7:
            break

    loss, eye_rotations, directions_h, pupils, predicted, residuals = evaluate(angles)
    if not np.isfinite(loss) or not np.isfinite(predicted[active]).all():
        return EyeKinematicsResult(
            identity, nan3, nan2, nan2.copy(), float("inf"), None, None, 0.0,
            "invalid", "unknown",
            {"reason": "pupil_projection_or_solver_failure", "dtype": "float64",
             "device": "cpu", "ipd_m": ipd, "rank_by_eye": tuple(rank_by_eye),
             "inferred_eyes": (), "fixation_status": "unknown"},
        )
    for eye in np.flatnonzero(active):
        J = np.empty((2, 2))
        for axis in range(2):
            shifted = angles.copy(); shifted[eye, axis] += eps
            pred = evaluate(shifted)[4][eye]
            J[:, axis] = (pred - predicted[eye]) / eps
        singular = np.linalg.svd(J, compute_uv=False)
        rank_by_eye[eye] = int(np.count_nonzero(singular > (singular[0] * cfg.rank_relative_tolerance if singular.size else 0)))
    valid_indices = [int(i) for i in np.flatnonzero(active) if rank_by_eye[i] == 2]
    if not valid_indices:
        status = "invalid"
        confidence = 0.0
    elif len(valid_indices) == 1:
        status = "degraded_one_eye"
    else:
        status = "solved"
    inferred = tuple(i for i in range(2) if i not in valid_indices)
    if len(valid_indices) == 1:
        observed_eye = valid_indices[0]
        hidden_eye = 1 - observed_eye
        angles[hidden_eye] = angles[observed_eye]
        eye_rotations[hidden_eye], directions_h[hidden_eye] = _eye_state(
            rig.local_primary_frames[hidden_eye], angles[hidden_eye]
        )
    eye_origins = R_ch @ centers.T
    eye_origins = eye_origins.T + translation
    directions_c = directions_h @ R_ch.T
    if len(valid_indices) == 2:
        fixation_depth, fixation_gap, fixation, fixation_status, theta_sep = _closest_approach(
            eye_origins, directions_c, confidence, cfg
        )
    else:
        fixation_depth, fixation_gap, fixation, fixation_status, theta_sep = (
            None, None, None, "requires_two_observed_eyes", None)

    clearance_valid: tuple[bool, bool] | None = None
    corrected_vertices = None
    clearance_reason: list[str | None] = [None, None]
    if rig.vertices_H is not None and rig.lid_vertex_indices is not None:
        from .eye_clearance import solve_eye_clearance
        original_vertices = np.asarray(rig.vertices_H, dtype=np.float64)
        corrected_vertices = original_vertices.copy()
        states = []
        for eye in range(2):
            # Full eye-local-to-head orientation, including the asset's primary frame.
            eye_frame = eye_rotations[eye] @ rig.local_primary_frames[eye]
            clearance = solve_eye_clearance(
                corrected_vertices, centers[eye], eye_frame,
                rig.lid_vertex_indices[eye], rig.lid_triangles[eye], rig.eye_radii[eye],
                clearance_m=cfg.clearance_m,
                corneal_radii=None if rig.corneal_radii is None else rig.corneal_radii[eye],
            )
            states.append(bool(clearance.valid))
            clearance_reason[eye] = clearance.reason
            if clearance.valid:
                corrected_vertices = np.asarray(clearance.vertices_H, dtype=np.float64).copy()
        clearance_valid = tuple(states)
        if not all(clearance_valid):
            corrected_vertices = original_vertices.copy()

    dirs_b = directions_h @ binocular
    dirs_b /= np.linalg.norm(dirs_b, axis=1, keepdims=True)
    h = np.arctan2(dirs_b[:, 0], dirs_b[:, 2])
    elevation = np.arctan2(dirs_b[:, 1], np.hypot(dirs_b[:, 0], dirs_b[:, 2]))
    gamma = _wrap_pi(float(h[1] - h[0]))
    coplanar = float(np.dot(baseline / ipd, np.cross(directions_h[0], directions_h[1])))
    diagnostics: dict[str, object] = {
        "reason": "rank_deficient_observation" if status == "invalid" else None,
        "dtype": "float64", "device": "cpu", "ipd_m": ipd,
        "eta": blend, "rank_by_eye": tuple(rank_by_eye),
        "per_eye_angles_rad": tuple(tuple(float(x) for x in row) for row in angles),
        "gamma_rad": gamma, "elevation_left_rad": float(elevation[0]),
        "elevation_right_rad": float(elevation[1]), "theta_sep_rad": theta_sep,
        "coplanarity_error": coplanar, "inferred_eyes": inferred,
        "fixation_status": fixation_status, "fixation_gap_m": fixation_gap,
        "fixation_depth_m": fixation_depth, "robust_loss": loss,
        "clearance_reason": tuple(clearance_reason),
        "convergence_objective": "direction_based_no_parallel_ray_distance",
    }
    out_pixels = predicted.copy()
    out_residuals = residuals.copy()
    if status == "invalid":
        out_pixels[:] = np.nan; out_residuals[:] = np.nan
    return EyeKinematicsResult(
        eye_rotations, pupils, out_pixels, out_residuals, loss,
        theta_sep, fixation, confidence, status, fixation_status, diagnostics,
        corrected_vertices, clearance_valid,
    )
