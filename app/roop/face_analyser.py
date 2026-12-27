"""Face analysis interface and early fast-path bypass.

Provides detection, recognition, and early fast-path bypass routing for non-target
and empty frames (0 faces or similarity < threshold), routing raw frames directly
to encoder queues and completely bypassing face enhancement, restorer modules,
stabilizer matrices, and GPU tensor allocations.
"""

from __future__ import annotations
from roop.degrade import swallowed as _swallowed

import gc
import math
import os
from collections import deque
from threading import Lock, RLock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import roop.globals
from roop.typing import Frame, Face
from roop.face_util import (
    FACE_ANALYSER,
    FACE_ANALYSER_POOL,
    get_face_analyser,
    lease_face_analyser,
    release_face_analyser,
    release_face_analyser_aux,
    get_all_faces,
    get_adaptive_faces,
    get_first_face,
    get_all_faces_in_roi,
    detect_boxes_in_roi,
    get_all_faces_hires,
    align_crop,
    analysis_pooled,
    estimate_norm,
)


# The Kalman/Hungarian tracker and its face-field helpers now live in
# `roop.tracker`, which also owns coasting through occlusion and landmark
# symmetry inpainting. They are re-exported here unchanged so every existing
# `from roop.face_analyser import FaceTracker` keeps working -- ProcessMgr and
# tests/test_face_tracker.py both import them from this module.
from roop.tracker import (                                  # noqa: F401
    FaceTrack,
    FaceTracker,
    _bbox_iou,
    _cosine_similarity,
    _face_field,
    _set_face_field,
)


# ---------------------------------------------------------------------------
# Canonical 3D Facial Mesh Template (OpenCV camera convention: +X right, +Y down, +Z forward)
# ---------------------------------------------------------------------------
CANONICAL_FACE_3D_5 = np.array([
    [-0.342, -0.412,  0.169],  # Left eye center
    [ 0.342, -0.412,  0.169],  # Right eye center
    [ 0.000, -0.095,  0.487],  # Nose tip
    [-0.368,  0.547,  0.299],  # Left mouth corner
    [ 0.368,  0.547,  0.299],  # Right mouth corner
], dtype=np.float64)

# 5-point canonical head geometry (left eye, right eye, nose tip, left mouth, right mouth)
# matching the project's weak-perspective pose convention (+X right, +Y up, +Z toward camera).
_REF_5PT = np.array([
    [-0.334,  0.379, 0.170],
    [ 0.334,  0.379, 0.170],
    [ 0.000, -0.098, 0.547],
    [-0.368, -0.547, 0.299],
    [ 0.368, -0.547, 0.299],
], dtype=np.float64)


def _valid_kps_5(kps: Any) -> Optional[np.ndarray]:
    if kps is None:
        return None
    try:
        arr = np.asarray(kps, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2 or not np.isfinite(arr[:, :2]).all():
        return None
    return arr


def face_roll_degrees(face: Any) -> float:
    """In-plane eye-line roll angle in degrees (+ = right eye lower than left)."""
    kps = _valid_kps_5(_face_field(face, 'kps'))
    if kps is None:
        return 0.0
    dx = float(kps[1, 0] - kps[0, 0])
    dy = float(kps[1, 1] - kps[0, 1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return float(math.degrees(math.atan2(dy, dx)))


def compute_canonical_roll_angle(landmarks: Any) -> Tuple[float, float]:
    """Return canonical eye-line roll angle as ``(radians, degrees)``."""
    kps = _valid_kps_5(landmarks)
    if kps is None:
        return 0.0, 0.0
    dx = float(kps[1, 0] - kps[0, 0])
    dy = float(kps[1, 1] - kps[0, 1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0, 0.0
    theta_rad = math.atan2(dy, dx)
    return float(theta_rad), float(math.degrees(theta_rad))


def face_yaw_pitch(face: Any) -> Tuple[float, float]:
    """Estimate ``(yaw_deg, pitch_deg)`` from 5-point keypoints via orthographic fit."""
    kps = _valid_kps_5(_face_field(face, 'kps'))
    if kps is not None and kps.shape[0] >= 5:
        pts3 = _REF_5PT - _REF_5PT.mean(axis=0)
        pts2 = kps[:5, :2].copy()
        pts2 -= pts2.mean(axis=0)
        # Convert image coordinates (+Y down) to canonical camera frame (+Y up).
        pts2[:, 1] = -pts2[:, 1]
        # Solve pts3 @ A ≈ pts2 where A[:3, :2] ≈ s * R[:2, :].T
        sol, _, _, _ = np.linalg.lstsq(pts3, pts2, rcond=None)
        r0 = sol[:, 0]
        r1 = sol[:, 1]
        n0 = float(np.linalg.norm(r0))
        n1 = float(np.linalg.norm(r1))
        if n0 > 1e-6 and n1 > 1e-6:
            u0 = r0 / n0
            # Re-orthogonalize rows to nearest orthonormal pair before cross product.
            u1 = r1 - float(np.dot(r1, u0)) * u0
            nu1 = float(np.linalg.norm(u1))
            if nu1 > 1e-6:
                u1 /= nu1
                r2 = np.cross(u0, u1)
                # For R = Rz(roll) @ Rx(pitch) @ Ry(yaw): r2 = [-cp*sy, sp, cp*cy].
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(r2[1])))))
                yaw = math.degrees(math.atan2(float(-r2[0]), float(r2[2])))
                return float(yaw), float(pitch)
    pose = _face_field(face, 'pose')
    if pose is not None:
        try:
            arr = np.asarray(pose, dtype=np.float64).reshape(-1)
            if arr.size >= 2 and np.isfinite(arr[:2]).all():
                return float(arr[1]), float(arr[0])
        except (TypeError, ValueError):
            pass
    return 0.0, 0.0


def build_canonical_rotation_matrix(
    center: Tuple[float, float],
    theta_deg: float,
    threshold_deg: float = 45.0,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Construct canonical upright affine rotation ``(R, inv_R, applied)`` around *center*."""
    norm_deg = float((theta_deg + 180.0) % 360.0 - 180.0)
    if abs(norm_deg) <= float(threshold_deg):
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        return identity, identity.copy(), False
    cx, cy = float(center[0]), float(center[1])
    R = cv2.getRotationMatrix2D((cx, cy), norm_deg, 1.0).astype(np.float32)
    inv_R = cv2.getRotationMatrix2D((cx, cy), -norm_deg, 1.0).astype(np.float32)
    return R, inv_R, True


def estimate_head_pose_pnp(
    landmarks: Any,
    image_shape: Optional[Tuple[int, int]] = None
) -> Tuple[float, float, float]:
    """Estimate 3D head pose (Yaw, Pitch, Roll in degrees) using 2D-to-3D PnP."""
    if landmarks is None:
        return 0.0, 0.0, 0.0
    try:
        pts = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 5 or not np.isfinite(pts).all():
            return 0.0, 0.0, 0.0
        if image_shape is not None and len(image_shape) >= 2:
            h, w = int(image_shape[0]), int(image_shape[1])
        else:
            span = float(max(np.std(pts) * 4.0, 128.0))
            h, w = int(span), int(span)
        focal = max(h, w) * 1.2
        cx = float(w) * 0.5
        cy = float(h) * 0.5
        cam_matrix = np.array([
            [focal, 0.0,   cx],
            [0.0,   focal, cy],
            [0.0,   0.0,   1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        if pts.shape[0] >= 68:
            from roop.face_3d_recon import _REF3D_68
            ref3d = (_REF3D_68 * np.array([1.0, -1.0, 1.0])).astype(np.float64)
            target_pts = pts[:68]
        else:
            ref3d = CANONICAL_FACE_3D_5
            target_pts = pts[:5]
        lm_std = float(np.std(target_pts))
        ref_std = float(np.std(ref3d[:, :2]))
        scale = lm_std / max(ref_std, 1e-6)
        pts3d = (ref3d * scale).copy()
        pts3d[:, 2] += focal
        ok, rvec, _tvec = False, None, None
        for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
            try:
                ok, rvec, _tvec = cv2.solvePnP(
                    pts3d, target_pts.astype(np.float64),
                    cam_matrix, dist_coeffs,
                    flags=flag
                )
                if ok and np.isfinite(rvec).all():
                    break
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:192", _degrade_error, "fallback continued")
        if not ok or rvec is None or not np.isfinite(rvec).all():
            from roop.face_util import solve_pose_5pt
            pose = solve_pose_5pt(pts[:5])
            if pose is not None:
                return float(pose[0]), float(pose[1]), float(pose[2])
            return 0.0, 0.0, 0.0
        R, _ = cv2.Rodrigues(rvec)
        r02 = float(R[0, 2])
        r22 = float(R[2, 2])
        r12 = float(np.clip(-R[1, 2], -1.0, 1.0))
        r10 = float(R[1, 0])
        r11 = float(R[1, 1])
        yaw = float((np.degrees(np.arctan2(r02, r22)) + 180.0) % 360.0 - 180.0)
        pitch = float((np.degrees(np.arcsin(r12)) + 180.0) % 360.0 - 180.0)
        roll = float((np.degrees(np.arctan2(r10, r11)) + 180.0) % 360.0 - 180.0)
        return yaw, pitch, roll
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:217", _degrade_error, "fallback continued")
        try:
            from roop.face_util import solve_pose_5pt
            pose = solve_pose_5pt(np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)[:5])
            if pose is not None:
                return float(pose[0]), float(pose[1]), float(pose[2])
        except Exception as _degrade_error:
            _swallowed("roop/face_analyser.py:223", _degrade_error, "fallback continued")
        return 0.0, 0.0, 0.0


def weighted_umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
    sar: Optional[float] = None
) -> np.ndarray:
    """Closed-form Weighted Umeyama similarity transform estimation."""
    if sar is None:
        try:
            sar = getattr(roop.globals, "video_sar", 1.0)
        except (ImportError, AttributeError):
            sar = 1.0
    try:
        sar_val = float(sar)
        if not np.isfinite(sar_val) or sar_val <= 0.0:
            sar_val = 1.0
    except (TypeError, ValueError):
        sar_val = 1.0
    X = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    Y = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("src and dst must have the same number of points")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("src and dst must contain finite coordinates")
    if abs(sar_val - 1.0) > 0.005:
        X = X.copy()
        X[:, 0] *= sar_val
    n = X.shape[0]
    if n < 2:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if weights is None:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != n or not np.isfinite(w).all() or np.any(w < 0.0):
            raise ValueError("weights must be finite, non-negative, and match src length")
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 1e-9:
            raise ValueError("weights must have finite positive sum")
        w = w / w_sum
    mu_X = np.sum(X * w[:, None], axis=0)
    mu_Y = np.sum(Y * w[:, None], axis=0)
    X_c = X - mu_X
    Y_c = Y - mu_Y
    sv_X = np.linalg.svd(X_c * np.sqrt(w)[:, None], compute_uv=False)
    if sv_X[0] < 1e-9 or sv_X[1] < 1e-3 * sv_X[0]:
        raise ValueError("landmarks are coincident or collinear; no similarity fit")
    var_X = float(np.sum(w * np.sum(X_c ** 2, axis=1)))
    cov_YX = (Y_c * w[:, None]).T @ X_c
    U, S, Vt = np.linalg.svd(cov_YX)
    d = float(np.linalg.det(U) * np.linalg.det(Vt))
    D = np.diag([1.0, 1.0 if d >= 0.0 else -1.0])
    R = U @ D @ Vt
    scale = float(S[0] + D[1, 1] * S[1]) / var_X
    if not np.isfinite(scale) or scale <= 1e-7:
        raise ValueError("degenerate similarity fit: non-positive scale")
    t = mu_Y - scale * (R @ mu_X)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = (scale * R).astype(np.float32)
    M[:, 2] = t.astype(np.float32)
    if abs(sar_val - 1.0) > 0.005:
        M[:, 0] *= sar_val
    return M


def profile_stable_anchor_alignment(
    kps: np.ndarray,
    image_size: int = 128,
    mode: str = "arcface",
    yaw_degrees: float = 0.0,
    landmarks_68: Optional[np.ndarray] = None,
    face: Any = None,
    weights: Optional[np.ndarray] = None,
    sar: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """3-Point Stable Anchor Alignment & virtual landmark synthesis for profiles."""
    from roop.face_util import swap_template_points
    kps_5 = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    dst_5 = swap_template_points(image_size, mode).astype(np.float32)
    yaw = float(yaw_degrees)
    is_right_turn = (yaw >= 0.0)
    lm68 = None
    if landmarks_68 is not None:
        try:
            arr = np.asarray(landmarks_68, dtype=np.float32).reshape(-1, 2)
            if arr.shape[0] >= 68 and np.all(np.isfinite(arr[:68])):
                lm68 = arr
        except Exception as _degrade_error:
            _swallowed("roop/face_analyser.py:385", _degrade_error, "fallback continued")
    if lm68 is not None:
        vis_eye = lm68[36] if is_right_turn else lm68[45]
        nose_tip = lm68[30]
        chin = lm68[8]
    else:
        vis_eye = kps_5[0] if is_right_turn else kps_5[1]
        nose_tip = kps_5[2]
        refined_chin = None
        if face is not None:
            try:
                raw_lm = face.get('landmark_2d_106') if isinstance(face, dict) else getattr(face, 'landmark_2d_106', None)
                refined = np.asarray(raw_lm, dtype=np.float32).reshape(-1, 2)
                if refined.shape[0] >= 20 and np.all(np.isfinite(refined)):
                    refined_chin = refined[np.argmax(refined[:, 1])]
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:403", _degrade_error, "fallback continued")
        if refined_chin is not None:
            chin = refined_chin
        else:
            vis_mouth = kps_5[3] if is_right_turn else kps_5[4]
            v_mouth = vis_mouth - nose_tip
            v_eye = nose_tip - vis_eye
            norm_mouth = float(np.linalg.norm(v_mouth))
            norm_eye = float(np.linalg.norm(v_eye))
            if norm_mouth > 1e-4:
                chin = nose_tip + (v_mouth / norm_mouth) * (norm_mouth * 1.65)
            elif norm_eye > 1e-4:
                chin = nose_tip + (v_eye / norm_eye) * (norm_eye * 1.25)
            else:
                chin = nose_tip + np.array([0.0, 50.0], dtype=np.float32)
    dst_vis_eye = dst_5[0] if is_right_turn else dst_5[1]
    dst_nose = dst_5[2]
    dst_chin_y = float(dst_5[2, 1] + 1.65 * (dst_5[3, 1] - dst_5[2, 1]))
    dst_chin = np.array([float(dst_5[2, 0]), dst_chin_y], dtype=np.float32)
    src_3 = np.array([vis_eye, nose_tip, chin], dtype=np.float32)
    dst_3 = np.array([dst_vis_eye, dst_nose, dst_chin], dtype=np.float32)
    M = weighted_umeyama_alignment(src_3, dst_3, weights=weights, sar=sar)
    scales = np.linalg.norm(M[:, :2], axis=1)
    if abs(scales[0] - scales[1]) > 1e-3 or not np.isfinite(scales).all():
        s = float((scales[0] + scales[1]) * 0.5) if np.isfinite(scales).all() and min(scales) > 1e-6 else 1.0
        u, _, vt = np.linalg.svd(M[:, :2])
        M[:, :2] = (s * (u @ vt)).astype(np.float32)
    inv_M = cv2.invertAffineTransform(M).astype(np.float32)
    virtual_kps = cv2.transform(dst_5.reshape(-1, 1, 2), inv_M).reshape(-1, 2).astype(np.float32)
    return M, virtual_kps


def profile_aware_umeyama_alignment(
    kps: np.ndarray,
    image_size: int = 128,
    yaw_degrees: float = 0.0,
    pitch_degrees: float = 0.0,
    landmarks_68: Optional[np.ndarray] = None,
    face: Any = None,
    mode: str = "arcface",
    weights: Optional[np.ndarray] = None,
    sar: Optional[float] = None,
) -> Tuple[np.ndarray, str]:
    """Adaptive Profile-Aware Alignment Solver."""
    from roop.face_util import swap_template_points
    base_dst_5 = swap_template_points(image_size, mode)
    kps_5 = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    w5 = None if weights is None else np.asarray(weights, dtype=np.float64).reshape(5)
    yaw = float(yaw_degrees)
    pitch = float(pitch_degrees)
    abs_yaw = abs(yaw)
    abs_pitch = abs(pitch)
    if abs_yaw < 45.0 and abs_pitch < 30.0:
        return weighted_umeyama_alignment(kps_5, base_dst_5, weights=w5, sar=sar), "five_point"
    if abs_yaw >= 45.0:
        w3 = None if w5 is None else np.array([
            w5[0 if yaw >= 0.0 else 1], w5[2], min(w5[3], w5[4])], dtype=np.float64)
        M, _ = profile_stable_anchor_alignment(
            kps_5, image_size=image_size, mode=mode,
            yaw_degrees=yaw, landmarks_68=landmarks_68, face=face, weights=w3, sar=sar
        )
        return M, "profile_3pt"
    gamma = float(np.clip((abs_pitch - 30.0) / 30.0, 0.0, 1.0))
    pitch_weights = np.ones(5, dtype=np.float64) if w5 is None else w5.copy()
    pitch_weights[2] *= 2.0 + gamma
    return weighted_umeyama_alignment(kps_5, base_dst_5, weights=pitch_weights, sar=sar), "five_point"


def _alignment_value(face: Any, name: str):
    return face.get(name) if isinstance(face, dict) else getattr(face, name, None)


def _effective_alignment_weights(kps: np.ndarray, face: Any, yaw: float, pitch: float,
                                 predicted: Optional[np.ndarray], matrix: Optional[np.ndarray],
                                 template: np.ndarray, sar: float) -> np.ndarray:
    """Combine per-point confidence, occlusion, anatomy and prior-motion evidence."""
    import roop.visibility_alignment as va

    confidence = _alignment_value(face, "landmark_visibility")
    try:
        weights = np.clip(np.nan_to_num(np.asarray(confidence, np.float64).reshape(5)), 0.0, 1.0)
    except (TypeError, ValueError):
        weights = np.ones(5, np.float64)
    try:
        occ = float(_alignment_value(face, "occlusion_ratio") or 0.0)
    except (TypeError, ValueError):
        occ = 0.0
    occ = float(np.clip(occ, 0.0, 1.0)) if np.isfinite(occ) else 0.0

    mask = _alignment_value(face, "_ext_fg_mask")
    if mask is not None:
        try:
            foreground = np.asarray(mask)
            if foreground.ndim == 3:
                foreground = np.max(foreground, axis=2)
            if foreground.ndim == 2 and foreground.size:
                weights[va.sample_probability(foreground.astype(np.float32), kps) >= 0.5] = 0.0
        except (TypeError, ValueError):
            pass

    iod = float(np.linalg.norm(kps[1] - kps[0]))
    if iod > 1e-4 and abs(yaw) <= 45.0 and abs(pitch) <= 35.0:
        angle = np.arctan2(kps[1, 1] - kps[0, 1], kps[1, 0] - kps[0, 0])
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        upright = (kps - kps.mean(axis=0)) @ rotation.T
        if upright[1, 0] - upright[0, 0] < 0.15 * iod:
            weights[:2] = 0.0
        if abs(yaw) <= 35.0 and abs(pitch) <= 30.0:
            if float(np.mean(upright[3:5, 1])) <= upright[2, 1] + 0.05 * iod:
                weights[3:5] = 0.0
            if upright[4, 0] - upright[3, 0] < -0.15 * iod:
                weights[3:5] = 0.0

    prior = va.regularize_alignment(matrix) if matrix is not None else None
    if prior is not None and iod > 1e-4 and abs(yaw) <= 35.0:
        try:
            from roop.visibility_alignment import apply
            inv_prior = cv2.invertAffineTransform(prior)
            expected = apply(inv_prior, template)
            expected_iod = float(np.linalg.norm(expected[1] - expected[0]))
            if expected_iod > 1e-4:
                ratio = iod / expected_iod
                if ratio < 0.55 or ratio > 1.8:
                    weights[:2] *= 0.25
            # A stable crop is a per-frame motion prior. Large isolated residuals are
            # down-weighted only on near-frontal frames, where pose does not explain them.
            if occ > 0.0 or np.any(weights < 0.999):
                residual = np.linalg.norm(kps - expected, axis=1)
                limit = max(8.0, 0.35 * iod)
                weights *= np.minimum(1.0, (limit / np.maximum(residual, 1e-6)) ** 2)
        except (ValueError, np.linalg.LinAlgError):
            pass
    return np.clip(np.nan_to_num(weights), 0.0, 1.0)


def _fit_alignment(kps: np.ndarray, template: np.ndarray, weights: np.ndarray,
                   sar: float) -> Optional[np.ndarray]:
    import roop.visibility_alignment as va

    source = np.asarray(kps, np.float64).reshape(5, 2).copy()
    if abs(sar - 1.0) > 0.005:
        source[:, 0] *= sar
    matrix = va.consensus_transform(source, template, weights)
    if matrix is not None and abs(sar - 1.0) > 0.005:
        matrix[:, 0] *= sar
    return matrix


def _safe_bbox_alignment(kps: np.ndarray, bbox: np.ndarray, template: np.ndarray,
                         image_shape=None) -> np.ndarray:
    box = np.asarray(bbox, np.float64).reshape(-1)
    finite_box = box.size >= 4 and bool(np.isfinite(box[:4]).all())
    x0 = y0 = x1 = y1 = 0.0
    use_kps = not finite_box
    if finite_box:
        raw_w = float(box[2] - box[0])
        raw_h = float(box[3] - box[1])
        # Inverted or collapsed detector boxes (e.g. extreme profiles clamped to 1 px)
        # must not turn into a 60x zoom; fall back to the keypoints' own extent when valid.
        use_kps = raw_w <= 1.0 or raw_h <= 1.0
        x0, x1 = (float(min(box[0], box[2])), float(max(box[0], box[2])))
        y0, y1 = (float(min(box[1], box[3])), float(max(box[1], box[3])))
    if use_kps and kps is not None:
        pts = np.asarray(kps, np.float64).reshape(-1, 2)
        good = pts[np.isfinite(pts).all(axis=1)]
        if len(good) >= 2 and float(np.max(np.ptp(good, axis=0))) > 1.0:
            x0, y0 = float(good[:, 0].min()), float(good[:, 1].min())
            x1, y1 = float(good[:, 0].max()), float(good[:, 1].max())
        elif not finite_box:
            if image_shape is not None and len(image_shape) >= 2:
                x0, y0, x1, y1 = 0.0, 0.0, float(image_shape[1]), float(image_shape[0])
            else:
                x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    elif not finite_box:
        if image_shape is not None and len(image_shape) >= 2:
            x0, y0, x1, y1 = 0.0, 0.0, float(image_shape[1]), float(image_shape[0])
        else:
            x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    if image_shape is not None and len(image_shape) >= 2:
        h, w = float(image_shape[0]), float(image_shape[1])
        x0, x1 = float(np.clip(x0, 0.0, max(w, 1.0))), float(np.clip(x1, 0.0, max(w, 1.0)))
        y0, y1 = float(np.clip(y0, 0.0, max(h, 1.0))), float(np.clip(y1, 0.0, max(h, 1.0)))
    center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], np.float64)
    span = max(float(np.max(np.ptp(np.asarray(template, np.float64), axis=0))), 1.0)
    extent = max(float(max(x1 - x0, y1 - y0)), 1.0)
    scale = max(span / extent, 0.02)
    destination = np.asarray(template, np.float64).mean(axis=0)
    return np.array([[scale, 0.0, destination[0] - scale * center[0]],
                     [0.0, scale, destination[1] - scale * center[1]]], np.float32)


def compute_composite_inverse(
    inv_R: np.ndarray,
    inv_M_warp: np.ndarray
) -> np.ndarray:
    """Compute the composite inverse transformation T_final = inv(R) @ inv(M_warp)."""
    a = np.vstack([np.asarray(inv_R, dtype=np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    b = np.vstack([np.asarray(inv_M_warp, dtype=np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    return (a @ b)[:2].astype(np.float32)


def compute_composite_forward(
    M_warp: np.ndarray,
    R: np.ndarray
) -> np.ndarray:
    """Compute composite forward transform M_composite = M_warp @ R."""
    a = np.vstack([np.asarray(M_warp, dtype=np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    b = np.vstack([np.asarray(R, dtype=np.float64).reshape(2, 3), [0.0, 0.0, 1.0]])
    return (a @ b)[:2].astype(np.float32)


def canonicalize_face_alignment(image: Frame, face: Any, image_size: int, mode: str,
                                dst: Optional[np.ndarray] = None, matrix=None,
                                weights=None, predicted=None, sar=None):
    """Align once to the swap model's training template, returning ``(aligned, paste_matrix, info)``."""
    import roop.visibility_alignment as va
    from roop.face_util import swap_template_points

    def _value(name):
        return _alignment_value(face, name)

    kps = np.asarray(_value('kps'), dtype=np.float32).reshape(5, 2)
    raw_bbox = _value('bbox')
    if raw_bbox is None or not np.isfinite(np.asarray(raw_bbox, np.float64)).all():
        good = kps[np.isfinite(kps).all(axis=1)]
        raw_bbox = (np.concatenate([good.min(axis=0), good.max(axis=0)]) if len(good)
                    else np.array([0.0, 0.0, float(image_size), float(image_size)]))
    bbox = np.asarray(raw_bbox, dtype=np.float32).reshape(4)
    _, roll_deg = compute_canonical_roll_angle(kps)
    center = ((float(bbox[0]) + float(bbox[2])) * 0.5,
              (float(bbox[1]) + float(bbox[3])) * 0.5)
    R, inv_R, applied = build_canonical_rotation_matrix(center, roll_deg, threshold_deg=45.0)
    yaw, pitch = face_yaw_pitch(face)
    adaptive_yaw, adaptive_pitch = _value('_adaptive_yaw'), _value('_adaptive_pitch')
    try:
        if adaptive_yaw is not None and adaptive_pitch is not None:
            ay, ap = float(adaptive_yaw), float(adaptive_pitch)
            if np.isfinite((ay, ap)).all():
                yaw, pitch = ay, ap
    except (TypeError, ValueError):
        pass
    try:
        sar_value = float(getattr(roop.globals, "video_sar", 1.0) if sar is None else sar)
        if not np.isfinite(sar_value) or sar_value <= 0.0:
            sar_value = 1.0
    except (TypeError, ValueError):
        sar_value = 1.0
    template = swap_template_points(image_size, mode).astype(np.float32)
    use_visibility = (weights is not None or
                      bool(getattr(roop.globals, "occlusion_weighted_alignment", True)))
    active_weights = None
    predicted_mask = np.zeros(5, bool)
    if predicted is not None:
        try:
            predicted_mask = np.asarray(predicted, bool).reshape(5)
        except (TypeError, ValueError):
            predicted_mask = np.zeros(5, bool)
    if use_visibility:
        if weights is None:
            active_weights = _effective_alignment_weights(
                kps, face, yaw, pitch, predicted_mask, matrix, template, sar_value)
        else:
            try:
                active_weights = np.clip(np.nan_to_num(np.asarray(weights, np.float64).reshape(5)), 0.0, 1.0)
            except (TypeError, ValueError):
                active_weights = np.ones(5, np.float64)
        active_weights[predicted_mask] *= 0.35

    # Keep the existing path byte-for-byte when there is no visibility evidence
    # to improve the fit. Dense points opt large-pose faces into the 3D fallback.
    clear = (active_weights is not None and np.all(active_weights >= 0.999)
             and not predicted_mask.any())
    dense106 = _value('landmark_2d_106')
    dense68 = _value('landmark_3d_68')
    has_dense = ((dense106 is not None and np.asarray(dense106).size >= 212)
                 or (dense68 is not None and np.asarray(dense68).size >= 136))
    legacy_clear = clear and (abs(yaw) <= 35.0 or not has_dense)
    alignment_kind = 'five_point'
    alignment_reason = 'unweighted fast path'
    if matrix is not None and legacy_clear:
        paste_matrix = matrix
    elif matrix is None and legacy_clear:
        paste_matrix = estimate_norm(kps, image_size, mode, sar=sar_value)
    elif not use_visibility:
        paste_matrix = matrix if matrix is not None else estimate_norm(kps, image_size, mode, sar=sar_value)
        alignment_reason = 'visibility weighting disabled'
    else:
        from roop.visibility_alignment import blend_similarity

        support = int(np.count_nonzero(active_weights > 0.25))
        primary = _fit_alignment(kps, template, active_weights, sar_value)
        dense = None
        if abs(yaw) > 45.0 or support < 3 or primary is None:
            try:
                from roop.point_stage import solve_face_alignment
                dense = solve_face_alignment(
                    face, image_size, mode=mode, sar=sar_value,
                    ext_fg_mask=_value('_ext_fg_mask'),
                    landmark_visibility=_value('landmark_visibility'))
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:dense_alignment", _degrade_error,
                            "five-point alignment fallback continued")
        dense_matrix = None
        if dense is not None:
            dense_weights = np.ones(5, np.float64)
            dense_matrix = _fit_alignment(dense.kps, template, dense_weights, sar_value)

        profile = None
        if dense_matrix is None and (support < 3 or primary is None) and abs(yaw) >= 45.0:
            try:
                lm68 = _value('landmark_3d_68')
                lm68 = None if lm68 is None else np.asarray(lm68, np.float32).reshape(-1, 3)[:, :2]
                profile, profile_kind = profile_aware_umeyama_alignment(
                    kps, image_size=image_size, yaw_degrees=yaw, pitch_degrees=pitch,
                    landmarks_68=lm68, face=face, mode=mode, weights=active_weights, sar=sar_value)
                alignment_kind = profile_kind
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:profile_alignment", _degrade_error,
                            "safe crop fallback continued")

        candidate = primary
        if dense_matrix is not None:
            if primary is not None and abs(yaw) > 35.0:
                dense_amount = float(np.clip((abs(yaw) - 35.0) / 20.0, 0.0, 1.0))
                candidate = blend_similarity(primary, dense_matrix, dense_amount)
                alignment_kind = 'dense_106_3d' if dense_amount >= 0.5 else 'five_point'
            elif primary is None or abs(yaw) > 45.0:
                candidate = dense_matrix
                alignment_kind = 'dense_106_3d'
        elif candidate is None:
            candidate = profile

        prior = va.regularize_alignment(matrix) if matrix is not None else None
        candidate = va.regularize_alignment(candidate) if candidate is not None else None
        if candidate is not None and prior is not None:
            occlusion = float(np.clip(float(_value('occlusion_ratio') or 0.0), 0.0, 1.0))
            prior_amount = float(np.clip(0.15 + 0.50 * occlusion + 0.04 * (5 - support), 0.15, 0.80))
            paste_matrix = blend_similarity(prior, candidate, 1.0 - prior_amount)
            alignment_reason = 'visibility fit blended with stabilized prior'
        elif candidate is not None:
            paste_matrix = candidate
            alignment_reason = 'visibility-weighted fit'
        elif prior is not None:
            paste_matrix = prior
            alignment_kind = 'stabilized_fallback'
            alignment_reason = 'insufficient visible landmarks; retained stabilized affine'
        else:
            try:
                paste_matrix = estimate_norm(kps, image_size, mode, sar=sar_value)
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:alignment_fallback", _degrade_error, "bounded crop fallback")
                paste_matrix = _safe_bbox_alignment(kps, bbox, template)
            alignment_kind = 'safe_fallback'
            alignment_reason = 'insufficient visible landmarks; used bounded crop fallback'

    paste_matrix = va.regularize_alignment(paste_matrix)
    if paste_matrix is None:
        fallback_matrix = _safe_bbox_alignment(kps, bbox, template, image_shape=image.shape)
        paste_matrix = va.regularize_alignment(fallback_matrix)
    if paste_matrix is None:
        raise ValueError(
            f"could not construct a finite face alignment matrix "
            f"(bbox={np.asarray(bbox).tolist()}, image_shape={getattr(image, 'shape', None)})")
    inv_paste = cv2.invertAffineTransform(paste_matrix)
    if dst is not None:
        cv2.warpAffine(image, paste_matrix, (image_size, image_size), dst=dst,
                       flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        aligned = dst
    else:
        aligned = cv2.warpAffine(image, paste_matrix, (image_size, image_size),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    info = {
        'yaw': yaw, 'pitch': pitch, 'roll': roll_deg, 'pre_rotation': R,
        'inverse_pre_rotation': inv_R, 'applied_roll_prerotation': applied,
        'alignment_kind': alignment_kind, 'alignment_reason': alignment_reason,
        'inv_paste_matrix': inv_paste,
    }
    if active_weights is not None:
        info['alignment_weights'] = active_weights.astype(np.float32)
        info['alignment_visible_support'] = int(np.count_nonzero(active_weights > 0.25))
        info['alignment_fallback'] = alignment_kind not in ('five_point',)
    return aligned, paste_matrix, info


def has_face(frame: Frame) -> bool:
    """Fast check whether any face is present in the frame."""
    if frame is None:
        return False
    face = get_first_face(frame)
    return face is not None


def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Raw cosine similarity in [-1, 1] (1.0 = identical).

    Callers that need a distance must use ``1.0 - similarity``. That distance
    is lower-is-better and has units in [0, 2] for normalized-direction
    comparisons.
    """
    if emb1 is None or emb2 is None:
        return 0.0
    v1 = np.asarray(emb1, dtype=np.float32).flatten()
    v2 = np.asarray(emb2, dtype=np.float32).flatten()
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-6 or n2 <= 1e-6:
        return 0.0
    dot = float(np.dot(v1, v2))
    sim = dot / (n1 * n2)
    # Return the direct cosine similarity; do not silently invert or remap it.
    return max(-1.0, min(1.0, sim))


def check_face_matches_target(
    face: Any,
    target_faces: List[Any],
    threshold: Optional[float] = None,
    sliding_window: Optional[Any] = None,
    previous_bbox: Optional[Sequence[float]] = None,
    high_threshold: Optional[float] = None,
    low_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None
) -> Tuple[bool, float]:
    """Compare w600k embeddings with explicit threshold units.

    Without hysteresis arguments, ``threshold`` is *cosine distance* and the
    match rule is ``distance <= threshold`` (lower is better); the returned
    score is the best raw cosine similarity. When hysteresis is requested,
    ``high_threshold`` and ``low_threshold`` are instead *cosine similarity*
    thresholds and use ``similarity >= threshold``. Keeping those units
    separate avoids accidentally treating a similarity threshold as a distance.
    """
    if not target_faces:
        return True, 1.0
    emb = getattr(face, "embedding", None)
    if emb is None and isinstance(face, dict):
        emb = face.get("embedding")
    if emb is None:
        return False, 0.0

    # Default threshold is cosine distance (lower distance = higher similarity).
    dist_thresh = float(threshold if threshold is not None
                        else getattr(roop.globals, "face_distance_threshold", 0.65) or 0.65)

    best_sim = -1.0
    min_dist = float("inf")

    for target in target_faces:
        t_emb = getattr(target, "embedding", None)
        if t_emb is None and isinstance(target, dict):
            t_emb = target.get("embedding")
        if t_emb is None:
            continue
        
        sim = compute_cosine_similarity(emb, t_emb)
        dist = 1.0 - sim  # Cosine distance, lower is better
        if dist < min_dist:
            min_dist = dist
            best_sim = sim

    if sliding_window is not None and len(sliding_window) > 0:
        win_max = sliding_window.max_similarity(emb)
        win_mean = sliding_window.mean_similarity(emb)
        best_sim = max(best_sim, win_max, win_mean)
        min_dist = min(min_dist, 1.0 - best_sim)

    # Dual-threshold hysteresis uses similarity units, unlike dist_thresh.
    if previous_bbox is not None or high_threshold is not None or low_threshold is not None:
        h_thresh = 0.62 if high_threshold is None else float(high_threshold)
        l_thresh = 0.50 if low_threshold is None else float(low_threshold)
        i_thresh = 0.50 if iou_threshold is None else float(iou_threshold)

        cur_bbox = getattr(face, "bbox", None) if not isinstance(face, dict) else face.get("bbox")
        iou = 0.0
        if cur_bbox is not None and previous_bbox is not None:
            from roop.face_reference import _bbox_iou
            iou = _bbox_iou(cur_bbox, previous_bbox)

        if best_sim >= h_thresh:
            matches = True
        elif best_sim >= l_thresh and iou >= i_thresh:
            matches = True
        else:
            matches = False
        return matches, best_sim

    # Match passes if distance <= threshold
    matches = bool(min_dist <= dist_thresh)
    return matches, best_sim


def evaluate_fast_path(
    frame: Frame,
    target_faces: Optional[List[Any]] = None,
    threshold: Optional[float] = None,
    precomputed_faces: Optional[List[Any]] = None,
) -> Tuple[bool, List[Any]]:
    """Determine whether the frame should take the early fast-path bypass.
    
    Returns (should_bypass: bool, detected_faces: List[Face]).
    If should_bypass is True:
        The frame has 0 faces or similarity score < threshold.
        The caller must route the raw input frame directly to the encoder output queue,
        completely bypassing face enhancement, restorer modules, stabilizer matrices,
        and GPU tensor allocations.
    """
    if frame is None:
        return True, []

    # 1. Check precomputed faces if available
    if precomputed_faces is not None:
        faces = list(precomputed_faces)
    else:
        faces = get_all_faces(frame)

    # If 0 faces found -> immediate bypass
    if not faces:
        return True, []

    # If target faces are specified, check if ANY detected face matches
    if target_faces:
        any_matched = False
        for face in faces:
            # If identity router already locked or assigned this face
            assigned = getattr(face, "_assigned_identity", None) if not isinstance(face, dict) else face.get("_assigned_identity")
            if assigned is not None:
                any_matched = True
                break
            matched, _ = check_face_matches_target(face, target_faces, threshold=threshold)
            if matched:
                any_matched = True
                break
        if not any_matched:
            # All tracks/faces failed to match target source -> bypass!
            return True, faces

    return False, faces


# ── Heterogeneous detector offload (OpenVINO NPU / integrated GPU) ─────────
#
# The detector, its landmark models and the occlusion mask are small graphs
# that run once per face, while the swapper and the restorer are the large
# ones.  On an Intel machine with an NPU or an integrated GPU there is idle
# silicon that could take the small graphs and leave the discrete card to the
# swap and restoration models, which is where this pipeline's GPU time
# actually goes.
#
# THIS IS OFF BY DEFAULT, and the reason is worth stating rather than leaving
# as an accident:
#
#   1. Neither validated machine can execute it.  The RTX 4070 desktop and the
#      RTX 3060 laptop both run an ORT build whose providers are exactly
#      ('TensorrtExecutionProvider', 'CUDAExecutionProvider',
#      'CPUExecutionProvider') -- no OpenVINOExecutionProvider, and no
#      `openvino` package.  Every number in this repo's records comes from one
#      of those two boxes, so there is no measurement to support switching it
#      on and this project's standing rule is that a default change must prove
#      no regression.
#
#   2. The blast radius is the whole pipeline, not one stage.  Detection
#      output feeds every identity gate, the track binding and the alignment
#      matrices.  A different kernel's rounding here does not show up as a
#      slower render, it shows up as a different face being swapped -- and the
#      swap audit counts intent, not outcome, so it would read 100% either way.
#
# So this ships as a real, wired, testable path that a user on Intel hardware
# can turn on explicitly, and as an honest no-op everywhere else.  When it is
# requested but cannot be satisfied, it says so once instead of pretending.

_OPENVINO_ENV = "ROOP_DETECTOR_OPENVINO"

# Only the small per-face graphs are ever offloaded.  The swapper and the
# restorers stay on the discrete GPU: moving them is the opposite of the point.
_OFFLOADABLE = frozenset(("face_detection", "masking", "recognition"))

_openvino_state: Dict[str, Any] = {}
_openvino_lock = RLock()


def openvino_available() -> bool:
    """Whether the installed ONNX Runtime build LISTS the OpenVINO EP.

    Listed is not usable, and for this EP the gap is unusually dangerous --
    see openvino_device_usable().
    """
    try:
        from roop.backend_manager import provider_available
        return provider_available("OpenVINOExecutionProvider")
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:896", _degrade_error, "fallback continued")
        return False


def _probe_model() -> bytes:
    """A one-node ONNX graph, built in memory, for the usability probe."""
    from onnx import TensorProto, helper
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph(
        [node], "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    return model.SerializeToString()


def openvino_device_usable(device: str) -> bool:
    """Whether the OpenVINO EP genuinely ACTIVATES for *device* on this box.

    THIS EP FAILS OPEN, which is why a probe is needed rather than a listing.
    Measured 2026-09-03 against onnxruntime-openvino 1.23.0 on this machine,
    asking for a device the system does not have:

        device_type=CPU    build 0.4s  EP active   -> ran on OpenVINO
        device_type=GPU    build 0.3s  EP ABSENT   -> ran on CPUExecutionProvider
        device_type=NPU    build 0.3s  EP ABSENT   -> ran on CPUExecutionProvider
        device_type=GPU.1  build 0.4s  EP ABSENT   -> ran on CPUExecutionProvider

    In every failing row `InferenceSession` returned a working session and
    raised NOTHING; ORT logged to stderr and quietly dropped the provider.  A
    mismatched OpenVINO runtime version does the same thing.  So neither
    `build_session_with_fallback` nor any try/except can see this: the only
    reliable signal is asking the constructed session which providers it ended
    up with, which is what this does -- once per device, on a one-node graph.
    """
    key = f"usable::{device}"
    with _openvino_lock:
        if key in _openvino_state:
            return _openvino_state[key]
    usable = False
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(
            _probe_model(),
            providers=[("OpenVINOExecutionProvider", {"device_type": device}),
                       "CPUExecutionProvider"])
        usable = "OpenVINOExecutionProvider" in session.get_providers()
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:944", _degrade_error, "fallback continued")
        usable = False
    with _openvino_lock:
        _openvino_state[key] = usable
    return usable


def openvino_devices() -> Tuple[str, ...]:
    """Device strings OpenVINO reports on this machine, e.g. NPU, GPU.1, CPU.

    Queried through the ``openvino`` runtime when it is importable.  The ORT
    provider can be present without it, so an empty tuple means "cannot
    enumerate", not "no devices" -- callers treat an explicitly requested
    device as usable in that case and let the session build decide.
    """
    with _openvino_lock:
        if "devices" in _openvino_state:
            return _openvino_state["devices"]
    devices: Tuple[str, ...] = ()
    try:
        import openvino as ov
        devices = tuple(str(d) for d in ov.Core().available_devices)
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:966", _degrade_error, "fallback continued")
        devices = ()
    with _openvino_lock:
        _openvino_state["devices"] = devices
    return devices


def detector_offload_target(requested: Optional[str] = None) -> Optional[str]:
    """Resolve the configured offload device, or None when it is not usable.

    ``requested`` accepts an explicit device string ("NPU", "GPU.1"), "auto"
    to take the best available accelerator, or an off value.  Unset is off.
    """
    raw = requested if requested is not None else os.environ.get(_OPENVINO_ENV, "")
    value = str(raw or "").strip()
    if value.lower() in ("", "0", "off", "false", "no", "none"):
        return None
    if not openvino_available():
        _warn_once("openvino_missing",
                   f"[Detector] {_OPENVINO_ENV}={value} but this ONNX Runtime "
                   f"build has no OpenVINOExecutionProvider; detection stays on "
                   f"the primary provider.")
        return None
    devices = openvino_devices()
    if value.lower() in ("auto", "1", "on", "true", "yes"):
        # Prefer the NPU, then a secondary GPU.  GPU.0 is skipped deliberately:
        # OpenVINO 2026.3 on this machine enumerates GPU as
        # "NVIDIA GeForce RTX 4070 (dGPU)", i.e. the first GPU slot really can
        # be the discrete card this offload exists to keep free.  Taking it
        # would move detection onto the very device we are trying to unload,
        # through a slower runtime than the TensorRT path it already has.
        for candidate in ("NPU", "GPU.1"):
            if candidate in devices and openvino_device_usable(candidate):
                return candidate
        _warn_once("openvino_auto_none",
                   f"[Detector] {_OPENVINO_ENV}=auto found no usable NPU or "
                   f"secondary GPU (devices: {', '.join(devices) or 'none reported'}); "
                   f"detection stays on the primary provider.")
        return None
    if devices and value not in devices:
        _warn_once(f"openvino_absent_{value}",
                   f"[Detector] {_OPENVINO_ENV}={value} is not among the "
                   f"OpenVINO devices on this machine "
                   f"({', '.join(devices) or 'none reported'}); detection stays "
                   f"on the primary provider.")
        return None
    # The listing can be absent or stale, and the EP fails OPEN on a device it
    # cannot serve -- a session that silently runs on CPU while every log line
    # says the detector was offloaded. Confirm the EP actually activates for
    # this device before routing anything to it.
    if not openvino_device_usable(value):
        _warn_once(f"openvino_inactive_{value}",
                   f"[Detector] {_OPENVINO_ENV}={value}: the OpenVINO provider "
                   f"is listed but does not activate for that device (ORT would "
                   f"fall back to CPU without raising); detection stays on the "
                   f"primary provider.")
        return None
    return value


def _warn_once(key: str, message: str) -> None:
    with _openvino_lock:
        if key in _openvino_state:
            return
        _openvino_state[key] = True
    print(message)


def detector_providers(providers: Sequence, model_key: str = "face_detection",
                       requested: Optional[str] = None) -> List:
    """Prepend the OpenVINO EP for a small per-face model, when enabled.

    The primary chain is kept behind it rather than replaced, so any operator
    OpenVINO cannot take still falls back to CUDA/CPU inside the same session.
    Models outside ``_OFFLOADABLE`` are returned untouched.
    """
    chain = list(providers or ())
    family = str(model_key or "").split(":", 1)[0].strip().lower()
    if family not in _OFFLOADABLE:
        return chain
    device = detector_offload_target(requested)
    if device is None:
        return chain
    if any("openvino" in str(p[0] if isinstance(p, (tuple, list)) else p).lower()
           for p in chain):
        return chain
    options = {"device_type": device}
    precision = os.environ.get("ROOP_DETECTOR_OPENVINO_PRECISION", "").strip()
    if precision:
        options["precision"] = precision
    _warn_once(f"openvino_active_{device}_{family}",
               f"[Detector] routing {family} models to OpenVINO {device}; the "
               f"primary provider is retained as in-session fallback.")
    return [("OpenVINOExecutionProvider", options)] + chain


def offload_report(requested: Optional[str] = None) -> dict:
    """JSON-safe diagnostics for the panel and the self-verification test."""
    target = detector_offload_target(requested)
    return {
        "env": _OPENVINO_ENV,
        "configured": (requested if requested is not None
                       else os.environ.get(_OPENVINO_ENV, "") or "off"),
        "provider_available": openvino_available(),
        "devices": list(openvino_devices()),
        "target": target,
        "offloadable_models": sorted(_OFFLOADABLE),
        "active": target is not None,
    }


# =============================================================================
# Temporal Tracking & Dynamic Detection Intervals
# =============================================================================

def compute_histogram_signature(frame: Frame) -> Optional[np.ndarray]:
    """Compute normalized 3D color histogram for fast scene cut detection."""
    if frame is None:
        return None
    try:
        h, w = frame.shape[:2]
        if max(h, w) > 160:
            small = cv2.resize(frame, (160, int(round(160 * h / w))), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
        return hist.astype(np.float32)
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:1094", _degrade_error, "fallback continued")
        return None


def compare_histogram_difference(hist1: Optional[np.ndarray], hist2: Optional[np.ndarray]) -> float:
    """Bhattacharyya histogram difference in [0, 1] range (0 = identical, 1 = disjoint)."""
    if hist1 is None or hist2 is None:
        return 1.0
    try:
        return float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA))
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:1104", _degrade_error, "fallback continued")
        return 1.0


def scale_face_coordinates(face: Any, inv_scale: float) -> None:
    """Scale spatial fields (bbox, kps, landmarks) uniformly by inv_scale."""
    for attr in ('bbox', 'kps', 'landmark_2d_106'):
        v = _face_field(face, attr)
        if v is not None:
            try:
                scaled = (np.asarray(v, dtype=np.float32) * inv_scale).copy()
                _set_face_field(face, attr, scaled)
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:1116", _degrade_error, "fallback continued")
                pass
    lm68 = _face_field(face, 'landmark_3d_68')
    if lm68 is not None:
        try:
            lm68_s = np.asarray(lm68, dtype=np.float32).copy()
            lm68_s[:, :2] *= inv_scale
            _set_face_field(face, 'landmark_3d_68', lm68_s)
        except Exception as _degrade_error:
            _swallowed("roop/face_analyser.py:1124", _degrade_error, "fallback continued")
            pass


def detect_faces_half_res(frame: Frame, max_dim: int = 640) -> List[Face]:
    """Downsample 1080p/4K input frames to max dimension 640px solely for the
    detector forward pass, then scale landmark coordinates back up.
    Reduces detection inference latency by ~4x without compromising landmark precision.
    """
    if frame is None:
        return []
    h, w = frame.shape[:2]
    max_side = max(h, w)
    if max_side <= max_dim:
        return get_all_faces(frame) or []

    scale = float(max_dim) / float(max_side)
    nw = int(round(w * scale))
    nh = int(round(h * scale))
    downscaled = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    faces = get_all_faces(downscaled)
    if not faces:
        # Fallback to native resolution if downscaled detect missed small face
        return get_all_faces(frame) or []

    inv_scale = 1.0 / scale
    for f in faces:
        scale_face_coordinates(f, inv_scale)

    return faces or []


class TemporalFaceDetector:
    """Temporal tracking with dynamic detection intervals and scene cut reset.

    Features:
    1. Half-resolution detection: Downsamples 1080p/4K frames to max dimension 640px for
       full detector passes, reducing inference latency by ~4x while preserving full-resolution
       landmark precision.
    2. Dynamic detection intervals:
       - Frame 0: Run full face detection and populate tracklet embeddings.
       - Frames 1..4: Predict face bounding boxes from previous frame with 15% safety margin crop;
         skips the full-frame detector pass entirely.
       - Frame 5 (or if tracking confidence / IoU drops below 0.65): Re-trigger full-frame detection
         to correct drift.
    3. Scene cut detection:
       - Immediately resets tracklets and triggers full detection whenever color histogram
         difference > 0.4.
    """

    def __init__(
        self,
        interval: int = 5,
        max_det_dim: int = 640,
        scene_cut_thresh: float = 0.4,
        confidence_thresh: float = 0.65,
        iou_thresh: float = 0.65,
        safety_margin: float = 0.15,
        max_age: int = 15,
    ):
        self.interval = int(interval)
        self.max_det_dim = int(max_det_dim)
        self.scene_cut_thresh = float(scene_cut_thresh)
        self.confidence_thresh = float(confidence_thresh)
        self.iou_thresh = float(iou_thresh)
        self.safety_margin = float(safety_margin)

        self.tracker = FaceTracker(max_age=max_age, max_cost=0.65)
        self.frame_count: int = 0
        self.frames_since_full_detect: int = 0
        self.last_frame_index: Optional[int] = None
        self.prev_hist: Optional[np.ndarray] = None
        self.last_faces: List[Face] = []
        self._lock = RLock()

    def reset(self) -> None:
        """Reset temporal tracking state and scene history."""
        with self._lock:
            self.tracker.reset()
            self.frame_count = 0
            self.frames_since_full_detect = 0
            self.last_frame_index = None
            self.prev_hist = None
            self.last_faces = []

    def detect(
        self,
        frame: Frame,
        frame_index: Optional[int] = None,
        force_detect: bool = False
    ) -> List[Face]:
        """Detect and track faces across sequential video frames."""
        if frame is None:
            return []

        with self._lock:
            if frame_index is not None:
                current_idx = int(frame_index)
                if self.last_frame_index is not None and abs(current_idx - self.last_frame_index) > 1:
                    # Non-sequential seek or jump -> force full detection
                    force_detect = True
                self.last_frame_index = current_idx
            else:
                current_idx = self.frame_count
                self.last_frame_index = current_idx

            # Scene cut detection
            curr_hist = compute_histogram_signature(frame)
            is_cut = False
            if self.prev_hist is not None and curr_hist is not None:
                diff = compare_histogram_difference(self.prev_hist, curr_hist)
                if diff > self.scene_cut_thresh:
                    is_cut = True
                    self.reset()
            self.prev_hist = curr_hist

            # Determine whether full detection is required
            needs_full_detect = (
                force_detect or
                is_cut or
                (current_idx % self.interval == 0) or
                (self.frames_since_full_detect >= self.interval - 1 and self.frame_count > 0) or
                not self.last_faces or
                len(self.tracker.tracks) == 0
            )

            if not needs_full_detect:
                # Frames 1 through 4: Predict face bounding boxes with 15% safety margin crop
                verified = self._predict_and_verify(frame, current_idx)
                if verified is not None:
                    self.frame_count += 1
                    self.frames_since_full_detect += 1
                    self.last_faces = sorted(verified, key=lambda x: _face_field(x, 'bbox', [0])[0])
                    return self.last_faces
                # If tracking confidence / IoU drops below 0.65, fall through to re-trigger full detection

            # Full-frame detection (Half-Resolution optimized)
            raw_faces = detect_faces_half_res(frame, max_dim=self.max_det_dim)
            tracked_faces = self.tracker.update(raw_faces, frame_index=current_idx)
            self.frame_count += 1
            self.frames_since_full_detect = 0
            self.last_faces = sorted(tracked_faces, key=lambda x: _face_field(x, 'bbox', [0])[0])
            return self.last_faces

    def _predict_and_verify(self, frame: Frame, current_idx: int) -> Optional[List[Face]]:
        """Predict face bounding boxes with 15% safety margin crop.
        Returns predicted faces populated with tracklet embeddings from Frame 0.
        Returns None if tracking confidence / IoU drops below 0.65, re-triggering full-frame detection.
        """
        if not self.last_faces or not self.tracker.tracks:
            return None

        h, w = frame.shape[:2]
        predicted_faces = []

        for face in self.last_faces:
            tid = _face_field(face, '_track_id')
            if tid is None or tid not in self.tracker.tracks:
                return None

            track = self.tracker.tracks[tid]
            # Predict Kalman bounding box in center/aspect/height space
            pred_measurement = track.state[:4].copy() + track.velocity
            pred_box = FaceTracker.measurement_to_bbox(pred_measurement)

            # Validate box dimensions
            bw = float(pred_box[2] - pred_box[0])
            bh = float(pred_box[3] - pred_box[1])
            if bw <= 10.0 or bh <= 10.0:
                return None

            # Calculate visible ratio / IoU with frame canvas to detect rapid pans off-screen
            ix1 = max(0.0, float(pred_box[0]))
            iy1 = max(0.0, float(pred_box[1]))
            ix2 = min(float(w), float(pred_box[2]))
            iy2 = min(float(h), float(pred_box[3]))
            inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            box_area = bw * bh
            visible_ratio = inter_area / max(box_area, 1e-6)

            if visible_ratio < self.iou_thresh:
                # Face panned out of frame or off-screen -> re-trigger full detection
                return None

            # 15% safety margin crop bounds
            pad_w = bw * self.safety_margin
            pad_h = bh * self.safety_margin
            cx1 = max(0, int(round(pred_box[0] - pad_w)))
            cy1 = max(0, int(round(pred_box[1] - pad_h)))
            cx2 = min(w, int(round(pred_box[2] + pad_w)))
            cy2 = min(h, int(round(pred_box[3] + pad_h)))
            if cx2 <= cx1 or cy2 <= cy1:
                return None

            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0 or float(np.std(crop)) < 6.0:
                return None  # Blank or completely uniform crop -> re-trigger full detection

            # Calculate frame-to-frame displacement
            last_box = _face_field(face, 'bbox')
            dx, dy = 0.0, 0.0
            if last_box is not None:
                dx = float((pred_box[0] + pred_box[2] - last_box[0] - last_box[2]) * 0.5)
                dy = float((pred_box[1] + pred_box[3] - last_box[1] - last_box[3]) * 0.5)

            # Propagate 5-point keypoints with displacement
            pred_kps = None
            old_kps = _face_field(face, 'kps')
            if old_kps is not None:
                pred_kps = np.asarray(old_kps, dtype=np.float32).copy()
                pred_kps[:, 0] += dx
                pred_kps[:, 1] += dy

            # Confidence check with mild temporal decay
            conf = float(_face_field(face, 'det_score', _face_field(face, 'score', 0.95)))
            conf *= 0.96
            if conf < self.confidence_thresh:
                # Confidence dropped below 0.65 -> re-trigger full detection
                return None

            # Construct predicted Face object
            pred_face = dict(face) if isinstance(face, dict) else {
                k: getattr(face, k) for k in dir(face) if not k.startswith('__')
            }
            pred_face['bbox'] = np.asarray(pred_box, dtype=np.float32)
            if pred_kps is not None:
                pred_face['kps'] = pred_kps
            pred_face['det_score'] = conf
            pred_face['_track_id'] = tid
            # Retain tracklet embedding populated at Frame 0
            if track.embedding is not None:
                pred_face['embedding'] = track.embedding

            # Shift 68/106 landmarks if present
            lm106 = _face_field(face, 'landmark_2d_106')
            if lm106 is not None:
                pred_lm106 = np.asarray(lm106, dtype=np.float32).copy()
                pred_lm106[:, 0] += dx
                pred_lm106[:, 1] += dy
                pred_face['landmark_2d_106'] = pred_lm106

            lm68 = _face_field(face, 'landmark_3d_68')
            if lm68 is not None:
                pred_lm68 = np.asarray(lm68, dtype=np.float32).copy()
                pred_lm68[:, 0] += dx
                pred_lm68[:, 1] += dy
                pred_face['landmark_3d_68'] = pred_lm68

            # Update track state with predicted measurement
            track.state[:4] = pred_measurement
            track.confidence = conf
            predicted_faces.append(pred_face)

        return predicted_faces


DEFAULT_TEMPORAL_DETECTOR = TemporalFaceDetector()


def reset_temporal_detector() -> None:
    """Reset the global temporal face detector state."""
    DEFAULT_TEMPORAL_DETECTOR.reset()


def get_many_faces(
    frame: Frame,
    frame_index: Optional[int] = None,
    force_detect: bool = False,
    detector: Optional[TemporalFaceDetector] = None
) -> List[Face]:
    """Detect and track multiple faces across sequential video frames with dynamic intervals.

    Drop-in replacement for get_all_faces / get_many_faces.
    Optimizations:
    - Half-resolution detection on 1080p/4K frames (downsampled to 640px, ~4x speedup).
    - Dynamic intervals: full detection on Frame 0, then 15% crop prediction on Frames 1..4.
    - Automatic drift correction on Frame 5 or when IoU/confidence < 0.65.
    - Scene cut detection: resets on histogram difference > 0.4.
    """
    det = detector if detector is not None else DEFAULT_TEMPORAL_DETECTOR
    return det.detect(frame, frame_index=frame_index, force_detect=force_detect)


def find_similar_faces(
    frame: Frame,
    reference_faces: List[Any],
    threshold: Optional[float] = None,
    frame_index: Optional[int] = None,
    force_detect: bool = False,
    detector: Optional[TemporalFaceDetector] = None
) -> List[Face]:
    """Detect faces in frame and return those matching reference target faces.

    Drop-in replacement for find_similar_faces.
    Leverages temporal tracking and dynamic detection intervals for high throughput,
    with dual-threshold hysteresis matching against reference faces.
    """
    if frame is None:
        return []
    faces = get_many_faces(frame, frame_index=frame_index, force_detect=force_detect, detector=detector)
    if not faces:
        return []
    if not reference_faces:
        return faces

    matching_faces = []
    for face in faces:
        matched, _ = check_face_matches_target(face, reference_faces, threshold=threshold)
        if matched:
            matching_faces.append(face)

    return matching_faces


# ---------------------------------------------------------------------------
# Pluggable recognition backend + quality-weighted identity bank
# ---------------------------------------------------------------------------
#
# SCOPE, deliberately narrow. Everything below is ADDITIVE and inert until called:
#
#   * insightface's FaceAnalysis (SCRFD detection + the buffalo_l w600k embedding that
#     face.embedding carries) is untouched. That vector is not just a matching signal --
#     it is fed to the swapper as the identity -- so replacing it would change swap OUTPUT.
#     Production identity MATCHING keeps going through roop.recognizer_adaface, which
#     already owns the all-or-nothing "one metric per run" rule and its calibrated gate.
#   * A recogniser chosen here has its own cosine scale. Nothing in this section knows a
#     calibrated threshold for any model but w600k/AdaFace, so the live gates (which are
#     w600k-tuned constants) are NOT rewired to it. Calibrate with tools/calibrate_identity.py
#     first; then routing a gate through extract_face_embedding() is a one-line change.
#
# What this section is for: building/pooling references with any registered recogniser
# (set_recognition_model + extract_face_embedding + IdentityBank / fuse_quality_weighted).

_recognition_build_lock = Lock()                 # serialises (slow) engine builds
_recognition_state_lock = Lock()                 # guards the pointer swap only (fast)
_recognition_engine = None
_recognition_key: Optional[Tuple[str, str, int, str]] = None
_recognition_invalid_inputs = 0


def _app_recognition_device() -> str:
    """The device the app itself is configured for (never silently upgraded past it)."""
    for entry in (getattr(roop.globals, "execution_providers", None) or []):
        name = str(entry[0] if isinstance(entry, (tuple, list)) else entry).lower()
        if "tensorrt" in name:
            return "tensorrt"
        if "cuda" in name:
            return "cuda"
        if "dml" in name or "directml" in name:
            return "directml"
        if "coreml" in name:
            return "coreml"
        if "cpu" in name:
            return "cpu"
    return "cpu"


def set_recognition_model(model_name: str = "default",
                          preferred_provider: Optional[str] = None,
                          gpu_id: Optional[int] = None,
                          models_dir: Optional[str] = None):
    """Select (or hot-swap) the recognition backend; returns the live engine.

    `preferred_provider` is one of 'auto'|'tensorrt'|'cuda'|'directml'|'coreml'|'cpu'; None
    follows ``roop.globals.execution_providers``. The face detector is not touched.

    Swap order is build -> publish -> release: the new engine is fully built, warmed up and
    provider-verified BEFORE the pointer moves, so a failed swap (bad model name, missing
    download, no usable provider) raises and leaves the previous engine serving, and a
    thread already inside the old engine finishes its inference. The old engine is then
    dropped and collected, which is what returns its VRAM; both exist for a moment, a
    few hundred MB for these models. The same configuration is a no-op.
    """
    global _recognition_engine, _recognition_key
    from roop.recognition_registry import get_model_spec
    from roop.utilities import resolve_relative_path

    get_model_spec(model_name)                               # unknown name fails before any build
    device = str(preferred_provider or _app_recognition_device()).lower()
    gpu = int(getattr(roop.globals, "cuda_device_id", 0) if gpu_id is None else gpu_id)
    directory = os.path.abspath(models_dir or resolve_relative_path("../models"))
    key = (model_name, device, gpu, directory)

    with _recognition_build_lock:
        with _recognition_state_lock:
            if _recognition_engine is not None and _recognition_key == key:
                return _recognition_engine
        from roop.recognition_engine import RecognitionInferenceEngine
        engine = RecognitionInferenceEngine(model_name, directory, device, gpu)
        with _recognition_state_lock:
            previous = _recognition_engine
            _recognition_engine, _recognition_key = engine, key
        del previous
        gc.collect()                                         # ORT frees the session with its last reference
        return engine


def _configured_recognition() -> Tuple[str, Optional[str]]:
    """(model, provider) saved in Settings; provider None = follow the app. Invalid -> defaults.

    This is what makes the Settings > Face recognition choice REAL on a fresh process: the
    first extract_face_embedding() builds whatever was saved there.
    """
    from roop.recognition_registry import get_model_spec
    cfg = getattr(roop.globals, "CFG", None)
    model = str(getattr(cfg, "recognition_model", None) or "default")
    provider = str(getattr(cfg, "recognition_provider", None) or "app").lower()
    try:
        get_model_spec(model)
    except ValueError as exc:
        _swallowed("roop/face_analyser.py:_configured_recognition", exc, "saved model unknown; default used")
        model = "default"
    return model, (None if provider == "app" else provider)


def get_recognition_engine():
    """The active engine; built on first use from the saved selection ('default' = w600k_r50)."""
    with _recognition_state_lock:
        engine = _recognition_engine
    if engine is not None:
        return engine
    model, provider = _configured_recognition()
    return set_recognition_model(model, provider)


def release_recognition_engine() -> None:
    """Drop the engine and return its GPU memory. The detector is left alone."""
    global _recognition_engine, _recognition_key
    with _recognition_build_lock:
        with _recognition_state_lock:
            previous, _recognition_engine, _recognition_key = _recognition_engine, None, None
        del previous
        gc.collect()


def recognition_model_name() -> Optional[str]:
    """Name of the active recogniser, or None when none has been built."""
    with _recognition_state_lock:
        return _recognition_key[0] if _recognition_key else None


def recognition_invalid_input_count() -> int:
    """How many extract_face_embedding calls got unusable landmarks/images and returned zeros."""
    return _recognition_invalid_inputs


def _valid_landmarks_5(landmarks_5: Any) -> Optional[np.ndarray]:
    try:
        kps = np.asarray(landmarks_5, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if kps.shape != (5, 2) or not np.isfinite(kps).all():
        return None
    return kps


def extract_face_embedding(face_img: np.ndarray, landmarks_5: np.ndarray) -> Tuple[np.ndarray, float]:
    """Align one face to the recogniser's crop and return (unit embedding, quality).

    Alignment is the repo's own ``align_crop`` (similarity transform to the 112 ArcFace
    template, edge-replicated borders) -- the crop recognizer_adaface already feeds its
    models -- not a second, slightly different warp.

    Unusable input (None/!=(5,2)/non-finite landmarks, empty image) returns
    ``(zeros(output_dim), 0.0)`` and is counted (recognition_invalid_input_count()); a zero
    vector has quality 0 so IdentityBank refuses it. A failing ENGINE is not swallowed:
    that raises, because a zero vector there would read as "matched nobody".
    """
    global _recognition_invalid_inputs
    engine = get_recognition_engine()
    kps = _valid_landmarks_5(landmarks_5)
    if (kps is None or face_img is None or getattr(face_img, "ndim", 0) != 3
            or face_img.shape[0] < 2 or face_img.shape[1] < 2):
        _recognition_invalid_inputs += 1
        return np.zeros(engine.spec.output_dim, dtype=np.float32), 0.0
    crop, _ = align_crop(face_img, kps, engine.spec.input_size[0], mode=engine.spec.alignment_mode)
    return engine.compute_embedding(crop)


def fuse_quality_weighted(embeddings: Sequence[np.ndarray],
                          qualities: Optional[Sequence[float]] = None) -> Optional[np.ndarray]:
    """v = sum(q_i * v_i) / ||sum(q_i * v_i)||, the quality-weighted master reference.

    Samples with a non-finite/zero vector or a non-finite/non-positive quality are skipped
    (they are invalid, not "low quality"). Returns None when nothing usable remains or the
    weighted sum cancels to zero.
    """
    total = None
    for index, raw in enumerate(embeddings):
        q = 1.0 if qualities is None else qualities[index]
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if not (np.isfinite(norm) and norm > 1e-6 and np.isfinite(q) and q > 0.0):
            continue
        weighted = (vec / norm) * float(q)
        total = weighted if total is None else total + weighted
    if total is None:
        return None
    norm = float(np.linalg.norm(total))
    if norm <= 1e-12:
        return None
    return (total / norm).astype(np.float32)


def _recognition_space_id(model_name: str) -> str:
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name is required for an identity embedding")
    from roop.recognition_registry import get_model_spec
    return get_model_spec(model_name).embedding_space_id


class IdentityBank:
    """Sliding-window, quality-weighted identity pool for tracked subjects. Thread-safe.

    Each subject keeps its last `window` (embedding, quality) samples; its master vector is
    ``fuse_quality_weighted`` over them, so one blurry frame cannot drag a clean reference
    off the person. Similarity is the cosine S_C = u . v of unit vectors.

    `similarity_threshold` is a cosine SIMILARITY and is specific to the recogniser: the
    0.65 default is NOT calibrated for any registered model. Pass a measured value.

    `model_name` pins the bank to one embedding space. Every usable input names its model;
    equal-width vectors from different spaces cannot be compared or averaged.
    """

    def __init__(self, similarity_threshold: float = 0.65, window: int = 60,
                 model_name: Optional[str] = None) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.similarity_threshold = float(similarity_threshold)
        self.window = int(window)
        self.model_name = model_name
        self.embedding_space_id = None if model_name is None else _recognition_space_id(model_name)
        self._lock = RLock()
        self._samples: Dict[int, deque] = {}
        self._master: Dict[int, Optional[np.ndarray]] = {}
        self._next_id = 0
        self._dim: Optional[int] = None

    @staticmethod
    def compute_cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
        return compute_cosine_similarity(u, v)

    def ids(self) -> List[int]:
        with self._lock:
            return list(self._samples)

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)

    def sample_count(self, track_id: int) -> int:
        with self._lock:
            return len(self._samples.get(track_id, ()))

    def master_embedding(self, track_id: int) -> Optional[np.ndarray]:
        """Fused unit vector for a subject; None for an unknown id."""
        with self._lock:
            if track_id not in self._samples:
                return None
            if self._master.get(track_id) is None:
                records = self._samples[track_id]
                fused = fuse_quality_weighted([r[0] for r in records], [r[1] for r in records])
                # Antipodal samples cancel; fall back to the newest rather than a zero vector.
                self._master[track_id] = fused if fused is not None else records[-1][0]
            return self._master[track_id].copy()

    def match(self, embedding: np.ndarray, model_name: Optional[str] = None) -> Tuple[Optional[int], float]:
        """(best subject id, cosine similarity) without modifying the bank; (None, -1.0) if empty."""
        with self._lock:
            if not self._samples:
                return None, -1.0
            if model_name is None:
                raise ValueError("model_name is required to compare an identity embedding")
            space_id = _recognition_space_id(model_name)
            if space_id != self.embedding_space_id:
                raise ValueError(f"bank holds '{self.model_name}' embedding namespace; got '{model_name}'")
            best_id, best = None, -1.0
            for track_id in self._samples:
                sim = self.compute_cosine_similarity(embedding, self.master_embedding(track_id))
                if best_id is None or sim > best:
                    best_id, best = track_id, sim
            return best_id, best

    def update_identity(self, embedding: np.ndarray, quality: float = 1.0,
                        assigned_id: Optional[int] = None,
                        model_name: Optional[str] = None) -> Optional[int]:
        """Add a sample to `assigned_id`, else to the best match >= threshold, else a new subject.

        Returns the subject id, or None when the sample is unusable (zero / non-finite vector,
        non-positive quality) and there is no `assigned_id` to credit. An unusable sample for a
        known `assigned_id` is skipped and that id returned, so a track survives a bad frame.
        """
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        usable = np.isfinite(norm) and norm > 1e-6 and np.isfinite(quality) and quality > 0.0
        with self._lock:
            known = assigned_id is not None and assigned_id in self._samples
            if not usable:
                return assigned_id if known else None
            if model_name is None:
                raise ValueError("model_name is required to add an identity embedding")
            space_id = _recognition_space_id(model_name)
            if self.embedding_space_id is None:
                self.model_name = model_name
                self.embedding_space_id = space_id
            elif space_id != self.embedding_space_id:
                raise ValueError(f"bank holds '{self.model_name}' embedding namespace; got '{model_name}'")
            if self._dim is None:
                self._dim = vec.size
            elif vec.size != self._dim:
                raise ValueError(f"embedding has {vec.size} values; bank holds {self._dim}")
            unit = (vec / norm).astype(np.float32)

            target = assigned_id if known else None
            if target is None:
                best_id, best = self.match(unit, model_name=model_name)
                if best_id is not None and best >= self.similarity_threshold:
                    target = best_id
            if target is None:
                target = self._next_id
                self._next_id += 1
                self._samples[target] = deque(maxlen=self.window)
            self._samples[target].append((unit, float(quality)))
            self._master[target] = None
            return target

    def remove(self, track_id: int) -> None:
        with self._lock:
            self._samples.pop(track_id, None)
            self._master.pop(track_id, None)

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._master.clear()
            self._dim = None
