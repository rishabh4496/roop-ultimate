"""Occlusion-visibility-weighted similarity alignment.

THE DEFECT THIS TARGETS
-----------------------
`face_analyser.canonicalize_face_alignment` builds the swap crop's matrix with
`face_util.estimate_norm`: an unweighted similarity fit of the detector's five
keypoints to the model template. When a hand, a microphone or another person's
cheek covers an eye or a mouth corner, the detector does not report "hidden": it
puts that keypoint SOMEWHERE (on the occluder, or on a plausible guess), and an
unweighted fit lets one wrong point out of five tilt, rescale and shift the
whole crop. The swap then wobbles behind the occluder.

WHAT THIS DOES
--------------
1. `visibility_weights`: each landmark gets ``w = clamp(1 - gain * P_occ, floor, 1)``
   from an occlusion probability map sampled AT the landmark.
2. `reconstruct_keypoints`: a primary keypoint with ``w < threshold`` is replaced by
   where the face's own last good observation puts it, after fitting that
   observation to the CURRENT frame with only the visible dense landmarks
   (`consensus_transform`: weighted similarity, a few IRLS rounds so a point that
   is still on the occluder is voted out). The head's rigid motion is read from
   what can be seen and applied to what cannot.
3. `solve_alignment`: weighted Umeyama of the (repaired) keypoints to the template.
4. `KinematicClamp`: when most of the face is covered, the new matrix may differ
   from the previous one only by a bounded scale / rotation / translation step, so
   a bad frame cannot jerk the crop.

Pure numpy, no model, no frame. The caller supplies the occlusion probability map
(`sample_probability`) and the previous observation.

The second half of the file solves the same problem from 24 tracked points and a 3D head, which also holds while the
head turns (`solve_visibility_weighted_similarity`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

GAIN = 1.5
FLOOR = 0.05
OCCLUDED_BELOW = 0.50        # a primary keypoint below this is rebuilt
CLAMP_ABOVE_OCCLUSION = 0.40  # kinematic clamp engages past this occluded fraction


def sample_probability(prob: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample of a HxW probability map at (N,2) frame points; off-map = 0,
    non-finite point = 1 (unknown position is treated as occluded, the conservative weight)."""
    p = np.asarray(prob, np.float32)
    h, w = p.shape[:2]
    if h < 1 or w < 1:
        raise ValueError("probability map must be non-empty")
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    finite = np.isfinite(pts).all(axis=1)
    pts = np.where(finite[:, None], pts, 0.0)
    x = np.clip(pts[:, 0], 0, w - 1)
    y = np.clip(pts[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)  # 1-pixel maps: x1 == x0
    fx, fy = x - x0, y - y0
    v = (p[y0, x0] * (1 - fx) * (1 - fy) + p[y0, x1] * fx * (1 - fy)
         + p[y1, x0] * (1 - fx) * fy + p[y1, x1] * fx * fy)
    off = (pts[:, 0] < 0) | (pts[:, 0] > w - 1) | (pts[:, 1] < 0) | (pts[:, 1] > h - 1)
    v = np.where(off, 0.0, v)
    v = np.where(finite, v, 1.0)
    return np.clip(v, 0.0, 1.0).astype(np.float32)


def visibility_weights(p_occ: np.ndarray, gain: float = GAIN, floor: float = FLOOR) -> np.ndarray:
    """``w = clamp(1 - gain * P_occ, floor, 1)``."""
    return np.clip(1.0 - gain * np.asarray(p_occ, np.float32), floor, 1.0).astype(np.float32)


MIN_SUPPORT = 3            # proposed: positive-weight points needed for a non-collinear 2-D fit
MIN_SUPPORT_WEIGHT_SCALE = 0.05  # proposed: normalized weight floor is scale/N (rejects 1e-4 at N=5, keeps dense N=106)
MIN_CONDITION = 1e-3       # proposed: second/first singular value of the weighted point spread


def _similarity(X: np.ndarray, Y: np.ndarray, wt: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """Raw weighted Umeyama on normalised weights: ``(2x3 matrix, signed scale)``. No support gate."""
    mx, my = (X * wt[:, None]).sum(0), (Y * wt[:, None]).sum(0)
    Xc, Yc = X - mx, Y - my
    var = float((wt * (Xc ** 2).sum(1)).sum())
    if var < 1e-9:
        return None, 0.0
    cov = (Yc * wt[:, None]).T @ Xc
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1.0
    R = U @ S @ Vt
    c = float((D * np.diag(S)).sum() / var)
    t = my - c * R @ mx
    return np.hstack([c * R, t[:, None]]).astype(np.float32), c


def weighted_similarity(src: np.ndarray, dst: np.ndarray,
                        w: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Closed-form weighted Umeyama: the 2x3 similarity minimising
    ``sum_k w_k ||M src_k - dst_k||^2`` (reflection excluded), with a positive scale.

    None (abstain) when fewer than MIN_SUPPORT points carry weight, when the weighted
    source points are (near-)collinear, or when the fitted scale is not positive."""
    X = np.asarray(src, np.float64).reshape(-1, 2)
    Y = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(X)
    if n < 2 or len(Y) != n:
        return None
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        return None
    wt = np.ones(n) if w is None else np.asarray(w, np.float64).reshape(-1)
    if wt.shape[0] != n or not np.all(np.isfinite(wt)) or np.any(wt < 0):
        return None
    s = wt.sum()
    if not np.isfinite(s) or s <= 1e-9:
        return None
    wt = wt / s
    if int((wt >= MIN_SUPPORT_WEIGHT_SCALE / n).sum()) < MIN_SUPPORT:
        return None
    sv_x = np.linalg.svd((X - (X * wt[:, None]).sum(0)) * np.sqrt(wt)[:, None], compute_uv=False)
    if sv_x[0] < 1e-9 or sv_x[1] < MIN_CONDITION * sv_x[0]:
        return None
    sv_y = np.linalg.svd((Y - (Y * wt[:, None]).sum(0)) * np.sqrt(wt)[:, None], compute_uv=False)
    if sv_y[0] < 1e-9 or sv_y[1] < MIN_CONDITION * sv_y[0]:
        return None
    M, c = _similarity(X, Y, wt)
    if M is None or not c > 0.0:
        return None
    return M


def apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    return (pts @ np.asarray(M, np.float32)[:, :2].T + np.asarray(M, np.float32)[:, 2]).astype(np.float32)


def decompose(M: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """(scale, rotation degrees, translation) of a similarity 2x3."""
    M = np.asarray(M, np.float64)
    return (float(np.hypot(M[0, 0], M[1, 0])),
            float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), M[:, 2].copy())


def compose_similarity(scale: float, deg: float, t: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[scale * np.cos(a), -scale * np.sin(a), t[0]],
                     [scale * np.sin(a), scale * np.cos(a), t[1]]], np.float32)


def alignment_condition(M: np.ndarray) -> float:
    """Condition number of an affine's linear part, or infinity when invalid."""
    try:
        A = np.asarray(M, np.float64).reshape(2, 3)[:, :2]
        if not np.isfinite(A).all():
            return float("inf")
        sv = np.linalg.svd(A, compute_uv=False)
        return float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else float("inf")
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return float("inf")


def regularize_alignment(M: np.ndarray, max_condition: float = 2.5) -> Optional[np.ndarray]:
    """Return a finite, positive-determinant affine with bounded conditioning."""
    try:
        raw = np.asarray(M).reshape(2, 3)
        A = np.asarray(raw, np.float64).copy()
    except (TypeError, ValueError):
        return None
    if not np.isfinite(A).all():
        return None
    linear = A[:, :2]
    det = float(np.linalg.det(linear))
    condition = alignment_condition(A)
    if det > 1e-4 and condition <= max_condition:
        return raw.copy()
    try:
        U, singular, Vt = np.linalg.svd(linear)
    except np.linalg.LinAlgError:
        return None
    rotation = U @ Vt
    if float(np.linalg.det(rotation)) < 0.0:
        U[:, -1] *= -1.0
        rotation = U @ Vt
    scale = max(float(np.sqrt(max(singular[0] * singular[-1], 0.0))), 0.0101)
    A[:, :2] = scale * rotation
    return A.astype(np.float32)


def blend_similarity(previous: np.ndarray, current: np.ndarray, amount: float) -> np.ndarray:
    """Interpolate two crop transforms by scale, shortest rotation and translation."""
    a = np.asarray(previous, np.float64).reshape(2, 3)
    b = np.asarray(current, np.float64).reshape(2, 3)
    amount = float(np.clip(amount, 0.0, 1.0))
    def polar(M):
        A = M[:, :2]
        U, singular, Vt = np.linalg.svd(A)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt
        return float(np.sqrt(max(singular[0] * singular[-1], 1e-12))), \
            float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    sa, aa = polar(a)
    sb, ab = polar(b)
    delta = (ab - aa + 180.0) % 360.0 - 180.0
    scale = float(np.exp((1.0 - amount) * np.log(sa) + amount * np.log(sb)))
    angle = np.radians(aa + amount * delta)
    out = np.array([[scale * np.cos(angle), -scale * np.sin(angle), 0.0],
                    [scale * np.sin(angle), scale * np.cos(angle), 0.0]], np.float64)
    out[:, 2] = (1.0 - amount) * a[:, 2] + amount * b[:, 2]
    return out.astype(np.float32)


def _lmeds_similarity(ref: np.ndarray, cur: np.ndarray, w: np.ndarray,
                      samples: int = 160) -> Tuple[Optional[np.ndarray], float]:
    """Least-median-of-squares similarity from two-point samples (deterministic).

    A starting fit from ALL points is already pulled toward whatever is stuck to
    the occluder, and IRLS started there stays pulled. A two-point sample drawn
    from the visible majority fits the head exactly; the sample whose (unweighted)
    MEDIAN residual over the pool is smallest is that one. Returns ``(M, median residual)``.
    """
    n = len(ref)
    rng = np.random.default_rng(12345)
    ok = np.where(w > 0.2)[0]
    pool = ok if len(ok) >= 4 else np.arange(n)
    best, best_med = None, float('inf')
    for _ in range(samples):
        i, j = rng.choice(pool, 2, replace=False)
        if float(np.linalg.norm(ref[i] - ref[j])) < 1e-3:
            continue
        M, c = _similarity(ref[[i, j]].astype(np.float64), cur[[i, j]].astype(np.float64), np.full(2, 0.5))
        if M is None or not c > 0.0:
            continue
        r = np.linalg.norm(apply(M, ref[pool]) - cur[pool], axis=1)
        med = float(np.median(r))
        if med < best_med:
            best, best_med = M, med
    return best, best_med


def consensus_transform(ref_pts: np.ndarray, cur_pts: np.ndarray, w: np.ndarray,
                        iters: int = 4, keep: float = 2.5) -> Optional[np.ndarray]:
    """Weighted similarity ref -> cur that the VISIBLE majority agrees on.

    A robust (least-median) start, then IRLS: points whose residual is large
    against that median are down-weighted, so a landmark that sits on the occluder
    (visible by probability, wrong in position) is voted out of the fit.
    """
    ref = np.asarray(ref_pts, np.float32).reshape(-1, 2)
    cur = np.asarray(cur_pts, np.float32).reshape(-1, 2)
    wt = np.asarray(w, np.float32).reshape(-1).copy()
    # The two-point LMedS start is only a seed. Never let it escape as a
    # solved transform when the visible weighted support is underdetermined.
    if weighted_similarity(ref, cur, wt) is None:
        return None
    M, med = _lmeds_similarity(ref, cur, wt)
    if M is None:
        return weighted_similarity(ref, cur, wt)
    scale = max(1.4826 * med, 0.5) * keep
    for _ in range(max(0, iters)):
        r = np.linalg.norm(apply(M, ref) - cur, axis=1)
        irls = np.where(r <= scale, 1.0, (scale / np.maximum(r, 1e-6)) ** 2)
        M2 = weighted_similarity(ref, cur, wt * irls)
        if M2 is None:
            break
        M = M2
    return M


@dataclass
class Observation:
    """A face's last good (unoccluded) observation, in frame pixels."""
    kps: np.ndarray                 # (5, 2)
    landmarks: np.ndarray           # (N, 2) dense (106 or 68), same layout as the current frame's


def reconstruct_keypoints(kps: np.ndarray, w_kps: np.ndarray,
                          landmarks: np.ndarray, w_landmarks: np.ndarray,
                          prior: Optional[Observation],
                          threshold: float = OCCLUDED_BELOW,
                          provenance: bool = False):
    """Replace each primary keypoint with ``w < threshold`` by the prior
    observation carried onto the current frame. Returns ``(kps, weights, n_rebuilt)``,
    or ``(kps, weights, n_rebuilt, predicted)`` with ``provenance=True`` where
    ``predicted[i]`` is True for every rebuilt (imputed, never measured) point.

    Without a usable prior (none, or a dense layout that does not match, or too
    few visible points to fit) nothing is rebuilt and the inputs come back as-is.
    """
    kps = np.asarray(kps, np.float32).reshape(5, 2).copy()
    w5 = np.asarray(w_kps, np.float32).reshape(5).copy()
    predicted = np.zeros(5, bool)

    def done(n):
        return (kps, w5, n, predicted) if provenance else (kps, w5, n)

    bad = np.where(w5 < threshold)[0]
    if len(bad) == 0 or prior is None:
        return done(0)
    lm = np.asarray(landmarks, np.float32).reshape(-1, 2)
    ref = np.asarray(prior.landmarks, np.float32).reshape(-1, 2)
    wl = np.asarray(w_landmarks, np.float32).reshape(-1)
    if lm.shape != ref.shape or wl.shape[0] != lm.shape[0]:
        return done(0)
    if int((wl >= threshold).sum()) < 8:
        return done(0)                    # not enough visible face to read the motion from
    T = consensus_transform(ref, lm, wl)
    if T is None:
        return done(0)
    carried = apply(T, np.asarray(prior.kps, np.float32).reshape(5, 2))
    kps[bad] = carried[bad]
    # A rebuilt point is a good estimate but not a measurement: it counts, at a
    # moderate weight, rather than at 1.0 or at its (near-zero) occluded weight.
    w5[bad] = 0.6
    predicted[bad] = True
    return done(int(len(bad)))


def solve_alignment(kps: np.ndarray, w_kps: np.ndarray, template: np.ndarray) -> Optional[np.ndarray]:
    """Weighted Umeyama of the five keypoints to the model template."""
    return weighted_similarity(np.asarray(kps, np.float32).reshape(5, 2),
                               np.asarray(template, np.float32).reshape(5, 2), w_kps)


CROP_CONVENTION = "2x3 similarity M: crop_xy = M @ [frame_x, frame_y, 1]; pixel-centre coordinates"


@dataclass(frozen=True)
class AlignmentQualification:
    """Record of one alignment decision: the matrix (None when abstaining), its support and why."""
    matrix: Optional[np.ndarray]
    crop_convention: str
    visible_support: int          # measured points: weight >= OCCLUDED_BELOW and not predicted
    predicted_support: int        # imputed points: never counted as measured coverage
    scale: float
    residual_median_px: Optional[float]
    condition: Optional[float]    # second / first singular value of the visible source spread
    fallback: bool
    reason: str


def qualify_alignment(kps: np.ndarray, w_kps: np.ndarray, template: np.ndarray,
                      predicted: Optional[np.ndarray] = None,
                      min_visible: int = MIN_SUPPORT) -> AlignmentQualification:
    """Fit the crop only from measured visible keypoints; abstain (fallback=True) otherwise.

    Predicted (imputed) points are excluded from the fit and from the support count, so a
    rebuilt point can help geometry but can never make a fit look better supported."""
    k = np.asarray(kps, np.float64).reshape(5, 2)
    t = np.asarray(template, np.float64).reshape(5, 2)
    w = np.asarray(w_kps, np.float64).reshape(5)
    pred = np.zeros(5, bool) if predicted is None else np.asarray(predicted, bool).reshape(5)
    if not (np.all(np.isfinite(k)) and np.all(np.isfinite(t)) and np.all(np.isfinite(w))):
        return AlignmentQualification(None, CROP_CONVENTION, 0, int(pred.sum()), 0.0, None, None, True,
                                      "non-finite input")
    visible = (w >= OCCLUDED_BELOW) & ~pred
    n_vis, n_pred = int(visible.sum()), int(pred.sum())

    def abstain(reason):
        return AlignmentQualification(None, CROP_CONVENTION, n_vis, n_pred, 0.0, None, None, True, reason)

    if n_vis < min_visible:
        return abstain("sparse visible support")
    M = weighted_similarity(k, t, np.where(visible, w, 0.0))
    if M is None:
        return abstain("degenerate fit: collinear, zero weight or non-positive scale")
    sv = np.linalg.svd((k[visible] - k[visible].mean(0)), compute_uv=False)
    resid = np.linalg.norm(apply(M, k[visible]) - t[visible], axis=1)
    return AlignmentQualification(M, CROP_CONVENTION, n_vis, n_pred, decompose(M)[0],
                                  float(np.median(resid)), float(sv[1] / sv[0]) if sv[0] > 0 else 0.0,
                                  False, "qualified")


class KinematicClamp:
    """Bound how far the alignment may move between frames while occluded.

    State is the previous accepted matrix and its per-frame velocity in
    (log-scale, rotation, translation). When the occluded fraction exceeds
    `engage_above`, the new matrix is pulled back to within `max_*` of the
    constant-velocity prediction; otherwise it passes through unchanged and just
    refreshes the state. The bounds are per frame and deliberately small: a head
    does not rescale 2% and turn 2 degrees between consecutive frames behind a
    hand unless the detector is wrong.
    """

    def __init__(self, engage_above: float = CLAMP_ABOVE_OCCLUSION,
                 max_log_scale: float = 0.02, max_deg: float = 1.5,
                 max_trans_frac: float = 0.01, crop: float = 256.0):
        self.engage_above = engage_above
        self.max_log_scale = max_log_scale
        self.max_deg = max_deg
        self.max_trans = max_trans_frac * crop
        self._prev: Optional[Tuple[float, float, np.ndarray]] = None
        self._vel = (0.0, 0.0, np.zeros(2))

    def reset(self) -> None:
        self._prev = None
        self._vel = (0.0, 0.0, np.zeros(2))

    def update(self, M: np.ndarray, occluded_fraction: float) -> np.ndarray:
        s, deg, t = decompose(M)
        ls = float(np.log(max(s, 1e-6)))
        if self._prev is None:
            self._prev = (ls, deg, t)
            return np.asarray(M, np.float32)
        pls, pdeg, pt = self._prev
        vls, vdeg, vt = self._vel
        if occluded_fraction > self.engage_above:
            pred = (pls + vls, pdeg + vdeg, pt + vt)
            ls = pred[0] + float(np.clip(ls - pred[0], -self.max_log_scale, self.max_log_scale))
            d_deg = (deg - pred[1] + 180.0) % 360.0 - 180.0
            deg = pred[1] + float(np.clip(d_deg, -self.max_deg, self.max_deg))
            d = t - pred[2]
            n = float(np.linalg.norm(d))
            t = pred[2] + (d * (self.max_trans / n) if n > self.max_trans else d)
        v_deg = (deg - pdeg + 180.0) % 360.0 - 180.0
        deg = (deg + 180.0) % 360.0 - 180.0
        self._vel = (ls - pls, v_deg, t - pt)
        self._prev = (ls, deg, t)
        return compose_similarity(float(np.exp(ls)), deg, t)

# ── 24 tracked points and the head they belong to (tracking stage 3, roop/point_stage.py) ─────────────
# Head coordinates: x right, y down, z towards the camera; the eye corners are about 1.09 apart.

UPPER, LOWER = slice(0, 16), slice(16, 24)
# The 106-point index of each point, measured on 50 near-frontal faces: left eye outer, inner, pupil; right eye
# inner, outer, pupil; left brow outer, mid, inner; right brow inner, mid, outer; nose bridge top, mid; temples;
# nose tip, wings; mouth corners; upper, lower lip; chin. Left and right are the picture's.
POINT_106 = (35, 39, 38, 89, 93, 88, 43, 49, 50, 102, 104, 101, 72, 73, 1, 17,
             86, 77, 83, 52, 61, 71, 53, 0)
_POINT_68 = (36, 39, range(36, 42), 42, 45, range(42, 48), 17, 19, 21, 22, 24, 26, 27, 28, None, None,
             30, 31, 35, 48, 54, 51, 57, None)
# Temples and chin: the jaw row of _REF3D_68 is lopsided (point 0 sits at y -0.553, its mirror 16 at 0.089).
_OWN_POINTS = {14: (-0.815, 0.47, -0.30), 15: (0.815, 0.47, -0.30), 23: (0.0, -1.41, 0.264)}
# The pupils follow the gaze, the brows and the mouth move by themselves.
STRUCTURAL_WEIGHT = np.array([1, 1, .5, 1, 1, .5, .6, .6, .6, .6, .6, .6, 1, 1, .6, .6,
                              .8, .6, .6, .2, .2, .1, .1, .2])

SEEN = 0.5                   # an upper point counts as visible from here on
MIN_UPPER = 6
# TAPNext++ reports 0.12 to 0.42 on covered points and 0.89 to 0.99 on clear ones (four real clips).
TRUST_VISIBILITY = (0.45, 0.80)
# Disagreement with the head, in eye distances, over which a tracked point stops counting. Eyes and nose are bone;
# a mouth corner may really be that far off.
TRUST_RIGID, TRUST_MOUTH = (0.08, 0.20), (0.35, 0.60)
KPS_POINTS = ((0, 1), (3, 4), (16,), (19,), (20,))      # the tracked points behind each of the five


def _generic_head() -> np.ndarray:
    from roop.face_3d_recon import _REF3D_68
    rows = [_OWN_POINTS[i] if row is None else _REF3D_68[row] if isinstance(row, int)
            else _REF3D_68[list(row)].mean(axis=0) for i, row in enumerate(_POINT_68)]
    return np.array(rows) * (1.0, -1.0, 1.0)


GENERIC_HEAD = _generic_head()


@dataclass(frozen=True)
class FaceHead:
    """One person's own 3D points."""
    points: np.ndarray                  # (24, 3)
    kps: np.ndarray                     # (5, 3): what the swap is placed by
    dense: Optional[np.ndarray] = None  # (106, 3)


@dataclass(frozen=True)
class HeadSolve:
    M: np.ndarray                             # (2, 3): the render's own fit of `kps`
    kps: np.ndarray                           # (5, 2) in frame pixels
    pose: Tuple[float, float, float]          # yaw, pitch, roll in degrees (head_pose.py), against the generic head
    params: np.ndarray                        # (6,): rotation vector, log scale, x, y
    trust: np.ndarray                         # (24,): 1 = the tracked position counts, 0 = the head's does


def _turned(params: np.ndarray, points3d: np.ndarray) -> np.ndarray:
    return np.exp(params[3]) * (np.asarray(points3d, np.float64) @ cv2.Rodrigues(params[:3])[0].T)


def project_head(params: np.ndarray, points3d: np.ndarray) -> np.ndarray:
    """Where head points (N, 3) land in the frame, (N, 2)."""
    return _turned(params, points3d)[:, :2] + params[4:]


def _first_guess(points3d: np.ndarray, points: np.ndarray, w: np.ndarray) -> Optional[np.ndarray]:
    """Weighted linear fit made into a rotation. The small ridge keeps a flat set of points solvable."""
    w = w / w.sum()
    mean3, mean2 = w @ points3d, w @ points
    X, Y = points3d - mean3, points - mean2
    A = np.linalg.solve((X * w[:, None]).T @ X + 1e-3 * np.eye(3), (X * w[:, None]).T @ Y).T
    U, D, Vt = np.linalg.svd(A, full_matrices=False)
    if D[0] < 1e-6:
        return None
    top = U @ Vt
    R = np.vstack([top, np.cross(top[0], top[1])])
    scale = D.mean()
    return np.concatenate([cv2.Rodrigues(R)[0].ravel(), [np.log(scale)], mean2 - scale * top @ mean3])


def _fit(points3d: np.ndarray, points: np.ndarray, w: np.ndarray, start: Optional[np.ndarray],
         eye3d: float) -> Optional[np.ndarray]:
    """Rotation, scale and position that put `points3d` on `points`: weighted, Huber, Gauss-Newton."""
    params = _first_guess(points3d, points, w) if start is None else np.array(start, np.float64)
    if params is None:
        return None
    counted = np.flatnonzero(w[UPPER] > 0)
    for _ in range(10):
        Y = _turned(params, points3d)
        r = points - Y[:, :2] - params[4:]
        size = np.linalg.norm(r, axis=1)
        limit = max(0.02 * eye3d * np.exp(params[3]), 1.345 * 1.4826 * float(np.median(size[counted])))
        h = w * np.minimum(1.0, limit / np.maximum(size, 1e-9))
        J = np.zeros((len(Y), 2, 6))
        J[:, 0, 1], J[:, 0, 2] = Y[:, 2], -Y[:, 1]
        J[:, 1, 0], J[:, 1, 2] = -Y[:, 2], Y[:, 0]
        J[:, :, 3] = Y[:, :2]
        J[:, 0, 4] = J[:, 1, 5] = 1.0
        H = np.einsum('n,nki,nkj->ij', h, J, J)
        step = np.linalg.solve(H + 1e-6 * np.diag(np.diag(H)) + 1e-12 * np.eye(6), np.einsum('n,nki,nk->i', h, J, r))
        if not np.all(np.isfinite(step)):
            return None
        params[:3] = cv2.Rodrigues(cv2.Rodrigues(step[:3])[0] @ cv2.Rodrigues(params[:3])[0])[0].ravel()
        params[3] += np.clip(step[3], -0.5, 0.5)
        params[4:] += step[4:]
        if np.abs(step[:4]).max() < 1e-6 and np.abs(step[4:]).max() < 1e-4:
            break
    return params if np.all(np.isfinite(params)) else None


def _lift(params: np.ndarray, points3d: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Frame points -> head points. Their depth is the inverse-distance mean of the 24 points around them."""
    known = _turned(params, points3d)
    d2 = ((points[:, None] - known[None, :, :2] - params[4:]) ** 2).sum(-1)
    near = 1.0 / (d2 + 1e-6)
    depth = near @ known[:, 2] / near.sum(1)
    return np.column_stack([points - params[4:], depth]) @ cv2.Rodrigues(params[:3])[0] / np.exp(params[3])


def fit_face_head(points: np.ndarray, kps: np.ndarray, dense: Optional[np.ndarray] = None) -> Optional[FaceHead]:
    """This person's 3D points from K clear frames: (K, 24, 2), (K, 5, 2) and (K, 106, 2). None without a usable one."""
    eye3d = float(np.linalg.norm(GENERIC_HEAD[[0, 1]].mean(0) - GENERIC_HEAD[[3, 4]].mean(0)))
    heads = []
    for k, (p, five) in enumerate(zip(np.asarray(points, np.float64), np.asarray(kps, np.float64))):
        lm = None if dense is None else np.asarray(dense[k], np.float64)
        if not (np.isfinite(p).all() and np.isfinite(five).all() and (lm is None or np.isfinite(lm).all())):
            continue
        params = _fit(GENERIC_HEAD, p, STRUCTURAL_WEIGHT, None, eye3d)
        if params is None:
            continue
        # what the generic head leaves over, taken in the picture's plane, belongs to this person
        left = np.column_stack([p - project_head(params, GENERIC_HEAD), np.zeros(24)])
        own = GENERIC_HEAD + left @ cv2.Rodrigues(params[:3])[0] / np.exp(params[3])
        heads.append((own, _lift(params, own, five), None if lm is None else _lift(params, own, lm)))
    if not heads:
        return None
    own, five, lm = zip(*heads)
    return FaceHead(np.median(own, 0), np.median(five, 0), None if dense is None else np.median(lm, 0))


def _ramp(x, low: float, high: float):
    return np.clip((np.asarray(x, np.float64) - low) / (high - low), 0.0, 1.0)


def solve_visibility_weighted_similarity(points: np.ndarray, visibility: np.ndarray, head: FaceHead,
                                         previous: Optional[HeadSolve] = None,
                                         image_size: int = 112) -> Optional[HeadSolve]:
    """The head's position from the points that are really seen, and the five swap points from it.

    A visible point that agrees with the head keeps its tracked place (an open mouth stays open), a hidden one takes
    the head's, and in between the two are blended. None when fewer than MIN_UPPER upper points are visible."""
    points = np.asarray(points, np.float64)
    good = np.isfinite(points).all(axis=1)
    vis = np.where(good, np.nan_to_num(np.clip(np.asarray(visibility, np.float64), 0.0, 1.0)), 0.0)
    points = np.where(good[:, None], points, 0.0)
    if int((vis[UPPER] >= SEEN).sum()) < MIN_UPPER:
        return None
    eye3d = float(np.linalg.norm(head.kps[1] - head.kps[0]))
    start = None if previous is None else previous.params
    params = _fit(head.points, points, STRUCTURAL_WEIGHT * vis ** 2, start, eye3d)
    if params is None:
        return None
    off = points - project_head(params, head.points)
    apart = np.linalg.norm(off, axis=1) / (eye3d * np.exp(params[3]))
    agrees = 1.0 - _ramp(apart, *TRUST_RIGID)
    agrees[19:] = 1.0 - _ramp(apart[19:], *TRUST_MOUTH)
    trust = _ramp(vis, *TRUST_VISIBILITY) * agrees
    kps = project_head(params, head.kps)
    for i, group in enumerate(KPS_POINTS):
        kps[i] += np.mean([trust[j] * off[j] for j in group], axis=0)
    return head_solve(params, kps, trust, image_size)


def head_solve(params: np.ndarray, kps: np.ndarray, trust: np.ndarray, image_size: int = 112) -> Optional[HeadSolve]:
    """The angles and the crop matrix that go with a head position and its five points."""
    from roop.face_util import _decompose_projection, estimate_norm
    pose = _decompose_projection((np.exp(params[3]) * cv2.Rodrigues(params[:3])[0][:2]).T)
    if pose is None:
        return None
    M = estimate_norm(kps.astype(np.float32), image_size)
    return HeadSolve(np.asarray(M), kps, tuple(pose[:3]), params, trust)
