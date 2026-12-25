"""Detection-to-track association cost for the whole-clip pre-pass.

`procmgr_tracking._precompute_tracks._consume` solves a Hungarian assignment
between this frame's detections and the live tracks. The cost it has always used
is `legacy_cost` below, lifted out unchanged so that it and the candidate share
one definition and one test:

    clean face :  (1 - IoU) + cosine_distance        (gated: IoU >= IOU_MIN and
                                                       cosine_distance <= EMB_MAX)
    dirty face :  (1 - IoU)                          (gated: IoU >= IOU_MIN)

A "dirty" face is one whose recognition crop is mostly its neighbour
(`roop/face_contact.py`). Its embedding measures the pair, so the legacy rule
ignores appearance for it entirely and leaves position to decide. That is the
right call when the reading is HALF the neighbour; it throws away evidence when
the reading is a fifth of it -- the contamination census (Stage 16,
`app/tests/probe_bystander_stage16.py`) found that at 0.2-0.4 crop overlap the
embedding still prefers the right person by a median 0.45 cosine, and only past
~0.4 does it stop being usable.

`composite_cost` divides the weighted sum by the weights of its available
terms. Cosine and generalized-IoU costs are mapped to [0, 1]; keypoint residual
is normalized by box diagonal and capped at 1; yaw/pitch/roll use wrapped
degrees and RMS distance normalized by 180. Missing or invalid optional terms
are omitted. Identity and IoU remain hard gates. This pre-pass receives only
box/velocity history, not predictive covariance, so it does not claim a
Mahalanobis motion gate.

Nothing here touches a model or a frame; the caller supplies numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np


INF_COST = 1e5          # what `_consume` writes for "not a candidate"


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in b[:4])
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = (max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
             + max(0.0, bx1 - bx0) * max(0.0, by1 - by0) - inter)
    return inter / union if union > 1e-9 else 0.0


def giou(a: Sequence[float], b: Sequence[float]) -> float:
    """Generalised IoU in [-1, 1]. Unlike IoU it still ranks two DISJOINT boxes
    (by how far apart they are), which is what lets a track whose box the
    detector missed by a few pixels prefer the nearer of two candidates."""
    ax0, ay0, ax1, ay1 = (float(v) for v in a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in b[:4])
    inter_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = inter_w * inter_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    if union <= 1e-9:
        return -1.0
    hull = (max(ax1, bx1) - min(ax0, bx0)) * (max(ay1, by1) - min(ay0, by0))
    if hull <= 1e-9:
        return -1.0
    return inter / union - (hull - union) / hull


def mahalanobis_bbox(detection: Sequence[float], prior: Sequence[float], covariance=None) -> Optional[float]:
    """Finite Mahalanobis distance in centre/log-size space, with a box-scale fallback."""
    try:
        det = np.asarray(detection, dtype=np.float64).reshape(4)
        pred = np.asarray(prior, dtype=np.float64).reshape(4)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not np.isfinite(det).all() or not np.isfinite(pred).all()
            or det[2] <= det[0] or det[3] <= det[1]
            or pred[2] <= pred[0] or pred[3] <= pred[1]):
        return None
    def measurement(box):
        return np.array(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5,
                         np.log(max(box[2] - box[0], 1e-6)),
                         np.log(max(box[3] - box[1], 1e-6))), dtype=np.float64)
    residual = measurement(det) - measurement(pred)
    try:
        cov = None if covariance is None else np.asarray(covariance, dtype=np.float64)
        if cov is None or cov.shape != (4, 4) or not np.isfinite(cov).all():
            width, height = pred[2] - pred[0], pred[3] - pred[1]
            cov = np.diag((max(width * 0.15, 1.0) ** 2,
                           max(height * 0.15, 1.0) ** 2, 0.15 ** 2, 0.15 ** 2))
        cov = (cov + cov.T) * 0.5
        cov += np.eye(4, dtype=np.float64) * 1e-9
        solved = np.linalg.solve(cov, residual)
        squared = float(residual @ solved)
    except (TypeError, ValueError, np.linalg.LinAlgError, OverflowError):
        return None
    return float(np.sqrt(max(0.0, squared))) if np.isfinite(squared) else None


def multicue_cost(det_bbox: Sequence[float], prior_bbox: Sequence[float],
                  cos_dist: Optional[float], mahalanobis: Optional[float],
                  weights=(0.4, 0.3, 0.3)) -> Optional[float]:
    """Normalized appearance, motion and GIoU cost; unavailable cues are omitted."""
    try:
        values = tuple(float(value) for value in weights)
        a = np.asarray(det_bbox, dtype=np.float64).reshape(4)
        b = np.asarray(prior_bbox, dtype=np.float64).reshape(4)
    except (TypeError, ValueError, OverflowError):
        return None
    if (len(values) != 3 or not all(np.isfinite(x) and x >= 0.0 for x in values)
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or a[2] <= a[0] or a[3] <= a[1] or b[2] <= b[0] or b[3] <= b[1]):
        return None
    terms = [(values[2], float(np.clip((1.0 - giou(a, b)) * 0.5, 0.0, 1.0)))]
    if cos_dist is not None:
        try:
            app = float(cos_dist)
        except (TypeError, ValueError, OverflowError):
            app = np.nan
        if np.isfinite(app) and 0.0 <= app <= 2.0 and values[0] > 0.0:
            terms.append((values[0], app * 0.5))
    if mahalanobis is not None:
        try:
            motion = float(mahalanobis)
        except (TypeError, ValueError, OverflowError):
            motion = np.nan
        if np.isfinite(motion) and motion >= 0.0 and values[1] > 0.0:
            terms.append((values[1], min(1.0, motion / 3.644)))
    total = sum(weight for weight, _ in terms if weight > 0.0)
    if not np.isfinite(total) or total <= 0.0:
        return None
    cost = sum(weight * value for weight, value in terms if weight > 0.0) / total
    return float(cost) if np.isfinite(cost) else None


def prototype_update_allowed(face: Any, other_faces=()) -> bool:
    """Freeze a track's appearance EMA on crop occlusion or any pair IoU > 0.10."""
    try:
        if float(face.get('occlusion_ratio', face.get('_emb_contam', 0.0)) or 0.0) > 0.15:
            return False
        box = np.asarray(face.get('bbox'), dtype=np.float64).reshape(4)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return True
    if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        return True
    for other in other_faces:
        if other is face:
            continue
        try:
            other_box = np.asarray(other.get('bbox'), dtype=np.float64).reshape(4)
            overlap = iou(box, other_box)
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(overlap) and overlap > 0.10:
            return False
    return True


def cosine_distance(a: Any, b: Any) -> float:
    a = np.asarray(a, np.float32).reshape(-1)
    b = np.asarray(b, np.float32).reshape(-1)
    if a.shape != b.shape or a.size == 0 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return 2.0
    d = float(np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)))
    if not np.isfinite(d) or d <= 1e-9:
        return 1.0
    val = float(1.0 - np.dot(a.astype(np.float64), b.astype(np.float64)) / d)
    return 2.0 if not np.isfinite(val) else float(np.clip(val, 0.0, 2.0))


def legacy_cost(box_iou: float, cos_dist: float, dirty: bool,
                iou_min: float, emb_max: float, frozen: bool = False) -> Optional[float]:
    """The cost `_consume` has always used. ``None`` = not a candidate.

    Kept bit-for-bit: `tests/test_association_cost.py` pins the four branches.
    `frozen` (`identity_lock.verification_frozen`): the embedding may not refuse this pair, but it still counts, so a
    face that reads like the track wins against one that does not.
    """
    if box_iou < iou_min:
        return None
    if cos_dist > emb_max and not dirty and not frozen:
        return None
    return (1.0 - box_iou) if dirty else ((1.0 - box_iou) + cos_dist)


def uncross_shared_crops(assigned: Dict[int, int], cost: np.ndarray, distance: np.ndarray,
                         dirty: Sequence[bool], min_gain: float) -> Dict[int, int]:
    """Undo a position-only pairing in which two shared crops each read as the OTHER one's track.

    A single such reading proves nothing: a shared crop reads as the neighbour one time in seven. Two at once, adding
    up to more than `min_gain`, are two people who changed sides while one hid the other. `cost` >= INF_COST marks a
    pair position does not allow; those are never made.
    """
    out = dict(assigned)
    rows = [r for r in out if dirty[r]]
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            ta, tb = out[a], out[b]
            if cost[a, tb] >= INF_COST or cost[b, ta] >= INF_COST:
                continue
            gain_a, gain_b = distance[a, ta] - distance[a, tb], distance[b, tb] - distance[b, ta]
            if gain_a > 0 and gain_b > 0 and gain_a + gain_b > min_gain:
                out[a], out[b] = tb, ta
    return out


@dataclass(frozen=True)
class CostWeights:
    identity: float = 1.0
    iou: float = 1.0
    kpt: float = 0.5
    pose: float = 0.25
    # identity reliability r(c): 1 below contam_full, linearly down to
    # contam_floor at contam_zero, flat beyond.
    contam_full: float = 0.30
    contam_zero: float = 0.60
    contam_floor: float = 0.25


def identity_reliability(contam: float, w: CostWeights) -> float:
    c = float(contam or 0.0)
    if c <= w.contam_full:
        return 1.0
    if c >= w.contam_zero:
        return w.contam_floor
    t = (c - w.contam_full) / max(w.contam_zero - w.contam_full, 1e-9)
    return 1.0 - t * (1.0 - w.contam_floor)


def propagate_kps(kps: Optional[np.ndarray], last_bbox: Optional[np.ndarray],
                  pred_bbox: np.ndarray) -> Optional[np.ndarray]:
    """The track's last keypoints carried onto its predicted box (translate by the
    centre displacement, scale by the size ratio). The cheap stand-in for optical
    flow when no flow state exists; a flow-propagated set can be passed instead."""
    if kps is None or last_bbox is None:
        return None
    k = np.asarray(kps, np.float32).reshape(-1, 2)
    lb = np.asarray(last_bbox, np.float32)
    pb = np.asarray(pred_bbox, np.float32)
    lw, lh = max(lb[2] - lb[0], 1e-3), max(lb[3] - lb[1], 1e-3)
    pw, ph = max(pb[2] - pb[0], 1e-3), max(pb[3] - pb[1], 1e-3)
    lc = np.array([(lb[0] + lb[2]) * 0.5, (lb[1] + lb[3]) * 0.5], np.float32)
    pc = np.array([(pb[0] + pb[2]) * 0.5, (pb[1] + pb[3]) * 0.5], np.float32)
    return ((k - lc) * np.array([pw / lw, ph / lh], np.float32) + pc).astype(np.float32)


def composite_cost(det_bbox: Sequence[float], det_kps: Optional[np.ndarray],
                   det_pose: Optional[np.ndarray], cos_dist: float,
                   contam: float, dirty: bool,
                   prior_bbox: Sequence[float], prior_kps: Optional[np.ndarray],
                   prior_pose: Optional[np.ndarray],
                   iou_min: float, emb_max: float,
                   w: CostWeights = CostWeights()) -> Optional[float]:
    """Return a weighted mean of finite, available normalized terms.

    IoU and cosine gates remain hard gates. No motion innovation is available
    in this caller's bbox/velocity-only prepass state, so this cost makes no
    Mahalanobis-motion claim.
    """
    try:
        det_box = np.asarray(det_bbox, dtype=np.float64).reshape(-1)
        prior_box = np.asarray(prior_bbox, dtype=np.float64).reshape(-1)
        cosine_distance = float(cos_dist)
        iou_threshold = float(iou_min)
        embedding_threshold = float(emb_max)
        weights = tuple(float(getattr(w, name)) for name in
                        ('identity', 'iou', 'kpt', 'pose'))
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None
    if (det_box.size != 4 or prior_box.size != 4
            or not np.isfinite(det_box).all() or not np.isfinite(prior_box).all()
            or det_box[2] <= det_box[0] or det_box[3] <= det_box[1]
            or prior_box[2] <= prior_box[0] or prior_box[3] <= prior_box[1]
            or not np.isfinite(cosine_distance) or not 0.0 <= cosine_distance <= 2.0
            or not np.isfinite(iou_threshold) or not 0.0 <= iou_threshold <= 1.0
            or not np.isfinite(embedding_threshold)
            or not 0.0 <= embedding_threshold <= 2.0
            or not all(np.isfinite(value) and value >= 0.0 for value in weights)):
        return None

    b_iou = iou(det_box, prior_box)
    if not np.isfinite(b_iou) or b_iou < iou_threshold:
        return None
    if cosine_distance > embedding_threshold and not dirty:
        return None
    try:
        reliability = identity_reliability(contam, w)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(reliability):
        return None

    weighted_terms = []
    identity_weight = weights[0] * float(reliability)
    if identity_weight > 0.0:
        weighted_terms.append((identity_weight, cosine_distance / 2.0))
    if weights[1] > 0.0:
        # Generalized IoU is in [-1, 1], so this maps its cost to [0, 1].
        overlap_cost = (1.0 - giou(det_box, prior_box)) / 2.0
        if not np.isfinite(overlap_cost):
            return None
        weighted_terms.append((weights[1], float(np.clip(overlap_cost, 0.0, 1.0))))

    if det_kps is not None and prior_kps is not None and weights[2] > 0.0:
        try:
            detected_points = np.asarray(det_kps, dtype=np.float64).reshape(-1, 2)
            prior_points = np.asarray(prior_kps, dtype=np.float64).reshape(-1, 2)
            if (detected_points.shape == prior_points.shape and detected_points.size
                    and np.isfinite(detected_points).all()
                    and np.isfinite(prior_points).all()):
                diagonal = max(float(np.hypot(det_box[2] - det_box[0],
                                              det_box[3] - det_box[1])), 1.0)
                residual = float(np.mean(np.linalg.norm(
                    detected_points - prior_points, axis=1))) / diagonal
                if np.isfinite(residual):
                    weighted_terms.append((weights[2], float(np.clip(residual, 0.0, 1.0))))
        except (TypeError, ValueError, OverflowError):
            pass

    if det_pose is not None and prior_pose is not None and weights[3] > 0.0:
        try:
            detected_pose = np.asarray(det_pose, dtype=np.float64).reshape(-1)
            prior_pose_array = np.asarray(prior_pose, dtype=np.float64).reshape(-1)
            if (detected_pose.shape == prior_pose_array.shape == (3,)
                    and np.isfinite(detected_pose).all()
                    and np.isfinite(prior_pose_array).all()):
                # face_analyser's yaw/pitch/roll contract is degrees.
                pose_delta = (detected_pose - prior_pose_array + 180.0) % 360.0 - 180.0
                pose_cost = float(np.sqrt(np.mean(pose_delta * pose_delta)) / 180.0)
                if np.isfinite(pose_cost):
                    weighted_terms.append((weights[3], float(np.clip(pose_cost, 0.0, 1.0))))
        except (TypeError, ValueError, OverflowError):
            pass

    total_weight = sum(weight for weight, _cost in weighted_terms)
    if not np.isfinite(total_weight) or total_weight <= 0.0:
        return None
    return float(sum(weight * term for weight, term in weighted_terms) / total_weight)
