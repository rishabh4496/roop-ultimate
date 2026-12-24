"""Which frames of a face are hard to place, and the stretches around them that are worth tracking (stage 3).

A frame is hard when the face finder was unsure or missed the face, the face is blurred or partly covered, or the head
turned or a point jumped since the frame before. Works on the face records tracking left behind and on numbers it
noted down while it had the picture; no model, no video. `roop/point_stage.py` is the only production caller.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Mapping, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from roop import visibility_alignment as va
from roop.stage2_plan import _field

MODES = ("off", "adaptive_fast", "full_shot", "ultra")

MIN_CONFIDENCE = 0.65
MIN_SHARPNESS = 0.60         # of this face's median in the shot
MAX_OVERLAP = 0.05           # share of the face box under another face
MASK_DROP = 0.15             # SAM 2 mask area against its median over MASK_WINDOW frames
MASK_WINDOW = 31
MAX_TURN = 8.0               # degrees since the frame before
MAX_JUMP = 0.08              # of the face width, after the head's own movement
LOWER_FACE_LIMIT = 0.10      # eye distances between the lower face and where the head puts it; 0.08 marks clean frames
JOIN, PAD = 20, 15
SHARP_SIZE = 96
_LOWER_FACE = slice(16, 21)  # nose tip, wings, mouth corners: lips and chin move when someone talks
_HEAD_FRAMES = 30            # clear frames the head is fitted on


def mode() -> str:
    """The `point_tracking` setting; anything unknown counts as off."""
    value = os.environ.get("ROOP_POINT_TRACKING", "off").strip().lower()
    return value if value in MODES else "off"


def face_sharpness(gray: Optional[np.ndarray], bbox: Any) -> Optional[float]:
    """Laplacian variance of the face at a fixed size, or None without a picture of it."""
    if gray is None:
        return None
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = (int(round(float(v))) for v in bbox)
    face = gray[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    if min(face.shape) < 2:
        return None
    small = cv2.resize(face, (SHARP_SIZE, SHARP_SIZE), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_32F).var())


class Signs(NamedTuple):
    """One entry per frame of the shot, from its first frame on."""
    hard: np.ndarray
    clear: np.ndarray        # really seen, and no sign


@dataclass(frozen=True)
class Stretch:
    first: int               # with the padding, inclusive
    last: int
    hard_first: int
    hard_last: int
    clear: Tuple[int, ...]   # its frames that show the face clearly


def _change(kps: np.ndarray, pairs: np.ndarray, widths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each (before, now): the head turn in degrees, and the largest leftover of the five points in face widths
    once the face's own shift, size and tilt are taken out."""
    from roop.face_util import solve_pose_5pt
    poses = np.array([solve_pose_5pt(k) or (np.nan,) * 3 for k in kps], np.float64).reshape(-1, 3)
    turn = np.abs((poses[pairs[:, 1]] - poses[pairs[:, 0]] + 180.0) % 360.0 - 180.0)
    z = kps[..., 0] + 1j * kps[..., 1]                       # a similarity is one complex factor and a shift
    a, b = z[pairs[:, 0]], z[pairs[:, 1]]
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    factor = (a.conj() * b).sum(1) / np.maximum((np.abs(a) ** 2).sum(1), 1e-9)
    left = np.abs(b - factor[:, None] * a).max(1)
    return np.nan_to_num(turn).max(1), np.nan_to_num(left / np.maximum(widths[pairs[:, 1]], 1.0))


def lower_face_miss(points: np.ndarray, head: va.FaceHead) -> np.ndarray:
    """(F, 24, 2) -> how far the lower face is from where the upper points put it, in eye distances.

    The upper points give a linear map of the head to the picture. It is one matrix for all frames, so a long shot
    costs as little as a short one; the exact solve is only needed on the frames that are tracked."""
    X = np.column_stack([head.points, np.ones(24)])
    w = va.STRUCTURAL_WEIGHT[va.UPPER, None]
    up = X[va.UPPER]
    fit = np.linalg.solve((up * w).T @ up + 1e-3 * np.diag([1.0, 1.0, 1.0, 0.0]), (up * w).T)     # (4, 16)
    eyes = head.kps[1] - head.kps[0]
    miss = []
    for some in np.array_split(points, max(1, len(points) // 1024)):
        A = np.einsum("ij,fjk->fik", fit, some[:, va.UPPER])
        placed = np.einsum("pi,fik->fpk", X[_LOWER_FACE], A)
        off = np.linalg.norm(some[:, _LOWER_FACE] - placed, axis=2)
        scale = np.linalg.norm(A[:, :3], axis=(1, 2)) / np.sqrt(2.0)
        miss.append(np.median(off, axis=1) / np.maximum(scale * np.linalg.norm(eyes), 1e-6))
    return np.concatenate(miss)


def signs(faces: Mapping[int, Any], first: int, last: int, overlap: Optional[Mapping[int, float]] = None,
          mask_area: Optional[Mapping[int, float]] = None, full: bool = False) -> Signs:
    """One person's face records in one shot, {frame: face}. `overlap` is the share of the face box under somebody
    else, `mask_area` the size of the person's SAM 2 mask; both per frame and optional. `full`: every frame is hard."""
    n = last - first + 1
    hard, clear = np.zeros(n, bool), np.zeros(n, bool)
    frames = [f for f in sorted(faces) if first <= f <= last and _field(faces[f], "kps") is not None]
    if not frames:
        return Signs(hard, clear)
    rows = [faces[f] for f in frames]
    at = np.array(frames) - first
    invented = np.array([bool(_field(x, "_interpolated") or _field(x, "_coasted")) for x in rows])
    score = np.array([1.0 if s is None else float(s) for s in (_field(x, "det_score") for x in rows)])
    sign = invented | ~(score >= MIN_CONFIDENCE)

    sharp = np.array([np.nan if v is None else float(v) for v in (_field(x, "_sharp") for x in rows)])
    known = ~invented & np.isfinite(sharp)
    if known.any():
        sign |= known & (sharp < MIN_SHARPNESS * np.median(sharp[known]))
    if overlap:
        sign |= np.array([overlap.get(f, 0.0) for f in frames]) > MAX_OVERLAP
    if mask_area:
        area = np.array([mask_area.get(f, 0.0) for f in frames], np.float64)
        half = MASK_WINDOW // 2
        usual = np.array([np.median(area[max(0, i - half):i + half + 1]) for i in range(len(area))])
        sign |= area < (1.0 - MASK_DROP) * usual

    kps = np.array([np.asarray(_field(x, "kps"), np.float64) for x in rows])
    boxes = np.array([np.asarray(_field(x, "bbox"), np.float64) for x in rows])
    now = np.flatnonzero(np.diff(at) == 1) + 1
    if len(now):
        turn, jump = _change(kps, np.column_stack([now - 1, now]), boxes[:, 2] - boxes[:, 0])
        sign[now] |= (turn > MAX_TURN) | (jump > MAX_JUMP)

    dense = [_field(x, "landmark_2d_106") for x in rows]
    usable = np.array([d is not None and np.shape(d) == (106, 2) for d in dense])
    good = np.flatnonzero(usable & ~sign)
    if len(good):
        pick = good[np.linspace(0, len(good) - 1, min(_HEAD_FRAMES, len(good))).astype(int)]
        index = list(va.POINT_106)
        head = va.fit_face_head(np.array([np.asarray(dense[i])[index] for i in pick]), kps[pick])
        if head is not None:
            some = np.flatnonzero(usable)
            miss = lower_face_miss(np.array([np.asarray(dense[i], np.float64)[index] for i in some]), head)
            sign[some] |= miss > LOWER_FACE_LIMIT
    hard[at] = True if full else sign
    clear[at] = ~sign
    return Signs(hard, clear)


def stretches(hard: np.ndarray, clear: np.ndarray, first: int, join: int = JOIN, pad: int = PAD) -> List[Stretch]:
    """Hard frames fewer than `join` frames apart are one stretch, with `pad` frames before and after it. Where two
    paddings would overlap they are cut in the middle, so no frame is corrected twice."""
    runs: List[List[int]] = []
    for f in np.flatnonzero(hard).tolist():
        if runs and f - runs[-1][1] - 1 < join:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    out = []
    for i, (a, b) in enumerate(runs):
        lo = max(0, a - pad, (runs[i - 1][1] + a) // 2 + 1 if i else 0)
        hi = min(len(hard) - 1, b + pad, (b + runs[i + 1][0]) // 2 if i + 1 < len(runs) else len(hard))
        seen = tuple(int(f) + first for f in np.flatnonzero(clear[lo:hi + 1]) + lo)
        out.append(Stretch(lo + first, hi + first, a + first, b + first, seen))
    return out
