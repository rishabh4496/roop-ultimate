"""Which frames of a face are hard to place, and the stretches around them that are worth tracking (stage 3).

A frame is hard when the face finder was unsure or missed the face, the face is blurred or partly covered, or the head
turned or a point jumped since the frame before. Works on the face records tracking left behind and on numbers it
noted down while it had the picture; no model, no video. `roop/point_stage.py` is the only production caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from roop import tracking_config, visibility_alignment as va
from roop.stage2_plan import _field

MIN_CONFIDENCE = 0.65
MIN_SHARPNESS = 0.60         # of this face's median in the shot
MAX_OVERLAP = 0.05           # share of the face box under another face
MASK_DROP = 0.15             # SAM 2 mask area against its median over MASK_WINDOW frames
MASK_WINDOW = 31
MAX_TURN = 8.0               # degrees since the frame before
MAX_JUMP = 0.08              # of the face width, after the head's own movement
LOWER_FACE_LIMIT = 0.10      # eye distances between the lower face and where the head puts it; 0.08 marks clean frames
ADAPTIVE_LOWER_FACE_LIMIT = 0.25  # adaptive_fast: 0.10-0.15 fired at the background occlusion rate on real footage
LOOK_CELLS = (14, 7)         # the lower face as so many grey cells
LOOK_LIMIT = 20.0            # grey levels; 14 real clips: calm faces 1 to 14, a hand over the mouth 39 to 175
ADAPTIVE_LOOK_LIMIT = 39.0   # adaptive_fast: lower edge of measured hand-over-mouth changes
_LOOK_STEPS = np.array([4, 6, 9, 13, 19, 28, 42, 63, 94, 141, 211])     # frames before and after that are compared
JOIN, PAD = 20, 15
ADAPTIVE_JOIN, ADAPTIVE_PAD = 10, 8
ADAPTIVE_MIN_RUN = 2         # adaptive_fast: ignore isolated 1-frame spikes
LONG, JOINT = 150, 4         # frames after which tracking starts again on a clear frame, and how far inside a clear run
SHARP_SIZE = 96
_LOWER_FACE = slice(16, 21)  # nose tip, wings, mouth corners: lips and chin move when someone talks
_HEAD_FRAMES = 30            # clear frames the head is fitted on


def mode() -> str:
    """The `tracking_speed_mode` setting; anything unknown counts as off."""
    return tracking_config.current().speed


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


def face_look(gray: Optional[np.ndarray], kps: Any) -> Optional[np.ndarray]:
    """What the lower face looks like: LOOK_CELLS grey cells below the nose, against the brightness around the eyes."""
    from roop.face_util import estimate_norm
    kps = np.asarray(kps, np.float32)
    if gray is None or not np.isfinite(kps).all():
        return None
    M = np.asarray(estimate_norm(kps, 112)) * (48 / 112)
    face = cv2.warpAffine(gray, M, (48, 48), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lower = cv2.resize(face[32:46, 10:38].astype(np.float32), LOOK_CELLS, interpolation=cv2.INTER_AREA)
    return np.round(lower.ravel() - np.median(face[12:30, 12:36])).astype(np.int16)


def look_change(looks: np.ndarray) -> np.ndarray:
    """(F, cells) -> how far each look is from one before AND one after it that look alike, in grey levels.

    A hand or another face over the mouth comes and goes, and the mouth is the same before and after. A head that turns
    slowly or a mouth that talks does not do that: only a few cells change, or the look does not come back.
    shortcut: a cover that lasts to the end of the shot, or longer than twice the largest step, is not seen as one."""
    F = np.asarray(looks, np.float32)
    n, rank = len(F), int(0.7 * F.shape[1])

    def apart(a, b):
        return np.partition(np.abs(a - b), rank, axis=-1)[..., rank]

    out = []
    for some in np.array_split(np.arange(n), max(1, n // 256)):
        before, after = some[:, None] - _LOOK_STEPS, some[:, None] + _LOOK_STEPS
        a, b = F[np.maximum(before, 0)], F[np.minimum(after, n - 1)]
        here = F[some][:, None]
        left = np.where(before >= 0, apart(here, a), -np.inf)
        right = np.where(after < n, apart(here, b), -np.inf)
        both = np.minimum(left[:, :, None], right[:, None]) - apart(a[:, :, None], b[:, None])
        out.append(np.maximum(both.reshape(len(some), -1).max(1), 0.0))
    return np.concatenate(out)


class Signs(NamedTuple):
    """One entry per frame of the shot, from its first frame on."""
    hard: np.ndarray
    clear: np.ndarray        # really seen, and no sign
    filled: np.ndarray       # not looked at on purpose (a detection interval above 1), and no sign
    fallback: Optional[np.ndarray] = None  # adaptive_fast only: non-strict, non-spike, non-invented frames
    cue_counts: Optional[Mapping[str, int]] = None


@dataclass(frozen=True)
class Stretch:
    first: int               # with the padding, inclusive
    last: int
    hard_first: int
    hard_last: int
    clear: Tuple[int, ...]   # its frames that show the face clearly
    filled: Tuple[int, ...] = ()
    fallback: Tuple[int, ...] = ()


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


def _drop_short(mask: np.ndarray, at: np.ndarray, min_run: int) -> np.ndarray:
    """Keep only runs of at least `min_run` consecutive frames."""
    if min_run <= 1 or not mask.any():
        return mask
    idx = np.flatnonzero(mask)
    keep = np.zeros_like(mask)
    for run in np.split(idx, np.flatnonzero(np.diff(at[idx]) > 1) + 1):
        if len(run) >= min_run:
            keep[run] = True
    return keep


def signs(faces: Mapping[int, Any], first: int, last: int, overlap: Optional[Mapping[int, float]] = None,
          mask_area: Optional[Mapping[int, float]] = None, full: bool = False, stride: int = 1,
          adaptive: bool = False) -> Signs:
    """One person's face records in one shot, {frame: face}. `overlap` is the share of the face inside somebody
    else's, `mask_area` the size of the person's SAM 2 mask; both per frame and optional. `full`: every frame is hard.
    `stride`: the face was looked for on every so many frames only, so shorter gaps say nothing about it.
    `adaptive`: adaptive_fast rules — cover and loss signs only, higher thresholds, no single-frame spikes."""
    n = last - first + 1
    hard, clear, filled = np.zeros((3, n), bool)
    frames = [f for f in sorted(faces) if first <= f <= last and _field(faces[f], "kps") is not None]
    cue_counts = {}
    if not frames:
        return Signs(hard, clear, filled, cue_counts)
    rows = [faces[f] for f in frames]
    at = np.array(frames) - first
    invented = np.array([bool(_field(x, "_interpolated") or _field(x, "_coasted")) for x in rows])
    score = np.array([1.0 if s is None else float(s) for s in (_field(x, "det_score") for x in rows)])
    run = np.cumsum(np.r_[0, (np.diff(at) != 1) | np.diff(invented)])
    skipped = invented & (np.bincount(run)[run] < stride)
    invented_cue = invented & ~skipped
    low_conf_cue = ~skipped & ~(score >= MIN_CONFIDENCE)
    sign = invented_cue | low_conf_cue
    cue_counts["invented"] = int(invented_cue.sum())
    cue_counts["low_conf"] = int(low_conf_cue.sum())

    sharp = np.array([np.nan if v is None else float(v) for v in (_field(x, "_sharp") for x in rows)])
    known = ~invented & np.isfinite(sharp)
    blur_hit = known & (sharp < MIN_SHARPNESS * np.median(sharp[known])) if known.any() else np.zeros(len(rows), bool)
    cue_counts["blur"] = int(blur_hit.sum())
    if overlap:
        share = np.array([overlap.get(f, 0.0) for f in frames])
        overlap_cue = share > MAX_OVERLAP + np.percentile(share, 10)  # cheeks that touch all the time are no cover
        sign |= overlap_cue
    else:
        overlap_cue = np.zeros(len(rows), bool)
    cue_counts["overlap"] = int(overlap_cue.sum())
    if mask_area:
        area = np.array([mask_area.get(f, 0.0) for f in frames], np.float64)
        half = MASK_WINDOW // 2
        usual = np.array([np.median(area[max(0, i - half):i + half + 1]) for i in range(len(area))])
        mask_drop_cue = area < (1.0 - MASK_DROP) * usual
        sign |= mask_drop_cue
    else:
        mask_drop_cue = np.zeros(len(rows), bool)
    cue_counts["mask_drop"] = int(mask_drop_cue.sum())

    kps = np.array([np.asarray(_field(x, "kps"), np.float64) for x in rows])
    boxes = np.array([np.asarray(_field(x, "bbox"), np.float64) for x in rows])
    turn_jump_hit = np.zeros(len(rows), bool)
    now = np.flatnonzero(np.diff(at) == 1) + 1
    turn_cue, jump_cue = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    if len(now):
        turn, jump = _change(kps, np.column_stack([now - 1, now]), boxes[:, 2] - boxes[:, 0])
        turn_cue[now], jump_cue[now] = turn > MAX_TURN, jump > MAX_JUMP
        turn_jump_hit[now] = turn_cue[now] | jump_cue[now]
    cue_counts["turn"] = int(turn_cue.sum())
    cue_counts["jump"] = int(jump_cue.sum())

    strict_sign = sign | blur_hit | turn_jump_hit
    raw_ad = sign.copy()
    looks = [None if invented[i] else _field(x, "_look") for i, x in enumerate(rows)]
    seen = np.array([i for i, v in enumerate(looks) if v is not None], int)
    appearance_cue = np.zeros(len(rows), bool)
    if len(seen):
        look_vals = look_change(np.stack([looks[i] for i in seen]))
        appearance_cue[seen] = look_vals > LOOK_LIMIT
        strict_sign[seen] |= appearance_cue[seen]
        raw_ad[seen] |= look_vals > ADAPTIVE_LOOK_LIMIT
    cue_counts["appearance"] = int(appearance_cue.sum())

    dense = [_field(x, "landmark_2d_106") for x in rows]
    usable = np.array([d is not None and np.shape(d) == (106, 2) for d in dense])
    good = np.flatnonzero(usable & ~strict_sign & ~skipped)
    lower_miss_cue = np.zeros(len(rows), bool)
    if len(good):
        pick = good[np.linspace(0, len(good) - 1, min(_HEAD_FRAMES, len(good))).astype(int)]
        index = list(va.POINT_106)
        head = va.fit_face_head(np.array([np.asarray(dense[i])[index] for i in pick]), kps[pick])
        if head is not None:
            some = np.flatnonzero(usable)
            miss = lower_face_miss(np.array([np.asarray(dense[i], np.float64)[index] for i in some]), head)
            lower_miss_cue[some] = miss > LOWER_FACE_LIMIT
            strict_sign[some] |= lower_miss_cue[some]
            raw_ad[some] |= miss > ADAPTIVE_LOWER_FACE_LIMIT
    cue_counts["lower_miss"] = int(lower_miss_cue.sum())
    clear[at] = ~strict_sign & ~skipped
    filled[at] = ~strict_sign & skipped
    if adaptive:
        hard[at] = True if full else _drop_short(raw_ad, at, ADAPTIVE_MIN_RUN)
        fallback = np.zeros(n, bool)
        fallback[at] = ~raw_ad & ~skipped & ~invented
        return Signs(hard, clear, filled, fallback, cue_counts)
    hard[at] = True if full else strict_sign
    return Signs(hard, clear, filled, None, cue_counts)


def stretches(hard: np.ndarray, clear: np.ndarray, first: int, join: int = JOIN, pad: int = PAD,
              filled: Optional[np.ndarray] = None, fallback: Optional[np.ndarray] = None) -> List[Stretch]:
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
        seen, skipped, loose = (() if x is None else tuple((np.flatnonzero(x[lo:hi + 1]) + lo + first).tolist())
                                for x in (clear, filled, fallback))
        out.append(Stretch(lo + first, hi + first, a + first, b + first, seen, skipped, loose))
    return out


def split_long(stretch: Stretch, limit: int = LONG) -> List[Stretch]:
    """A long stretch as several that meet on clear frames inside it, because tracked points drift with every frame.
    Only frames well inside a clear run count: a clear one between hard ones may be a cover that nobody noticed."""
    clear = {*stretch.clear, *stretch.filled}
    inner = [f for f in stretch.clear if stretch.hard_first < f < stretch.hard_last
             and all(g in clear for g in range(f - JOINT, f + JOINT + 1))]
    cuts, start = [], stretch.hard_first
    while stretch.hard_last - start > limit:
        later = [f for f in inner if f > start]
        if not later:
            break
        start = max([f for f in later if f <= start + limit] or later[:1])
        cuts.append(start)
    firsts, lasts = [stretch.first, *cuts], [*cuts, stretch.last]
    return [Stretch(a, b, stretch.hard_first if i == 0 else a + 1, stretch.hard_last if i == len(cuts) else b - 1,
                    tuple(f for f in stretch.clear if a <= f <= b),
                    tuple(f for f in stretch.filled if a <= f <= b),
                    tuple(f for f in stretch.fallback if a <= f <= b)) for i, (a, b) in enumerate(zip(firsts, lasts))]
