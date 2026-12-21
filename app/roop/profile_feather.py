"""Stage 3: far-cheek feather for extreme profiles (|yaw| past 55 deg, full by 70 deg).

The paste matte is an ellipse intersected with the target's landmark hull and then blurred uniformly
(`MaskingMixin.paste_upscale`). A uniform blur is centred on the hull edge, so ~50% swap alpha sits exactly ON
the silhouette and the outer half of the ramp lands on whatever is behind the head. On a frontal face that
edge is cheek and the half-alpha is invisible; on a profile the far-side edge is the silhouette against the
background, where the swap net's own pixels are hair / ear / grey fill. That band is the "ear / background
tearing" of an extreme profile.

`far_cheek_weight` returns a crop-space multiplier that is 1 on the near side and inside the face, and ramps
smoothly to exactly 0 AT the far-side hull edge (and stays 0 beyond it), over a width proportional to the face
width. `paste_upscale` multiplies the blurred matte by it (warped to the matte canvas) BEFORE the swap's own
`extend` coverage is unioned in, so the swap's nose and lips on a turned face are still guaranteed.

The far side is the side the nose points to (nose-tip x vs the eye midpoint, in the aligned crop where roll is
removed). Rows above / below the 106-point hull (forehead extension, chin) take the nearest hull row's edge.
``ROOP_FAR_CHEEK_FEATHER`` scales it (0 disables; default 1).
"""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple

import cv2
import numpy as np

ENV = "ROOP_FAR_CHEEK_FEATHER"
YAW_START = 55.0          # deg: weight begins
YAW_FULL = 70.0           # deg: full strength
RAMP_FRACTION = 0.12      # ramp width as a fraction of the face's width in the crop
#: Faces the feather was applied to in this process (the swap audit's proof that the path runs).
APPLIED = [0]


def strength(environ=os.environ) -> float:
    raw = environ.get(ENV, "1")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 1.0
    return float(min(1.0, max(0.0, v))) if np.isfinite(v) else 1.0


def yaw_gain(yaw_deg: float) -> float:
    a = abs(float(yaw_deg))
    if not np.isfinite(a) or a <= YAW_START:
        return 0.0
    t = min(1.0, (a - YAW_START) / (YAW_FULL - YAW_START))
    return float(t * t * (3.0 - 2.0 * t))


def _apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    M = np.asarray(M, np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def far_cheek_weight(landmarks: Any, kps: Any, frame_to_crop: np.ndarray, size: Tuple[int, int],
                     yaw_deg: float, scale: float = 1.0) -> Optional[np.ndarray]:
    """float32 (h, w) multiplier in crop space, or None when it would be all ones.

    landmarks / kps are FRAME coordinates (106 and 5 points); ``frame_to_crop`` maps them into the crop."""
    gain = yaw_gain(yaw_deg) * float(scale)
    if gain <= 1e-3 or landmarks is None or kps is None:
        return None
    h, w = int(size[0]), int(size[1])
    lm = _apply(frame_to_crop, landmarks)
    k = _apply(frame_to_crop, kps)
    if lm.shape[0] < 20 or k.shape[0] < 3 or not np.isfinite(lm).all() or not np.isfinite(k).all():
        return None
    eye_mid_x = 0.5 * (k[0, 0] + k[1, 0])
    face_w = float(lm[:, 0].max() - lm[:, 0].min())
    if face_w < 8.0:
        return None
    lean = k[2, 0] - eye_mid_x
    if abs(lean) < 0.02 * face_w:
        return None                       # nose on the eye midline: no far side to speak of
    side = 1.0 if lean > 0 else -1.0
    hull = cv2.convexHull(np.round(lm).astype(np.int32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    rows = mask.any(axis=1)
    if not rows.any():
        return None
    if side > 0:
        edge = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(np.float32)
    else:
        edge = np.argmax(mask, axis=1).astype(np.float32)
    ys = np.nonzero(rows)[0]
    # rows outside the hull take the nearest hull row's edge (forehead extension above, chin below)
    edge[: ys[0]] = edge[ys[0]]
    edge[ys[-1] + 1:] = edge[ys[-1]]
    ramp = max(2.0, RAMP_FRACTION * face_w)
    xs = np.arange(w, dtype=np.float32)[None, :]
    inward = (edge[:, None] - xs) * side             # >0 inside the far edge, <=0 at / beyond it
    t = np.clip(inward / ramp, 0.0, 1.0)
    wgt = t * t * (3.0 - 2.0 * t)
    return (1.0 - gain * (1.0 - wgt)).astype(np.float32)


def apply_to_canvas(matte: np.ndarray, weight: np.ndarray, IM: np.ndarray, origin: Tuple[int, int]) -> np.ndarray:
    """Multiply a float matte living on a canvas at frame position ``origin`` by the crop-space ``weight``.

    ``IM`` maps crop -> frame. Outside the crop the weight is 1."""
    IMc = np.array(IM, np.float64)
    IMc[0, 2] -= origin[0]
    IMc[1, 2] -= origin[1]
    wc = cv2.warpAffine(weight, IMc, (matte.shape[1], matte.shape[0]), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    if matte.ndim == 3:
        wc = wc[:, :, None]
    return (matte * wc).astype(matte.dtype, copy=False)
