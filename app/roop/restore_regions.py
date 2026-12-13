"""Per-region restorer weights (Stage 5): how much of the restorer's own detail each part of the face keeps.

THE RESIDUAL. A face restorer (GPEN / CodeFormer / GFPGAN / Restore Ultra / UltraMax) is given the swap crop and
returns a restored crop in the SAME aligned space (ProcessMgr.process_face hands every restorer the aligned crop;
there is one call site). What the restorer added is the residual

    r = restored - up(swap)        up() = the swap crop at the restored crop's size (bicubic)

and every crop the pipeline pastes is `up(swap) + r`. This module scales r per region:

    out = up(swap) + W * r         W = eyes on the eyes, mouth on the mouth / teeth, skin everywhere else

so `restore_skin_weight` 0.6 keeps 60% of the restorer's skin work (less plastic skin, less pore boil) while
`restore_eye_weight` 1.0 keeps the crisp lashes and iris. All three at 1.0 is a bit-identical no-op (`weight_map`
returns None and nothing is computed); that is the default.

THE REGIONS come from the face's 5 alignment keypoints mapped into the crop (eye centres, nose tip, mouth corners),
not from the parser: the keypoints exist on every path (preview, render, batch, Stage 4 or legacy compositing) and
for every restorer, they are the smoothed ones the crop itself was aligned with, so the regions are as stable as
the crop, and an ellipse costs ~0.2 ms at the 1/4-resolution it is drawn at. Sizes are fractions of the inter-ocular
distance `d`:

    eye    ellipse at each eye centre, semi-axes 0.30 d x 0.17 d (lids and lashes included), rotated with the eye line
    mouth  ellipse at the mouth-corner midpoint, semi-axes (half the corner distance + 0.14 d) x 0.30 d
    feather  Gaussian, sigma 0.06 d, so a region boundary is never a visible step in detail

Where an eye and the mouth overlap (they cannot on a real face) the mouth is mixed in last.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np

KEYS = ("restore_eye_weight", "restore_mouth_weight", "restore_skin_weight")
ENVS = ("ROOP_RESTORE_EYE_WEIGHT", "ROOP_RESTORE_MOUTH_WEIGHT", "ROOP_RESTORE_SKIN_WEIGHT")
_DRAW_SCALE = 4            # masks are drawn at 1/4 resolution and resized up (they are feathered anyway)
EYE_AXES = (0.30, 0.17)
MOUTH_PAD, MOUTH_HALF_HEIGHT = 0.14, 0.30
FEATHER = 0.06


def _clamp(value, default=1.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(1.0, max(0.0, v))


def weights_from(source, environ=os.environ) -> Tuple[float, float, float]:
    """(eyes, mouth, skin) in [0, 1]. Per key: the ROOP_RESTORE_*_WEIGHT env var (Settings' ENV_SETTINGS sets
    it), else `source.<key>` (roop.globals: an API / bench override), else `source.CFG.<key>` (config.yaml);
    1.0 for anything missing or malformed."""
    cfg = getattr(source, "CFG", None)
    out = []
    for key, env in zip(KEYS, ENVS):
        raw = environ.get(env)
        if raw is None:
            raw = getattr(source, key, None)
        if raw is None and cfg is not None:
            raw = getattr(cfg, key, None)
        out.append(_clamp(1.0 if raw is None else raw))
    return tuple(out)


def is_neutral(weights) -> bool:
    return all(w >= 0.999 for w in weights)


def weight_map(shape, kps_crop, weights) -> Optional[np.ndarray]:
    """(H, W, 1) float32 weight map for a crop of `shape`, or None when every weight is 1 (no-op) or the keypoints
    are unusable (then the caller keeps the restorer output unchanged: no region is ever guessed)."""
    eyes, mouth, skin = weights
    if is_neutral(weights):
        return None
    k = np.asarray(kps_crop, dtype=np.float64).reshape(-1, 2) if kps_crop is not None else None
    if k is None or k.shape[0] < 5 or not np.all(np.isfinite(k[:5])):
        return None
    h, w = int(shape[0]), int(shape[1])
    s = float(_DRAW_SCALE)
    hs, ws = max(1, int(round(h / s))), max(1, int(round(w / s)))
    le, re, _nose, lm, rm = (k[i] / s for i in range(5))
    d = float(np.hypot(*(re - le)))
    if d < 1.0:
        return None
    angle = math.degrees(math.atan2(re[1] - le[1], re[0] - le[0]))

    def ellipse(center, ax, ay, ang):
        m = np.zeros((hs, ws), np.float32)
        cv2.ellipse(m, (int(round(center[0] * 16)), int(round(center[1] * 16))),
                    (max(1, int(round(ax * 16))), max(1, int(round(ay * 16)))),
                    ang, 0, 360, 1.0, -1, cv2.LINE_AA, 4)
        return m

    eye_m = np.maximum(ellipse(le, EYE_AXES[0] * d, EYE_AXES[1] * d, angle),
                       ellipse(re, EYE_AXES[0] * d, EYE_AXES[1] * d, angle))
    mc = (lm + rm) / 2.0
    mw = float(np.hypot(*(rm - lm))) / 2.0 + MOUTH_PAD * d
    m_angle = math.degrees(math.atan2(rm[1] - lm[1], rm[0] - lm[0]))
    mouth_m = ellipse(mc, mw, MOUTH_HALF_HEIGHT * d, m_angle)
    sigma = max(0.5, FEATHER * d)
    eye_m = cv2.GaussianBlur(eye_m, (0, 0), sigma)
    mouth_m = cv2.GaussianBlur(mouth_m, (0, 0), sigma)
    # skin everywhere, then each region mixed in by its feathered mask
    wmap = np.full((hs, ws), skin, np.float32)
    wmap = wmap * (1.0 - eye_m) + eyes * eye_m
    wmap = wmap * (1.0 - mouth_m) + mouth * mouth_m
    wmap = cv2.resize(wmap, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(wmap, 0.0, 1.0)[:, :, None]


def apply(restored: np.ndarray, swap: np.ndarray, kps_crop, weights) -> np.ndarray:
    """`up(swap) + W * (restored - up(swap))` as uint8, or `restored` itself when the weights are neutral or the
    region map cannot be built."""
    if restored is None or swap is None:
        return restored
    wmap = weight_map(restored.shape, kps_crop, weights)
    if wmap is None:
        return restored
    base = swap
    if base.shape[:2] != restored.shape[:2]:
        base = cv2.resize(base, (restored.shape[1], restored.shape[0]), interpolation=cv2.INTER_CUBIC)
    base = base.astype(np.float32)
    out = base + wmap * (restored.astype(np.float32) - base)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
