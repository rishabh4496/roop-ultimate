"""Stage 3 addendum: dense piecewise-affine warp of the SWAPPED crop onto the target's landmark geometry.

The swap input stays the production 5-point similarity alignment (a denser input template was tried and
doubled features on b1.mp4; A-tier spec 3.3: the piecewise warp acts inside the crop AFTER the swap). What a
5-point similarity cannot express is where the swap net then puts the jaw, mouth corners and cheek contour: on
wide speech, yawns and 40-75 deg turns the generated face's contour and mouth can sit off the target's, and the
paste matte (built from the TARGET's hull) then cuts through generated cheek or exposes target cheek.

`dense_piecewise_warp(swap_crop, swap_lm, target_lm)` moves the swap crop's own 68 landmarks toward the
target's, region by region (jaw/cheek contour, mouth, nose, eyes, brows), with 16 fixed anchors on the crop
border so nothing outside the face moves. Triangulation is Delaunay on the destination points (always a valid
mesh; MediaPipe's fixed 468-point topology is not available offline here, and a FIXED frontal 68-point topology
inverts on profiles, where the far-side points cross the nose line). A triangle of 4 px^2 or more that would fold
halves the shift of its own landmarks, up to MAX_RELAX rounds; the warp is skipped if one still folds.
The resample is cv2.remap with cubic interpolation from a dense map built per pixel from barycentric
coordinates (scipy Delaunay.find_simplex).

Landmarks: callers run ONE landmark net (1k3d68) on both crops with the same box, so the detector's own bias
cancels in the residual; `tools/stage3_geometry_probe.py --warp` scores the result with a different net
(2d106det) so a warp that only moves its driver's points to its driver's targets does not count as a win.

Gate: |yaw| in [YAW_MIN, YAW_MAX] or an open mouth (inner-lip gap / mouth width over MOUTH_OPEN), unless
``force``. ``contour_morph`` (0..1, default 1) scales the jaw/cheek weight: 1 snaps the swap's contour onto the
target's, 0 leaves it where the swap net drew it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

YAW_MIN = 40.0
YAW_MAX = 75.0
MOUTH_OPEN = 0.35
#: Displacements under this (mean, px at the crop size) are not worth a resample.
MIN_RESIDUAL_PX = 0.6
#: Per-point displacement cap as a fraction of the crop width.
MAX_SHIFT_FRACTION = 0.08
#: Triangles under this area (px^2) may flip without refusing the warp (A-tier spec 3.3 sliver guard).
MIN_TRI_AREA = 4.0
#: Relaxation rounds: each halves the shift of the landmarks of every folded triangle.
MAX_RELAX = 6

REGION_WEIGHTS = {
    "jaw": (range(0, 17), 1.0),
    "brows": (range(17, 27), 0.5),
    "nose": (range(27, 36), 0.6),
    "eyes": (range(36, 48), 0.7),
    "mouth": (range(48, 68), 1.0),
}


@dataclass(frozen=True)
class WarpResult:
    image: np.ndarray
    applied: bool
    reason: str
    mean_shift_px: float = 0.0
    #: The backward maps (float32 x, y) when applied, so a mask in the same crop space can follow the warp.
    maps: Optional[Tuple[np.ndarray, np.ndarray]] = None


def mouth_open_ratio(lm68: np.ndarray) -> float:
    lm = np.asarray(lm68, np.float64)
    width = float(np.linalg.norm(lm[54] - lm[48]))
    gap = float(np.linalg.norm(lm[66] - lm[62]))
    return gap / width if width > 1e-6 else 0.0


def _border_anchors(h: int, w: int) -> np.ndarray:
    xs = np.linspace(0, w - 1, 5)
    ys = np.linspace(0, h - 1, 5)
    top = [(x, 0.0) for x in xs]
    bottom = [(x, float(h - 1)) for x in xs]
    left = [(0.0, y) for y in ys[1:-1]]
    right = [(float(w - 1), y) for y in ys[1:-1]]
    return np.array(top + bottom + left + right, np.float64)       # 16 points


def _weights(contour_morph: float, regions=None) -> np.ndarray:
    """Per-landmark weight; ``regions`` (names of REGION_WEIGHTS) limits the warp to those, None = all."""
    w = np.zeros(68, np.float64)
    for name, (idx, wt) in REGION_WEIGHTS.items():
        if regions is not None and name not in regions:
            continue
        w[list(idx)] = wt * (contour_morph if name == "jaw" else 1.0)
    return w


def _signed_areas(pts: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    a, b, c = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def _maps(dst: np.ndarray, src: np.ndarray, tri, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pixel backward map: a destination pixel's barycentric coords in its destination triangle, applied
    to that triangle's source vertices."""
    gy, gx = np.mgrid[0:h, 0:w]
    pix = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    simplex = tri.find_simplex(pix)
    inside = simplex >= 0
    map_xy = pix.copy()
    s = simplex[inside]
    T = tri.transform[s]                                   # (n, 3, 2)
    d = pix[inside] - T[:, 2]
    bary2 = np.einsum("nij,nj->ni", T[:, :2], d)
    bary = np.concatenate([bary2, 1.0 - bary2.sum(1, keepdims=True)], 1)
    verts = tri.simplices[s]                               # (n, 3)
    map_xy[inside] = np.einsum("ni,nij->nj", bary, src[verts])
    return (map_xy[:, 0].reshape(h, w).astype(np.float32), map_xy[:, 1].reshape(h, w).astype(np.float32))


def gate(target_lm68: np.ndarray, yaw_deg: Optional[float]) -> Tuple[bool, str]:
    if yaw_deg is not None and np.isfinite(yaw_deg) and YAW_MIN <= abs(float(yaw_deg)) <= YAW_MAX:
        return True, "yaw"
    if mouth_open_ratio(target_lm68) >= MOUTH_OPEN:
        return True, "mouth_open"
    return False, "gated"


def dense_piecewise_warp(swap_crop: np.ndarray, swap_lm68: np.ndarray, target_lm68: np.ndarray, *,
                         yaw_deg: Optional[float] = None, contour_morph: float = 1.0,
                         force: bool = False, regions=None) -> WarpResult:
    """Warp ``swap_crop`` so its 68 landmarks move toward ``target_lm68`` (both in crop pixels)."""
    from scipy.spatial import Delaunay, QhullError

    if swap_lm68 is None or target_lm68 is None:
        return WarpResult(swap_crop, False, "no_landmarks")
    s = np.asarray(swap_lm68, np.float64).reshape(-1, 2)[:68]
    t = np.asarray(target_lm68, np.float64).reshape(-1, 2)[:68]
    if s.shape[0] != 68 or t.shape[0] != 68 or not (np.isfinite(s).all() and np.isfinite(t).all()):
        return WarpResult(swap_crop, False, "bad_landmarks")
    if not force:
        ok, why = gate(t, yaw_deg)
        if not ok:
            return WarpResult(swap_crop, False, why)
    h, w = swap_crop.shape[:2]
    shift = (t - s) * _weights(float(np.clip(contour_morph, 0.0, 1.0)), regions)[:, None]
    cap = MAX_SHIFT_FRACTION * w
    norm = np.linalg.norm(shift, axis=1, keepdims=True)
    shift = np.where(norm > cap, shift * (cap / np.maximum(norm, 1e-9)), shift)
    mean_shift = float(np.linalg.norm(shift, axis=1).mean())
    if mean_shift < MIN_RESIDUAL_PX:
        return WarpResult(swap_crop, False, "small_residual", mean_shift)
    anchors = _border_anchors(h, w)
    src = np.concatenate([s, anchors])
    shift = np.where(((s + shift) < 0).any(1, keepdims=True) | ((s + shift)[:, :1] > w - 1)
                     | ((s + shift)[:, 1:] > h - 1), 0.0, shift)          # never push a point off the crop
    for _ in range(MAX_RELAX):
        dst = np.concatenate([s + shift, anchors])
        try:
            tri = Delaunay(dst)
        except QhullError:                                 # degenerate (coincident points)
            return WarpResult(swap_crop, False, "delaunay_degenerate", mean_shift)
        a_dst, a_src = _signed_areas(dst, tri.simplices), _signed_areas(src, tri.simplices)
        # A fold is an orientation flip of a triangle of real size. Under MIN_TRI_AREA (A-tier spec 3.3: 4 px^2)
        # it is a sliver of bunched far-cheek points on a profile, sub-pixel in effect.
        folded = (a_dst * a_src < 0) & (np.minimum(np.abs(a_dst), np.abs(a_src)) >= MIN_TRI_AREA)
        if not folded.any():
            mx, my = _maps(dst, src, tri, h, w)
            out = cv2.remap(swap_crop, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            return WarpResult(out, True, "applied", float(np.linalg.norm(shift, axis=1).mean()), (mx, my))
        # relax only the landmarks of folded triangles (anchors never move)
        bad = np.unique(tri.simplices[folded].ravel())
        bad = bad[bad < 68]
        shift[bad] *= 0.5
    return WarpResult(swap_crop, False, "foldover", mean_shift)


# ── Production entry point ───────────────────────────────────────────────────

ENV = "ROOP_DENSE_PIECEWISE_WARP"
ENV_MORPH = "ROOP_SWAP_CONTOUR_MORPH"
#: Faces warped / considered in this process (proof the path runs; see the swap audit).
COUNTS = {"applied": 0, "considered": 0}


def enabled_from(cfg, environ=None) -> bool:
    import os
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV)
    if raw is None:
        return bool(getattr(cfg, "dense_piecewise_warp", False)) if cfg is not None else False
    return str(raw).strip().lower() in ("1", "true", "on", "yes")


def contour_morph_from(cfg, environ=None) -> float:
    import os
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_MORPH)
    if raw is None:
        raw = getattr(cfg, "swap_contour_morph", 1.0) if cfg is not None else 1.0
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 1.0
    return float(np.clip(v, 0.0, 1.0)) if np.isfinite(v) else 1.0


def crop_landmarks68(model, crop: np.ndarray, bbox_crop: np.ndarray, kps_crop: np.ndarray) -> Optional[np.ndarray]:
    """The 1k3d68 net's 68 (x, y) on ``crop`` for the face in ``bbox_crop`` (crop pixels)."""
    from insightface.app.common import Face
    f = Face(bbox=np.asarray(bbox_crop, np.float32), kps=np.asarray(kps_crop, np.float32), det_score=1.0)
    model.get(crop, f)
    lm = f.get("landmark_3d_68")
    return None if lm is None else np.asarray(lm, np.float64)[:, :2]


def warp_swap_crop(swap_crop: np.ndarray, target_crop: np.ndarray, target_face, M: np.ndarray, model,
                   yaw_deg: Optional[float], contour_morph: float = 1.0) -> WarpResult:
    """Run the landmark net on the target crop and the swap crop with the SAME box (the target's, through M),
    and warp the swap crop toward the target's geometry. Gate first, so a gated face costs no inference."""
    COUNTS["considered"] += 1
    bbox = np.asarray(getattr(target_face, "bbox", None), np.float64).reshape(2, 2)
    corners = np.array([[bbox[0, 0], bbox[0, 1]], [bbox[1, 0], bbox[0, 1]],
                        [bbox[1, 0], bbox[1, 1]], [bbox[0, 0], bbox[1, 1]]])
    M = np.asarray(M, np.float64)
    c = corners @ M[:, :2].T + M[:, 2]
    bbox_crop = np.concatenate([c.min(0), c.max(0)])
    kps_crop = np.asarray(getattr(target_face, "kps"), np.float64) @ M[:, :2].T + M[:, 2]
    t = crop_landmarks68(model, target_crop, bbox_crop, kps_crop)
    if t is None:
        return WarpResult(swap_crop, False, "no_landmarks")
    ok, why = gate(t, yaw_deg)
    if not ok:
        return WarpResult(swap_crop, False, why)
    s = crop_landmarks68(model, swap_crop, bbox_crop, kps_crop)
    r = dense_piecewise_warp(swap_crop, s, t, yaw_deg=yaw_deg, contour_morph=contour_morph, force=True)
    if r.applied:
        COUNTS["applied"] += 1
    return r
