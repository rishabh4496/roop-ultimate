"""Composite swapped faces as separate RGBA layers over one untouched snapshot of the frame.

Every layer is computed from the same plate, so no swap ever reads another's result, and who owns a contested pixel is
decided once, from depth, instead of by paint order:

    P_front(k over j) = 1 / (1 + exp(-(D_k - D_j) / tau_z))
    W_1 = P_front(1) * M_1,   W_2 = (1 - W_1) * M_2,   ...   (nearest first, so the weights never add past 1)
    out = plate + sum W_k * (rgb_k - plate)

with M_k = alpha * inst_mask * (1 - occ_fg_mask). P_front only acts where the two supports meet: the factor on W_1 is
1 - M_2 * (1 - P_front), which is P_front on M_2 = 1 and 1 where the other face is not.

`depth_map` (plate-sized, larger = nearer) makes this a soft z-buffer: D_k - D_j at a pixel is how much closer the
visible surface there is to k's median visible depth than to j's, so the face that is actually seen wins the pixel.
Where that surface is in front of both (a hand) this is the plain difference of the medians, and so is it used where
the surface is well behind both (background says nothing about who is in front).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

import roop.globals

SEAM_EMA_ALPHA = 0.35        # weight of the current frame; roop.globals.occlusion_seam_ema_alpha overrides


@dataclass
class Layer:
    rgb: np.ndarray                              # float32 (h, w, 3) BGR in 0..255 matching box
    alpha: np.ndarray                            # float32 (h, w) in 0..1
    box: Tuple[int, int, int, int]               # (x0, y0, x1, y1) in plate coords
    depth: float = 0.0                           # larger = nearer to camera
    track_id: int = -1
    inst_mask: Optional[np.ndarray] = None       # float32 (h, w) 0..1
    occ_fg_mask: Optional[np.ndarray] = None     # float32 (h, w) 0..1 (non-target foreground occluder)


def composite(plate_uint8: np.ndarray, layers: List[Layer], depth_map: Optional[np.ndarray] = None,
              tau_z: float = 0.05, delta_z: float = 0.02, seam_ema_state: Optional[dict] = None,
              bystanders: Optional[List[Layer]] = None) -> np.ndarray:
    """A new frame: `layers` over `plate_uint8`. Neither the plate nor any layer array is written to.

    `delta_z`: depth differences up to this count as equal, so estimator noise does not tilt a tie.
    `bystanders`: people who are not swapped. Only their inst_mask (else alpha), depth and occ_fg_mask are read; where
    one of them is nearer, or has a foreground occluder, the swap is taken out and the plate stays.
    `seam_ema_state`: a dict the caller keeps for one shot; ownership of a pair with two different track_ids is then
    smoothed over frames."""
    out = plate_uint8.copy()
    height, width = plate_uint8.shape[:2]
    boxes = [_clip(layer.box, width, height) for layer in layers]
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return out
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    roi = (x0, y0, x1, y1)
    z = None if depth_map is None else np.asarray(depth_map, np.float32)[y0:y1, x0:x1]

    swaps, others = [], []
    for layer in layers:
        alpha = np.clip(_place(layer, layer.alpha, roi), 0.0, 1.0)
        mask = alpha.copy()
        if layer.inst_mask is not None:
            mask *= np.clip(_place(layer, layer.inst_mask, roi), 0.0, 1.0)
        if layer.occ_fg_mask is not None:
            mask *= 1.0 - np.clip(_place(layer, layer.occ_fg_mask, roi), 0.0, 1.0)
        swaps.append((layer, mask))
    for layer in bystanders or ():
        shape = layer.alpha if layer.inst_mask is None else layer.inst_mask
        others.append((layer, np.clip(_place(layer, shape, roi), 0.0, 1.0)))

    everyone = swaps + others
    covered = sum((m > 0.5).astype(np.uint8) for _, m in everyone)
    depths = [_median_depth(layer, mask, covered, z) for layer, mask in everyone]

    ema = getattr(roop.globals, 'occlusion_seam_ema_alpha', SEAM_EMA_ALPHA)
    ema = SEAM_EMA_ALPHA if ema is None else min(1.0, max(0.0, float(ema)))
    tau = max(float(tau_z), 1e-6)

    def p_front(i, j):
        """How surely person i is in front of person j, per pixel (or one number without a depth map)."""
        first, second = sorted((i, j), key=lambda n: (everyone[n][0].track_id, tuple(everyone[n][0].box)))
        ids = (everyone[first][0].track_id, everyone[second][0].track_id)
        near_a, near_b = depths[first], depths[second]
        step = near_a - near_b
        if z is not None:
            seen = z >= min(near_a, near_b) - abs(step) / 2.0
            step = np.where(seen, np.abs(z - near_b) - np.abs(z - near_a), step)
        step = np.sign(step) * np.maximum(np.abs(step) - delta_z, 0.0)
        s = 1.0 / (1.0 + np.exp(np.clip(-step / tau, -60.0, 60.0)))
        if seam_ema_state is not None and ids[0] != ids[1]:          # unknown people would share one history
            s = _smooth(seam_ema_state, ids, s, everyone[first][1], everyone[second][1], roi, ema)
        return s if i == first else 1.0 - s

    for i, (layer, mask) in enumerate(swaps):
        for j in range(len(swaps), len(everyone)):
            other_layer, other = everyone[j]
            if ((mask > 0) & (other > 0)).any():
                mask *= 1.0 - other * (1.0 - p_front(i, j))
            elif seam_ema_state is not None:
                seam_ema_state.pop(_pair(layer.track_id, other_layer.track_id), None)
            if other_layer.occ_fg_mask is not None:
                mask *= 1.0 - np.clip(_place(other_layer, other_layer.occ_fg_mask, roi), 0.0, 1.0)

    # Nearest first. The keys after depth only make the result independent of the order of `layers`.
    order = sorted(range(len(swaps)), key=lambda n: (-depths[n], swaps[n][0].track_id, tuple(swaps[n][0].box),
                                                    float(swaps[n][1].sum()), float(np.sum(swaps[n][0].rgb))))
    base = out[y0:y1, x0:x1].astype(np.float32)
    mixed = base.copy()
    left = np.ones(base.shape[:2], np.float32)
    for position, k in enumerate(order):
        layer, mask = swaps[k]
        ahead = np.ones_like(left)
        for j in order[position + 1:]:
            behind = swaps[j][1]
            if ((mask > 0) & (behind > 0)).any():
                ahead *= 1.0 - behind * (1.0 - p_front(k, j))
            elif seam_ema_state is not None:
                seam_ema_state.pop(_pair(layer.track_id, swaps[j][0].track_id), None)
        weight = np.minimum(left * ahead * mask, left)
        left -= weight
        mixed += weight[..., None] * (_place(layer, layer.rgb, roi) - base)
    out[y0:y1, x0:x1] = np.rint(mixed).clip(0, 255).astype(out.dtype)
    return out


def _clip(box, width, height):
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _place(layer: Layer, values: np.ndarray, roi) -> np.ndarray:
    """`values` (shaped like the layer's box) laid into a zero float32 array covering `roi`."""
    bx0, by0, bx1, by1 = (int(v) for v in layer.box)
    values = np.asarray(values, np.float32)
    if values.shape[:2] != (by1 - by0, bx1 - bx0):
        raise ValueError("layer array %s does not match box %s" % (values.shape, (bx0, by0, bx1, by1)))
    if values.ndim == 3 and values.shape[2] == 1:
        values = values[..., 0]
    x0, y0, x1, y1 = roi
    out = np.zeros((y1 - y0, x1 - x0) + values.shape[2:], np.float32)
    left, top, right, bottom = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
    if right > left and bottom > top:
        out[top - y0:bottom - y0, left - x0:right - x0] = values[top - by0:bottom - by0, left - bx0:right - bx0]
    return out


def _median_depth(layer, mask, covered, z) -> float:
    """The layer's depth where only it is seen; `layer.depth` without a depth map or a visible pixel."""
    if z is not None:
        alone = (mask > 0.5) & (covered == 1)
        for where in (alone, mask > 0):
            if where.any():
                return float(np.median(z[where]))
    return float(layer.depth)


def _pair(a, b):
    return (a, b) if a <= b else (b, a)


def _smooth(state: dict, ids, s, mine, theirs, roi, alpha):
    """Exponential average of one pair's ownership field over frames. `ids`: in ascending order.

    The caller drops the entry when the two no longer overlap.
    shortcut: the previous field is not motion-compensated; warp it with optical flow if a moving seam lags."""
    key = tuple(ids)
    x0, y0, x1, y1 = roi
    s = np.broadcast_to(np.asarray(s, np.float32), mine.shape).copy()
    old = state.get(key)
    if old is not None:
        px, py, field = old
        left, top = max(x0, px), max(y0, py)
        right, bottom = min(x1, px + field.shape[1]), min(y1, py + field.shape[0])
        if right > left and bottom > top:
            here = s[top - y0:bottom - y0, left - x0:right - x0]
            here += (1.0 - alpha) * (field[top - py:bottom - py, left - px:right - px] - here)
    state[key] = (x0, y0, s)
    return s
