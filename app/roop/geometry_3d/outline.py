"""The outline of the 3D head as an edge for the swap, and which of two heads is nearer."""
from __future__ import annotations

import threading
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from roop.tracking_config import HEAD_ASSET, Geometry

from .base import HeadFit
from .ict_model import IctModel
from .stage import unpack

CELLS = 128                  # the longer side of the outline's grid: a vertex every one or two cells
MARGIN = 0.03                # of the face width: how far the swap may reach past the outline
UNSURE = 1.5                 # times the fit's own error on top of that, so a poor fit widens the edge and never eats a face
FEATHER_AT = 256.0           # the face width in pixels the feather setting is given for
_lock = threading.Lock()
_shell: Optional["_Shell"] = None


class _Shell:
    """The face part of the head, ready to be posed: vertex numbers, mean, and the two tables as plain float32 rows."""

    def __init__(self, model: IctModel) -> None:
        mean = model.v_mean[:FACE_VERTICES]
        self.mean = mean.reshape(-1)
        self.ids = model.id_deltas[:, :FACE_VERTICES].reshape(len(model.id_deltas), -1).astype(np.float32)
        self.exps = model.exp_deltas[:, :FACE_VERTICES].reshape(len(model.exp_deltas), -1).astype(np.float32)
        self._who: Tuple[bytes, np.ndarray] = (b"", self.mean)

    def posed(self, fit: HeadFit) -> np.ndarray:
        """The vertices in front of the camera, centimetres."""
        who, rest = self._who
        key = fit.alpha.tobytes()
        if who != key:                   # one person after the other: the shape is worked out once, not per frame
            rest = self.mean + fit.alpha @ self.ids
            self._who = key, rest
        return (rest + fit.beta @ self.exps).reshape(-1, 3) @ fit.R.T + fit.t


FACE_VERTICES = 6706         # ICT-FaceKit's own "narrow face area": forehead to chin, without ears, scalp and neck


def _head() -> _Shell:
    global _shell
    with _lock:
        if _shell is None:
            _shell = _Shell(IctModel.load(HEAD_ASSET))
        return _shell


def outline(fit: HeadFit, how: Geometry) -> Tuple[np.ndarray, float, float, float]:
    """(0 or 255 on a small grid, x and y of its corner in the picture, picture pixels per cell)."""
    at = fit.camera.project(_head().posed(fit)).astype(np.float32)
    low, high = at.min(0), at.max(0)
    step = float(max(*(high - low), 1.0)) / CELLS
    edge = 8 + int(np.ceil(CELLS * (MARGIN + UNSURE * fit.error + how.feather / FEATHER_AT)))     # closing, margin, feather
    x, y = (float(v) - edge * step for v in low)
    cols, rows = (int(np.ceil(v / step)) + 2 * edge for v in high - low)
    cells = ((at - (x, y)) / step).astype(np.int32)
    grid = np.zeros((rows, cols), np.uint8)
    grid[cells[:, 1], cells[:, 0]] = 255
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT)
    rims = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return cv2.drawContours(np.zeros_like(grid), rims, -1, 255, cv2.FILLED), x, y, step      # an open mouth is no hole


def keep_inside(matte: np.ndarray, origin: Tuple[int, int], face: Any, how: Geometry) -> np.ndarray:
    """`matte` (1 = swap, its corner at `origin` in the picture) with what lies past the face's own outline
    taken out, in place."""
    fit = unpack(face)
    if fit is None:
        return matte
    grid, x, y, step = outline(fit, how)
    width = step * CELLS
    reach = (MARGIN + UNSURE * fit.error) * width
    soft = max(how.feather * width / FEATHER_AT, step)
    # half of the feather lies inside: the middle of the edge is `reach` past the outline
    out = cv2.distanceTransform(255 - grid, cv2.DIST_L2, 5) - cv2.distanceTransform(grid, cv2.DIST_L2, 5)
    share = np.clip(0.5 + (reach - out * step) / soft, 0.0, 1.0).astype(np.float32)
    share *= share * (3.0 - 2.0 * share)            # no corner in the slope, so no line in the skin
    # past the grid there is nothing to keep; only the pixels under it are worked out
    x, y = x - origin[0], y - origin[1]
    x0, y0 = (max(int(np.floor(v)) - 1, 0) for v in (x, y))
    x1, y1 = (min(int(np.ceil(v + n * step)) + 1, most) for v, n, most in zip((x, y), grid.shape[::-1], matte.shape[1::-1]))
    x1, y1 = max(x1, x0), max(y1, y0)
    matte[:y0], matte[y1:], matte[y0:y1, :x0], matte[y0:y1, x1:] = 0, 0, 0, 0
    if x1 > x0 and y1 > y0:
        move = np.array([[step, 0, x + step / 2 - 0.5 - x0], [0, step, y + step / 2 - 0.5 - y0]])
        big = cv2.warpAffine(share, move, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
        matte[y0:y1, x0:x1] *= big
    return matte


def nearer_last(faces: List[Any], order: List[int], how: Geometry) -> List[int]:
    """`order` (far to near) with two touching heads swapped round where their 3D heads say the other way about."""
    order = list(order)
    fits = [unpack(x) for x in faces]
    if how.occlusion <= 0:
        return order
    gap = 4.0 + 16.0 * (1.0 - how.occlusion)        # centimetres; the lens is a guess, so near ties are left alone
    pairs = [(i, j) for i, a in enumerate(fits) for j, b in enumerate(fits)
             if a is not None and b is not None and a.t[2] - b.t[2] >= gap]
    for _ in order:                                 # one swap can undo another; as many rounds as heads settle it
        for back, near in pairs:
            if order.index(near) < order.index(back):
                order.remove(near)
                order.insert(order.index(back) + 1, near)
    return order
