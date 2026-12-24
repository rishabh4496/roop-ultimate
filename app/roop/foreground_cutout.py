"""People in front of a swapped face keep their own pixels: a hug, a kiss, a head that passes by (tracking stage 5).

SAM 2 marks the pixels of a person that can be SEEN. So where a bystander's pixels lie on a swapped face, the bystander
is in front of it there, and no depth has to be guessed. `mark` leaves that shape on the swapped face's record between
Stage 2 and Stage 3; `keep_in_front` puts the untouched picture back there after the frame is painted. That is the same
as taking the shape out of the swap's own mask, whatever the occluder, XSeg and parser masks had left of it, and it
also covers what is painted later (mouth, eyes, colour).

The record holds one uint32 array: x, y, width, height of the piece in picture pixels, rows and columns of its grid,
then the run lengths of `samurai_sentry.rle_encode`. Plain numbers, so the project checkpoint keeps it like any other.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from roop.sam2_runs import people_in_shots
from roop.samurai_sentry import BYSTANDER, TARGET, rle_decode, rle_encode
from roop.stage2_plan import _field

CUTOUT = "_front_cutout"
REACH = 0.5                  # of the face box on each side: as far as a swap can paint
FEATHER = 3                  # picture pixels, outside the person in front
_SQUARE = np.ones((FEATHER + 1, FEATHER + 1), np.uint8)
SMALLEST = 12                # grid cells; less is a rough mask edge


def mark(faces_by_frame: Mapping[int, List[Any]], track_source_map: Mapping[Any, Any], cuts: Optional[Iterable[int]],
         frame_count: int, masks: Mapping[int, Mapping[int, Any]], shape: Tuple[int, int]) -> int:
    """Leave the cut-out on every swapped face that a bystander covers; returns how many. `shape`: picture (h, w)."""
    marked = 0
    for _, _, people in people_in_shots(faces_by_frame, track_source_map, cuts, frame_count):
        for person, seen in people:
            for f, face in seen.items() if person.role == TARGET else ():
                here = masks.get(f, {})
                front = [x.rle for x in here.values() if x.role == BYSTANDER and x.rle is not None and not x.coasted]
                if front and person.id in here:
                    piece = _piece(_field(face, "bbox"), front, here[person.id].rle, shape)
                    if piece is not None:
                        face[CUTOUT] = piece
                        marked += 1
    return marked


def _piece(box, front, own, shape) -> Optional[np.ndarray]:
    rows, cols = front[0]["size"]
    sy, sx = shape[0] / rows, shape[1] / cols
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = (x1 - x0) * REACH, (y1 - y0) * REACH
    a, b = max(0, int((x0 - w) // sx)), min(cols, int(np.ceil((x1 + w) / sx)))
    c, d = max(0, int((y0 - h) // sy)), min(rows, int(np.ceil((y1 + h) / sy)))
    if b <= a or d <= c:
        return None
    cover = np.logical_or.reduce([rle_decode(r)[c:d, a:b] for r in front])
    if own is not None:
        cover &= ~rle_decode(own)[c:d, a:b]              # the same pixels cannot belong to both
    ys, xs = np.flatnonzero(cover.any(1)), np.flatnonzero(cover.any(0))
    if not len(ys) or cover.sum() < SMALLEST:
        return None
    # only a person who reaches the face box itself is on the swap; its corners alone hold background
    inner = cover[max(0, int(y0 // sy) - c):int(np.ceil(y1 / sy)) - c, max(0, int(x0 // sx) - a):int(np.ceil(x1 / sx)) - a]
    if not inner.any():
        return None
    cover = cover[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    a, c = a + xs[0], c + ys[0]
    left, top = round(a * sx), round(c * sy)
    right, bottom = round((a + cover.shape[1]) * sx), round((c + cover.shape[0]) * sy)
    return np.concatenate([[left, top, right - left, bottom - top, *cover.shape],
                           rle_encode(cover)["counts"]]).astype(np.uint32)


def keep_in_front(painted: np.ndarray, plate: np.ndarray, faces: Iterable[Any]) -> int:
    """Put `plate` back into `painted` (in place) where somebody stands in front of one of `faces`; returns how many."""
    done = 0
    for face in faces:
        piece = _field(face, CUTOUT)
        if piece is None:
            continue
        x, y, w, h, rows, cols = (int(v) for v in piece[:6])
        x0, y0 = max(0, x - FEATHER), max(0, y - FEATHER)
        x1, y1 = min(plate.shape[1], x + w + FEATHER), min(plate.shape[0], y + h + FEATHER)
        if x >= plate.shape[1] or y >= plate.shape[0] or w < 1 or h < 1:
            continue
        cover = rle_decode({"size": (rows, cols), "counts": piece[6:]}).astype(np.uint8) * 255
        cover = cv2.threshold(cv2.resize(cover, (w, h), interpolation=cv2.INTER_LINEAR), 127, 255, cv2.THRESH_BINARY)[1]
        cover = cover[:plate.shape[0] - y, :plate.shape[1] - x]
        soft = np.zeros((y1 - y0, x1 - x0), np.uint8)
        soft[y - y0:y - y0 + cover.shape[0], x - x0:x - x0 + cover.shape[1]] = cover
        # grown and then averaged by the same square: full on the person, down to nothing FEATHER pixels outside
        soft = cv2.dilate(soft, _SQUARE, anchor=(1, 1), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        soft = cv2.blur(soft, _SQUARE.shape, anchor=(FEATHER - 1, FEATHER - 1), borderType=cv2.BORDER_REPLICATE)
        front, here = plate[y0:y1, x0:x1], painted[y0:y1, x0:x1]
        here[:] = cv2.copyTo(front, cv2.threshold(soft, 254, 255, cv2.THRESH_BINARY)[1], here)
        rim = np.flatnonzero((soft > 0) & (soft < 255))
        r, c = np.divmod(rim, soft.shape[1])
        keep, back = soft[r, c, None] / np.float32(255.0), here[r, c].astype(np.float32)
        mixed = back + (front[r, c].astype(np.float32) - back) * keep
        here[r, c] = mixed if here.dtype.kind == "f" else np.rint(mixed).astype(here.dtype)
        done += 1
    return done
