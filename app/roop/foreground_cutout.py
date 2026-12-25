"""People in front of a swapped face keep their own pixels: a hug, a kiss, a head that passes by (tracking stage 5).

SAM 2 marks the pixels of a person that can be SEEN. So where a bystander's pixels lie on a swapped face, the bystander
is in front of it there, and no depth has to be guessed. `mark` leaves that shape on the swapped face's record between
Stage 2 and Stage 3; `keep_in_front` puts the untouched picture back there after the frame is painted. That is the same
as taking the shape out of the swap's own mask, whatever the occluder, XSeg and parser masks had left of it, and it
also covers what is painted later (mouth, eyes, colour).

Which of two touching people is nearer (`face_contact.front_order`, solved over the shot) decides the rest: which of two
swapped faces is painted last, that a nearer swapped face is not cut along the middle of the overlap, and that a mask
that was only carried on for some frames still counts while its person is in front. Two swapped faces keep their own
pixels the same way.

The record holds one uint32 array: x, y, width, height of the piece in picture pixels, rows and columns of its grid,
then the run lengths of `samurai_sentry.rle_encode`. Plain numbers, so the project checkpoint keeps it like any other.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from roop.face_contact import front_order
from roop.sam2_runs import people_in_shots
from roop.samurai_sentry import BYSTANDER, TARGET, rle_decode, rle_encode
from roop.stage2_plan import _field

CUTOUT = "_front_cutout"
SIDE = "_side_cutout"        # the same between two swapped faces; its rim lies inside, so no original skin shows between
CONTACT = "_contact"         # int32 rows: track id of somebody it touches, 1 = this face is in front, 1 = both masks known
TOUCHING = 0.01              # overlap of the two face boxes. The masks themselves never share a pixel
APART = 15                   # frames without touching after which the order is worked out anew
HANGING = 0.35               # of the face box: how far hair, neck and collar of a person in front reach past their face mask
RIM = 0.04                   # of the face box: how far a face can reach past its own mask
REACH = 0.5                  # of the face box on each side: as far as a swap can paint
FEATHER = 3                  # picture pixels, outside the person in front
_SQUARE = np.ones((FEATHER + 1, FEATHER + 1), np.uint8)
SMALLEST = 12                # grid cells; less is a rough mask edge


def mark(faces_by_frame: Mapping[int, List[Any]], track_source_map: Mapping[Any, Any], cuts: Optional[Iterable[int]],
         frame_count: int, masks: Mapping[int, Mapping[int, Any]], shape: Tuple[int, int], zorder: bool = False,
         cutout: bool = True) -> int:
    """Leave the cut-outs on every swapped face that somebody covers; returns how many. `shape`: picture (h, w)."""
    marked = 0
    for _, _, people in people_in_shots(faces_by_frame, track_source_map, cuts, frame_count):
        order = _orders(people, masks, shape) if zorder else {}
        sights = {person.id: seen for person, seen in people}
        for person, seen in people:
            for f, face in seen.items() if person.role == TARGET else ():
                here = masks.get(f, {})
                if person.id not in here:
                    continue
                front, side, contact, hanging = [], [], [], []
                for x in here.values():
                    ahead = order.get((person.id, x.person_id), {}).get(f)      # is this face in front of them?
                    both = _known(here[person.id]) and _known(x)
                    if ahead is not None:
                        contact.append((_field(sights[x.person_id][f], "_track_id"), ahead, both))
                    if x.rle is None or (x.coasted and ahead is not False):
                        continue
                    if x.role == BYSTANDER:
                        if cutout:
                            front.append(x.rle)              # also from behind: no pixel of theirs may change
                            if ahead is False and both:
                                hanging.append(x.rle)
                    elif ahead is not None and both:
                        side.append(x.rle)
                if contact:
                    face[CONTACT] = np.array(contact, np.int32)
                for key, some, more in ((CUTOUT, front, hanging), (SIDE, side, ())):
                    piece = _piece(_field(face, "bbox"), some, here[person.id].rle, shape, more) if some else None
                    if piece is not None:
                        face[key] = piece
                        marked += key == CUTOUT
    return marked


def _known(x) -> bool:
    return x is not None and x.rle is not None and not x.coasted


def _orders(people, masks, shape):
    """{(person, other): {frame: is person in front}} for every two people whose faces touch."""
    out = {}
    for i, (a, seen_a) in enumerate(people):
        for b, seen_b in people[i + 1:]:
            if TARGET not in (a.role, b.role):
                continue
            frames, share, visible, size = [], [], [], []
            for f in sorted(seen_a.keys() & seen_b.keys()):
                box_a, box_b = (np.asarray(_field(s[f], "bbox"), float) for s in (seen_a, seen_b))
                both = np.r_[np.maximum(box_a[:2], box_b[:2]), np.minimum(box_a[2:], box_b[2:])]
                area_a, area_b, shared = (float(np.prod(np.maximum(x[2:] - x[:2], 0))) for x in (box_a, box_b, both))
                if shared <= TOUCHING * max(area_a + area_b - shared, 1e-6):
                    continue
                here = masks.get(f, {})
                mine, other = here.get(a.id), here.get(b.id)
                frames.append(f)
                share.append(_share(mine.rle, other.rle, both, shape) if _known(mine) and _known(other) else np.nan)
                points = [_field(s[f], "_visible_anchors") for s in (seen_a, seen_b)]
                visible.append(np.nan if None in points else points[0] - points[1])
                size.append(np.log2(max(area_a, 1.0) / max(area_b, 1.0)))
            for run in np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) > APART) + 1):
                if len(run):
                    ahead = front_order(*(np.array(v, float)[run] for v in (share, visible, size)))
                    for k, first in zip(run, ahead):
                        out.setdefault((a.id, b.id), {})[frames[k]] = bool(first)
                        out.setdefault((b.id, a.id), {})[frames[k]] = not first
    return out


def _share(a, b, box, shape) -> float:
    """-1 to 1: who owns the picture inside `box`, the second or the first person."""
    rows, cols = a["size"]
    x0, x1 = int(box[0] * cols / shape[1]), int(np.ceil(box[2] * cols / shape[1]))
    y0, y1 = int(box[1] * rows / shape[0]), int(np.ceil(box[3] * rows / shape[0]))
    n, m = (int(rle_decode(x)[max(y0, 0):y1, max(x0, 0):x1].sum()) for x in (a, b))
    return (n - m) / (n + m) if n + m >= SMALLEST else np.nan


def paint_order(faces: List[Any], order: List[int]) -> List[int]:
    """`order` (indices into `faces`, far to near) changed only where somebody is known to be in front of another."""
    order, at = list(order), {_field(x, "_track_id"): i for i, x in enumerate(faces)}
    for _ in order:                          # three people in a circle have no right order; this still ends
        for i, x in enumerate(faces):
            for tid, ahead, _known_both in _contacts(x):
                j = at.get(int(tid))
                if j is not None and j != i and bool(ahead) != (order.index(i) > order.index(j)):
                    back, near = (j, i) if ahead else (i, j)
                    order.remove(near)
                    order.insert(order.index(back) + 1, near)
    return order


def known_pairs(faces: List[Any], swapped: int, shape) -> Tuple[set, dict]:
    """What the people masks settle between `faces` (the first `swapped` of them are painted), by index: the pairs
    (i, j) in which face i needs no other border towards j, and for an i in front {(i, j): (x, y, j's pixels on i)}."""
    solved, behind, at = set(), {}, {_field(x, "_track_id"): i for i, x in enumerate(faces)}
    for i, x in enumerate(faces[:swapped]):
        for tid, ahead, both in _contacts(x):
            j = at.get(int(tid))
            if j is None or j == i or not both:
                continue
            if ahead or j < swapped:                    # a bystander in front keeps the older protection as well
                solved.add((i, j))
            if ahead:
                piece = _field(x, SIDE if j < swapped else CUTOUT)
                found = None if piece is None else _soft_shape(piece, shape, inside=False)
                behind[i, j] = None if found is None else (found[0], found[1], found[2] > 0)
    return solved, behind


def _contacts(face):
    found = _field(face, CONTACT)
    return () if found is None else np.asarray(found).reshape(-1, 3)


def _piece(box, front, own, shape, hanging=()) -> Optional[np.ndarray]:
    """`hanging`: those of `front` around whom everything counts as theirs that the mask of this face leaves out. SAM 2
    follows faces, so hair and neck in front are in nobody's mask, and the swap was painted onto them."""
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
        mine = rle_decode(own)[c:d, a:b]
        if len(hanging):
            theirs = np.logical_or.reduce([rle_decode(r)[c:d, a:b] for r in hanging])
            near, rim = (cv2.dilate(m.astype(np.uint8), np.ones([2 * max(1, round((x1 - x0) * far / s)) + 1 for s in (sy, sx)],
                                                               np.uint8)) for m, far in ((theirs, HANGING), (mine, RIM)))
            edge = cv2.dilate(theirs.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0       # the border is theirs too
            cover |= (near > 0) & (rim == 0) | edge
            mine &= ~edge
        cover &= ~mine                                   # the same pixels cannot belong to both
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
    return sum(after_painting(painted, before_painting(plate, face, copy=False)) for face in faces)


def before_painting(picture: np.ndarray, face: Any, copy: bool = True) -> list:
    """What must still be there after `face` is painted into `picture`: [(x, y, how much of it, its pixels)]."""
    kept = []
    for key in (CUTOUT, SIDE):
        piece = _field(face, key)
        found = None if piece is None else _soft_shape(piece, picture.shape, inside=key == SIDE)
        if found is not None:
            x, y, soft = found
            part = picture[y:y + soft.shape[0], x:x + soft.shape[1]]
            kept.append((x, y, soft, part.copy() if copy else part))
    return kept


def over_crop(face: Any, M: np.ndarray, size: int) -> Optional[np.ndarray]:
    """0..255 in a crop of `size` pixels (`M`: picture to crop): where other people stand over `face`, None without."""
    out = None
    for piece in (_field(face, CUTOUT), _field(face, SIDE)):
        if piece is None:
            continue
        x, y, w, h, rows, cols = (int(v) for v in piece[:6])
        cover = rle_decode({"size": (rows, cols), "counts": piece[6:]}).astype(np.uint8) * 255
        here = np.array([[w / cols, 0, x + 0.5 * w / cols - 0.5], [0, h / rows, y + 0.5 * h / rows - 0.5], [0, 0, 1]])
        part = cv2.warpAffine(cover, np.asarray(M, np.float64) @ here, (size, size), flags=cv2.INTER_LINEAR)
        out = part if out is None else np.maximum(out, part)
    return out


def occ_fg_mask(face: Any, M: np.ndarray, shape) -> Optional[np.ndarray]:
    """float32 0..1 of `shape` (h, w): where other people stand over `face`, None without.

    `M` (2x3, picture -> target) is the alignment matrix for a face crop (`occluder_fill.fill_crop`), or
    [[1, 0, -x0], [0, 1, -y0]] for a box in the picture (`layer_composite.Layer.occ_fg_mask`)."""
    found = over_crop(face, M, max(shape[:2]))
    return None if found is None else found[:shape[0], :shape[1]].astype(np.float32) / 255.0


def without_others(crop: np.ndarray, face: Any, M: Optional[np.ndarray]) -> np.ndarray:
    """`crop` for a network that looks for one face: whoever stands over `face` is painted over with the average colour
    of the rest. It took the more complete face for the one it was asked about, and the swap went off in a hug."""
    if M is None or face is None or crop.shape[0] != crop.shape[1]:
        return crop
    front = over_crop(face, M, crop.shape[0])
    if front is None:
        return crop
    front = cv2.dilate(front, np.ones((5, 5), np.uint8)) > 127
    if not front.any() or front.all():
        return crop
    out = crop.copy()
    out[front] = crop[~front].mean(0)
    return out


def _soft_shape(piece, shape, inside):
    """(x, y, 0..255) of a cut-out in the picture. The rim lies outside the shape, with `inside` in it."""
    x, y, w, h, rows, cols = (int(v) for v in piece[:6])
    if x >= shape[1] or y >= shape[0] or w < 1 or h < 1:
        return None
    x0, y0 = max(0, x - FEATHER), max(0, y - FEATHER)
    x1, y1 = min(shape[1], x + w + FEATHER), min(shape[0], y + h + FEATHER)
    cover = rle_decode({"size": (rows, cols), "counts": piece[6:]}).astype(np.uint8) * 255
    cover = cv2.threshold(cv2.resize(cover, (w, h), interpolation=cv2.INTER_LINEAR), 127, 255, cv2.THRESH_BINARY)[1]
    cover = cover[:shape[0] - y, :shape[1] - x]
    soft = np.zeros((y1 - y0, x1 - x0), np.uint8)
    soft[y - y0:y - y0 + cover.shape[0], x - x0:x - x0 + cover.shape[1]] = cover
    # grown and then averaged by the same square: full on the person, down to nothing FEATHER pixels outside
    if inside:
        soft = cv2.erode(soft, _SQUARE, anchor=(1, 1), borderType=cv2.BORDER_REPLICATE)
    else:
        soft = cv2.dilate(soft, _SQUARE, anchor=(1, 1), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return x0, y0, cv2.blur(soft, _SQUARE.shape, anchor=(FEATHER - 1, FEATHER - 1), borderType=cv2.BORDER_REPLICATE)


def after_painting(painted: np.ndarray, kept: list) -> int:
    """Put back (in place) what `before_painting` kept; returns how many shapes."""
    for x, y, soft, front in kept:
        here = painted[y:y + soft.shape[0], x:x + soft.shape[1]]
        here[:] = cv2.copyTo(front, cv2.threshold(soft, 254, 255, cv2.THRESH_BINARY)[1], here)
        rim = np.flatnonzero((soft > 0) & (soft < 255))
        r, c = np.divmod(rim, soft.shape[1])
        keep, back = soft[r, c, None] / np.float32(255.0), here[r, c].astype(np.float32)
        mixed = back + (front[r, c].astype(np.float32) - back) * keep
        here[r, c] = mixed if here.dtype.kind == "f" else np.rint(mixed).astype(here.dtype)
    return len(kept)
