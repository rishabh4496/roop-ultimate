"""The last step before the swap: where each swapped face is, whether its swap is on, and when identity may veto
(tracking stage 4).

Works per person and shot on the face records of `ProcessMgr._temporal_faces`, with what SAM 2 and the point tracker
measured, when they ran. Numbers only: no model, no video. Positions come from the finder's own measurements, which
`_build_temporal_faces` puts aside under `RAW` before its causal filter runs. A person's result is written in one go.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import takewhile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from roop import tracking_config
from roop.enhance_blend import steady_sharpness
from roop.identity_lock import verification_frozen
from roop.point_stage import _inside
from roop.pose_source_selector import steady_pose
from roop.sam2_runs import people_in_shots
from roop.samurai_sentry import TARGET, rle_decode
from roop.temporal_smoother import BidirectionalRTSSmoother, frame_quality
from roop.temporal_stabilizer import _bbox_jump
from roop.temporal_state_machine import FADE_FRAMES, GONE, SwapState, swap_timeline

RAW = "_raw_geometry"            # (five points, 106 points or None, box) before the causal filter
STATE, PRESENCE, FROZEN = "_swap_state", "_swap_presence", "_verify_frozen"
ANCHORS = "_visible_anchors"      # share of the 24 tracked points that were visible, where they were tracked
FOLLOWED = 0.25                  # quality of a position that optical flow or a prediction made, not the finder
LONGEST_BRIDGE = 15              # frames without a record the path is drawn through
WEAK, ON_ITS_SIDE = 0.7, 45.0    # finder score below which, and degrees from the face beyond which, it may be hair
LEFT, BACK = 0.25, 0.36          # visible points below which only the back of a head is left, and from which it is a face again
PROFILE = 80.0                   # degrees to the side
# stage 5B, for the render: how sharp the face is against its usual look (left out where it is), the way it moves in
# pixels a frame, the angles its source face is chosen by, and its colours while it was clear with how far they count
SHARPNESS, VELOCITY, SOURCE_POSE = "_sharpness", "_velocity", "_source_pose"
TONE, CLEAN_TONE, CLEAN_WEIGHT = "_tone", "_clean_tone", "_clean_weight"
SOFT = 0.85                      # sharpness below which a face counts as blurred at all
COVERED, OVERLAPPED = 0.70, 0.10         # visible points below, share under another face above: colours are not its own
UNCOVERED = 0.80                 # visible points from which on nothing is in front of a face, whatever the blur
UNSURE, SMEARED = 0.65, 0.60     # visible points and sharpness below which the source face is not changed
SETTLE = 4.0                     # frames in which the clean colours come in before a cover, and let go after it


def enabled() -> bool:
    return tracking_config.current().engine


@dataclass
class LockReport:
    faces: int = 0
    smoothed: int = 0
    faded: int = 0               # frames painted at less than full strength
    frozen: int = 0


def apply(faces: Mapping[int, List[Any]], track_source_map: Mapping[Any, Any], cuts: Optional[Iterable[int]],
          frame_count: int, masks: Optional[Mapping[int, Mapping[int, Any]]] = None,
          points: Optional[Mapping[int, Mapping[int, Tuple[float, float]]]] = None, mask_engine: bool = True,
          sar: float = 1.0, stalls: Iterable[int] = ()) -> LockReport:
    """`masks`: SAM 2's result per frame and person. `points`: per person and frame, the visible share of the upper
    and of all tracked points. `mask_engine`: a mask will say what of a face without a sighting is visible.
    `stalls`: frames that come so long after the one before that nothing leads from one to the other.
    shortcut: apart from those, frames count as evenly spaced; pass their times on if uneven clips show it."""
    report = LockReport()
    try:
        for first, last, people in people_in_shots(faces, track_source_map, cuts, frame_count):
            for person, seen in people:
                if person.role == TARGET and seen:
                    for face, values in _one(faces, first, last, person.id, seen, masks or {},
                                             (points or {}).get(person.id, {}), mask_engine, sar, set(stalls), report):
                        for key, value in values.items():
                            face[key] = value
    finally:
        for some in faces.values():
            for face in some:
                for key in (RAW, TONE):
                    face.pop(key, None)
                    getattr(face, "__dict__", {}).pop(key, None)     # a Face keeps every field twice
    return report


def _one(faces, first, last, person, seen, masks, points, mask_engine, sar, stalls, report) -> List[Tuple[Any, Dict[str, Any]]]:
    frames = np.array(sorted(seen))
    records = [seen[f] for f in frames]
    made = np.array([bool(r.get("_interpolated") or r.get("_coasted")) for r in records])
    at = frames - first

    def over_shot(values, fill=np.nan):
        out = np.full(last - first + 1, fill)
        out[at] = values
        return out

    # what is known about each frame
    sharp = np.array([np.nan if r.get("_sharp") is None else float(r["_sharp"]) for r in records])
    usual = np.median(sharp[~made & np.isfinite(sharp)]) if np.any(~made & np.isfinite(sharp)) else np.nan
    blur = np.minimum(sharp / max(usual, 1e-6), 1.0)
    overlap = np.array([max((_inside(r, x) for x in faces[f] if x is not r), default=0.0)
                        for f, r in zip(frames, records)])
    upper, anchors = np.full((2, last - first + 1), np.nan)
    for f, (above, whole) in points.items():
        if first <= f <= last:
            upper[f - first], anchors[f - first] = above, whole
    area, affinity = np.full((2, last - first + 1), np.nan)
    for f in range(first, last + 1) if masks else ():
        mine = masks.get(f, {}).get(person)
        if mine is not None:
            area[f - first] = 0.0 if mine.rle is None else float(rle_decode(mine.rle).sum())
            affinity[f - first] = mine.confidence
    whole = area[at][~made & (area[at] > 0)]
    mask = np.minimum(area / np.median(whole), 1.0) if len(whole) else area
    presence = np.fmax(mask, upper)                      # NaN only where neither tracker measured the frame

    raw = [r.get(RAW) for r in records]
    tracked = np.array([bool(r.get("_points_tracked")) for r in records])
    open_ = ~made & (anchors[at] >= UNCOVERED) & (overlap <= OVERLAPPED)
    measured = (None if any(x is None for x in raw) else
                [_measured(r, x, o, b, sar) for r, x, o, b in zip(records, raw, open_, blur)])
    away = (np.zeros(len(frames), bool) if measured is None else
            _turned_away(frames, anchors[at], overlap, [_pose(m[0]) for m in measured]))
    seen_well = np.where(away, 0.02, frame_quality(anchors[at], affinity[at]))
    # Beside a smeared frame the finder already sees the head too much from the front, sharp as the frame may be.
    next_to = np.where(np.diff(frames) == 1, [blur[1:], blur[:-1]], np.nan)
    beside = np.fmin(blur, np.fmin(np.r_[next_to[0], np.nan], np.r_[np.nan, next_to[1]]))
    path, starts = (None, None) if measured is None else _smooth(
        frames, records, measured, made, seen_well * frame_quality(np.where(tracked, 1.0, blur)),
        seen_well * frame_quality(np.where(tracked & ~open_, 1.0, np.maximum(np.minimum(beside / SOFT, 1.0) ** 5, 0.02))), sar, stalls)

    # A filled frame counts as seen, as before, unless every tracker that looked says that nothing is there. The back of
    # a head and what the finder took for the face never do.
    stray = away | _strays(frames, made, records, None if measured is None else np.array([m[0] for m in measured], float),
                           starts or (), first, last)
    line = swap_timeline(over_shot(~stray & ~(made & (presence[at] < GONE)), 0.0) > 0, mask, upper, over_shot(overlap),
                         anchors, over_shot(blur),
                         over_shot(~stray & (~made | mask_engine | (presence[at] > 0)), 0.0) > 0)
    yaw = np.array([np.nan if p is None else p[0] for p in map(_pose, records if path is None else path.kps)])
    gated = tracking_config.current().gated
    frozen = verification_frozen(overlap, anchors[at], blur, yaw) if gated else np.zeros(len(frames), bool)

    extra = _for_the_render(frames, records, made, blur, overlap, anchors[at], path, starts or ())

    out = []
    for i, (f, record) in enumerate(zip(frames, records)):
        k = at[i]
        values: Dict[str, Any] = {STATE: SwapState(line.states[k]).value,
                                  FROZEN: bool(frozen[i] or record.get(FROZEN)), **extra[i]}
        if np.isfinite(presence[k]):
            values[PRESENCE] = float(presence[k])
        if np.isfinite(anchors[k]):
            values[ANCHORS] = float(anchors[k])
        if line.opacity[k] < 1.0:
            values["swap_weight"] = float(line.opacity[k])
        if path is not None and _smoothed_geometry_sane(path, i, record, raw[i]):
            values.update(_geometry(path, i, record))
            values["_stage2_geometry"] = True
            if i == 0 or f in starts or f - frames[i - 1] != 1:
                values["_stage2_reset"] = True
            report.smoothed += 1
        report.faces += 1
        report.faded += "swap_weight" in values
        report.frozen += values[FROZEN]
        out.append((record, values))
    return out


def _turned_away(frames, anchors, overlap, poses) -> np.ndarray:
    """Frames on which the head is turned past its profile: hardly a point of the face is left, nobody is in front, and
    right before or after it was seen from the side. The finder is no help, it is 99 % sure of a face on an ear.
    shortcut: a hand over nearly all of a face that is in profile looks the same; SAM 2 on the hand would tell."""
    few = (anchors < BACK) & (overlap <= OVERLAPPED)
    side = np.array([p is not None and abs(p[0]) >= PROFILE for p in poses]) & ~few
    out = np.zeros(len(few), bool)
    for some in np.split(np.arange(len(few)), np.flatnonzero(np.diff(frames) > LONGEST_BRIDGE) + 1):
        edges = np.flatnonzero(np.diff(np.r_[False, few[some], False].astype(int)))
        for a, b in edges.reshape(-1, 2):
            run = some[a:b]
            out[run] = (anchors[run] < LEFT).any() and (side[some[max(a - 1, 0):a]].any() or side[some[b:b + 1]].any())
    return out


def _strays(frames, made, records, kps, starts, first, last) -> np.ndarray:
    """Frames on which the finder took something else for the face. A head that turns away leaves hair and an ear, and
    for a few frames the finder sees a weak face in them, in another place and tilted. So: next to a disappearance, a
    jump away from the face, lying on its side, and no clear sighting. A face that is clear, upright or stays did move."""
    out = np.zeros(len(frames), bool)
    if kps is None:
        return out
    down = (kps[:, 3:5].mean(1) - kps[:, :2].mean(1)) @ (1, 1j)        # eyes to mouth; the line of the eyes says nothing in profile
    clear = ~made & (np.array([float(r.get("det_score") or 0.0) for r in records]) >= WEAK)
    jump = np.isin(frames, list(starts))
    for some in np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) != 1) + 1):        # without a gap
        runs = np.split(some, np.flatnonzero(jump[some[1:]]) + 1)
        for order, at_the_edge in ((runs, frames[some[0]] == first), (runs[::-1], frames[some[-1]] == last)):
            weak = list(takewhile(lambda run: not clear[run].any(), order))
            if not weak or len(weak) == len(runs) or at_the_edge or sum(map(len, weak)) > 2 * FADE_FRAMES:
                continue
            those, face = np.concatenate(weak), order[len(weak)]
            face = face[np.abs(frames[face] - frames[weak[-1][0]]).argmin()]
            if (np.abs(np.angle(down[those[~made[those]]] / down[face], deg=True)) > ON_ITS_SIDE).any():
                out[those] = True
    return out


def _for_the_render(frames, records, made, blur, overlap, anchors, path, starts) -> List[Dict[str, Any]]:
    """Per record, what keeps the painted face steady (see SHARPNESS and the names after it)."""
    now = tracking_config.current()
    n = len(frames)
    out: List[Dict[str, Any]] = [{} for _ in range(n)]
    speed = np.zeros((n, 2)) if path is None else np.nan_to_num(path.state[:, 8:10])
    covered = (anchors < COVERED) | (overlap > OVERLAPPED)
    if now.motion_blur or now.enhancer_fade:
        width = np.array([max(float(r["bbox"][2] - r["bbox"][0]), 1.0) for r in records])
        slow = np.hypot(*speed.T) < 0.02 * width
        # over a face that stands still it is the hand that is soft, not the picture
        whole = np.full(frames[-1] - frames[0] + 1, np.nan)
        whole[frames - frames[0]] = np.where(made | (covered & slow), np.nan, blur)
        sharpness = steady_sharpness(whole)[frames - frames[0]]
        for i in np.flatnonzero(sharpness < SOFT):
            out[i][SHARPNESS] = float(sharpness[i])
            if now.motion_blur:
                out[i][VELOCITY] = (float(speed[i, 0]), float(speed[i, 1]))
    if now.source_hold > 0:
        pose = np.array([p or (np.nan,) * 3 for p in map(_pose, records)]) if path is None or path.pose is None else path.pose
        runs = [i for i in range(1, n) if frames[i] in starts or frames[i] - frames[i - 1] != 1]
        held = steady_pose(pose, (anchors < UNSURE) | (blur < SMEARED), now.source_hold, runs)
        for i in np.flatnonzero(np.isfinite(held).all(1)):
            out[i][SOURCE_POSE] = held[i].astype(np.float32)
    if now.color_lock:
        clear = np.array([r.get(TONE) is not None for r in records]) & ~made & ~covered
        edges = np.flatnonzero(np.diff(np.r_[False, covered, False]))
        for a, b in zip(edges[::2], edges[1::2]) if clear.any() else ():
            # not the last ones before it, which the hand may already touch; without any, the first ones after it
            before, after = np.flatnonzero(clear[:max(a - 2, 0)])[-6:], b + np.flatnonzero(clear[b:])[:6]
            some = before if len(before) else after
            if not len(some):
                continue
            tone = np.median([records[j][TONE] for j in some], axis=0).astype(np.uint8)
            away = np.maximum(np.maximum(frames[a] - frames, frames - frames[b - 1]), 0)
            weight = np.exp(-away / SETTLE)
            for i in np.flatnonzero(weight > 0.02):
                if weight[i] > out[i].get(CLEAN_WEIGHT, 0.0):
                    out[i][CLEAN_TONE], out[i][CLEAN_WEIGHT] = tone, float(weight[i])
    return out


def _pose(face: Any):
    from roop.face_util import solve_pose_5pt
    return solve_pose_5pt(face["kps"] if isinstance(face, dict) else face)


def _measured(record: Any, raw: Tuple, uncovered: bool, blur: float, sar: float) -> Tuple:
    """(five points, 106 points, box) a position is taken from: the point tracker's where it placed the face. On a face
    that nothing covers its points slip along the smear, by half a face and more, where the finder is right to a few
    pixels; tilt and size are the other way round. So such a face stays where the finder saw it, and takes as much of the
    points' tilt and size as it is blurred."""
    from roop.trajectory_cache import similarity_matrices, template_points
    if not record.get("_points_tracked"):
        return raw
    placed = record["kps"], record.get("landmark_2d_106"), record["bbox"]
    if not uncovered:
        return placed
    wide = np.array([sar, 1.0])
    ours, theirs = similarity_matrices(np.stack([raw[0], placed[0]]).astype(np.float64), template_points(), sar)[:, :, 0]
    factor = complex(*ours) / complex(*theirs) if np.isfinite([ours, theirs]).all() else 1.0
    factor **= 1.0 - min(blur / SOFT, 1.0) ** 2 if np.isfinite(blur) else 0.0
    turn, middle = np.array([[factor.real, factor.imag], [-factor.imag, factor.real]]), np.mean(raw[0], axis=0) * wide

    def moved(xy):
        return ((np.asarray(xy, np.float64)[:, :2] * wide - middle) @ turn + middle) / wide
    box = np.asarray(raw[2], np.float64).reshape(2, 2)
    centre = box.mean(0)
    box = (box - centre) * abs(factor) + moved(centre[None])
    return moved(raw[0]), None if raw[1] is None else moved(raw[1]), box.ravel()


def _smooth(frames, records, measured, made, quality, look, sar, stalls):
    """(the smoothed track, the frames a new run starts on)."""
    kps, lm, box = zip(*measured)
    n = len(frames)

    def column(values, points):
        good = [v is not None and np.shape(v)[0] == points for v in values]
        return np.array([np.asarray(v, np.float64)[:, :2] if g else np.full((points, 2), np.nan)
                         for v, g in zip(values, good)])

    boxes = np.array(box, np.float64)
    # nothing leads from one of these frames to the next: a teleport between two sightings, or too long without any
    real = np.flatnonzero(~made)
    a, b = real[:-1], real[1:]
    direct = b - a == 1
    starts = set(frames[b[direct & _bbox_jump(boxes[a], boxes[b])]].tolist())
    starts |= set(frames[1:][np.diff(frames) > LONGEST_BRIDGE].tolist()) | (stalls & set(frames[1:].tolist()))

    # a frame the finder missed counts where the point tracker placed it, not where that fades back to the guess
    guess = made & (np.array([float(r.get("_points_tracked") or 0.0) for r in records]) < 0.99)
    quality, look = np.where(guess, 0.0, quality), np.where(guess, 0.0, look)
    flow = np.array([bool(r.get("_flow_bridged")) for r in records])
    points = column(kps, 5)
    pose = np.array([p or (np.nan,) * 3 for p in map(_pose, points)], np.float64)
    dense = np.concatenate([column(lm, 106), column([r.get("landmark_3d_68") for r in records], 68)], 1)
    dense = np.concatenate([dense, boxes.reshape(n, 2, 2)], 1)

    def smooth():
        runs, inside = np.cumsum(np.isin(frames, list(starts))), np.zeros(n, bool)
        for r in np.unique(runs[real]):
            its = real[runs[real] == r]
            inside[its[0]:its[-1] + 1] = True
        # between two sightings of one run these know better than the guess
        ours, seen = (np.where(guess & (flow | ~inside), FOLLOWED, q) for q in (quality, look))
        return BidirectionalRTSSmoother().smooth(frames, points, ours, pose, starts, sar=sar, dense=dense, look=seen)
    path = smooth()

    # Blur misplaces a face by a part of the eye distance. Further than all of it from the path, it really moved.
    far = np.linalg.norm(path.kps.mean(1) - points.mean(1), axis=1) > np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    moved = frames[1:][(far & ~made)[1:] != (far & ~made)[:-1]]
    if len(moved):
        starts |= set(moved.tolist())
        path = smooth()
    return path, starts


def _smoothed_geometry_sane(path, i: int, record: Any, raw_entry: Optional[Tuple]) -> bool:
    """True if the smoother's geometry for frame `i` is finite, non-collapsed and has a positive box."""
    kps = path.kps[i]
    if not np.isfinite(kps).all():
        return False
    if raw_entry is not None and raw_entry[0] is not None:
        raw_kps = np.asarray(raw_entry[0], np.float64)
        if np.isfinite(raw_kps).all() and float(np.ptp(raw_kps, axis=0).max()) > 1.0:
            if float(np.ptp(kps, axis=0).max()) <= 1e-2:
                return False
    if path.dense is None or path.dense.shape[1] < 176:
        return True
    box = np.asarray(path.dense[i, 174:], np.float64).ravel()
    if box.size != 4:
        return False
    if not np.isfinite(box).all():
        # Dense smoothing may decline on a low-look run (e.g. a sharp jump while blurred)
        # while the 5-point path itself stayed valid: keep the pre-smoother bbox/landmarks.
        return True
    w, h = float(box[2] - box[0]), float(box[3] - box[1])
    if w <= 1.0 or h <= 1.0:
        return False
    return True


def _geometry(path, i: int, record: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kps": path.kps[i].astype(np.float32)}
    out_box = path.dense[i, 174:].ravel()
    if np.isfinite(out_box).all():
        out["bbox"] = out_box.astype(np.float32)
    for key, part in (("landmark_2d_106", slice(0, 106)), ("landmark_3d_68", slice(106, 174))):
        old = record.get(key)
        if old is not None and len(old) == part.stop - part.start:
            if not np.isfinite(path.dense[i, part]).all():
                continue
            new = np.array(old, np.float32)
            new[:, :2] = path.dense[i, part]
            out[key] = new
    if path.pose is not None and np.isfinite(path.pose[i]).all():
        out["_stabilized_pose"] = path.pose[i].astype(np.float32)
    return out
