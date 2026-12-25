"""The last step before the swap: where each swapped face is, whether its swap is on, and when identity may veto
(tracking stage 4).

Works per person and shot on the face records of `ProcessMgr._temporal_faces`, with what SAM 2 and the point tracker
measured, when they ran. Numbers only: no model, no video. Positions come from the finder's own measurements, which
`_build_temporal_faces` puts aside under `RAW` before its causal filter runs. A person's result is written in one go.
"""
from __future__ import annotations

from dataclasses import dataclass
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
from roop.temporal_state_machine import GONE, SwapState, swap_timeline

RAW = "_raw_geometry"            # (five points, 106 points or None, box) before the causal filter
STATE, PRESENCE, FROZEN = "_swap_state", "_swap_presence", "_verify_frozen"
ANCHORS = "_visible_anchors"      # share of the 24 tracked points that were visible, where they were tracked
FOLLOWED = 0.25                  # quality of a position that optical flow or a prediction made, not the finder
LONGEST_BRIDGE = 15              # frames without a record the path is drawn through
# stage 5B, for the render: how sharp the face is against its usual look (left out where it is), the way it moves in
# pixels a frame, the angles its source face is chosen by, and its colours while it was clear with how far they count
SHARPNESS, VELOCITY, SOURCE_POSE = "_sharpness", "_velocity", "_source_pose"
TONE, CLEAN_TONE, CLEAN_WEIGHT = "_tone", "_clean_tone", "_clean_weight"
SOFT = 0.85                      # sharpness below which a face counts as blurred at all
COVERED, OVERLAPPED = 0.70, 0.10         # visible points below, share under another face above: colours are not its own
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

    # A filled frame counts as seen, as before, unless every tracker that looked says that nothing is there.
    line = swap_timeline(over_shot(~(made & (presence[at] < GONE)), 0.0) > 0, mask, upper, over_shot(overlap), anchors,
                         over_shot(blur), over_shot(~made | mask_engine | (presence[at] > 0), 0.0) > 0)

    raw = [r.get(RAW) for r in records]
    path, starts = (None, None) if any(x is None for x in raw) else _smooth(
        frames, records, raw, made, frame_quality(np.where([bool(r.get("_points_tracked")) for r in records], 1.0, blur),
                                                  anchors[at], affinity[at]), sar, stalls)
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
        if path is not None and np.isfinite(path.kps[i]).all():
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


def _measured(record: Any, raw: Tuple) -> Tuple:
    """(five points, 106 points, box) a position is taken from: the point tracker's where it placed the face."""
    if record.get("_points_tracked"):
        return record["kps"], record.get("landmark_2d_106"), record["bbox"]
    return raw


def _smooth(frames, records, raw, made, quality, sar, stalls):
    """(the smoothed track, the frames a new run starts on)."""
    kps, lm, box = zip(*(_measured(r, x) for r, x in zip(records, raw)))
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

    quality = np.where(made, 0.0, quality)
    inside = np.zeros(n, bool)
    if len(real):
        inside[real[0]:real[-1] + 1] = True
    flow = np.array([bool(r.get("_flow_bridged")) for r in records])
    quality[made & (flow | ~inside)] = FOLLOWED          # elsewhere the sightings on both sides know better
    points = column(kps, 5)
    pose = np.array([p or (np.nan,) * 3 for p in map(_pose, points)], np.float64)
    dense = np.concatenate([column(lm, 106), column([r.get("landmark_3d_68") for r in records], 68)], 1)
    dense = np.concatenate([dense, boxes.reshape(n, 2, 2)], 1)
    groups = np.isfinite(dense).all(2)
    dense = np.where(groups[..., None], dense, points.mean(1)[:, None])      # a record without them does not get them
    path = BidirectionalRTSSmoother().smooth(frames, points, quality, pose, starts, sar=sar, dense=dense)

    # Blur misplaces a face by a part of the eye distance. Further than all of it from the path, it really moved.
    far = np.linalg.norm(path.kps.mean(1) - points.mean(1), axis=1) > np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    moved = frames[1:][(far & ~made)[1:] != (far & ~made)[:-1]]
    if len(moved):
        starts |= set(moved.tolist())
        path = BidirectionalRTSSmoother().smooth(frames, points, quality, pose, starts, sar=sar, dense=dense)
    return path, starts


def _geometry(path, i: int, record: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kps": path.kps[i].astype(np.float32), "bbox": path.dense[i, 174:].ravel().astype(np.float32)}
    for key, part in (("landmark_2d_106", slice(0, 106)), ("landmark_3d_68", slice(106, 174))):
        old = record.get(key)
        if old is not None and len(old) == part.stop - part.start:
            new = np.array(old, np.float32)
            new[:, :2] = path.dense[i, part]
            out[key] = new
    if path.pose is not None and np.isfinite(path.pose[i]).all():
        out["_stabilized_pose"] = path.pose[i].astype(np.float32)
    return out
