"""The step between face tracking and the swap: on hard frames, place the face by 24 tracked points (stage 3).

`find` says whom to follow and where, `run` follows them and writes the result into the face records of
`ProcessMgr._temporal_faces`. Only frames of a hard stretch change, only people who are swapped, and no face is ever
added. A person's result is written in one go, so a stop leaves that person as they were.

What the render reads and what therefore changes: the five points, the smoothed crop matrix made from them, the head
pose, and of the dense points and the box the parts that were hidden.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

import cv2
import numpy as np

import roop.globals
from roop import hard_spans as hs
from roop import visibility_alignment as va
from roop.head_pose import INSIGHTFACE_ORDER, HeadPose, insightface_tuple, normalize_pose_tuple
from roop.sam2_runs import _uncovered, people_in_shots
from roop.samurai_sentry import TARGET, rle_decode
from roop.stage2_plan import _field

HIDDEN = va.TRUST_VISIBILITY[0]
CARRY, CARRY_FADE = 15, 5    # frames a head movement is carried on without a solve, the last ones fading out
FEW, WIDE, AGREE = 3, 0.5, 0.08      # points that hold a face, how far apart, how well they fit (eye distances)
FITS, SLIPS, SIDE = 0.05, 0.10, 45.0     # mean miss of the points in eye distances, and the yaw from which it counts
SLOWER = 0.8                 # of the movement is kept per carried frame
_INDEX = list(va.POINT_106)


class Job(NamedTuple):
    seen: Mapping[int, Any]              # one person's face record per frame of the shot
    stretches: List[hs.Stretch]
    others: Mapping[int, List[np.ndarray]] = {}      # per frame, the middle of everybody else's five points
    person: Any = None
    overlap: Mapping[int, float] = {}    # per frame, the share of the face that lies inside another one
    cue_counts: Optional[Mapping[str, int]] = None
    skipped: Optional[Mapping[str, int]] = None


@dataclass
class PointReport:
    stretches: int = 0
    frames: int = 0                      # hard frames that hold a face
    corrected: int = 0
    kept: int = 0
    reasons: Counter = field(default_factory=Counter)    # why hard frames kept today's points
    # {person: {frame: visible share of the upper points, of all}}, also for frames without a face
    seen: Dict[Any, Dict[int, Tuple[float, float]]] = field(default_factory=dict)
    cue_counts: Counter = field(default_factory=Counter)


class _Stopped(Exception):
    pass


def find(faces_by_frame: Mapping[int, List[Any]], track_source_map: Mapping[Any, Any], cuts: Optional[Iterable[int]],
         frame_count: int, mode: str, masks: Optional[Mapping[int, Mapping[int, Any]]] = None,
         stride: int = 1) -> List[Job]:
    """The hard stretches of everybody who is swapped. `masks`: SAM 2's result per frame and person, when it ran.
    `stride`: faces were looked for on every so many frames."""
    jobs = []
    for first, last, people in people_in_shots(faces_by_frame, track_source_map, cuts, frame_count):
        for person, seen in people:
            if person.role != TARGET:
                continue
            overlap = {}
            for f, face in seen.items():
                overlap[f] = max((_inside(face, x) for x in faces_by_frame[f] if x is not face), default=0.0)
            area = {}
            for f in seen if masks else ():
                mine = masks.get(f, {}).get(person.id)
                if mine is not None:
                    area[f] = 0.0 if mine.rle is None else float(rle_decode(mine.rle).sum())
            adaptive = mode == "adaptive_fast"
            s = hs.signs(seen, first, last, overlap, area if len(area) == len(seen) else None, mode == "full_shot",
                         stride, adaptive=adaptive)
            found = hs.stretches(s.hard, s.clear, first, join=hs.ADAPTIVE_JOIN if adaptive else hs.JOIN,
                                 pad=hs.ADAPTIVE_PAD if adaptive else hs.PAD, filled=s.filled, fallback=s.fallback)
            cue_counts = {name: int(count) for name, count in (s.cue_counts or {}).items() if count}
            runnable, skipped = [], Counter()
            for stretch in found:
                has_seed = any(_has_dense_seed(seen[f]) for f in stretch.clear if f in seen)
                if not has_seed and stretch.fallback:
                    has_seed = any(_has_dense_seed(seen[f]) for f in stretch.fallback if f in seen)
                if not has_seed:
                    # Preserve the old report accounting while avoiding a tracker call for a span that cannot seed.
                    skipped["no clear frame"] += sum(
                        f in seen for f in range(stretch.hard_first, stretch.hard_last + 1))
                else:
                    runnable.append(stretch)
            # hs.stretches partitions hard runs and caps padding at their midpoints, so these spans cannot
            # duplicate or subsume one another. split_long's shared clear boundary is intentional and later.
            if runnable or cue_counts or skipped:
                others = ({f: [np.mean(_field(x, "kps"), axis=0) for x in faces_by_frame[f]
                              if x is not face and _field(x, "kps") is not None] for f, face in seen.items()}
                          if runnable else {})
                jobs.append(Job(seen, runnable, others, person.id, overlap, cue_counts, dict(skipped)))
    return jobs


def _has_dense_seed(face: Any) -> bool:
    """A clear frame can seed TAPNext++ only if all of its dense 106 points are finite."""
    try:
        dense = np.asarray(_field(face, "landmark_2d_106"), np.float64)
    except (TypeError, ValueError):
        return False
    return dense.shape == (106, 2) and bool(np.isfinite(dense).all())


def _inside(face: Any, other: Any) -> float:
    """The share of a face that lies inside another one: of its points where both have them, else of its box."""
    if _field(other, "bbox") is None:
        return 0.0
    boxes = 1.0 - _uncovered(_field(face, "bbox"), [_field(other, "bbox")])
    mine, theirs = _field(face, "landmark_2d_106"), _field(other, "landmark_2d_106")
    if boxes == 0.0 or mine is None or theirs is None:
        return boxes
    outline = cv2.convexHull(np.asarray(theirs, np.float32))
    return float(np.mean([cv2.pointPolygonTest(outline, (float(x), float(y)), False) >= 0 for x, y in mine]))


def length(jobs: Iterable[Job]) -> int:
    """How many frames `run` walks through."""
    return sum(s.last - s.first + 1 for job in jobs for s in job.stretches)


def run(jobs: List[Job], feed: Any, tracker: Any, keep_going: Callable[[], bool] = lambda: True,
        on_progress: Callable[[int, int], None] = lambda done, total: None) -> PointReport:
    report = PointReport()
    done, total = 0, length(jobs)
    for job in jobs:
        report.cue_counts.update(job.cue_counts or {})
        edits: List[Tuple[Any, Dict[str, Any]]] = []
        skipped = Counter(job.skipped or {})
        skipped_frames = sum(skipped.values())
        mine = PointReport(stretches=len(job.stretches), frames=skipped_frames, kept=skipped_frames,
                           reasons=skipped)
        try:
            for stretch in job.stretches:
                edits += _correct(job, stretch, feed, tracker, keep_going, mine,
                                  lambda n, before=done: on_progress(before + n, total))
                done += stretch.last - stretch.first + 1
                on_progress(done, total)
        except _Stopped:
            break
        for face, values in edits:
            for key, value in values.items():
                face[key] = value
        for name in ("stretches", "frames", "corrected", "kept", "reasons"):
            setattr(report, name, getattr(report, name) + getattr(mine, name))
        for person, shares in mine.seen.items():
            report.seen.setdefault(person, {}).update(shares)
    return report


def _quality(face: Any, usual_sharpness: float) -> float:
    """How good a clear frame is to start from: sure, sharp and turned as little as possible."""
    from roop.face_util import solve_pose_5pt
    pose, score, sharp = solve_pose_5pt(_field(face, "kps")), _field(face, "det_score"), _field(face, "_sharp")
    yaw = 0.0 if pose is None else min(abs(pose[0]), 90.0)
    return (float(1.0 if score is None else score) * float(np.cos(np.radians(yaw)))
            * (1.0 if sharp is None else min(1.0, float(sharp) / max(usual_sharpness, 1e-6))))


def _dense(face: Any) -> np.ndarray:
    """The 106 points and, when the face has them, the picture positions of the 68."""
    more = _field(face, "landmark_3d_68")
    lm = np.asarray(_field(face, "landmark_2d_106"), np.float64)
    return lm if more is None else np.vstack([lm, np.asarray(more, np.float64)[:, :2]])


def solve_face_alignment(face: Any, image_size: int, mode: str = "arcface",
                         sar: Optional[float] = None, ext_fg_mask: Any = None,
                         landmark_visibility: Any = None) -> Optional[va.HeadSolve]:
    """Fit a crop from visible 2D-106 points or projected 3D-68 anchors.

    The generic head supplies the missing profile-side anchors; measured points
    in an external foreground mask are excluded before the pose fit.
    """
    points = None
    visible = None
    lm106 = _field(face, "landmark_2d_106")
    if lm106 is not None:
        try:
            lm106 = np.asarray(lm106, np.float64).reshape(-1, 2)
            if lm106.shape[0] >= 106:
                points = lm106[list(va.POINT_106)]
                visible = np.ones(24, np.float64)
        except (TypeError, ValueError):
            points = visible = None
    if points is None:
        lm68 = _field(face, "landmark_3d_68")
        try:
            lm68 = np.asarray(lm68, np.float64).reshape(-1, 3)[:, :2]
            if lm68.shape[0] >= 68:
                points = np.zeros((24, 2), np.float64)
                visible = np.ones(24, np.float64)
                for index, row in enumerate(va._POINT_68):
                    if row is None:
                        visible[index] = 0.0
                    elif isinstance(row, int):
                        points[index] = lm68[row]
                    else:
                        points[index] = lm68[list(row)].mean(axis=0)
        except (TypeError, ValueError, IndexError):
            points = visible = None
    if points is None or visible is None or not np.isfinite(points[visible > 0]).all():
        return None

    try:
        confidence = np.asarray(landmark_visibility, np.float64).reshape(5)
        confidence = np.clip(np.nan_to_num(confidence), 0.0, 1.0)
    except (TypeError, ValueError):
        confidence = np.ones(5, np.float64)
    for index, group in enumerate(va.KPS_POINTS):
        visible[list(group)] *= confidence[index]
    if ext_fg_mask is not None:
        mask = np.asarray(ext_fg_mask)
        if mask.ndim == 3:
            mask = np.max(mask, axis=2)
        if mask.ndim == 2 and mask.size:
            visible[va.sample_probability(mask.astype(np.float32), points) >= 0.5] = 0.0

    kps3d = np.asarray([va.GENERIC_HEAD[list(group)].mean(axis=0) for group in va.KPS_POINTS])
    head = va.FaceHead(va.GENERIC_HEAD, kps3d)
    return va.solve_visibility_weighted_similarity(points, visible, head, image_size=image_size)


def _correct(job: Job, stretch: hs.Stretch, feed: Any, tracker: Any, keep_going: Callable[[], bool],
             report: PointReport, tracked: Callable[[int], None]) -> List[Tuple[Any, Dict[str, Any]]]:
    seen = job.seen
    hard = [f for f in range(stretch.hard_first, stretch.hard_last + 1) if f in seen]
    report.frames += len(hard)

    def keep(reason: str) -> list:
        report.kept += len(hard)
        report.reasons[reason] += len(hard)
        return []

    boxes = {f: np.asarray(_field(seen[f], "bbox"), np.float64) for f in range(stretch.first, stretch.last + 1)
             if f in seen}
    def dense_map(frames: Iterable[int]) -> Dict[int, np.ndarray]:
        return {f: _dense(seen[f]) for f in frames if f in seen and _has_dense_seed(seen[f])}

    dense = dense_map(stretch.clear)
    clear = stretch.clear
    if not dense and stretch.fallback:
        dense = dense_map(stretch.fallback)
        clear = stretch.fallback
    if not dense:
        return keep("no clear frame")
    sharp = [s for s in (_field(seen[f], "_sharp") for f in dense) if s is not None]
    usual = float(np.median(sharp)) if sharp else 1.0
    seeds = {f: d[_INDEX] for f, d in dense.items()}
    quality = {f: _quality(seen[f], usual) for f in dense}

    n = stretch.last - stretch.first + 1
    points, vis, anchors = np.full((n, 24, 2), np.nan), np.zeros((n, 24)), []
    lo, hi = stretch.last, stretch.first
    work = hs.Stretch(stretch.first, stretch.last, stretch.hard_first, stretch.hard_last, clear, stretch.filled,
                      stretch.fallback)
    for piece in hs.split_long(work):
        piece_seeds = {f: seeds[f] for f in piece.clear if f in seeds}
        if not piece_seeds and piece.fallback:
            fb_dense = dense_map(piece.fallback)
            if fb_dense:
                dense.update(fb_dense)
                seeds.update({f: d[_INDEX] for f, d in fb_dense.items()})
                quality.update({f: _quality(seen[f], usual) for f in fb_dense})
                piece_seeds = {f: seeds[f] for f in piece.fallback if f in fb_dense}
                piece = hs.Stretch(piece.first, piece.last, piece.hard_first, piece.hard_last,
                                   tuple(piece_seeds), piece.filled, piece.fallback)
        if not piece_seeds:
            return keep("no clear frame")
        t = tracker.track(feed, piece, boxes, piece_seeds, quality, between_anchors=True)
        if not keep_going():
            raise _Stopped
        if t is None:
            return keep("the video could not be read")
        tracked(piece.last - stretch.first + 1)
        # Beyond its clear frame a direction runs alone and drifts, so the correction lives between the two.
        a, b = t.anchors[0], t.anchors[-1]
        a, b = (a if a < piece.hard_first else piece.first), (b if b > piece.hard_last else piece.last)
        points[a - stretch.first:b + 1 - stretch.first] = t.points[a - t.first:b + 1 - t.first]
        vis[a - stretch.first:b + 1 - stretch.first] = t.visibility[a - t.first:b + 1 - t.first]
        lo, hi = min(lo, a), max(hi, b)
        anchors += [f for f in t.anchors if f in dense and f not in anchors]

    at = np.arange(stretch.first, stretch.last + 1)
    vis[np.abs(at[:, None] - np.array(anchors)).min(1) > hs.LONG] = 0.0      # points drift: too far to be believed
    visible = vis >= HIDDEN
    report.seen.setdefault(job.person, {}).update(
        {f: (float(visible[f - stretch.first][va.UPPER].mean()), float(visible[f - stretch.first].mean()))
         for f in range(lo, hi + 1)})
    same = all(len(dense[f]) == len(dense[anchors[0]]) for f in anchors)
    head = va.fit_face_head(np.array([seeds[f] for f in anchors]), np.array([_field(seen[f], "kps") for f in anchors]),
                            np.array([dense[f] if same else dense[f][:106] for f in anchors]))
    if head is None:
        return keep("no usable clear frame")
    solves: Dict[int, Tuple[va.HeadSolve, float]] = {}
    last = None
    for f in range(lo, hi + 1):
        s = va.solve_visibility_weighted_similarity(points[f - stretch.first], vis[f - stretch.first], head, last)
        if s is not None:
            solves[f], last = (s, 1.0), s
    _carry(solves, lo, hi, head)
    _keep_places(solves, head)
    _hold_on(solves, points, vis, stretch.first, lo, hi, head)
    start = {f: va.solve_visibility_weighted_similarity(seeds[f], np.ones(24), head) for f in anchors}
    start = {f: s for f, s in start.items() if s is not None}
    if not start:
        return keep("no usable clear frame")

    nearest = np.linalg.norm(head.dense[:, None] - head.points[None], axis=2).argmin(1)
    out = []
    for f in range(lo, hi + 1):
        if f not in seen:
            continue
        is_hard = stretch.hard_first <= f <= stretch.hard_last
        share = min(1.0, (f - lo) / max(stretch.hard_first - lo, 1) if f < stretch.hard_first
                    else (hi - f) / max(hi - stretch.hard_last, 1) if f > stretch.hard_last else 1.0)
        reason = "points hidden" if f not in solves else None
        if reason is None:
            solved, strength = solves[f]
            width = max(boxes[f][2] - boxes[f][0], 1.0)
            middle = solved.kps.mean(0)
            own = np.linalg.norm(middle - np.mean(_field(seen[f], "kps"), axis=0))
            if (np.linalg.norm(middle - (boxes[f][:2] + boxes[f][2:]) / 2) > width
                    or any(np.linalg.norm(middle - x) < own for x in job.others.get(f, ()))):
                reason = "on another face"
            elif job.overlap.get(f, 0.0) <= hs.MAX_OVERLAP:
                i = f - stretch.first
                strength *= _fits(seen[f], solved, points[i], visible[i], head)
                reason = None if strength > 0 else "points do not fit"
        if reason is not None:
            report.kept += is_hard
            report.reasons[reason] += int(is_hard)
            continue
        report.corrected += is_hard
        if share * strength > 0:
            i = f - stretch.first
            out.append((seen[f], _values(seen[f], solved, share * strength, points[i], vis[i] < HIDDEN, nearest, head,
                                         f, seen, start)))
    report.reasons += Counter()                  # drops the zero entries
    return out


def _fits(face: Any, solved: va.HeadSolve, points: np.ndarray, visible: np.ndarray,
          head: va.FaceHead) -> float:
    """How far to believe the solved place of a head seen from the side, 0 to 1. The few points left there slide over the
    cheek, no turn of the head fits them all, and the best one looks too much to the front. The finder is right then.
    shortcut: a hand over a profile, or a smeared one, goes to the finder too if the points do not fit."""
    from roop.face_util import solve_pose_5pt
    pose, score = solve_pose_5pt(_field(face, "kps")), _field(face, "det_score")
    if (pose is None or abs(pose[0]) < SIDE or not (1.0 if score is None else score) >= hs.MIN_CONFIDENCE
            or _field(face, "_interpolated") or _field(face, "_coasted")):
        return 1.0
    if not visible.any():
        return 0.0
    miss = np.linalg.norm(va.project_head(solved.params, head.points) - points, axis=1)[visible].mean()
    eyes = np.linalg.norm(head.kps[1] - head.kps[0]) * np.exp(solved.params[3])
    return float(np.interp(miss / eyes, (FITS, SLIPS), (1.0, 0.0)))


def _turn(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The rotation vector that takes one rotation vector to another. Their plain difference is wrong upside down,
    where the same head is +180 degrees on one frame and -180 on the next."""
    return cv2.Rodrigues(cv2.Rodrigues(after)[0] @ cv2.Rodrigues(before)[0].T)[0].ravel()


def _turned_by(rotation: np.ndarray, turn: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(cv2.Rodrigues(turn)[0] @ cv2.Rodrigues(rotation)[0])[0].ravel()


def _carry(solves: Dict[int, Tuple[va.HeadSolve, float]], lo: int, hi: int, head: va.FaceHead) -> None:
    """Where too few points are visible, the head moves on as before, slower and slower, from both sides of the gap."""
    known = sorted(solves)
    for f0, f1 in zip([lo - 1, *known], [*known, hi + 1]):
        if f1 - f0 < 2:
            continue
        for f in range(f0 + 1, f1):
            ways = []
            for edge, step in ((f0, 1), (f1, -1)):
                k = abs(f - edge)
                if edge not in solves or k > CARRY or solves[edge][1] < 1.0:
                    continue
                before = solves.get(edge - step)
                p = solves[edge][0].params
                speed = np.zeros(6)
                if before is not None and before[1] == 1.0:
                    speed = np.r_[_turn(before[0].params[:3], p[:3]), p[3:] - before[0].params[3:]]
                speed = speed * SLOWER * (1.0 - SLOWER ** k) / (1.0 - SLOWER)
                ways.append((np.r_[_turned_by(p[:3], speed[:3]), p[3:] + speed[3:]], 1.0 / k,
                             min(1.0, (CARRY + 1 - k) / (CARRY_FADE + 1))))
            if not ways:
                continue
            a, b = ways[0], ways[-1]
            t = b[1] / (a[1] + b[1])
            params = np.r_[_turned_by(a[0][:3], t * _turn(a[0][:3], b[0][:3])), (1.0 - t) * a[0][3:] + t * b[0][3:]]
            s = va.head_solve(params, va.project_head(params, head.kps), np.zeros(24))
            if s is not None:
                solves[f] = s, min(max(x[2] for x in ways), 1.0 - 1e-9)
    # strengths below 1 mark carried frames, so that no gap is carried on from a carried frame


def _keep_places(solves: Dict[int, Tuple[va.HeadSolve, float]], head: va.FaceHead) -> None:
    """A face is never quite the 3D head: a point that is seen sits a little beside its place on it. One that hides for
    a moment keeps what it had before and after, else an eye corner that comes and goes tilts the whole face."""
    frames = np.array(sorted(solves))
    size = np.exp([solves[f][0].params[3] for f in frames])[:, None]
    kps = np.array([solves[f][0].kps for f in frames])
    beside = (kps - [va.project_head(solves[f][0].params, head.kps) for f in frames]) / size[..., None]
    trust = np.array([[solves[f][0].trust[list(group)].mean() for group in va.KPS_POINTS] for f in frames])
    for i in range(5):
        seen = np.flatnonzero(trust[:, i] >= 0.5)
        for at in np.flatnonzero(trust[:, i] < 1.0) if len(seen) else ():
            near = [side[pick] for side, pick in ((seen[seen < at], -1), (seen[seen > at], 0)) if len(side)]
            away = np.array([abs(frames[k] - frames[at]) for k in near], float)
            if not near or away.min() > CARRY:
                continue
            had = np.array([beside[k, i] / trust[k, i] for k in near]) * np.clip(
                (CARRY + 1 - away) / (CARRY_FADE + 1), 0.0, 1.0)[:, None]
            kps[at, i] += (1.0 - trust[at, i]) * size[at] * ((1.0 / away) @ had / (1.0 / away).sum())
    for f, five in zip(frames, kps):
        s, strength = solves[f]
        solves[f] = va.head_solve(s.params, five, s.trust) or s, strength


def _hold_on(solves: Dict[int, Tuple[va.HeadSolve, float]], points: np.ndarray, vis: np.ndarray, first: int,
             lo: int, hi: int, head: va.FaceHead) -> None:
    """Behind somebody else's head often only the chin and the mouth still show: too few points for the turn of a head,
    but its place and tilt move with them. So the last whole solve before and the first after that saw them too are
    carried along."""
    known = np.array(sorted(f for f, (_, strength) in solves.items() if strength == 1.0), int)
    clear = (vis >= va.SEEN) & np.isfinite(points).all(2)
    for f in sorted(set(range(lo, hi + 1)) - set(known.tolist())):
        fit, ways = known[(clear[known - first] & clear[f - first]).sum(1) >= FEW], []
        for edge in (*fit[fit < f][-1:].tolist(), *fit[fit > f][:1].tolist()):
            solve, both = solves[edge][0], np.flatnonzero(clear[f - first] & clear[edge - first])
            a, b = (points[k - first, both] @ (1, 1j) for k in (edge, f))
            a0, b0 = a.mean(), b.mean()
            turn = ((a - a0).conj() * (b - b0)).sum()
            turn /= max(abs(turn), 1e-9)
            eyes = np.linalg.norm(solve.kps[1] - solve.kps[0])
            if np.ptp(a.real) + np.ptp(a.imag) < WIDE * eyes or np.abs(b0 + turn * (a - a0) - b).max() > AGREE * eyes:
                continue
            kps, middle = b0 + turn * (solve.kps @ (1, 1j) - a0), b0 + turn * (solve.params[4:6] @ (1, 1j) - a0)
            params = np.r_[_turned_by(solve.params[:3], np.array([0, 0, np.angle(turn)])), solve.params[3],
                           middle.real, middle.imag]
            ways.append((params, np.column_stack([kps.real, kps.imag]), 1.0 / abs(f - edge)))
        if ways:
            (p, kps, near), (q, others, far) = ways[0], ways[-1]
            t = far / (near + far)
            params = np.r_[_turned_by(p[:3], t * _turn(p[:3], q[:3])), (1.0 - t) * p[3:] + t * q[3:]]
            trust = va._ramp(vis[f - first], *va.TRUST_VISIBILITY)
            solve = va.head_solve(params, (1.0 - t) * kps + t * others, trust)
            if solve is not None:
                solves[f] = solve, 1.0


def _between(start: Mapping[int, Any], f: int, value: Callable[[int], np.ndarray]) -> np.ndarray:
    """`value` of the clear frames before and after `f`, mixed by how near they are."""
    before, after = [a for a in start if a <= f], [a for a in start if a >= f]
    a, b = (max(before) if before else min(after)), (min(after) if after else max(before))
    t = 0.0 if a == b else (f - a) / (b - a)
    return (1.0 - t) * value(a) + t * value(b)


def _moved(old: np.ndarray, new: np.ndarray, w: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The shift, tilt and size that take the finder's points to the tracked ones, for its other points nearby."""
    if np.count_nonzero(w) < 3:
        return lambda xy: xy
    a, b = old[:, 0] + 1j * old[:, 1], new[:, 0] + 1j * new[:, 1]
    a0, b0 = np.average(a, weights=w), np.average(b, weights=w)
    factor = (w * (a - a0).conj() * (b - b0)).sum() / max((w * np.abs(a - a0) ** 2).sum(), 1e-9)

    def move(xy: np.ndarray) -> np.ndarray:
        z = b0 + factor * (xy[:, 0] + 1j * xy[:, 1] - a0)
        return np.column_stack([z.real, z.imag])
    return move


def _values(face: Any, solved: va.HeadSolve, share: float, points: np.ndarray, hidden: np.ndarray, nearest: np.ndarray,
            head: va.FaceHead, f: int, seen: Mapping[int, Any], start: Mapping[int, va.HeadSolve]) -> Dict[str, Any]:
    """The new fields of one face record: today's values moved by `share` towards the solved ones."""
    old = np.asarray(_field(face, "kps"), np.float64)
    kps = (old + share * (solved.kps - old)).astype(np.float32)
    out: Dict[str, Any] = {"kps": kps, "_points_tracked": float(share)}
    if _field(face, "reuse_flow_warp"):
        out["reuse_flow_warp"] = False           # a covered face is swapped fresh, not copied from the frame before

    # The paste outline and the choice of source read the dense points: hidden ones go where the head puts them, the
    # rest move as the points that are really seen do. Not as the five do, a covered mouth would drag them along.
    placed, gone = va.project_head(solved.params, head.dense), hidden[nearest]
    found = _field(face, "landmark_2d_106")
    move = _moved(np.asarray(found, np.float64)[_INDEX], np.where(solved.trust[:, None] > 0, points, 0.0),
                  solved.trust) if np.shape(found) == (106, 2) else lambda xy: xy
    for key, part in (("landmark_2d_106", slice(0, 106)), ("landmark_3d_68", slice(106, 174))):
        lm = _field(face, key)
        if lm is not None and len(placed[part]) == len(lm):
            new = np.array(lm, np.float32)
            new[:, :2] += share * (np.where(gone[part][:, None], placed[part], move(new[:, :2])) - new[:, :2])
            out[key] = new

    if hidden[va.LOWER].mean() > 1 / 3:
        def box_on_head(a: int) -> np.ndarray:                 # centre and size, in units of the head
            b = np.asarray(_field(seen[a], "bbox"), np.float64)
            return (b.reshape(2, 2) - start[a].params[4:]).ravel() / np.exp(start[a].params[3])
        box = _between(start, f, box_on_head) * np.exp(solved.params[3]) + np.tile(solved.params[4:], 2)
        was = np.asarray(_field(face, "bbox"), np.float64)
        out["bbox"] = (was + share * (box - was)).astype(np.float32)

    pose = normalize_pose_tuple(_field(face, "pose"), INSIGHTFACE_ORDER)
    if pose is not None and all(normalize_pose_tuple(_field(seen[a], "pose"), INSIGHTFACE_ORDER) for a in start):
        def apart(a: int) -> np.ndarray:                       # what the 3D-68 model says beyond the solver
            return np.array(tuple(normalize_pose_tuple(_field(seen[a], "pose"), INSIGHTFACE_ORDER))) - start[a].pose
        one = apart(min(start))                                # upside down the angles jump by 360 between two frames
        new = np.array(solved.pose) + _between(start, f, lambda a: one + (apart(a) - one + 180.0) % 360.0 - 180.0)
        was = np.array(tuple(pose))
        turned = was + share * ((new - was + 180.0) % 360.0 - 180.0)
        out["pose"] = np.array(insightface_tuple(HeadPose(*turned)), np.float32)

    affine, template = _field(face, "_stabilized_affine"), _field(face, "_stabilized_template")
    if affine is not None and template is not None:
        out["_stabilized_affine"] = _moved_affine(np.asarray(affine), old, kps, template)
    return out


def _moved_affine(affine: np.ndarray, old: np.ndarray, new: np.ndarray, template: Any) -> np.ndarray:
    """The pre-pass's smoothed crop matrix, moved by what the new points change in the plain one. The smoothing stays,
    and a change of nothing gives the same matrix."""
    from roop.trajectory_cache import similarity_matrices, template_points
    sar = float(getattr(roop.globals, "video_sar", 1.0) or 1.0)
    plain = similarity_matrices(np.stack([old, new]), template_points(int(template[1]), template[0]), sar)
    whole = np.concatenate([np.stack([plain[0], plain[1], affine.astype(np.float64)]),
                            np.tile([[[0.0, 0.0, 1.0]]], (3, 1, 1))], axis=1)
    if not np.isfinite(whole).all():
        return affine
    return (whole[1] @ np.linalg.inv(whole[0]) @ whole[2])[:2].astype(affine.dtype)
