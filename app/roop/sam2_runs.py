"""Which frames SAM 2 looks at, whom it follows there, and what is kept of it.

The tracker (`roop/samurai_sentry.py`) follows every person of a shot from the frames where they are clearest. This
turns the Stage 2 result into that: the faces of `ProcessMgr._temporal_faces`, their tracks' sources in
`_track_source_map` and the cuts in `_shot_boundaries`. A track with a source is a TARGET, one without is a BYSTANDER,
who is followed only so that a target cannot be confused with them, and only when they come near one.

A shot is followed from its first to its last frame, except more than GAP frames away from any target: on a long take
most of the clip can be empty, and SAM 2 would cost 13 ms on each of those frames.

Without tracks (temporal detection off, or nothing found) the Stage 1 ranges, else the whole clip, are followed from
the faces a detector finds on a few frames; every face is a target then, as before.

Pure functions, no models: `tests/test_sam2_runs.py`.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from roop.face_contact import contact_closeness
from roop.samurai_sentry import BYSTANDER, TARGET, Person, Seed, TrackedFace, rle_decode
from roop.stage2_plan import _field, _source_of

Shot = Tuple[int, int, List[Person], List[Seed]]        # (first, last inclusive, who, where they are clear)

GAP = 90
PAD = 10
TOUCHING = 0.8                      # contact_closeness: a quarter of a face height apart
MIN_SIGHTS = 5                      # a bystander really seen less often is a false detection or passes by
MAX_BYSTANDERS = 4                  # shortcut: each person costs ~5 ms a frame, raise when crowds must be cut out
NEAR = 1 / 3                        # contact_closeness: two face heights apart
SAME_PERSON = 0.55                  # cosine, as in bystander_bank.bystanders_from_tracks
CLEAR = 0.7                         # share of a face box that no other face box covers
SOON = 15                           # frames between a head turning away and a face found on the back of it
A_FACE = 13.0                       # length of the w600k vector: the back of a head stayed under 10.7, anyone real passed 14.7 within 5 frames
SAME_VIEW = 25.0                    # degrees a head may have turned while the finder did not see it


def _cosine(a, b) -> float:
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / size) if a.shape == b.shape and size > 0 else 0.0


def _uncovered(box, others) -> float:
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    worst = 0.0
    for o in others:
        w, h = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
        worst = max(worst, max(0.0, w) * max(0.0, h) / area)
    return 1.0 - worst


def _spans(frames: Sequence[int], first: int, last: int, grow: int = GAP) -> List[List[int]]:
    """`frames` (sorted) grown by `grow` on both sides, joined where they meet, inside first..last."""
    out: List[List[int]] = []
    for f in frames:
        a, b = max(first, f - grow), min(last, f + grow)
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


class ShotPeople(NamedTuple):
    first: int
    last: int                                            # inclusive
    people: List[Tuple[Person, Dict[int, Any]]]          # everyone in it, with their face record per frame


def _means(track_source_map: Mapping[Any, Any]) -> Dict[Any, Any]:
    return {tid: b[1] for tid, b in (track_source_map or {}).items() if isinstance(b, (tuple, list)) and len(b) > 1}


def people_in_shots(faces_by_frame: Mapping[int, Sequence[Any]], track_source_map: Mapping[Any, Any],
                    cuts: Optional[Iterable[int]], frame_count: int) -> List[ShotPeople]:
    """Who is in each shot. A person's id is the id of their longest track piece in it."""
    source = {tid: _source_of(b) for tid, b in (track_source_map or {}).items()}
    mean = _means(track_source_map)
    everyone = not any(s is not None for s in source.values())       # "swap all": nobody is bound to a source
    starts = [0] + sorted({int(c) for c in cuts or () if 0 < int(c) < frame_count})
    by_shot: Dict[int, List[int]] = {}
    for f in sorted(int(f) for f in faces_by_frame if 0 <= int(f) < frame_count and faces_by_frame[f]):
        by_shot.setdefault(bisect_right(starts, f) - 1, []).append(f)

    shots: List[ShotPeople] = []
    for s, frames in sorted(by_shot.items()):
        first, last = starts[s], (starts[s + 1] if s + 1 < len(starts) else frame_count) - 1
        sights: Dict[int, Dict[int, Any]] = {}
        for f in frames:
            for face in faces_by_frame[f]:
                tid = _field(face, "_track_id")
                if tid is not None and _field(face, "bbox") is not None:
                    sights.setdefault(int(tid), {})[f] = face
        # pieces of one person's track become one person: two on the same face would fight over its pixels
        groups: List[Tuple[Person, List[int]]] = []
        order = sorted(sights, key=lambda t: (not everyone and source.get(t) is None, -len(sights[t]), t))
        for tid in order:
            target = everyone or source.get(tid) is not None
            if not target and (len(_seen(sights[tid])) < MIN_SIGHTS or _same_head(
                    sights[tid], [sights[t] for t in order if everyone or source.get(t) is not None])):
                continue
            home = None
            for person, members in groups:
                if any(sights[tid].keys() & sights[m].keys() for m in members):
                    continue
                alike = _cosine(mean.get(tid), mean.get(members[0])) >= SAME_PERSON
                same_source = target and not everyone and person.source_face_id == source[tid]
                if alike or (person.role == TARGET and same_source):
                    home = person, members
                    break
            if home is None:
                groups.append((Person(tid, TARGET if target else BYSTANDER, source.get(tid)), [tid]))
            elif target or home[0].role == BYSTANDER:
                home[1].append(tid)              # an unmatched piece that looks like a target is left out altogether
        shots.append(ShotPeople(first, last, [(p, {f: x for m in members for f, x in sights[m].items()})
                                              for p, members in groups]))
    return shots


def _seen(faces: Mapping[int, Any]) -> set:
    """The frames on which the finder really saw them."""
    return {f for f, x in faces.items() if not (_field(x, "_interpolated") or _field(x, "_coasted"))}


def _same_head(faces: Mapping[int, Any], targets: List[Mapping[int, Any]]) -> bool:
    """Is a bystander only the hair or an ear of a target who turned away? Then the two are never seen side by side,
    and the one is where the other just was."""
    mine = _seen(faces)
    if any(np.linalg.norm(_field(faces[f], "embedding")) >= A_FACE for f in mine
           if _field(faces[f], "embedding") is not None):
        return False                         # a face for sure: somebody stepped in front of the target
    for target in targets:
        theirs = _seen(target)
        if theirs and not mine & theirs:
            seen = np.array(sorted(theirs))
            f, g = min(((f, int(seen[np.abs(seen - f).argmin()])) for f in mine), key=lambda p: abs(p[0] - p[1]))
            a, b = _field(faces[f], "bbox"), _field(target[g], "bbox")
            if abs(f - g) <= SOON and min(_uncovered(a, [b]), _uncovered(b, [a])) < 0.5:
                return True
    return False


def _in_doubt(targets, close, sights, boxes) -> List[int]:
    """Frames where the finder may be wrong: a loss, a suspect observation, or contact."""
    from roop import hard_spans

    out = set()
    for t in targets:
        seen = sorted(sights[t])
        real = [f for f in seen if not (_field(sights[t][f], "_interpolated") or _field(sights[t][f], "_coasted"))]
        out.update(f for f in seen if _field(sights[t][f], "_interpolated") or _field(sights[t][f], "_coasted"))

        # A target commonly has an observation cadence greater than one frame. Only
        # treat a gap as a loss when it exceeds that target's usual cadence; short,
        # regular sampling intervals are not evidence that the finder lost them.
        deltas = [b - a for a, b in zip(real, real[1:])]
        if deltas:
            counts = Counter(deltas)
            cadence = max(counts, key=lambda step: (counts[step], -step))
            out.update(f for a, b in zip(real, real[1:])
                       if cadence < b - a <= GAP for f in range(a + 1, b))

        if seen:
            signs = hard_spans.signs(sights[t], min(seen), max(seen))
            out.update(min(seen) + int(f) for f in np.flatnonzero(signs.hard))

        # Keep quality markers usable even when a caller has no keypoints for the
        # face record (hard_spans.signs needs keypoints to evaluate its full set).
        sharp = [(f, float(value)) for f in seen
                 if (value := _field(sights[t][f], "_sharp")) is not None
                 and not (_field(sights[t][f], "_interpolated") or _field(sights[t][f], "_coasted"))
                 and np.isfinite(value)]
        if sharp:
            floor = hard_spans.MIN_SHARPNESS * float(np.median([value for _, value in sharp]))
            out.update(f for f, value in sharp if value < floor)
        for f in seen:
            face = sights[t][f]
            score = _field(face, "det_score")
            if score is not None and np.isfinite(score) and float(score) < hard_spans.MIN_CONFIDENCE:
                out.add(f)
            pose = _field(face, "pose")
            if pose is not None:
                try:
                    pose = np.asarray(pose, dtype=float).reshape(-1)
                    if pose.size >= 2 and np.isfinite(pose[1]) and abs(float(pose[1])) >= 55.0:
                        out.add(f)
                except (TypeError, ValueError):
                    pass

        # Target-to-target contact matters too; those faces are all targets and
        # therefore never appear in the bystander candidate list.
        neighbours = list(close) + [other for other in targets if other != t]
        for pid in neighbours:
            for f, box in boxes[t].items():  # where the finder lost them they may still be: it often does in a hug
                other_box = boxes[pid].get(f)
                if other_box is None:
                    continue
                if contact_closeness(other_box, box, max(1.0, box[3] - box[1])) >= TOUCHING:
                    out.add(f)
    return sorted(out)


def _doubtful_shots(first, last, targets, close, groups, boxes, seeds) -> List[Shot]:
    sights = {p.id: seen for p, seen in groups}
    people = {p.id: p for p, _ in groups}
    starts = {pid: sorted(s.frame for s in seeds if s.person_id == pid) for pid in [t.id for t in targets] + close}

    def present(a, b):
        near = []
        for pid in close:
            reach = max((contact_closeness(box, boxes[t.id][f], max(1.0, box[3] - box[1]))
                         for t in targets for f, box in boxes[pid].items()
                         if a <= f <= b and f in boxes[t.id]), default=0.0)
            if reach >= NEAR:
                near.append((reach, pid))
        near = [pid for _, pid in sorted(near, key=lambda item: (-item[0], item[1]))[:MAX_BYSTANDERS]]
        return [t.id for t in targets if any(a <= f <= b for f in sights[t.id])] + near

    spans = _spans(_in_doubt([t.id for t in targets], close, sights, boxes), first, last, PAD)
    grown: List[List[int]] = []
    for a, b in spans:                       # everybody needs a frame to start from
        lo, hi = a, b
        for pid in present(a, b):
            if not any(a <= f <= b for f in starts[pid]):
                f = min(starts[pid], key=lambda f: max(a - f, f - b), default=None)
                if f is not None and max(a - f, f - b) <= GAP:
                    lo, hi = min(lo, f), max(hi, f)
        if grown and lo <= grown[-1][1] + 1:
            grown[-1][1] = max(grown[-1][1], hi)
        else:
            grown.append([lo, hi])
    out = []
    for a, b in grown:
        who = [people[pid] for pid in present(a, b) if any(a <= f <= b for f in starts[pid])]
        if any(p.role == TARGET for p in who):
            member_ids = {p.id for p in who}
            span_seeds = [s for s in seeds if s.person_id in member_ids and a <= s.frame <= b]
            out.append((a, b, who, span_seeds))
    return out


def shots_from_tracks(faces_by_frame: Mapping[int, Sequence[Any]], track_source_map: Mapping[Any, Any],
                      cuts: Optional[Iterable[int]], frame_count: int, everywhere: bool = True) -> List[Shot]:
    """`everywhere` False: only the stretches where a target was lost or somebody else is right next to one."""
    mean = _means(track_source_map)
    shots: List[Shot] = []
    for first, last, groups in people_in_shots(faces_by_frame, track_source_map, cuts, frame_count):
        boxes = {p.id: {f: np.asarray(_field(face, "bbox"), float) for f, face in seen.items()} for p, seen in groups}
        targets = [p for p, _ in groups if p.role == TARGET]
        if not targets:
            continue
        reach = {}
        for p, _ in groups:
            if p.role == BYSTANDER:
                reach[p.id] = max((contact_closeness(box, boxes[t.id][f], max(1.0, box[3] - box[1]))
                                   for t in targets for f, box in boxes[p.id].items() if f in boxes[t.id]), default=0.0)
        close = sorted((pid for pid, c in reach.items() if c >= NEAR), key=lambda pid: -reach[pid])
        if everywhere:
            close = close[:MAX_BYSTANDERS]
        people = targets + [p for p, _ in groups if p.id in close]

        seeds = []
        for person, seen in groups:
            if person not in people:
                continue
            strangers = [mean.get(q.id) for q, _ in groups if q.id != person.id]
            for f, face in seen.items():
                if _field(face, "_interpolated") or _field(face, "_coasted"):
                    continue                 # nobody saw this box
                box = boxes[person.id][f]
                clear = _uncovered(box, [_field(x, "bbox") for x in faces_by_frame[f]
                                        if x is not face and _field(x, "bbox") is not None])
                if clear < CLEAR:
                    continue
                score = _field(face, "det_score")
                quality = clear * (float(score) if score is not None and np.isfinite(score) else 0.5)
                look, own = _field(face, "embedding"), mean.get(int(_field(face, "_track_id")))
                if look is not None and own is not None:
                    margin = _cosine(look, own) - max((_cosine(look, e) for e in strangers), default=0.0)
                    quality *= float(np.clip(0.5 + margin, 0.1, 1.0))
                seeds.append(Seed(person.id, f, box, quality))
        if not everywhere:
            shots += _doubtful_shots(first, last, targets, close, groups, boxes, seeds)
            continue
        for a, b in _spans(sorted({f for t in targets for f in boxes[t.id]}), first, last):
            shots.append((a, b, people, seeds))
    return shots


class Lost(NamedTuple):
    before: Any                     # the records of the last and the next sighting
    after: Any
    frame: int
    share: float                    # how far the frame is from the first to the second
    shift: np.ndarray               # pixels beside the straight way between them, as SAM 2 saw it


def lost_in_contact(faces_by_frame: Mapping[int, Sequence[Any]], track_source_map: Mapping[Any, Any],
                    cuts: Optional[Iterable[int]], frame_count: int,
                    masks: Mapping[int, Mapping[int, TrackedFace]]) -> List[Lost]:
    """Frames where the finder has no record of a target although SAM 2 saw them all the way from one sighting to the
    next, cheek to cheek with a bystander. A mask does not tell a face from the back of a head, so contact has to be
    the reason they were lost, and they must look the same way before and after.
    shortcut: nothing before the first or after the last sighting of a shot, whose other end is not known."""
    from roop.face_util import solve_pose_5pt
    out: List[Lost] = []
    for _, _, people in people_in_shots(faces_by_frame, track_source_map, cuts, frame_count):
        beside = [p.id for p, _ in people if p.role == BYSTANDER]
        for person, seen in people:
            if person.role != TARGET:
                continue
            real = [f for f in sorted(seen) if not (_field(seen[f], "_interpolated") or _field(seen[f], "_coasted"))
                    and _field(seen[f], "kps") is not None]
            for a, b in zip(real, real[1:]):
                missing = [f for f in range(a + 1, b) if f not in seen]
                if not missing or b - a > GAP:
                    continue
                here = {f: masks.get(f, {}).get(person.id) for f in range(a, b + 1)}
                if any(x is None or x.coasted or x.rle is None for x in here.values()):
                    continue
                if not all(any(o in masks[f] and not masks[f][o].coasted and contact_closeness(
                        masks[f][o].box, here[f].box, max(1.0, here[f].box[3] - here[f].box[1])) >= TOUCHING
                        for o in beside) for f in missing):
                    continue
                poses = [solve_pose_5pt(_field(seen[f], "kps")) for f in (a, b)]
                if None in poses or max(abs((x - y + 180.0) % 360.0 - 180.0) for x, y in zip(*poses)) > SAME_VIEW:
                    continue
                middle = {f: (np.asarray(x.box[:2], float) + x.box[2:]) / 2 for f, x in here.items()}
                for f in missing:
                    w = (f - a) / (b - a)
                    out.append(Lost(seen[a], seen[b], f, w, middle[f] - (1 - w) * middle[a] - w * middle[b]))
    return out


def spans_without_tracks(ranges: Optional[Sequence[Sequence[int]]], frame_count: int) -> List[Tuple[int, int]]:
    """Stage 1's inclusive ranges, else the whole clip."""
    out = [(max(int(a), 0), min(int(b), int(frame_count) - 1)) for a, b in ranges or []]
    return [(a, b) for a, b in out if b >= a] or [(0, max(int(frame_count) - 1, 0))]


def frames_to_look_at(first: int, last: int) -> List[int]:
    return sorted({int(round(v)) for v in np.linspace(first, last, 5)})


def shot_from_detections(first: int, last: int, seen: Mapping[int, Sequence[Any]]) -> Optional[Shot]:
    """Everybody on the frame that shows the most people most surely. No identity, so one frame has to do."""
    def worth(f):
        return len(seen[f]), sum(float(_field(face, "det_score") or 0.0) for face in seen[f]), -f
    frames = [f for f in seen if seen[f]]
    if not frames:
        return None
    best = max(frames, key=worth)
    people = [Person(i, TARGET) for i in range(len(seen[best]))]
    return first, last, people, [Seed(i, best, np.asarray(_field(face, "bbox"), float))
                                 for i, face in enumerate(seen[best])]


def coverage(shots: Sequence[Sequence[Any]], frame_count: int) -> Tuple[int, float]:
    n = sum(s[1] - s[0] + 1 for s in shots)
    return n, (100.0 * n / frame_count if frame_count else 0.0)


def target_mask(people: Mapping[int, TrackedFace]) -> Optional[np.ndarray]:
    """What of this frame may be swapped: the visible pixels of all targets. None when no target was followed here."""
    masks = [f.rle for f in people.values() if f.role == TARGET]
    if not masks:
        return None
    out = None
    for rle in masks:
        if rle is not None:
            out = rle_decode(rle) if out is None else out | rle_decode(rle)
    return np.zeros((1, 1), bool) if out is None else out       # followed, but hidden
