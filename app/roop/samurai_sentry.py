"""Follow every person of a shot with SAM 2.1, without training and without mixing them up.

SAM 2 finds an object again from a memory of its last frames. Its stock predictor writes EVERY frame into that memory
and believes the decoder's own favourite of three candidate masks, so one frame with a hand, a smear or the
neighbour's face in it teaches it the wrong thing. This drives the same network parts (image encoder, memory
attention, mask decoder, memory encoder) and decides differently:

  which mask    SAMURAI's idea: the candidate's own score mixed with how well its box fits a Kalman prediction, minus a
                penalty for fitting where a NEIGHBOUR is predicted (SENTRY's idea).
  what to learn a frame enters the memory only when `admit` says it is clean.
  a jump        a candidate that lands on another person's path is refused; the face is carried by optical flow
                (`flow_coast`), else by the Kalman filter, and nothing is learned until the two have parted.
  from where    each person starts at up to three clean anchor frames, not at frame 0, and is followed both ways.
                Passes from neighbouring anchors meet half-way and overlap; there the more certain one wins.

A LANE is one person followed from one anchor in one direction. All lanes step together in one batch, forward and
backward ones at different frames, which is what makes this fast enough.

The frames come from `shot_feed` in windows, so memory does not grow with the length of the shot. Pictures are squashed
to `input_size` (512; SAM 2's own 1024 runs at 12 frames/s for two people on an RTX 4070).

Written from the papers (SAMURAI, arXiv 2411.11922; SENTRY); no code of either. `_decode` and `_recall` follow
`sam2/modeling/sam2_base.py` (Meta, Apache-2.0).
"""
from __future__ import annotations

import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from roop.face_contact import contact_closeness
from roop.flow_coast import FlowCoaster

TARGET, BYSTANDER = "TARGET", "BYSTANDER"

TAU_IOU, TAU_PRESENCE, TAU_OVERLAP = 0.50, 0.0, 0.20
SHARP_FLOOR = 0.35                  # of the person's usual sharpness (squared Laplacian) in this shot
LAMBDA_DISTRACTOR = 0.5
JUMP_WIDTHS = 0.6
NEAR = 0.5                          # contact_closeness: a gap of one face height or less
COVERED, SWOLLEN = 0.8, 1.25         # visible area against the person's usual area
STRAY = 0.002                       # share of a mask that may stick out of its box on each side
SAME_MASK = 0.7                     # two people cannot be the same pixels
SIGHTED = 0.5                       # box_iou with where the face finder saw this very person: that is no jump
EDGE = 0.1                          # of a face; nearer to the picture's edge the head is not all in it
MEMORY = 7
ANCHORS, ANCHOR_SPACING = 3, 100
WINDOW, OVERLAP = 300, 15           # frames on the GPU at a time: 2 MB of features and 0.8 MB of picture each
ENCODE_BATCH = 4                    # 8 is 5% faster and needs 0.4 GB more
MAX_LANES = 8                       # anchors per `_start` call; lanes per `_advance` unless `_max_lanes` allows more
MASK_SIDE = 640                     # longest side of the masks handed on


def _max_lanes(device) -> int:
    """Lanes per `_advance` batch: 16 on a CUDA card with 10 GB or more (a 36-lane window is 3 batches, not 5), else
    MAX_LANES. ROOP_SAM2_MAX_LANES overrides it."""
    env = os.environ.get("ROOP_SAM2_MAX_LANES", "").strip()
    if env.isdigit() and int(env) >= 1:
        return int(env)
    import torch
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        if torch.cuda.get_device_properties(device).total_memory >= 10 * 2 ** 30:
            return 16
    return MAX_LANES


@dataclass(frozen=True)
class Person:
    id: int
    role: str
    source_face_id: Optional[int] = None


@dataclass(frozen=True)
class Seed:
    """A frame where this person is clearly visible: `box` xyxy in frame pixels, `quality` 0..1."""
    person_id: int
    frame: int
    box: Any
    quality: float = 1.0


@dataclass
class TrackedFace:
    frame: int
    person_id: int
    role: str
    source_face_id: Optional[int]
    box: np.ndarray                 # xyxy in frame pixels
    confidence: float
    occluded: bool
    coasted: bool                   # the box was carried, not seen
    rle: Optional[dict]             # visible pixels, on a grid of at most MASK_SIDE; None when nothing is visible


# ── the decisions, without a network ─────────────────────────────────────────────────────────────────
def box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


class KalmanBox:
    """Constant velocity over (centre x, centre y, width / height, height)."""

    def __init__(self, box):
        self.x = np.zeros(8)
        self.x[:4] = self._measure(box)
        h = self.x[3]
        self.P = np.diag(np.square([h / 10, h / 10, 0.02, h / 10, h / 8, h / 8, 0.01, h / 16]))

    @staticmethod
    def _measure(box):
        w, h = max(1.0, float(box[2] - box[0])), max(1.0, float(box[3] - box[1]))
        return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, w / h, h], float)

    def predict(self, dt: float = 1.0) -> np.ndarray:
        F, h = np.eye(8), self.x[3]
        F[range(4), range(4, 8)] = dt
        q = np.array([h / 20, h / 20, 0.01, h / 20, h / 40, h / 40, 0.001, h / 80])
        self.x, self.P = F @ self.x, F @ self.P @ F.T + np.diag(np.square(q)) * dt
        self.x[2], self.x[3] = np.clip(self.x[2], 0.2, 5.0), max(1.0, self.x[3])
        return self.box

    def update(self, box, trust: float = 1.0) -> None:
        h = self.x[3]
        R = np.diag(np.square([h / 20, h / 20, 0.05, h / 20])) / max(0.05, trust) ** 2
        gain = np.linalg.solve(self.P[:4, :4] + R, self.P[:4]).T
        self.x = self.x + gain @ (self._measure(box) - self.x[:4])
        self.P = self.P - gain @ self.P[:4]

    def slow(self) -> None:
        """An unseen face does not fly on for ever: lose 3% of the speed per frame."""
        self.x[4:] *= 0.97

    @property
    def box(self) -> np.ndarray:
        cx, cy, a, h = self.x[:4]
        return np.array([cx - a * h / 2, cy - h / 2, cx + a * h / 2, cy + h / 2])

    @property
    def speed(self) -> float:
        return float(np.hypot(self.x[4], self.x[5]) / self.x[3])


def alpha_iou(speed: float) -> float:
    """How much the motion model counts: 0.25 at rest, 0.45 from a quarter of a face height per frame."""
    return 0.25 + 0.20 * min(1.0, max(0.0, speed) / 0.25)


def hybrid_scores(boxes, affinity, predicted_box, alpha) -> np.ndarray:
    return np.array([alpha * box_iou(b, predicted_box) + (1 - alpha) * float(a) for b, a in zip(boxes, affinity)])


def admit(iou, presence, sharpness, floor, overlap) -> Tuple[bool, str]:
    """May this frame be remembered? Written so that a NaN never passes."""
    for ok, reason in ((iou >= TAU_IOU, "iou"), (presence >= TAU_PRESENCE, "presence"),
                       (sharpness >= floor, "blur"), (overlap < TAU_OVERLAP, "overlap")):
        if not ok:
            return False, reason
    return True, ""


def jumped_onto(candidate_box, own_predicted_box, other_boxes) -> Optional[int]:
    """The neighbour this candidate has jumped to, or None."""
    c, p = np.asarray(candidate_box, float), np.asarray(own_predicted_box, float)
    if np.hypot(*((c[:2] + c[2:] - p[:2] - p[2:]) / 2)) <= JUMP_WIDTHS * (p[2] - p[0]):
        return None
    own, hits = box_iou(c, p), [box_iou(c, o) for o in other_boxes]
    best = int(np.argmax(hits)) if hits else -1
    return best if hits and hits[best] > own else None


def whole_box(box, usual_size, neighbours) -> np.ndarray:
    """`box` of a partly hidden person, grown back to `usual_size` on the sides where a neighbour covers it. The box of
    the visible part alone drifts away from the neighbour and teaches the motion model a wrong speed."""
    out = np.array(box, float)
    for axis in (0, 1):
        lo, hi, size = out[axis], out[axis + 2], float(usual_size[axis])
        if hi - lo >= 0.95 * size:
            continue
        cuts = [o for o in neighbours if contact_closeness(box, o, size) > 0.9]
        low = any(o[axis] < lo and o[axis + 2] > lo - 0.05 * size for o in cuts)
        high = any(o[axis + 2] > hi and o[axis] < hi + 0.05 * size for o in cuts)
        if low and not high:
            out[axis] = hi - size
        elif high and not low:
            out[axis + 2] = lo + size
    return out


def in_picture(box, shape) -> float:
    """What a frame counts as a starting point: little when the edge of the picture (h, w) cuts the head off. Everything
    later is measured against the size at the start, so the whole head coming in would look like somebody else's."""
    (x0, y0, x1, y1), (h, w) = box, shape
    a, b = EDGE * (x1 - x0), EDGE * (y1 - y0)
    return 1.0 if x0 >= a and y0 >= b and x1 <= w - a and y1 <= h - b else 0.3


class MemoryRing:
    """The best recent frames of one lane, at most `capacity`. The newest always stays; age slowly costs quality."""

    def __init__(self, capacity: int = MEMORY):
        self.capacity = int(capacity)
        self._held: List[Optional[Tuple[int, float, int]]] = []        # slot -> (frame, quality, when)
        self._now = 0

    def __len__(self):
        return len(self._held)

    @property
    def frames(self) -> List[int]:
        return [f for f, _, _ in self._held]

    def add(self, frame: int, quality: float) -> int:
        self._now += 1
        entry = (int(frame), float(quality), self._now)
        if len(self._held) < self.capacity:
            self._held.append(entry)
            return len(self._held) - 1
        slot = min(range(self.capacity), key=lambda i: (self._held[i][1] * 0.97 ** (self._now - self._held[i][2]),
                                                        self._held[i][2]))
        self._held[slot] = entry
        return slot

    def newest_first(self) -> List[int]:
        return sorted(range(len(self._held)), key=lambda i: -self._held[i][2])


def rle_encode(mask) -> dict:
    """Row by row run lengths, background first."""
    flat = np.asarray(mask, bool).ravel()
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], edges, [flat.size])))
    if flat.size and flat[0]:
        counts = np.concatenate(([0], counts))
    return {"size": list(np.shape(mask)), "counts": counts.astype(np.uint32)}


def rle_decode(rle: dict) -> np.ndarray:
    counts = np.asarray(rle["counts"], np.int64)
    return np.repeat(np.arange(len(counts)) % 2 == 1, counts).reshape(rle["size"])


def pick_anchors(quality: Dict[int, Dict[int, float]], limit: int = ANCHORS, spacing: int = ANCHOR_SPACING
                 ) -> Dict[int, List[int]]:
    """{person: {frame: quality}} -> {person: frames to start from}. Frames that serve several people come first: then
    their lanes run side by side and see each other."""
    chosen: Dict[int, List[int]] = {p: [] for p in quality}
    best = {p: max(q.values()) for p, q in quality.items() if q}
    for _ in range(limit):
        open_ = set(best)
        while open_:
            total: Dict[int, float] = {}
            for p in open_:
                for f, q in quality[p].items():
                    if q >= 0.7 * best[p] and all(abs(f - g) >= spacing for g in chosen[p]):
                        total[f] = total.get(f, 0.0) + q
            if not total:
                break
            frame = max(total, key=lambda f: (total[f], -f))
            served = {p for p in open_ if quality[p].get(frame, 0.0) >= 0.7 * best[p]}
            for p in served:
                if all(abs(frame - g) >= spacing for g in chosen[p]):
                    chosen[p].append(frame)
            open_ -= served
    return {p: sorted(frames) for p, frames in chosen.items()}


# ── one person, one direction ────────────────────────────────────────────────────────────────────────
@dataclass
class _Note:
    """What one frame left in memory: mask features and the object pointer."""
    frame: int
    features: Any
    pointer: Any


@dataclass
class _Found:
    """One person on one frame, in network pixels."""
    score: float
    box: np.ndarray
    confidence: float
    occluded: bool
    coasted: bool
    logits: Any                     # (h, w) on the device, or None
    logits_box: Optional[np.ndarray] = None      # where `logits` was seen, when it is carried to `box`
    pointer: Any = None


class _Lane:
    def __init__(self, person: Person, anchor: _Note, start: _Found, step: int, stop: int, area: float):
        self.person, self.anchor, self.step, self.stop = person, anchor, step, stop
        self.frame = anchor.frame + step
        self.kalman = KalmanBox(start.box)
        self.ring = MemoryRing()
        self.notes: List[_Note] = []
        self.last, self.area = start, area
        self.usual_size = start.box[2:] - start.box[:2]
        self.coaster: Optional[FlowCoaster] = None
        self.apart = True                       # False from a contact that hid this person until the two have parted
        self.shown = 1.0                        # visible share of the person when last seen

    @property
    def done(self) -> bool:
        return (self.stop - self.frame) * self.step < 0

    def swollen(self, box, area) -> bool:
        """Too big for one person: the mask has run into somebody else."""
        return area > SWOLLEN * self.area or bool(np.any(box[2:] - box[:2] > SWOLLEN * self.usual_size))

    def remember(self, note: _Note, quality: float) -> None:
        slot = self.ring.add(note.frame, quality)
        self.notes[slot:slot + 1] = [note]


def usable_size(size: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """(the size of SAM 2 this PC can run, tiny when `size` is not here or not approved; why it is not `size`)."""
    import torch
    if size is None:
        return None, None
    if not torch.cuda.is_available():
        return None, "no NVIDIA GPU"
    from roop.processors.Mask_SAM2 import checkpoint
    why = None
    for one in dict.fromkeys((size, "tiny")):
        try:
            import sam2  # noqa: F401
            checkpoint(one)
            return one, why
        except (ImportError, OSError, RuntimeError, ValueError) as exc:     # blocked, missing or damaged: the caller prints why
            why = why or "%s: %s" % (type(exc).__name__, exc)
    return None, why


class SamuraiSentryTracker:
    """`track_shot` yields every frame of a shot with the people found on it. One thread; `close()` frees the GPU."""

    def __init__(self, size: str = "tiny", input_size: int = 512):
        import torch
        from roop.processors.Mask_SAM2 import load_predictor
        self._t = torch
        self.model = load_predictor(size, input_size)
        self.device = self.model.device
        self.size, self.grid = int(input_size), int(input_size) // 16
        # bfloat16 needs Ampere; is_bf16_supported() also says yes for cards that only emulate it, slowly
        native = self.device.type != "cuda" or torch.cuda.get_device_capability(self.device)[0] >= 8
        self.dtype = torch.bfloat16 if native else torch.float16
        self.max_lanes = _max_lanes(self.device)
        self._features: Optional[List[Any]] = None
        self._flow: Optional[Any] = None
        self._no_prompt: Optional[Tuple[Any, Any, Any]] = None
        # wall seconds per substage; host clocks, see `_window`
        self.stats: Dict[str, Any] = {"frames": 0, "windows": 0, "admitted": 0, "refused": {}, "rejected_jumps": 0,
                                      "coasted": 0, "seconds": 0.0, "feed_wait_s": 0.0, "encode_s": 0.0,
                                      "propagate_s": 0.0, "finish_s": 0.0}

    def close(self) -> None:
        if self.model is None:
            return
        self.model = self._features = self._flow = self._no_prompt = None
        from roop.model_lifecycle import end_stage
        end_stage("stage2")                      # the flow network, if a refused jump loaded it
        if self.device.type == "cuda":
            self._t.cuda.empty_cache()

    # -- the shots ------------------------------------------------------------
    def track_shot(self, feed, first: int, last: int, persons: Sequence[Person], seeds: Sequence[Seed]
                   ) -> Iterator[Tuple[int, Dict[int, TrackedFace]]]:
        return self.track_shots(feed, [(first, last, persons, seeds)])

    def track_shots(self, feed, shots) -> Iterator[Tuple[int, Dict[int, TrackedFace]]]:
        """`shots`: (first, last, persons, seeds), in order. Nothing learned in one shot is used in the next. The next
        window, of this shot or the next one, is decoded while this one is tracked."""
        from roop.shot_feed import windows
        if self.model is None:
            raise RuntimeError("SamuraiSentryTracker is closed")
        height, width = feed.shape
        scale = np.array([self.size / width, self.size / height] * 2)
        plan = [(shot, k, spans) for shot in shots for spans in [windows(shot[0], shot[1], WINDOW, OVERLAP)]
                for k in range(len(spans))]
        carried: Dict[int, Tuple[int, _Found]] = {}
        held: Dict[int, Dict[int, _Found]] = {}  # results of the overlap with the next window
        ended = -1                               # index in `plan` of a window the clip ended in
        with ThreadPoolExecutor(1, thread_name_prefix="shot-feed") as ahead:
            coming = ahead.submit(feed.read, *plan[0][2][0]) if plan else None
            for i, ((first, last, persons, seeds), k, spans) in enumerate(plan):
                waited = time.perf_counter()
                window = coming.result()
                self.stats["feed_wait_s"] += time.perf_counter() - waited
                if i + 1 < len(plan):
                    coming = ahead.submit(feed.read, *plan[i + 1][2][plan[i + 1][1]])
                (a, b), n = spans[k], len(window.images)
                if n == 0:
                    continue
                if k == 0:
                    by_id = {p.id: p for p in persons}
                    self._seeds: Dict[int, Dict[int, Tuple[np.ndarray, float]]] = {p.id: {} for p in persons}
                    for s in seeds:
                        if s.person_id in by_id and first <= s.frame <= last:
                            self._seeds[s.person_id][int(s.frame)] = (
                                np.asarray(s.box, float) * scale, float(s.quality) * in_picture(s.box, (height, width)))
                    self._usual: Dict[int, deque] = {p.id: deque(maxlen=300) for p in persons}   # sharpness when clear
                    carried, held = {}, {}
                elif ended == i - 1:
                    continue
                more = k + 1 < len(spans) and n == b - a + 1
                if k + 1 < len(spans) and not more:
                    ended = i
                started = time.perf_counter()
                found = self._window(window, a, a + n - 1, by_id, carried)
                for f, people in held.items():
                    for pid, old in people.items():
                        if pid not in found.setdefault(f, {}) or old.score > found[f][pid].score:
                            found[f][pid] = old
                border = spans[k + 1][0] if more else a + n
                held = {f: found.get(f, {}) for f in range(border, a + n)}
                carried = {}
                for pid in by_id:                # the best sight of each person in the overlap starts the next window
                    seen = [(f, p[pid]) for f, p in held.items() if pid in p and p[pid].pointer is not None]
                    if seen:
                        carried[pid] = max(seen, key=lambda item: item[1].score)
                finishing = time.perf_counter()
                out = self._finish(range(a, border), found, by_id, (height, width))
                self.stats["finish_s"] += time.perf_counter() - finishing
                self.stats["seconds"] += time.perf_counter() - started
                self.stats["frames"] += len(out)
                self.stats["windows"] += 1
                yield from out
        t = self.stats
        print(f"[SAM2] timing: feed={t['feed_wait_s']:.1f}s encode={t['encode_s']:.1f}s "
              f"prop={t['propagate_s']:.1f}s finish={t['finish_s']:.1f}s", flush=True)

    def _window(self, window, first, last, persons, carried) -> Dict[int, Dict[int, _Found]]:
        torch = self._t
        found: Dict[int, Dict[int, _Found]] = {f: {} for f in range(first, last + 1)}
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=self.dtype):
            quality = {}
            for pid, seen in self._seeds.items():
                sharp = {f: self._sharpness(window, f, box) for f, (box, _) in seen.items() if first <= f <= last}
                self._usual[pid].extend(sharp.values())
                top = max(sharp.values(), default=0.0) or 1.0
                quality[pid] = {f: seen[f][1] * (0.2 + 0.8 * s / top) for f, s in sharp.items()}
            anchors = pick_anchors(quality)
            starts = [(pid, f, self._seeds[pid][f][0], None) for pid, frames in anchors.items() for f in frames]
            for pid, (f, seen) in carried.items():
                if not any(abs(f - g) < ANCHOR_SPACING for g in anchors[pid]):       # a clean detection is better
                    starts.append((pid, f, seen.box, seen))
            if not starts:
                return found
            # shortcut: host wall clock; the GPU is not synchronised here, so encode's GPU work is counted in propagate
            # until the first read-back. A sync per stage would change the speed being measured. Upgrade: CUDA events.
            encoding = time.perf_counter()
            self._encode(window.images)
            self.stats["encode_s"] += time.perf_counter() - encoding
            self._window_times = window.times
            propagating = time.perf_counter()
            lanes: List[_Lane] = []
            for i in range(0, len(starts), MAX_LANES):
                lanes += self._start(window, starts[i:i + MAX_LANES], persons, found)
            self._plan_lanes(lanes, first, last)
            lanes = sorted((lane for lane in lanes if not lane.done), key=lambda x: (x.anchor.frame, x.step))
            while lanes:
                self._advance(window, lanes[:self.max_lanes], found)
                lanes = [lane for lane in lanes if not lane.done]
            self.stats["propagate_s"] += time.perf_counter() - propagating
        return found

    @staticmethod
    def _plan_lanes(lanes: List[_Lane], first: int, last: int) -> None:
        """Set where each lane ends: at the window's edge, or 7 frames past half-way to the next anchor."""
        frames: Dict[int, List[int]] = {}
        for lane in lanes:
            frames.setdefault(lane.person.id, []).append(lane.anchor.frame)
        for lane in lanes:
            here = lane.anchor.frame
            beyond = [f for f in frames[lane.person.id] if (f - here) * lane.step > 0]
            if beyond:
                other = min(beyond, key=lambda f: abs(f - here))
                half = (here + other) // 2 + 7 * lane.step
                lane.stop = min(half, other - 1) if lane.step > 0 else max(half, other + 1)
            else:
                lane.stop = last if lane.step > 0 else first

    # -- the network ----------------------------------------------------------
    def _encode(self, images) -> None:
        """Image features of the whole window, into buffers that are made once."""
        torch, model = self._t, self.model
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        for i in range(0, len(images), ENCODE_BATCH):
            out = model.forward_image((images[i:i + ENCODE_BATCH].to(self.device).float() / 255.0 - mean) / std)
            levels = out["backbone_fpn"][-model.num_feature_levels:]
            if self._features is None or len(self._features[0]) < len(images):
                self._features = None
                self._features = [torch.empty((len(images), *x.shape[1:]), device=self.device, dtype=self.dtype)
                                  for x in levels]
                self._where = out["vision_pos_enc"][-1][:1].flatten(2).permute(2, 0, 1).clone()
            for store, x in zip(self._features, levels):
                store[i:i + len(x)] = x

    def _pick(self, window, frames):
        at = self._t.tensor([f - window.first for f in frames], device=self.device)
        return [level[at] for level in self._features]

    def _decode(self, pixels, fine, boxes=None):
        """(mask logits (B, M, h, w), affinity (B, M), tokens (B, M, C), presence (B, 1)); M = 1 with a box, else 3."""
        torch, model = self._t, self.model
        B = len(pixels)
        if boxes is None and self._no_prompt is not None:
            pass                                 # the same three tensors on every step
        elif boxes is None:
            coords = torch.zeros(1, 1, 2, device=self.device)
            labels = -torch.ones(1, 1, dtype=torch.int32, device=self.device)
        else:
            # the two corners, and the middle of the face as a point inside: the box alone can come back as hair only
            corners = np.asarray(boxes, np.float32).reshape(B, 2, 2)
            coords = torch.as_tensor(np.concatenate([corners, corners.mean(1, keepdims=True)], 1), device=self.device)
            labels = torch.tensor([[2, 3, 1]], dtype=torch.int32, device=self.device).expand(B, 3)
        if boxes is None and self._no_prompt is not None:
            sparse, dense, where = self._no_prompt
        else:
            sparse, dense = model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
            where = model.sam_prompt_encoder.get_dense_pe()
            if boxes is None:
                self._no_prompt = sparse, dense, where
        return model.sam_mask_decoder(
            image_embeddings=pixels, image_pe=where, sparse_prompt_embeddings=sparse.expand(B, -1, -1),
            dense_prompt_embeddings=dense.expand(B, -1, -1, -1), multimask_output=boxes is None, repeat_image=False,
            high_res_features=fine)

    def _pointer(self, tokens, presence):
        seen = (presence > 0).to(tokens.dtype)
        return seen * self.model.obj_ptr_proj(tokens) + (1 - seen) * self.model.no_obj_ptr

    def _memorise(self, top, logits, presence, prompted: bool):
        """Mask features of (B, h, w) logits over (B, C, g, g) image features."""
        big = self._t.nn.functional.interpolate(logits[:, None].float(), (self.size, self.size), mode="bilinear",
                                                align_corners=False)
        features, where = self.model._encode_new_memory([top.flatten(2).permute(2, 0, 1)], [(self.grid, self.grid)],
                                                        big, presence, prompted)
        self._memory_where = where[-1][:1].flatten(2).permute(2, 0, 1)
        return features

    def _recall(self, lanes: List[_Lane]):
        """(memory, its position code, number of pointer tokens) for a batch of lanes, each with its own frames. A lane
        with fewer frames repeats its anchor, because the attention takes no padding."""
        torch, model = self._t, self.model
        kept = [[lane.notes[i] for i in lane.ring.newest_first()] for lane in lanes]
        slots = min(max(map(len, kept)), model.num_maskmem - 1)
        time_code = model.maskmem_tpos_enc[:, 0, 0]                                  # [0] newest ... [-1] anchor
        rows, codes, pointers, ages = [], [], [], []
        for lane, notes in zip(lanes, kept):
            use = [(lane.anchor, model.num_maskmem - 1)] + [(note, i) for i, note in enumerate(notes[:slots])]
            use += [(lane.anchor, model.num_maskmem - 1)] * (slots + 1 - len(use))
            rows.append(torch.stack([note.features for note, _ in use]))
            codes.append(time_code[[i for _, i in use]])
            pointers.append(torch.stack([note.pointer for note, _ in use]))
            ages.append([abs(lane.frame - note.frame) for note, _ in use])
        rows = torch.stack(rows)                                                     # (B, slots, C, g, g)
        B, S, C = rows.shape[:3]
        memory = rows.flatten(3).permute(1, 3, 0, 2).reshape(-1, B, C)               # slot by slot, cell by cell
        code = torch.stack(codes, 1)[:, None] + self._memory_where[None]             # (S, cells, B, C)
        from sam2.modeling.sam2_utils import get_1d_sine_pe
        age = torch.tensor(ages, device=self.device, dtype=torch.float32) / (model.max_obj_ptrs_in_encoder - 1)
        age = model.obj_ptr_tpos_proj(get_1d_sine_pe(age, dim=model.hidden_dim))     # (B, S, C)
        split = model.hidden_dim // C
        points = torch.stack(pointers).reshape(B, S * split, C).transpose(0, 1)
        return (torch.cat([memory, points.to(memory.dtype)]),
                torch.cat([code.reshape(-1, B, C), age.repeat_interleave(split, 1).transpose(0, 1)]), S * split)

    def _start(self, window, starts, persons, found) -> List[_Lane]:
        """Look at each anchor frame once and make a forward and a backward lane from it."""
        frames = [f for _, f, _, _ in starts]
        *fine, top = self._pick(window, frames)
        cells = top + self.model.no_mem_embed.reshape(1, -1, 1, 1)
        logits, affinity, tokens, presence = self._decode(cells, fine, [box for _, _, box, _ in starts])
        logits, pointer = logits[:, 0].float(), self._pointer(tokens[:, 0], presence)
        for i, (_, _, _, seen) in enumerate(starts):
            if seen is not None:                 # carried over from the last window: its mask, not a new guess
                logits[i], pointer[i], presence[i] = seen.logits.float(), seen.pointer, 10.0
        features = self._memorise(top, logits, presence, True)
        boxes, areas = (x.cpu().numpy() for x in self._boxes(logits[:, None]))
        sure = (affinity[:, 0].float() * presence[:, 0].float().sigmoid()).cpu().numpy()
        lanes = []
        for i, (pid, f, box, seen) in enumerate(starts):
            at = boxes[i, 0] if areas[i, 0] > 0 else np.asarray(box, float)
            start = _Found(1.0 if seen is None else seen.score, at, float(sure[i]), False, False,
                           logits[i].to(self.dtype), pointer=pointer[i])
            found[f][pid] = start
            note = _Note(f, features[i], pointer[i])
            # without a mask here the person is as large as the face box; at 0 every later mask would be too large
            area = float(areas[i, 0] or np.prod(at[2:] - at[:2]) * (logits.shape[-1] / self.size) ** 2)
            lanes += [_Lane(persons[pid], note, start, step, f, max(area, 1.0)) for step in (1, -1)]
        return lanes

    def _boxes(self, logits):
        """((B, M, 4) boxes in network pixels, (B, M) areas in cells). A few stray cells per side (STRAY) are
        ignored, so that one speck does not stretch a box."""
        torch, mask = self._t, (logits > 0).float()
        area, sides = mask.sum((-2, -1)), []
        for axis in (-2, -1):
            run = mask.sum(axis).cumsum(-1) / area[..., None].clamp(min=1.0)
            sides.append(((run <= STRAY).sum(-1), (run < 1 - STRAY).sum(-1) + 1))
        (x0, x1), (y0, y1) = sides
        return torch.stack([x0, y0, x1, y1], -1).float() * (self.size / logits.shape[-1]), area

    # -- one step -------------------------------------------------------------
    def _advance(self, window, lanes: List[_Lane], found) -> None:
        torch, B = self._t, len(lanes)
        predicted = [lane.kalman.predict(self._elapsed(window, lane)) for lane in lanes]
        near = [self._neighbours(lanes, i, predicted, found) for i in range(B)]
        beside = {(lane.person.id, lane.frame, lane.step) for lane in lanes}
        # neighbours that another lane has already followed through this frame
        settled = [(i, found[lane.frame][pid].logits) for i, lane in enumerate(lanes) for pid, _ in near[i]
                   if (pid, lane.frame, lane.step) not in beside and pid in found[lane.frame]
                   and not found[lane.frame][pid].coasted]
        *fine, top = self._pick(window, [lane.frame for lane in lanes])
        memory, code, pointers = self._recall(lanes)
        cells = self.model.memory_attention(
            curr=top.flatten(2).permute(2, 0, 1), curr_pos=self._where.expand(-1, len(lanes), -1), memory=memory,
            memory_pos=code, num_obj_ptr_tokens=pointers).permute(1, 2, 0).reshape(top.shape)
        logits, affinity, tokens, presence = self._decode(cells, fine)
        logits = logits.float()
        boxes, areas = self._boxes(logits)
        flat = (logits > 0).flatten(0, 1).flatten(1).float()
        if settled:
            others = (torch.stack([x for _, x in settled]).float() > 0).flatten(1).float()
            mine = flat.reshape(B, 3, -1)[[i for i, _ in settled]]
            both = torch.cat([(mine * others[:, None]).sum(-1), others.sum(-1, keepdim=True)], 1).cpu().numpy()
        # one transfer for everything the decisions need
        packed = torch.cat([boxes.reshape(B, -1), areas, affinity.float(), presence.float(),
                            (flat @ flat.T).reshape(B, -1)], 1).cpu().numpy().astype(float)
        boxes, areas = packed[:, :12].reshape(B, 3, 4), packed[:, 12:15]
        affinity, presence_at = packed[:, 15:18], packed[:, 18]
        shared = packed[:, 19:].reshape(B, 3, B, 3)

        choice: List[Optional[int]] = []
        for i, lane in enumerate(lanes):
            if max((box_iou(predicted[i], o) for _, o in near[i]), default=0.0) < 0.05:
                lane.apart = True
            if not presence_at[i] >= TAU_PRESENCE or areas[i].max() < 1:
                choice.append(None)
                continue
            scores = hybrid_scores(boxes[i], affinity[i], predicted[i], alpha_iou(lane.kalman.speed))
            for _, other in near[i]:
                scores -= LAMBDA_DISTRACTOR * np.array([box_iou(b, other) for b in boxes[i]])
            if near[i]:                          # a mask over both people is the last resort
                scores[[lane.swollen(b, a) for b, a in zip(boxes[i], areas[i])]] -= 1.0
            scores[areas[i] < 1] = -np.inf
            choice.append(int(np.argmax(scores)))
        overlap = [0.0] * B
        stolen = set()                           # the best candidate is a mask that somebody else already has
        for n, (i, _) in enumerate(settled):
            k = choice[i]
            if k is not None:
                together, theirs = float(both[n, k]), float(both[n, 3])
                overlap[i] = max(overlap[i], together / max(1.0, min(areas[i, k], theirs)))
                if together > SAME_MASK * (areas[i, k] + theirs - together):
                    stolen.add(i)
        refused = stolen | self._refuse_jumps(lanes, choice, boxes, areas, shared, predicted, near)

        for i in stolen:
            lanes[i].apart = False
        self.stats["rejected_jumps"] += len(refused)

        learn, results = [], []
        for i, lane in enumerate(lanes):
            k = choice[i]
            if k is None or i in refused:
                results.append(self._carry(window, lane, k is not None, [box for _, box in near[i]]))
                continue
            lane.coaster = None
            box = boxes[i, k]
            overlap[i] = max([overlap[i]] + [shared[i, k, j, choice[j]]
                                             / max(1.0, min(areas[i, k], areas[j, choice[j]]))
                           for j in range(B) if j != i and lanes[j].frame == lane.frame and choice[j] is not None
                           and lanes[j].step == lane.step])
            sharp, usual = self._sharpness(window, lane.frame, box), self._usual[lane.person.id]
            ok, reason = admit(affinity[i, k], presence_at[i], sharp, SHARP_FLOOR * float(np.median(usual or [0.0])),
                               overlap[i] if lane.apart else 1.0)
            covered = areas[i, k] < COVERED * lane.area
            if ok and covered:
                ok, reason = False, "covered"
            elif ok and lane.swollen(box, areas[i, k]):
                ok, reason = False, "swollen"
            lane.shown = min(1.0, areas[i, k] / lane.area)
            if covered and near[i]:
                lane.apart = False
            if ok:
                learn.append(i)
                usual.append(sharp)
                self.stats["admitted"] += 1
            else:
                self.stats["refused"][reason] = self.stats["refused"].get(reason, 0) + 1
            if ok or not near[i]:                # slowly even when refused: a person who comes closer is not a mistake
                rate = 0.05 if ok else 0.02
                lane.area += rate * (areas[i, k] - lane.area)
                lane.usual_size = lane.usual_size + rate * (box[2:] - box[:2] - lane.usual_size)
            box = whole_box(box, lane.usual_size, [o for _, o in near[i]])
            lane.kalman.update(box, trust=max(0.05, affinity[i, k]))
            sure = float(affinity[i, k] / (1 + np.exp(-presence_at[i])))
            score = float(hybrid_scores([box], [affinity[i, k]], predicted[i], alpha_iou(lane.kalman.speed))[0])
            results.append(_Found(score, box, sure, bool(covered), False, logits[i, k].to(self.dtype)))

        if learn or any(r.logits is not None and not r.coasted for r in results):
            chosen = [k or 0 for k in choice]
            pointer = self._pointer(tokens[torch.arange(B), chosen], presence)
            for i, r in enumerate(results):
                if not r.coasted:
                    r.pointer = pointer[i]
        if learn:
            features = self._memorise(top[learn], torch.stack([logits[i, choice[i]] for i in learn]), presence[learn],
                                      False)
            for n, i in enumerate(learn):
                quality = float(affinity[i, choice[i]] / (1 + np.exp(-presence_at[i])))
                lanes[i].remember(_Note(lanes[i].frame, features[n], results[i].pointer), quality)
        for lane, r in zip(lanes, results):
            other = found[lane.frame].get(lane.person.id)
            if other is None or r.score > other.score:
                found[lane.frame][lane.person.id] = r
            if not r.coasted:
                lane.last = r
            lane.frame += lane.step

    def _refuse_jumps(self, lanes, choice, boxes, areas, shared, predicted, near) -> set:
        """Lanes whose best candidate is somebody else."""
        refused = set()
        for i, lane in enumerate(lanes):
            k, others = choice[i], [o for _, o in near[i]]
            if k is None or not others:
                continue
            box = whole_box(boxes[i, k], lane.usual_size, others)
            sighting = self._seeds.get(lane.person.id, {}).get(lane.frame)
            if sighting is not None and box_iou(boxes[i, k], sighting[0]) >= max(
                    SIGHTED, *(box_iou(boxes[i, k], o) for o in others)):
                continue
            # while they touch, even a small step onto the other one is a jump
            touching = max(box_iou(predicted[i], o) for o in others) > 0.05
            taken = touching and max(box_iou(box, o) for o in others) > box_iou(box, predicted[i])
            if taken or lane.swollen(boxes[i, k], areas[i, k]) or jumped_onto(box, predicted[i], others) is not None:
                refused.add(i)
        # two people on the same pixels: whoever was hidden before yields, else the worse fit
        for i in range(len(lanes)):
            for j in range(i):
                a, b = choice[i], choice[j]
                if (a is None or b is None or lanes[i].frame != lanes[j].frame or lanes[i].step != lanes[j].step
                        or lanes[i].person.id == lanes[j].person.id):
                    continue
                both = shared[i, a, j, b]
                if both > SAME_MASK * (areas[i, a] + areas[j, b] - both):
                    rank = [(round(lanes[n].shown, 1), box_iou(boxes[n, c], predicted[n])) for n, c in ((i, a), (j, b))]
                    refused.add(i if rank[0] < rank[1] else j)
        for i in refused:
            lanes[i].apart = False
        return refused

    def _neighbours(self, lanes, i, predicted, found) -> List[Tuple[int, np.ndarray]]:
        """(person, predicted box) of everybody close to lane `i` on its frame."""
        me, out = lanes[i], {}
        for pid, seen in self._seeds.items():
            if me.frame in seen:
                out[pid] = seen[me.frame][0]
        for pid, other in found[me.frame].items():
            if not other.coasted:
                out[pid] = other.box
        for j, lane in enumerate(lanes):
            if lane.frame == me.frame and lane.step == me.step:
                out[lane.person.id] = predicted[j]
        out.pop(me.person.id, None)
        height = max(1.0, predicted[i][3] - predicted[i][1])
        return [(pid, box) for pid, box in out.items() if contact_closeness(predicted[i], box, height) >= NEAR]

    def _carry(self, window, lane: _Lane, seen: bool, others) -> _Found:
        """The person is hidden (`seen` False) or the mask was refused: move the last box on."""
        self.stats["coasted"] += 1
        box = None
        if seen:
            if lane.coaster is None:
                lane.coaster = FlowCoaster(tracker_factory=self._flow_tracker)
                lane.coaster.anchor(window.gray(lane.frame - lane.step), lane.last.box)
            moved = lane.coaster.step(window.gray(lane.frame))
            flowed = None if moved is None or not moved.consistent else np.asarray(moved.bbox, float)
            # behind somebody, the pixels that move are the other person's
            if flowed is not None and all(box_iou(flowed, o) <= box_iou(flowed, lane.kalman.box) for o in others):
                box = flowed
                lane.kalman.update(box, trust=0.5)
        if box is None:
            lane.kalman.slow()
            box = lane.kalman.box
        box = np.clip(box, 0, self.size)
        # 0.1: better than nothing, worse than any sight of the face from the other direction
        return _Found(0.1 if seen else 0.05, box, 0.1 if seen else 0.0, True, True,
                      lane.last.logits if seen else None, lane.last.box)

    def _flow_tracker(self):
        if self._flow is None:
            from roop import flow_backend
            self._flow = flow_backend.select(log=lambda line: print(line, flush=True))
        return self._flow

    def _elapsed(self, window, lane: _Lane) -> float:
        """Time since the lane's last frame, in usual frames of this window (variable frame rate)."""
        t, i = window.times, lane.frame - window.first
        usual = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        return float(np.clip(abs(t[i] - t[i - lane.step]) / usual, 0.25, 4.0)) if usual > 0 else 1.0

    def _sharpness(self, window, frame: int, box) -> float:
        cells = window.sharp[frame - window.first]
        n = len(cells) / self.size
        x0, y0 = (int(np.clip(v * n, 0, len(cells) - 1)) for v in box[:2])
        x1, y1 = (int(np.clip(np.ceil(v * n), lo + 1, len(cells))) for v, lo in zip(box[2:], (x0, y0)))
        return float(cells[y0:y1, x0:x1].mean())

    # -- the hand-over ----------------------------------------------------------
    def _finish(self, frames, found, persons, shape) -> List[Tuple[int, Dict[int, TrackedFace]]]:
        """Frame-pixel boxes and compact masks."""
        torch = self._t
        H, W = shape
        shrink = min(1.0, MASK_SIDE / max(H, W))
        h, w = max(1, round(H * shrink)), max(1, round(W * shrink))
        to_frame, to_mask = np.array([W, H] * 2) / self.size, np.array([w, h] * 2) / self.size
        todo = [(f, pid, r) for f in frames for pid, r in sorted(found.get(f, {}).items())]
        out: Dict[int, Dict[int, TrackedFace]] = {f: {} for f in frames}
        seen = sorted((item for item in todo if item[2].logits is not None), key=lambda item: item[2].coasted)
        for f, pid, r in todo:
            p = persons[pid]
            out[f][pid] = TrackedFace(f, pid, p.role, p.source_face_id, (r.box * to_frame).astype(np.float32),
                                      min(1.0, r.confidence), r.occluded, r.coasted, None)
        for i in range(0, len(seen), 64):
            part = seen[i:i + 64]
            big = torch.nn.functional.interpolate(torch.stack([r.logits for _, _, r in part])[:, None].float(), (h, w),
                                                  mode="bilinear", align_corners=False)[:, 0]
            masks = (big > 0).to(torch.uint8).cpu().numpy()
            for (f, pid, r), mask in zip(part, masks):
                if r.coasted:
                    a, b = r.logits_box * to_mask, r.box * to_mask
                    s = (b[2:] - b[:2]) / np.maximum(1e-3, a[2:] - a[:2])
                    move = np.array([[s[0], 0, b[0] - s[0] * a[0]], [0, s[1], b[1] - s[1] * a[1]]])
                    mask = cv2.warpAffine(mask, move, (w, h), flags=cv2.INTER_NEAREST)
                    for other in out[f].values():            # it never covers somebody who was seen there
                        if not other.coasted and other.rle is not None:
                            mask[rle_decode(other.rle)] = 0
                elif mask.any() and not r.occluded:  # finer than the box so far; a hidden face keeps its whole box
                    out[f][pid].box = _mask_box(mask, to_frame / to_mask)
                out[f][pid].rle = rle_encode(mask)
        return [(f, out[f]) for f in frames]


def _mask_box(mask, scale) -> np.ndarray:
    box, area = np.empty(4), float(mask.sum(dtype=np.int64))
    for axis in (0, 1):
        run = mask.sum(axis, dtype=np.int64).cumsum() / area
        box[axis], box[axis + 2] = (run <= STRAY / 4).sum(), (run < 1 - STRAY / 4).sum() + 1
    return (box * scale).astype(np.float32)
