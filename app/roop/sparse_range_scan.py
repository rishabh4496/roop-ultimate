"""Sparse auto-range pre-scan (Stage 1): which frames can a swap possibly touch?

Two sources feed one pipeline of detector workers (one per resident FaceAnalysis instance, a bounded queue, the
main thread collecting):

- NVDEC (the default, ``ROOP_HW_IO`` != 0): decoded in VRAM (``run_demux_hw``).
- cv2 (fallback when NVDEC cannot open the file): ``run_demux``.

Both decode EVERY frame of the trimmed window in order (``_demux``), compare each with the one before it on a 64x36 luma
thumbnail (``CUT_DELTA_Y``) so that cuts are exact frames, and sample every ``S``-th frame, the first and last frame of
every shot, and any frame in between that looks like neither neighbouring sample (``odd_frames``): a face that shows for
one frame is such a frame. A shot that already has a positive sample is not sampled again (``ShotLedger``): its whole
span is active anyway. History: ``docs/audits/STAGE1_SEQUENTIAL_SCAN.md``, ``docs/audits/2027-v5/P8C.md``.

- Base stride ``S = max(1, min(12, floor(0.20 * fps)))``.
- Positive frames, with relaxed hysteresis floors:
    universal mode  any face with det_score >= max(0.25, det_thresh - 0.15)
    targeted mode   max cosine(face, target) >= max(0.15, tau_swap - 0.12), on w600k
                    embeddings, so B-roll of other people does not open Stage 2
- Each island of positives is dilated by ``M = ceil(1.25 * S) + 2`` frames on both ends, expanded to the shot(s)
  it touches, and ranges whose gap is <= ``MERGE_GAP`` frames are coalesced.

During rendering and the tracking pre-pass active frames get the full pipeline; inactive
frames go straight to the encoder queue and skip every GPU network.

A clean scan that finds NOTHING returns ``[]`` and an all-False mask (the video really has
no frame to swap). A scan that could not look properly (unreadable file, detector or
decode errors, a stream that ends before the window does, user stop) fails SAFE to the full range instead -
"found nothing" and "could not look" are different answers.
"""

from __future__ import annotations

import inspect
import math
import os
import threading
import time
from queue import Empty, Full, Queue
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import roop
from roop.degrade import swallowed as _swallowed

STRIDE_FPS_FRACTION = 0.20      # S = floor(0.20 * fps) ...
STRIDE_MAX = 12                 # ... capped here
CUT_THUMB_SIZE = (64, 36)       # (w, h) of the luma thumbnail the cut test reads
CUT_DELTA_Y = 22.0              # mean abs luma difference (0-255) that means a hard cut
EVENT_DELTA_Y = 8.0             # one thumbnail cell this far from both neighbouring samples: look at the frame
DET_RELAX = 0.15                # universal gate: det_thresh - 0.15 ...
DET_FLOOR = 0.25                # ... but never below this
SIM_RELAX = 0.12                # targeted gate: tau_swap - 0.12 ...
SIM_FLOOR = 0.15                # ... but never below this
PAD_FACTOR = 1.25               # dilation M = ceil(1.25 * S) + 2
PAD_EXTRA = 2
MERGE_GAP = 45                  # coalesce dilated ranges at most this many frames apart

_SENTINEL = object()            # demuxer -> worker: no more frames
_DONE = object()                # worker -> collector: this worker has exited
_POLL_S = 0.1                   # how often a blocked queue operation re-checks the stop flag


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested without a GPU or a video)
# --------------------------------------------------------------------------------------

def sparse_stride(fps: float) -> int:
    """Base sampling stride S = max(1, min(12, floor(0.20 * fps)))."""
    try:
        value = float(fps)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        value = 25.0
    # fps / 5 rather than 0.2 * fps: 0.2 is not exact in binary and 30 * 0.2 must give 6.
    return max(1, min(STRIDE_MAX, int(math.floor(value / 5.0 + 1e-9))))


def dilation_pad(stride: int) -> int:
    """Symmetric pad M = ceil(1.25 * S) + 2 applied to both ends of every island."""
    return int(math.ceil(PAD_FACTOR * max(1, int(stride)))) + PAD_EXTRA


def det_score_floor(det_thresh: float) -> float:
    """Universal-mode face gate: max(0.25, det_thresh - 0.15)."""
    return max(DET_FLOOR, float(det_thresh) - DET_RELAX)


def similarity_floor(swap_similarity: float) -> float:
    """Targeted-mode embedding gate: max(0.15, tau_swap - 0.12), cosine SIMILARITY."""
    return max(SIM_FLOOR, float(swap_similarity) - SIM_RELAX)


def luma_thumb(frame: np.ndarray) -> np.ndarray:
    """64x36 float32 luma of a BGR (or gray) frame. Shrinks first, converts second."""
    small = cv2.resize(frame, CUT_THUMB_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small.astype(np.float32)


def luma_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two thumbnails (0-255)."""
    return float(np.mean(np.abs(a - b)))


def _field(face: Any, name: str) -> Any:
    value = getattr(face, name, None)
    if value is None and isinstance(face, dict):
        value = face.get(name)
    return value


def unit_embeddings(faces: Iterable[Any]) -> Optional[np.ndarray]:
    """(n, d) matrix of L2-normalised embeddings of `faces`, or None when none has one."""
    rows = []
    for face in faces or ():
        emb = _field(face, 'embedding')
        if emb is None:
            continue
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.size and np.isfinite(norm) and norm > 0:
            rows.append(vec / norm)
    if not rows:
        return None
    width = rows[0].shape[0]
    rows = [r for r in rows if r.shape[0] == width]
    return np.stack(rows)


def frame_is_positive(faces: Sequence[Any], det_floor: float,
                      target_matrix: Optional[np.ndarray] = None,
                      sim_floor: Optional[float] = None) -> bool:
    """Relaxed hysteresis gate for one sampled frame.

    Universal (``target_matrix`` None): any face scoring >= ``det_floor``.
    Targeted: the best cosine similarity of any face against any target >= ``sim_floor``, or a face scoring >=
    ``det_floor`` whose identity could not be measured: "could not tell who" must not read as "somebody else".
    """
    if not faces:
        return False
    floor = SIM_FLOOR if sim_floor is None else float(sim_floor)
    positive = False
    for face in faces:
        vec = unit_embeddings([face]) if target_matrix is not None else None
        if vec is None:
            positive |= float(_field(face, 'det_score') or 0.0) >= det_floor
        elif vec.shape[1] != target_matrix.shape[1]:
            raise ValueError('face and target embeddings come from different models')     # the scan then fails safe
        else:
            positive |= float(np.max(vec @ target_matrix.T)) >= floor
    return positive


def build_active_ranges(positives: Iterable[int], total_frames: int, stride: int,
                        trim_in: int = 0, trim_out: Optional[int] = None,
                        merge_gap: int = MERGE_GAP,
                        scene_cuts: Optional[Sequence[int]] = None,
                        expand_to_edges: bool = False) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Positive sample indices -> dilated, coalesced inclusive ranges plus a bool mask.

    Indices are clip-relative (0 = first frame of the trimmed interval), so the trim bounds
    default to [0, total_frames - 1]. Positives closer than ``stride`` frames form one
    island [a, b]; each island becomes [max(trim_in, a - M), min(trim_out, b + M)].

    When ``scene_cuts`` are provided, any island containing positive sample(s) is expanded
    to span the full shot(s) from the scene cut boundary where the shot started up to the
    scene cut boundary where the shot ended, preventing face unswaps at the beginning and
    end of cut scenes. ``expand_to_edges`` makes the clip's own first and last frame count as shot
    boundaries too, so the first and the last shot expand to the clip edge like every other shot
    (the sequential hardware scan stops sampling a shot once one sample is positive, so it relies
    on the shot, not the pad, to cover the rest of it).

    Two ranges whose gap ``next_start - prev_end`` is <= ``merge_gap`` are merged. No positives
    -> ``[]`` and an all-False mask, never an exception.
    """
    if total_frames <= 0:
        return [], np.zeros(0, dtype=bool)
    lo = max(0, int(trim_in))
    hi = total_frames - 1 if trim_out is None else min(total_frames - 1, int(trim_out))
    mask = np.zeros(total_frames, dtype=bool)
    points = sorted({int(p) for p in positives if lo <= int(p) <= hi})
    if not points:
        return [], mask

    stride = max(1, int(stride))
    islands: List[Tuple[int, int]] = []
    a = b = points[0]
    for p in points[1:]:
        if p - b <= stride:
            b = p
        else:
            islands.append((a, b))
            a = b = p
    islands.append((a, b))

    pad = dilation_pad(stride)
    cuts_list = sorted({int(c) for c in (scene_cuts or ()) if lo <= int(c) <= hi})

    merged: List[Tuple[int, int]] = []
    for a, b in islands:
        start, end = max(lo, a - pad), min(hi, b + pad)
        if cuts_list or expand_to_edges:
            prior_cuts = [c for c in cuts_list if c <= a]
            if prior_cuts:
                shot_start = prior_cuts[-1]
                start = min(start, shot_start)
            elif expand_to_edges:
                start = lo
            post_cuts = [c for c in cuts_list if c > b]
            if post_cuts:
                shot_end = post_cuts[0] - 1
                end = max(end, shot_end)
            elif expand_to_edges:
                end = hi

        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    for start, end in merged:
        mask[start:end + 1] = True
    return merged, mask


def _sample_grid_size(total_frames: int, stride: int) -> int:
    """Number of grid samples the demuxer will take: every S-th frame plus the last."""
    n = (total_frames + stride - 1) // stride
    return n + (0 if (total_frames - 1) % stride == 0 else 1)


class ShotLedger:
    """Which shot each queued sample belongs to, and which shots already have a positive sample.

    A positive sample makes ``build_active_ranges`` expand its island to the whole shot (cut to cut), so once a
    shot has one, every further sample inside it is redundant work: the demuxer stops cutting new ones and the
    workers drop the ones already queued. Written by the demuxer (``register``) and the collector
    (``mark_positive``), read by the workers (``skip``); a sample that races past the check is only wasted work,
    never a wrong answer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shot_of: Dict[int, int] = {}
        self._positive: set = set()
        self.skipped = 0

    def register(self, idx: int, shot: int) -> None:
        with self._lock:
            self._shot_of[int(idx)] = int(shot)

    def mark_positive(self, idx: int) -> None:
        with self._lock:
            shot = self._shot_of.get(int(idx))
            if shot is not None:
                self._positive.add(shot)

    def resolved(self, shot: int) -> bool:
        with self._lock:
            return int(shot) in self._positive

    def skip(self, idx: int) -> bool:
        """True (and counted) when sample ``idx`` is in a shot that is already positive."""
        with self._lock:
            shot = self._shot_of.get(int(idx))
            hit = shot is not None and shot in self._positive
            if hit:
                self.skipped += 1
            return hit


def gpu_luma_thumbs(tensors: Sequence[Any], torch: Any) -> Any:
    """(n, 36, 64) float32 luma of n CUDA ``(3, H, W)`` RGB frames: batched pooling kernel(s), no host sync.
    The same 64x36 area-averaged luma the cv2 path compares (``luma_thumb``), so ``CUT_DELTA_Y`` means the same.
    Stacks matching shapes into a single GPU pooling/luma op (chunked only when float32 staging would exceed
    512 MiB, e.g. 4K on a 6 GB card); falls back per-frame when shapes, dtypes, or devices differ."""
    target_hw = (CUT_THUMB_SIZE[1], CUT_THUMB_SIZE[0])
    if not tensors:
        return torch.empty((0, target_hw[0], target_hw[1]), dtype=torch.float32)
    shape0 = tuple(tensors[0].shape)
    dtype0 = tensors[0].dtype
    device0 = tensors[0].device
    if all(tuple(t.shape) == shape0 and t.dtype == dtype0 and t.device == device0 for t in tensors[1:]):
        bytes_per_frame = max(1, int(tensors[0].numel()) * 4)
        max_chunk = max(1, (512 * 1024 * 1024) // bytes_per_frame)
        chunks = []
        for start in range(0, len(tensors), max_chunk):
            batch = torch.stack(tensors[start:start + max_chunk], dim=0)
            small = torch.nn.functional.adaptive_avg_pool2d(batch.float(), target_hw)
            chunks.append(0.299 * small[:, 0] + 0.587 * small[:, 1] + 0.114 * small[:, 2])
            del batch, small
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    out = []
    for t in tensors:
        small = torch.nn.functional.adaptive_avg_pool2d(t.unsqueeze(0).float(), target_hw)[0]
        out.append(0.299 * small[0] + 0.587 * small[1] + 0.114 * small[2])
    return torch.stack(out)


def odd_frames(thumbs: np.ndarray, lo: int, hi: int) -> List[int]:
    """Frames strictly between the samples ``lo`` and ``hi`` that must be sampled too, as positions in ``thumbs``.

    A face can come and go between two samples. Such a frame looks like neither of them where the face is, so: take the
    frame whose most different cell differs most from BOTH samples; if that is more than ``EVENT_DELTA_Y``, sample it and
    ask again on either side. What is left unsampled matches a neighbouring sample in every cell. Costs nothing on a still
    picture, up to every frame of a face-free shot that moves, and a shot that has a face stops asking (``ShotLedger``)."""
    out: List[int] = []
    todo = [(lo, hi)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        between = thumbs[a + 1:b]
        score = np.minimum(np.abs(between - thumbs[a]), np.abs(between - thumbs[b])).max(axis=(1, 2))
        k = int(np.argmax(score))
        if score[k] > EVENT_DELTA_Y:
            k += a + 1
            out.append(k)
            todo += [(a, k), (k, b)]
    return out


def _demux(read_batch: Callable[[int], Sequence[Any]], thumbs_of: Callable[[Sequence[Any]], np.ndarray],
           total_frames: int, stride: int, put: Callable[[Tuple[str, int, Optional[np.ndarray]]], bool],
           stopped: Callable[[], bool], ledger: Optional[ShotLedger], info: Dict[str, Any],
           batch_size: Optional[int] = None) -> Dict[str, Any]:
    """Decode every frame of the window once, in order, and hand the ones a detector must see to ``put``.

    Sampled: every ``stride``-th frame, the first and the last frame of every shot, the window's last frame, and the
    frames in between that look like neither neighbour (``odd_frames``). Every frame is compared with the one before it,
    so a cut is an exact frame. Each batch ends on a sample: a batch is all that has to be held to judge the frames
    between two samples. ``put((kind, clip_relative_index, bgr_or_None))`` returns False when the scan was stopped;
    ``kind`` is ``'sample'`` for base-stride / shot-edge frames and ``'event'`` for ``odd_frames`` samples."""
    info.update(decoded=0, samples=0, event_samples=0, cuts=0, read_failures=0, stopped=False, scene_cuts=[])
    stride = max(1, int(stride))
    step = stride if batch_size is None else max(1, int(batch_size))
    prev: Optional[np.ndarray] = None       # thumbnail of the last frame of the batch before: a sample
    shot = idx = 0
    while idx < total_frames:
        if stopped():
            info['stopped'] = True
            break
        frames = read_batch(1 if prev is None else min(step, total_frames - idx))
        if not len(frames):
            break
        seq = thumbs_of(frames)
        if prev is not None:
            seq = np.concatenate([prev[None], seq])
        base = idx + len(frames) - len(seq)                 # frame number of seq[0]
        prev = seq[-1]
        cuts = (np.flatnonzero(np.abs(np.diff(seq, axis=0)).mean(axis=(1, 2)) > CUT_DELTA_Y) + 1).tolist()
        edges = [0, *cuts, len(seq)]
        for n, (lo, end) in enumerate(zip(edges, edges[1:])):
            if n:
                shot += 1
                info['cuts'] += 1
                info['scene_cuts'].append(base + lo)
            # When batching multiple strides, keep every stride boundary as a 'sample' edge and run
            # odd_frames between consecutive grid/shot edges so moving B-roll matches the per-stride schedule.
            grid_splits = [p for p in range(lo + 1, end - 1) if (base + p) % stride == 0]
            sub_pts = [lo, *grid_splits, end - 1]
            edge_set = set(sub_pts)
            odd_set = set()
            for sa, sb in zip(sub_pts, sub_pts[1:]):
                odd_set.update(odd_frames(seq, sa, sb))
            for pos in sorted(edge_set | odd_set):
                i = base + pos
                if i < idx or (ledger is not None and ledger.resolved(shot)):
                    continue        # sampled with the batch before, or in a shot already known to be active
                try:
                    bgr = frames[i - idx].bgr()
                except Exception as exc:
                    _swallowed("sparse_range_scan:sample", exc, "sample frame skipped")
                    info['read_failures'] += 1
                    bgr = None
                if ledger is not None:
                    ledger.register(i, shot)
                is_odd = pos in odd_set
                info['samples'] += 1
                info['event_samples'] += is_odd
                if not put(('event' if is_odd else 'sample', i, bgr)):
                    info['stopped'] = True
                    break
            if info['stopped']:
                break
        idx += len(frames)
        info['decoded'] = idx
        if info['stopped']:
            break
    return info


class _CvFrame:
    def __init__(self, image: np.ndarray) -> None:
        self.image = image

    def bgr(self) -> np.ndarray:
        return self.image


def run_demux(cap: Any, frame_start: int, total_frames: int, stride: int,
              put: Callable[[Tuple[str, int, Optional[np.ndarray]]], bool],
              stopped: Callable[[], bool], ledger: Optional[ShotLedger] = None,
              source_path: Optional[str] = None) -> Dict[str, Any]:
    """``_demux`` over a cv2 capture. ``frame_start`` is reached by decoding when the clip has a variable frame rate:
    a seek lands one frame late on a third of those and ``get`` still reports the frame that was asked for."""
    from roop.range_seek import seeker_for
    info: Dict[str, Any] = dict(start_mismatch=False, decode_backend='cv2')
    if frame_start > 0:
        reached = seeker_for(cap, source_path, first_start=frame_start).goto(frame_start)
        landed = cap.get(cv2.CAP_PROP_POS_FRAMES)
        info['start_mismatch'] = not reached or (landed is not None and int(landed) != frame_start)

    def read_batch(n: int) -> List[_CvFrame]:
        out: List[_CvFrame] = []
        while len(out) < n and cap.grab():
            ok, image = cap.retrieve()
            if not ok or image is None:
                raise ValueError('a decoded frame could not be read')
            out.append(_CvFrame(image))
        return out

    return _demux(read_batch, lambda frames: np.stack([luma_thumb(f.image) for f in frames]),
                  total_frames, stride, put, stopped, ledger, info)


def run_demux_hw(reader: Any, total_frames: int, stride: int,
                 put: Callable[[Tuple[str, int, Optional[np.ndarray]]], bool],
                 stopped: Callable[[], bool], ledger: Optional[ShotLedger] = None) -> Dict[str, Any]:
    """``_demux`` over the sequential NVDEC reader: frames stay in VRAM, only thumbnails and samples are downloaded.

    Why every frame is decoded: the keyframe schedule this replaces decoded only the I-frames, so on a clip with 2-6 s
    GOPs the samples were 1-4 s apart while the padding came from the nominal 0.2 s stride. On b1.mp4 (191 hard cuts in
    3000 frames) it lost 78 of 1235 face frames, and each ``decoder[i]`` re-decoded from the previous IDR."""
    import torch

    def read_batch(n: int) -> Sequence[Any]:
        reader.consumed()       # thumbnails and samples are on the host: wait for this thread, not for the detectors too
        return reader.read_batch(n)

    stride = max(1, int(stride))
    buf = getattr(reader, 'buffer_size', None)
    if isinstance(buf, int) and not isinstance(buf, bool) and buf > 0:
        batch_size = (buf // stride) * stride if buf >= stride else buf
    else:
        batch_size = stride

    return _demux(read_batch,
                  lambda frames: gpu_luma_thumbs([f.tensor for f in frames], torch).cpu().numpy(),
                  total_frames, stride, put, stopped, ledger,
                  dict(start_mismatch=False, decode_backend='nvdec_sequential'),
                  batch_size=batch_size)


# --------------------------------------------------------------------------------------
# Detector backend
# --------------------------------------------------------------------------------------

class FaceAnalyserProbe:
    """Production backend: leases a FaceAnalysis instance per call (roop.face_util).

    ``prepare()`` runs on the calling (main) thread BEFORE any worker exists. Building the
    pool there is what runs the engine-hash-cached aux canary (face_util._guard_aux_models,
    synchronous inside _build_face_analyser) and loads every TensorRT engine once, so the
    workers never trigger a build, a canary or an engine-cache write concurrently.
    """

    def __init__(self, det_floor: float, target_matrix: Optional[np.ndarray] = None,
                 sim_floor: Optional[float] = None, rescue: bool = True):
        self.det_floor = float(det_floor)
        self.target_matrix = target_matrix
        self.sim_floor = sim_floor
        self.rescue = bool(rescue)
        self.passes = 0                     # detector passes run, for the job report
        self._passes_lock = threading.Lock()
        self._guard = None
        self._pooled = None

    def prepare(self) -> int:
        from roop import face_util
        from roop.procmgr_runtime import _gpu_guard
        workers = face_util.prescan_pool_size()
        if self.target_matrix is not None and not face_util.prescan_has_recognition():
            print("[SparseScan] recognition model is not loaded; scanning in universal "
                  "(any face) mode instead of per-identity.", flush=True)
            self.target_matrix = None
        self._guard = _gpu_guard
        self._pooled = face_util.analysis_pooled
        return workers

    def _pass(self, frame: np.ndarray, turn: Optional[str]) -> bool:
        from roop import face_util
        with self._passes_lock:
            self.passes += 1
        with self._guard(pooled=self._pooled(), owner='analysis'):
            faces = face_util.detect_faces_for_prescan(
                frame, det_thresh=self.det_floor, embed=self.target_matrix is not None, turn=turn)
        return frame_is_positive(faces, self.det_floor, self.target_matrix, self.sim_floor)

    def positive(self, frame: np.ndarray, allow_turns: bool = True) -> bool:
        """Upright pass, then (when ``rescue`` and ``allow_turns``) one pass per cardinal turn until one is positive.

        The trigger for the turns is "the upright pass was not POSITIVE", not "it found nothing": at
        the relaxed pre-scan floor a junk 0.42 detection makes the frame non-empty, which would switch
        the rescue off exactly when it is needed (a real inverted face was one turn away).
        ``allow_turns=False`` is used on ``odd_frames`` event samples so moving non-target B-roll does
        not pay 4x detector passes per frame; rotated faces are still checked on every base stride ``S``
        sample and shot edge."""
        from roop import face_util
        if self._pass(frame, None):
            return True
        return self.rescue and allow_turns and any(self._pass(frame, turn) for turn in face_util.PRESCAN_TURNS)

    @property
    def targeted(self) -> bool:
        return self.target_matrix is not None


# A scan that finds a cut between two samples bisects for its first frame, at most this many cuts per scan (each costs
# ~log2(gap) random-access decodes). Past it a cut keeps the position of the sample that revealed it.
MAX_CUTS_LOCALIZED = 128


def with_edge_samples(samples: Sequence[int], total_frames: int) -> List[int]:
    """Sorted, de-duplicated sample schedule that always includes the first and last frame of the interval.

    The keyframe schedule samples I-frames (plus a midpoint only where the GOP exceeds 60 frames), so a face that
    is present from the first frame to the last was only seen from the first keyframe to the last one and padded
    by M = 10 frames: with a 45-frame GOP and a trim starting mid-GOP, up to 44 leading and trailing frames fell
    outside every active range and went out unswapped (122 of 155 frames covered on a clip with a face in every
    frame). The software path and the dense-keyframe branch already sample the last frame; this makes both ends
    sampled on every path.
    """
    last = max(0, int(total_frames) - 1)
    return sorted({int(i) for i in samples if 0 <= int(i) <= last} | {0, last})


def locate_cut_frame(lo: int, hi: int, in_new_shot: Callable[[int], bool]) -> Tuple[int, int]:
    """First frame of the new shot, given ``lo`` (still the old shot) and ``hi`` (already the new one).

    Bisection on ``in_new_shot(frame)``; returns ``(frame, probes)``, ``probes <= ceil(log2(hi - lo))``. A cut that the
    encoder did not mark with a keyframe is only visible at the next sampled keyframe, up to a GOP late: the scan used
    to record that keyframe as the cut (a cut at 120 in a clip whose keyframes are 105 and 150 was reported at 150)."""
    probes = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        probes += 1
        if in_new_shot(mid):
            hi = mid
        else:
            lo = mid
    return hi, probes


def _full_range(total: int, mode: str, **extra: Any) -> Tuple[List[Tuple[int, int]], np.ndarray, Dict[str, Any]]:
    total = max(1, int(total))
    stats = {"active_frames": total, "total_frames": total, "skipped_frames": 0,
             "percentage": 100.0, "ranges": [(0, total - 1)], "mode": mode}
    stats.update(extra)
    return [(0, total - 1)], np.ones(total, dtype=bool), stats


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------

def _hardware_scan_fell_back(exc: BaseException) -> None:
    """The Stage 1 pre-scan left NVDEC for cv2: move its decode label off ``NVDEC-DLPack`` and put the reason where
    the per-job report (``video_io.fallbacks``), the HARDWARE section and the HUD badge read it."""
    from roop import video_io_hw as hw
    hw.telemetry.hardware_fallback("decode", "stage1-keyframes", hw.BACKEND_NVDEC_DLPACK, hw.BACKEND_CPU,
                                   f"sparse range scan: {type(exc).__name__}: {exc}")


def scan_active_ranges(
    source_video: str,
    target_faces: Optional[Sequence[Any]] = None,
    frame_start: int = 0,
    frame_end: Optional[int] = None,
    frame_count: Optional[int] = None,
    fps: float = 25.0,
    stride: Optional[int] = None,
    swap_distance_threshold: Optional[float] = None,
    det_thresh: Optional[float] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    detector: Any = None,
    capture: Any = None,
) -> Tuple[List[Tuple[int, int]], np.ndarray, Dict[str, Any]]:
    """Scan the clip sparsely and return ``(ranges, mask, stats)``.

    Parameters
    ----------
    target_faces : faces whose identity must be present for a frame to count. Empty/None
        means universal mode: any face counts. Non-empty with no valid embedding fails safe
        to the full range instead of silently switching to universal mode. Only pass the
        faces being REPLACED (the video's targets), never the source faces.
    frame_start, frame_end, frame_count : the trimmed interval, absolute frame indices.
    stride : override of the fps-derived S (tests, diagnostics).
    swap_distance_threshold : the swap's cosine-DISTANCE threshold (options.face_distance_
        threshold); tau_swap = 1 - that.
    det_thresh : the detector's configured score threshold (default roop.globals).
    progress_cb : called on the calling thread as ``(samples_done, samples_total)``.
    should_stop : polled by the demuxer each frame; true aborts and fails safe to full.
    detector, capture : injection points for tests (a probe with ``prepare()``/``positive()``,
        a cv2.VideoCapture look-alike).

    Returns ranges relative to the clip start (inclusive), a bool mask of the clip length and
    telemetry. See the module docstring for the empty / fail-safe rules.
    """
    frame_start = max(0, int(frame_start or 0))

    reader = None                    # the sequential NVDEC source; None = the cv2 capture below
    if capture is None:
        if not source_video or not os.path.isfile(source_video):
            return _full_range(frame_count or 1, "fail_safe_full", error="file_not_found")
        from roop.video_io_hw import hw_io_wanted, HwUnavailable, NvZeroCopyReader
        if hw_io_wanted():
            try:
                end = int(frame_end) if frame_end is not None and int(frame_end) > 0 else None
                # The tag stays "stage1-keyframes": the per-job report, the HUD badge and face_bank label the Stage 1
                # decoder by it, and `_hardware_scan_fell_back` re-labels the same tag when this scan leaves NVDEC.
                reader = NvZeroCopyReader(source_video, start_frame=frame_start, end_frame=end,
                                          tag="stage1-keyframes")
            except HwUnavailable as exc:
                _hardware_scan_fell_back(exc)
                print(f"[SparseScan] NVDEC pre-scan unavailable ({exc}); using the cv2 demuxer", flush=True)
            except Exception as exc:
                # A RUNTIME failure (a decoder fault, a bad window) - not a missing package. ROOP_STRICT_FALLBACK=1
                # re-raises it. The relabel keeps the report from crediting NVDEC for a pre-scan cv2 finished.
                _swallowed("sparse_range_scan:hw_scan", exc, "NVDEC open failed; using the cv2 demuxer")
                _hardware_scan_fell_back(exc)
        if reader is None:
            capture = cv2.VideoCapture(source_video)
    cap = capture
    if reader is None and not cap.isOpened():
        cap.release()
        return _full_range(frame_count or 1, "fail_safe_full", error="cannot_open_video")

    demux_thread: Optional[threading.Thread] = None
    workers: List[threading.Thread] = []
    stop = threading.Event()
    ledger = ShotLedger()
    try:
        if reader is not None:
            video_total_frames = int(reader.num_frames or 0)
            actual_fps = float(reader.fps or fps or 25.0)
        else:
            video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 25.0)
        if actual_fps <= 0 or not np.isfinite(actual_fps):
            actual_fps = 25.0

        if frame_end is None or frame_end <= 0:
            frame_end = video_total_frames if video_total_frames > 0 else (
                frame_start + max(1, int(frame_count or 1)))
        total_frames = max(1, frame_end - frame_start)

        S = max(1, int(stride)) if stride is not None else sparse_stride(actual_fps)
        M = dilation_pad(S)

        # A clip this short is cheaper to just process.
        if total_frames <= S * 2:
            return _full_range(total_frames, "full_short_clip")

        if det_thresh is None:
            det_thresh = float(getattr(roop.globals, 'face_detector_threshold', 0.60))
        det_floor = det_score_floor(det_thresh)
        target_list = list(target_faces) if target_faces is not None else []
        target_matrix = unit_embeddings(target_list)
        if target_list and target_matrix is None:
            reason = "no valid target face embeddings"
            print(f"[SparseScan] Scan not usable ({reason}); safely processing the full video.",
                  flush=True)
            return _full_range(total_frames, "fail_safe_full", reason=reason,
                               targeted=True, stride=S, pad=M, det_floor=det_floor,
                               decoded_frames=0, read_failures=0, detector_errors=0,
                               hits_count=0, start_mismatch=False,
                               decode_backend='nvdec_sequential' if reader is not None else 'cv2')
        sim_floor = None
        if target_matrix is not None:
            distance = swap_distance_threshold
            if distance is None:
                distance = float(getattr(roop.globals, 'face_distance_threshold', 0.65) or 0.65)
            sim_floor = similarity_floor(1.0 - float(distance))
        probe = detector if detector is not None else FaceAnalyserProbe(det_floor, target_matrix, sim_floor)

        # Barrier. Everything below this line may start threads; everything above runs on
        # the calling thread. prepare() returns only once the analyser pool is built, which
        # is after the aux canary has judged (and if need be rebuilt) every aux engine.
        worker_count = max(1, int(probe.prepare()))
        if reader is not None:
            width, height = int(reader.width or 0) or 640, int(reader.height or 0) or 360
        else:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or 360
        warm = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(worker_count):       # one pass per instance: each leases a different one
            try:
                probe.positive(warm)
            except Exception as exc:
                _swallowed("sparse_range_scan:warmup", exc, "warm-up detect skipped")
                from roop.gpu_recovery import is_fatal_cuda_error
                if is_fatal_cuda_error(exc):
                    raise

        try:
            _sig = inspect.signature(probe.positive)
            _probe_takes_allow_turns = (
                'allow_turns' in _sig.parameters
                or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values())
            )
        except (TypeError, ValueError):
            _probe_takes_allow_turns = False

        work_q: Queue = Queue(maxsize=worker_count * 2)
        result_q: Queue = Queue()
        fatal_errors: List[BaseException] = []
        info_box: Dict[str, Any] = {}

        def _put(item: Any) -> bool:
            while not stop.is_set():
                try:
                    work_q.put(item, timeout=_POLL_S)
                    return True
                except Full:
                    continue
            return False

        def _demux() -> None:
            try:
                stopped = lambda: stop.is_set() or bool(should_stop and should_stop())
                if reader is not None:
                    info_box.update(run_demux_hw(reader, total_frames, S, _put, stopped, ledger))
                else:
                    info_box.update(run_demux(cap, frame_start, total_frames, S, _put, stopped, ledger, source_video))
            except Exception as exc:
                _swallowed("sparse_range_scan:demux", exc, "demuxer error")
                info_box['error'] = repr(exc)
            finally:
                for _ in range(worker_count):
                    _put(_SENTINEL)
                if reader is not None:
                    reader.close()
                else:
                    cap.release()

        busy_s: List[float] = []          # one entry per worker, appended as it exits (no lock needed)

        def _work() -> None:
            busy = 0.0
            try:
                while True:
                    try:
                        item = work_q.get(timeout=_POLL_S)
                    except Empty:
                        if stop.is_set():
                            return
                        continue
                    if item is _SENTINEL:
                        return
                    kind, idx, frame = item
                    if frame is None:
                        result_q.put((kind, idx, False, True))
                        continue
                    if ledger.skip(idx):
                        result_q.put((kind, idx, False, False))      # its shot turned positive while it queued
                        continue
                    t_det = time.perf_counter()
                    try:
                        # Skip the 3 rotated rescue turns on odd_frames ('event') samples only;
                        # base stride S and shot-edge ('sample') frames keep all 3 rescue turns.
                        if _probe_takes_allow_turns:
                            is_pos = bool(probe.positive(frame, allow_turns=(kind != 'event')))
                        else:
                            is_pos = bool(probe.positive(frame))
                        result_q.put((kind, idx, is_pos, False))
                    except Exception as exc:
                        _swallowed("sparse_range_scan:detect", exc, "sample frame skipped")
                        from roop.gpu_recovery import is_fatal_cuda_error
                        if is_fatal_cuda_error(exc):
                            fatal_errors.append(exc)
                            stop.set()
                            return
                        result_q.put((kind, idx, False, True))
                    busy += time.perf_counter() - t_det
            finally:
                busy_s.append(busy)
                result_q.put(_DONE)

        t0 = time.perf_counter()
        demux_thread = threading.Thread(target=_demux, name="sparse_demux", daemon=True)
        workers = [threading.Thread(target=_work, name=f"sparse_det{i}", daemon=True)
                   for i in range(worker_count)]
        for t in workers:
            t.start()
        demux_thread.start()

        positives: List[int] = []
        detector_errors = 0
        samples_done = 0
        total_samples = _sample_grid_size(total_frames, S)
        live_workers = worker_count
        while live_workers:
            item = result_q.get()
            if item is _DONE:
                live_workers -= 1
                continue
            kind, idx, positive, errored = item
            detector_errors += int(errored)
            if positive:
                positives.append(idx)
                ledger.mark_positive(idx)
            if kind in ('sample', 'event'):
                samples_done += 1
                if progress_cb is not None:
                    try:
                        progress_cb(samples_done, max(samples_done, total_samples))      # event samples come on top
                    except Exception as exc:
                        _swallowed("sparse_range_scan:progress_cb", exc, "progress callback failed")
        demux_thread.join(timeout=5.0)
        for t in workers:
            t.join(timeout=2.0)
        if fatal_errors:
            raise fatal_errors[0]
        elapsed = time.perf_counter() - t0
        if progress_cb is not None and samples_done < total_samples:
            try:                          # shots that resolved early leave samples unscheduled: end the bar at 100%
                progress_cb(total_samples, total_samples)
            except Exception as exc:
                _swallowed("sparse_range_scan:progress_cb", exc, "progress callback failed")

        info = dict(info_box)
        canonical_cuts = [int(c) for c in (info.get('scene_cuts') or ()) if 0 <= int(c) < total_frames]
        abs_cuts = [c + frame_start for c in canonical_cuts]
        common = dict(stride=S, pad=M, workers=worker_count, det_floor=det_floor,
                      sim_floor=sim_floor, targeted=bool(getattr(probe, 'targeted', target_matrix is not None)),
                      samples_total=max(total_samples, samples_done), samples_done=samples_done,
                      cuts=info.get('cuts', len(canonical_cuts)), event_samples=info.get('event_samples', 0),
                      detector_calls=getattr(probe, 'passes', None),
                      scene_cuts=abs_cuts,
                      scene_cuts_abs=abs_cuts,
                      scene_cuts_canonical=canonical_cuts,
                      decoded_frames=info.get('decoded', 0), read_failures=info.get('read_failures', 0),
                      detector_errors=detector_errors, hits_count=len(positives),
                      start_mismatch=bool(info.get('start_mismatch')),
                      decode_backend=info.get('decode_backend', 'cv2'),
                      shots=len(canonical_cuts) + 1,
                      skipped_samples=ledger.skipped,
                      elapsed_s=round(elapsed, 3),
                      scan_fps=round(info.get('decoded', 0) / elapsed, 1) if elapsed > 0 else None,
                      # Detector time summed over the pool / (workers x wall clock): 100% = no worker ever
                      # waited on the demuxer. Low means the pool is starved by decode, not that it is slow.
                      worker_busy_s=round(sum(busy_s), 3),
                      worker_utilization_pct=(round(100.0 * sum(busy_s) / (worker_count * elapsed), 1)
                                              if elapsed > 0 and worker_count else None))

        # A scan that did not finish cannot say which frames are inactive, so it never
        # returns a partial answer. One that could not look at some samples (read or
        # detector errors, or a short decode) also fails safe even if it found positives.
        reason = None
        if info.get('stopped'):
            reason = "stopped"
        elif info.get('error'):
            reason = "demux error"
        elif info.get('start_mismatch'):
            reason = "initial seek landed on another frame"    # every range would be shifted
        elif info.get('decoded', 0) == 0:
            reason = "no frame decoded"
        elif info.get('decoded', 0) < total_frames:
            # The decoder ended before the window did. Every frame past that point would read as "no face" and go
            # out unswapped, so a short decode is "could not look" even when an earlier sample was positive.
            reason = f"decoded {info.get('decoded', 0)} of {total_frames} frames"
        elif detector_errors or info.get('read_failures', 0):
            # Any errored or unreadable sample leaves an interval uninspected; even with positives elsewhere,
            # dropping that interval would silently leave real faces unswapped.
            reason = f"{detector_errors} detector / {info.get('read_failures', 0)} read error(s)"
        if reason is not None:
            print(f"[SparseScan] Scan not usable ({reason}); safely processing the full video.",
                  flush=True)
            return _full_range(total_frames, "fail_safe_full", reason=reason, **common)

        ranges, mask = build_active_ranges(positives, total_frames, S, scene_cuts=canonical_cuts,
                                           expand_to_edges=True)
        active_count = int(np.sum(mask))
        percentage = round((active_count / total_frames) * 100.0, 1)
        stats = dict(common, active_frames=active_count, total_frames=total_frames,
                     skipped_frames=total_frames - active_count, percentage=percentage,
                     ranges=ranges,
                     mode="sparse_auto_range" if ranges else "no_target_found")
        if reader is not None:
            try:                          # chapter markers for the timeline
                from roop.face_bank import get_face_bank
                bank = get_face_bank()
                if bank is not None:
                    bank.scene_cuts.update(int(c) for c in abs_cuts)
            except Exception as exc:
                _swallowed("sparse_range_scan:update_bank_cuts", exc, "scene cuts bank sync fallback")
        if not ranges:
            print("[SparseScan] No target face found in any sampled frame; every frame will "
                  "pass through unchanged.", flush=True)
        else:
            print(f"[SparseScan] Active ranges: {len(ranges)} segment(s) covering "
                  f"{active_count}/{total_frames} frames ({percentage}%). "
                  f"{total_frames - active_count} non-target frames will pass through at maximum speed.",
                  flush=True)
        return ranges, mask, stats

    finally:
        stop.set()
        for t in workers:
            t.join(timeout=5.0)
        if demux_thread is not None:
            demux_thread.join(timeout=5.0)
        if reader is not None:
            reader.close()
        else:
            cap.release()
