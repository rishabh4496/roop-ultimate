"""P8F pure segment-commit rules: partition proof, stale-commit guard, heterogeneous dispatch (stdlib only)."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

Segment = Tuple[int, int]


def check_partition(L: int, R: int, segments: Iterable[Segment]) -> Tuple[bool, str]:
    """Sort verified [s_i, e_i) and require s_0=L, e_last=R, e_i>s_i, e_i=s_(i+1)."""
    for name, value in (("L", L), ("R", R)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative int")
    if R <= L:
        return False, "empty or inverted range"
    ordered = sorted(segments)
    if not ordered:
        return False, "no segments"
    for start, end in ordered:
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("segment bounds must be ints")
        if end <= start:
            return False, f"segment [{start},{end}) has end <= start"
    if ordered[0][0] != L:
        return False, f"first segment starts at {ordered[0][0]}, not {L}"
    if ordered[-1][1] != R:
        return False, f"last segment ends at {ordered[-1][1]}, not {R}"
    for (_, prev_end), (next_start, _) in zip(ordered, ordered[1:]):
        if prev_end != next_start:
            return False, f"gap or overlap at {prev_end} vs {next_start}"
    return True, "ok"


@dataclass(frozen=True)
class CommitKey:
    job_generation: int
    input_hash: str
    settings_hash: str
    range_start: int
    range_end: int


class StaleCommit(Exception):
    pass


class SegmentCollision(Exception):
    pass


class SegmentLedger:
    """Exactly-once logical visibility for one generation. A stale generation never commits."""

    def __init__(self, generation: int) -> None:
        self.generation = generation
        self._lock = threading.Lock()
        self._reserved: Dict[Tuple[int, int], CommitKey] = {}
        self._committed: Dict[CommitKey, str] = {}

    def reserve(self, key: CommitKey) -> None:
        with self._lock:
            if key.job_generation != self.generation:
                raise StaleCommit(f"generation {key.job_generation} != current {self.generation}")
            span = (key.range_start, key.range_end)
            held = self._reserved.get(span)
            if held is not None and (held.input_hash, held.settings_hash) != (key.input_hash, key.settings_hash):
                raise SegmentCollision(f"range {span} already owned by a different input/settings")
            self._reserved[span] = key

    def commit(self, key: CommitKey, artifact_digest: str) -> None:
        with self._lock:
            if key.job_generation != self.generation:
                raise StaleCommit(f"generation {key.job_generation} != current {self.generation}")
            if self._reserved.get((key.range_start, key.range_end)) != key:
                raise StaleCommit("commit without matching reservation")
            if key in self._committed:
                raise SegmentCollision("second commit of the same key")
            self._committed[key] = artifact_digest

    def committed_count(self) -> int:
        with self._lock:
            return len(self._committed)


@dataclass(frozen=True)
class WorkerCost:
    """Measured per-worker rates and fixed costs (seconds). rate_fps must be measured, not copied."""

    name: str
    rate_fps: Optional[float]
    startup_s: float = 0.0
    seek_s: float = 0.0
    transport_s: float = 0.0
    encode_s: float = 0.0
    wait_s: float = 0.0
    feasible: bool = True


def predicted_completion(frames: int, worker: WorkerCost) -> Optional[float]:
    """cost = startup + demand/rate + seek + transport + encode + wait. None = unknown, never assigned."""
    if not worker.feasible or worker.rate_fps is None:
        return None
    parts = (worker.startup_s, worker.seek_s, worker.transport_s, worker.encode_s, worker.wait_s)
    if not math.isfinite(worker.rate_fps) or worker.rate_fps <= 0 or any(
        not math.isfinite(p) or p < 0 for p in parts
    ):
        return None
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0 or not math.isfinite(frames):
        raise ValueError("frames must be a non-negative int")
    return sum(parts) + frames / worker.rate_fps


def assign_chunk(frames: int, workers: Sequence[WorkerCost]) -> Optional[str]:
    """Pick the feasible worker with minimum predicted completion; None when no worker qualifies."""
    best: Optional[Tuple[float, str]] = None
    for worker in workers:
        cost = predicted_completion(frames, worker)
        if cost is not None and (best is None or cost < best[0]):
            best = (cost, worker.name)
    return best[1] if best else None
