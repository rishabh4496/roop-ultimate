"""Bounded rotated-rescue decisions with reason tags (V5 P2A).

Each rescue pass asks the budget first. The per-frame and per-job caps are PROPOSED values,
not measured ones; they are locked before any holdout is read. A denied request is recorded
as ``needs_review`` so an uncertain frame is reported, never filled with invented detections.
"""
from collections import Counter, deque
import os
import threading

import roop.globals
from roop import stage_telemetry
from roop.timeline_tracks import frames_to_ranges, ui_ranges

REASONS = ("no_detection", "partial_miss", "small_face", "huge_face", "high_roll",
           "low_visibility", "border_clip", "outlier_landmark", "scene_cut", "periodic_scan")


class RescueBudget:
    def __init__(self, per_frame: int = 3, per_job: int | None = None,
                 max_concurrent: int | None = None, max_review: int = 1000) -> None:
        if isinstance(per_frame, bool) or not isinstance(per_frame, int) or per_frame < 1:
            raise ValueError("per_frame must be a positive integer")
        if per_job is not None and (isinstance(per_job, bool) or not isinstance(per_job, int) or per_job < 1):
            raise ValueError("per_job must be None or a positive integer")
        if max_concurrent is not None and (
                isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) or max_concurrent < 1):
            raise ValueError("max_concurrent must be None or a positive integer")
        if isinstance(max_review, bool) or not isinstance(max_review, int) or max_review < 1:
            raise ValueError("max_review must be a positive integer")
        self.per_frame = per_frame
        self.per_job = per_job
        self.max_concurrent = max_concurrent
        self.max_review = max_review
        self.granted = Counter()      # reason -> passes granted (frame-index coverage by reason)
        self._review = deque(maxlen=max_review)   # bounded (frame_index, reason) for denied requests
        self.frame_index = None
        self._frame_used = 0
        self._job_used = 0
        self._active_leases = 0
        self.review_dropped = 0                   # denials pushed out past max_review
        self.lease_underflows = 0                 # release_lease calls with no lease held
        self._lock = threading.Lock()

    @property
    def needs_review(self):
        with self._lock:
            return list(self._review)

    @property
    def dropped_review_count(self):
        return self.review_dropped

    def start_frame(self, frame_index) -> None:
        with self._lock:
            self.frame_index = frame_index
            self._frame_used = 0

    def _record_denied_locked(self, reason: str) -> None:
        if len(self._review) == self._review.maxlen:
            self.review_dropped += 1
        self._review.append((self.frame_index, reason))

    def _request_locked(self, reason: str) -> bool:
        if reason not in REASONS:
            raise ValueError(f"unknown rescue reason {reason!r}")
        exhausted = (
            self._frame_used >= self.per_frame
            or (self.per_job is not None and self._job_used >= self.per_job)
            or (self.max_concurrent is not None and self._active_leases >= self.max_concurrent)
        )
        if exhausted:
            self._record_denied_locked(reason)
            return False
        self._frame_used += 1
        self._job_used += 1
        self.granted[reason] += 1
        return True

    def request(self, reason: str) -> bool:
        with self._lock:
            return self._request_locked(reason)

    def refund(self, reason: str) -> None:
        """Give back a slot granted by `request` for a pass that raised before doing its work.

        The cap bounds the work spent on a frame; a pass that failed spent none, and the partial-miss
        retry exists to repeat exactly that pass. Never refunds more than was granted."""
        with self._lock:
            if self._frame_used > 0 and self._job_used > 0 and self.granted[reason] > 0:
                self._frame_used -= 1
                self._job_used -= 1
                self.granted[reason] -= 1

    def acquire_lease(self, reason: str) -> bool:
        """Reserve a rescue slot while enforcing per-frame, per-job, and concurrent-lease caps."""
        with self._lock:
            if not self._request_locked(reason):
                return False
            self._active_leases += 1
            return True

    def release_lease(self) -> None:
        with self._lock:
            if self._active_leases > 0:
                self._active_leases -= 1
            else:
                self.lease_underflows += 1


def review_report(review, frame_start=0):
    """{reason: clip-relative frames} -> per-reason count and the 1-based source ranges the UI shows.

    None (the scan did not run) stays None; {} means it ran and every frame was resolved."""
    if review is None:
        return None
    return {reason: {"frames": len(frames), "ranges": ui_ranges(frames_to_ranges(frames), frame_start)}
            for reason, frames in review.items()}


def review_lines(report, max_ranges=8):
    """One log line per reason, for frames that ended with fewer faces than people selected."""
    lines = []
    for reason, entry in (report or {}).items():
        shown = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in entry["ranges"][:max_ranges])
        more = len(entry["ranges"]) - max_ranges
        lines.append(f"NEEDS REVIEW ({reason}): {entry['frames']} frame(s) had fewer faces than people selected: "
                     f"{shown}" + (f" and {more} more range(s)" if more > 0 else ""))
    return lines


def publish_review(review, frame_start, video) -> None:
    """Stage 2 report plus one line per reason for the console and the job log (api._run_swap)."""
    report = review_report(review, frame_start)
    stage_telemetry.put(stage_telemetry.STAGE_2_ACTIVE_PREPASS, needs_review=report)
    lines = [f"{os.path.basename(str(video or ''))}: {line}" for line in review_lines(report)]
    for line in lines:
        print(f"[Track] {line}", flush=True)
    roop.globals.last_needs_review = [*(getattr(roop.globals, "last_needs_review", None) or []), *lines]
