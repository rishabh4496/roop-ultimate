"""P6C: review / QC / correction event contract, review queue ordering, append-only log.

Pure stdlib, no I/O. Events are immutable; a log is a tuple that only grows. The studio UI and the job
runner must consume events through `append_event` and `review_queue`, never by editing stored events.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

KINDS = ("review", "qc", "correction")
REASON_CODES = frozenset({
    "observation_uncertainty", "missed_eligible_frame", "protected_occlusion", "track_reset",
    "target_ambiguity", "candidate_reference_diff", "export_failure",
})
RESOLUTIONS = frozenset({"approved_selection", "abstain", "original", "reopened"})     # reopened takes the last answer back


@dataclass(frozen=True)
class ReviewEvent:
    seq: int
    kind: str
    job_id: str
    generation: int
    frame: int
    timebase: Fraction
    track: str
    reason: str
    resolution: str = ""
    ref_seq: int = 0  # correction events point at the review event they resolve
    last_frame: int = 0  # of the range that begins at `frame`
    detail: str = ""


def make_event(seq, kind, job_id, generation, frame, timebase, track, reason,
               resolution="", ref_seq=0, last_frame=None, detail="") -> ReviewEvent:
    """Validate and build one event. Malformed or unknown values are refused, never coerced."""
    for name, v in (("seq", seq), ("generation", generation), ("frame", frame), ("ref_seq", ref_seq),
                    ("last_frame", last_frame := frame if last_frame is None else last_frame)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name} must be a non-negative int")
    if last_frame < frame or not isinstance(detail, str):
        raise ValueError("last_frame must not be before frame, and detail must be text")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if not isinstance(job_id, str) or not job_id or not isinstance(track, str) or not track:
        raise ValueError("job_id and track must be non-empty strings")
    if isinstance(timebase, bool) or not isinstance(timebase, (int, Fraction)) or timebase <= 0:
        raise ValueError("timebase must be a positive int or Fraction")
    if reason not in REASON_CODES:
        raise ValueError(f"unknown reason {reason!r}")
    if kind == "correction":
        if resolution not in RESOLUTIONS or ref_seq < 1:
            raise ValueError("correction needs a resolution and a ref_seq to a review event")
    elif resolution or ref_seq:
        raise ValueError("only correction events carry a resolution or ref_seq")
    return ReviewEvent(seq, kind, job_id, generation, frame, Fraction(timebase), track, reason,
                       resolution, ref_seq, last_frame, detail)


def append_event(log: tuple, event: ReviewEvent) -> tuple:
    """Append-only: seq must be the next number, and generation may not go backwards for a job."""
    if event.seq != len(log) + 1:
        raise ValueError(f"seq {event.seq} is not the next sequence number {len(log) + 1}")
    for prev in reversed(log):
        if prev.job_id == event.job_id:
            if event.generation < prev.generation:
                raise ValueError("stale generation for this job")
            break
    if event.kind == "correction":
        target = log[event.ref_seq - 1] if event.ref_seq <= len(log) else None
        if target is None or target.kind == "correction" or target.job_id != event.job_id \
                or target.generation != event.generation:
            raise ValueError("correction must resolve a review event of the same job and generation")
    return log + (event,)


def review_queue(log: tuple) -> tuple:
    """Open review items: newest event per (job, generation, frame, track, reason), ordered by frame then track.

    An item is closed while the latest correction of its review event answers it. Identical duplicates are collapsed.
    """
    given = {e.ref_seq: e.resolution for e in log if e.kind == "correction"}
    resolved = {seq for seq, answer in given.items() if answer != "reopened"}
    latest = {}
    for e in log:
        if e.kind != "correction" and e.seq not in resolved:
            latest[(e.job_id, e.generation, e.frame, e.track, e.reason)] = e
    return tuple(sorted(latest.values(), key=lambda e: (e.frame, e.track, e.reason, e.seq)))
