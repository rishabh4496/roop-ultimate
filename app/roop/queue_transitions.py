"""P6B: pure job-lifecycle transition table, exactly-once commit ledger, half-open interval validator.

Pure stdlib, no I/O. Callers (routes_queue, checkpoint writer) must route every state change through
`transition` and every output commit through `record_commit`; nothing here touches the filesystem.
"""
from __future__ import annotations

import hashlib
from fractions import Fraction

from .render_plan import canonical_json

SUBMITTED = "SUBMITTED"
VALIDATING = "VALIDATING"
QUEUED = "QUEUED"
RUNNING = "RUNNING"
PAUSE_REQUESTED = "PAUSE_REQUESTED"
PAUSED = "PAUSED"
CANCEL_REQUESTED = "CANCEL_REQUESTED"
CANCELLED = "CANCELLED"
VERIFYING = "VERIFYING"
COMPLETED = "COMPLETED"
FAILED = "FAILED"
RECOVERY_REQUIRED = "RECOVERY_REQUIRED"

# Only VERIFYING reaches COMPLETED, so a job is never COMPLETED without a verified commit.
# FAILED -> QUEUED and RECOVERY_REQUIRED -> QUEUED are retries; they must start a new attempt id.
TRANSITIONS: dict = {
    SUBMITTED: {VALIDATING, FAILED, CANCELLED},
    VALIDATING: {QUEUED, FAILED, CANCELLED},
    QUEUED: {RUNNING, CANCELLED},
    RUNNING: {PAUSE_REQUESTED, CANCEL_REQUESTED, VERIFYING, FAILED, RECOVERY_REQUIRED},
    PAUSE_REQUESTED: {PAUSED, RUNNING, CANCEL_REQUESTED, FAILED, RECOVERY_REQUIRED},
    PAUSED: {RUNNING, CANCELLED, FAILED},
    CANCEL_REQUESTED: {CANCELLED, FAILED, RECOVERY_REQUIRED},
    VERIFYING: {COMPLETED, FAILED, RECOVERY_REQUIRED},
    RECOVERY_REQUIRED: {QUEUED, CANCELLED, FAILED},
    FAILED: {QUEUED},
    CANCELLED: set(),
    COMPLETED: set(),
}


def transition(state: str, target: str) -> str:
    """Return `target` if the edge is legal, else raise ValueError. Unknown states are refused."""
    if state not in TRANSITIONS or target not in TRANSITIONS:
        raise ValueError(f"unknown job state: {state!r} -> {target!r}")
    if target not in TRANSITIONS[state]:
        raise ValueError(f"illegal job transition {state} -> {target}")
    return target


def commit_digest(plan_hash: str, media_sha256: str, unit_id: str, output_schema: str, lineage: str) -> str:
    """Digest identifying one logical output unit: plan, media identity, unit, schema and job lineage."""
    return hashlib.sha256(canonical_json([plan_hash, media_sha256, unit_id, output_schema, lineage])).hexdigest()


def record_commit(ledger: dict, unit_key: str, digest: str):
    """Exactly-once ledger. Returns (new_ledger, outcome): 'new', 'duplicate' (same digest) or 'conflict'.

    A conflict never overwrites the first digest; the caller must quarantine the new output.
    """
    if not isinstance(unit_key, str) or not unit_key or not isinstance(digest, str) or not digest:
        raise ValueError("unit_key and digest must be non-empty strings")
    if unit_key not in ledger:
        return {**ledger, unit_key: digest}, "new"
    if ledger[unit_key] == digest:
        return ledger, "duplicate"
    return ledger, "conflict"


def validate_intervals(intervals, start, end) -> list:
    """Half-open [s_i, e_i) validator. Exact Fraction/int only (floats refused).

    Requires: non-empty; each e_i > s_i; s_0 == start; e_i == s_(i+1) (contiguous, no gap/overlap);
    e_last == end. Returns a list of problems; empty means valid. Length sums alone are not checked.
    """
    problems = []
    for v in (start, end):
        if isinstance(v, bool) or not isinstance(v, (int, Fraction)):
            return ["start and end must be int or Fraction"]
    if not intervals:
        return ["no intervals"]
    prev_end = None
    for i, pair in enumerate(intervals):
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            return [f"interval {i} is not an (s, e) pair"]
        s, e = pair
        for v in (s, e):
            if isinstance(v, bool) or not isinstance(v, (int, Fraction)):
                return [f"interval {i} has a non-exact bound"]
        if not e > s:
            problems.append(f"interval {i} is empty or reversed")
        if i == 0 and s != start:
            problems.append("first interval does not start at start")
        if prev_end is not None and s != prev_end:
            problems.append(f"interval {i} is not contiguous with interval {i - 1}")
        prev_end = e
    if prev_end != end:
        problems.append("last interval does not end at end")
    return problems
