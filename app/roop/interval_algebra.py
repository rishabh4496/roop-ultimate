"""P8C pure half-open interval algebra over absolute frame indices [L, R) (stdlib only)."""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

Interval = Tuple[int, int]


def _checked(interval: Interval) -> Interval:
    start, end = interval
    for value in (start, end):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"interval bounds must be non-negative ints: {interval!r}")
    if end <= start:
        raise ValueError(f"half-open interval needs end > start: {interval!r}")
    return start, end


def merge_half_open(intervals: Iterable[Interval]) -> List[Interval]:
    """Sort and merge overlapping or touching [s, e) windows."""
    merged: List[Interval] = []
    for start, end in sorted(_checked(i) for i in intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def coverage_gate(eligible: Iterable[int], active: Sequence[Interval]) -> Tuple[bool, List[int]]:
    """Check E is a subset of A. Returns (passed, missing sorted indices).

    An empty eligible set passes trivially; the caller must separately ensure the prescan itself
    succeeded, because a failed prescan must never be read as 'no face'.
    """
    windows = merge_half_open(active)
    missing: List[int] = []
    for index in sorted(set(eligible)):
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"eligible index must be a non-negative int: {index!r}")
        if not any(start <= index < end for start, end in windows):
            missing.append(index)
    return (not missing), missing
