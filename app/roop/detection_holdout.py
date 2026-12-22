"""Holdout scoring for detections (V5 P2A): one-to-one matching, precision, recall, Wilson CI.

Pure functions. They compute numbers from labelled inputs only; they never supply a value.
A zero denominator yields None (unavailable), never 0.0.
"""
import math
import numbers


def _valid_box(name, box):
    try:
        seq = list(box)
    except TypeError as exc:
        raise ValueError(f"{name} must have four coordinates") from exc
    if len(seq) != 4:
        raise ValueError(f"{name} must have four coordinates")
    vals = []
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v):
            raise ValueError(f"{name} coordinates must be finite numbers")
        vals.append(float(v))
    x0, y0, x1, y1 = vals
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"{name} must be a positive-area box")
    return x0, y0, x1, y1


def _nonneg_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def iou(a, b):
    ax0, ay0, ax1, ay1 = _valid_box("a", a)
    bx0, by0, bx1, by1 = _valid_box("b", b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def match_one_to_one(candidates, truths, iou_threshold=0.5):
    """Greedy one-to-one match by descending IoU. Returns (tp, fp, fn) counts.

    A second detection of an already-matched truth is a false positive, not a success."""
    if isinstance(iou_threshold, bool) or not math.isfinite(float(iou_threshold)) or not (0.0 <= float(iou_threshold) <= 1.0):
        raise ValueError("iou_threshold must be a finite number in [0, 1]")
    for c in candidates:
        _valid_box("candidate", c)
    for t in truths:
        _valid_box("truth", t)
    pairs = sorted(((iou(c, t), ci, ti) for ci, c in enumerate(candidates)
                    for ti, t in enumerate(truths)), reverse=True)
    used_c, used_t, tp = set(), set(), 0
    for score, ci, ti in pairs:
        if score <= 0.0 or score < iou_threshold:      # disjoint boxes never match, even at threshold 0
            break
        if ci in used_c or ti in used_t:
            continue
        used_c.add(ci)
        used_t.add(ti)
        tp += 1
    return tp, len(candidates) - tp, len(truths) - tp


def precision(tp, fp):
    tp = _nonneg_int("tp", tp)
    fp = _nonneg_int("fp", fp)
    return None if tp + fp == 0 else tp / (tp + fp)


def recall(tp, fn):
    tp = _nonneg_int("tp", tp)
    fn = _nonneg_int("fn", fn)
    return None if tp + fn == 0 else tp / (tp + fn)


def wilson_interval(successes, trials, z=1.96):
    """95% Wilson score interval for a proportion; None when there are no trials."""
    successes = _nonneg_int("successes", successes)
    trials = _nonneg_int("trials", trials)
    if successes > trials:
        raise ValueError("successes cannot exceed trials")
    if isinstance(z, bool) or not math.isfinite(float(z)) or float(z) <= 0.0:
        raise ValueError("z must be a finite positive number")
    if trials == 0:
        return None
    z = float(z)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(max(0.0, p * (1 - p) / trials + z * z / (4 * trials * trials))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
