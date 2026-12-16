"""The Stage 2 pre-pass knobs that are read in more than one place, in one place.

`prepass_detect_interval` (K)
    Run the face detector on every K-th frame of the tracking pre-pass (frame 0, K, 2K, ... counted from the
    last full detection, so a shot cut restarts the count) and carry the faces between by optical flow, then
    bridge each hole between two real detections (`procmgr_tracking._build_temporal_faces`). 1 detects on
    every frame, exactly as the pre-pass always did. It is NOT `temporal_step`, which skips the frames
    outright and linearly interpolates them (measured 6x worse landmark error on turned heads at 2).

    Read at USE time from ``ROOP_PREPASS_DETECT_INTERVAL`` (the setting exports it; see settings.py).

"""
from __future__ import annotations

import os
from typing import Mapping, Optional

DETECT_INTERVAL_MIN = 1
DETECT_INTERVAL_MAX = 8
#: What a fresh install runs. See docs/CHANGELOG.md (2026-10-21, Phase 14) for the measurement behind it.
DETECT_INTERVAL_DEFAULT = 1

def clamp_interval(value) -> int:
    try:
        k = int(float(value))
    except (TypeError, ValueError):
        return DETECT_INTERVAL_DEFAULT
    return max(DETECT_INTERVAL_MIN, min(DETECT_INTERVAL_MAX, k))


def detect_interval(env: Optional[Mapping[str, str]] = None) -> int:
    """K, clamped to 1..8. Unset or unparsable -> `DETECT_INTERVAL_DEFAULT`."""
    env = os.environ if env is None else env
    raw = env.get('ROOP_PREPASS_DETECT_INTERVAL')
    if raw is None or str(raw).strip() == '' or str(raw).strip().lower() == 'auto':
        return DETECT_INTERVAL_DEFAULT
    return clamp_interval(raw)


def max_misses_for(interval: int, base: int) -> int:
    """How many consecutive undetected frames a track survives before the tracker calls it lost.

    With a detection every K frames a healthy track is undetected for K - 1 frames in a row, and one missed
    key frame (an occlusion) doubles that. The default of 3 would declare every track of K >= 5 lost between
    two key frames and force a full-frame recovery on each, which is the work K exists to remove."""
    k = clamp_interval(interval)
    return max(int(base), 2 * k - 1) if k > 1 else int(base)
