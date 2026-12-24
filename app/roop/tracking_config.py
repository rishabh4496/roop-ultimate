"""What the tracking settings say, read fresh for every render. `tracking_engine: classic` turns the whole engine off."""
from __future__ import annotations

import os
from typing import NamedTuple, Optional

DEFAULTS = {
    "tracking_engine": "samurai_sentry_tapnext",
    "tracking_speed_mode": "adaptive_fast",
    "flow_backend": "neuflow_v2",
    "temporal_smoother_mode": "bidirectional_rts",
    "occlusion_gated_identity": True,
    "bystander_foreground_cutout": True,
    "sam2_tracker_model": "sam2.1_hiera_tiny",
}
ENV = {
    "tracking_engine": "ROOP_TRACKING_ENGINE",
    "tracking_speed_mode": "ROOP_TRACKING_SPEED_MODE",
    "flow_backend": "ROOP_FLOW_BACKEND",
    "temporal_smoother_mode": "ROOP_TEMPORAL_SMOOTHER",
    "occlusion_gated_identity": "ROOP_OCCLUSION_GATED_IDENTITY",
    "bystander_foreground_cutout": "ROOP_BYSTANDER_CUTOUT",
    "sam2_tracker_model": "ROOP_SAM2_TRACKER_MODEL",
}
ENGINES = (DEFAULTS["tracking_engine"], "classic")
SPEEDS = ("off", "adaptive_fast", "full_shot", "ultra")
SMOOTHERS = (DEFAULTS["temporal_smoother_mode"], "causal")
SAM2 = {"sam2.1_hiera_tiny": "tiny", "sam2.1_hiera_small": "small", "off": None}


class Tracking(NamedTuple):
    engine: bool
    speed: str                   # where faces are followed by points and by SAM 2: see hard_spans, sam2_runs
    two_way: bool
    gated: bool                  # a covered, blurred or turned-away face is not vetoed by its likeness
    cutout: bool
    sam2: Optional[str]          # the size of the model, None without


def _value(key: str) -> str:
    return os.environ.get(ENV[key], str(DEFAULTS[key])).strip().lower()


def values() -> dict:
    """The seven settings as this process would use them."""
    return {key: _value(key) in ("1", "true", "yes", "on") if isinstance(DEFAULTS[key], bool) else _value(key)
            for key in DEFAULTS}


def solved_with() -> list:
    """What a saved Stage 2 must have been solved with to be used again; the point and people trackers are apart."""
    now = current()
    return [now.engine, now.two_way, now.gated, now.cutout]


def current() -> Tracking:
    if _value("tracking_engine") != ENGINES[0]:
        return Tracking(False, "off", False, False, False, None)
    speed = _value("tracking_speed_mode")
    on = ("1", "true", "yes", "on")
    return Tracking(True, speed if speed in SPEEDS else "off", _value("temporal_smoother_mode") == SMOOTHERS[0],
                    _value("occlusion_gated_identity") in on, _value("bystander_foreground_cutout") in on,
                    SAM2.get(_value("sam2_tracker_model"), "tiny"))
