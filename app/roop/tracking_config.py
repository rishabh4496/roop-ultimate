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
    # stage 5B: keep the painted face steady
    "contact_zorder_solver": True,
    "occlusion_safe_color_lock": True,
    "velocity_matched_motion_blur": True,
    "continuous_enhancer_attenuation": True,
    "source_angle_hysteresis_deg": 6.0,
}
ENV = {
    "tracking_engine": "ROOP_TRACKING_ENGINE",
    "tracking_speed_mode": "ROOP_TRACKING_SPEED_MODE",
    "flow_backend": "ROOP_FLOW_BACKEND",
    "temporal_smoother_mode": "ROOP_TEMPORAL_SMOOTHER",
    "occlusion_gated_identity": "ROOP_OCCLUSION_GATED_IDENTITY",
    "bystander_foreground_cutout": "ROOP_BYSTANDER_CUTOUT",
    "sam2_tracker_model": "ROOP_SAM2_TRACKER_MODEL",
    "contact_zorder_solver": "ROOP_CONTACT_ZORDER",
    "occlusion_safe_color_lock": "ROOP_OCCLUSION_COLOR_LOCK",
    "velocity_matched_motion_blur": "ROOP_VELOCITY_MOTION_BLUR",
    "continuous_enhancer_attenuation": "ROOP_ENHANCER_ATTENUATION",
    "source_angle_hysteresis_deg": "ROOP_SOURCE_ANGLE_HYSTERESIS",
}
ENGINES = (DEFAULTS["tracking_engine"], "classic")
SPEEDS = ("off", "adaptive_fast", "full_shot", "ultra")
SMOOTHERS = (DEFAULTS["temporal_smoother_mode"], "causal")
MOST_HYSTERESIS = 20.0         # degrees; more would keep a frontal source on a clear profile
SAM2 = {"sam2.1_hiera_tiny": "tiny", "sam2.1_hiera_small": "small", "off": None}


class Tracking(NamedTuple):
    engine: bool
    speed: str                   # where faces are followed by points and by SAM 2: see hard_spans, sam2_runs
    two_way: bool
    gated: bool                  # a covered, blurred or turned-away face is not vetoed by its likeness
    cutout: bool
    sam2: Optional[str]          # the size of the model, None without
    zorder: bool                 # who is in front is solved over the shot, also between two swapped faces
    color_lock: bool             # a covered face is matched to its colours while it was clear
    motion_blur: bool            # the swap is blurred along the way the face moves
    enhancer_fade: bool          # the restorer fades with the picture's own blur and at its size limits
    source_hold: float           # degrees a head must turn on before another source face is taken, 0 = off


def _value(key: str) -> str:
    return os.environ.get(ENV[key], str(DEFAULTS[key])).strip().lower()


def values() -> dict:
    """The settings as this process would use them."""
    return {key: _on(key) if isinstance(DEFAULTS[key], bool) else
            _hysteresis() if isinstance(DEFAULTS[key], float) else _value(key) for key in DEFAULTS}


def _on(key: str) -> bool:
    return _value(key) in ("1", "true", "yes", "on")


def _hysteresis() -> float:
    key = "source_angle_hysteresis_deg"
    try:
        value = float(_value(key))
    except ValueError:
        value = DEFAULTS[key]
    return min(max(value, 0.0), MOST_HYSTERESIS) if value == value else DEFAULTS[key]


def solved_with() -> list:
    """What a saved Stage 2 must have been solved with to be used again; the point and people trackers are apart."""
    now = current()
    return [now.engine, now.two_way, now.gated, now.cutout, now.zorder, now.source_hold]


def current() -> Tracking:
    if _value("tracking_engine") != ENGINES[0]:
        return Tracking(False, "off", False, False, False, None, False, False, False, False, 0.0)
    speed = _value("tracking_speed_mode")
    return Tracking(True, speed if speed in SPEEDS else "off", _value("temporal_smoother_mode") == SMOOTHERS[0],
                    _on("occlusion_gated_identity"), _on("bystander_foreground_cutout"),
                    SAM2.get(_value("sam2_tracker_model"), "tiny"), _on("contact_zorder_solver"),
                    _on("occlusion_safe_color_lock"), _on("velocity_matched_motion_blur"),
                    _on("continuous_enhancer_attenuation"), _hysteresis())
