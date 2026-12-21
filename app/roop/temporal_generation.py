"""Pure temporal-continuity decisions for presentation-time generations."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Hashable


@dataclass(frozen=True)
class TemporalState:
    """Continuity identity and the last canonical presentation timestamp."""

    initialized: bool = False
    pts: Fraction | None = None
    source_generation: Hashable | None = None
    selection_generation: Hashable | None = None
    model_generation: Hashable | None = None
    config_generation: Hashable | None = None
    scene_id: Hashable | None = None
    track_id: Hashable | None = None


@dataclass(frozen=True)
class TemporalDecision:
    state: TemporalState
    pts: Fraction
    pts_relation: str
    reset: bool
    reset_reasons: tuple[str, ...]
    output_authorized: bool


def decide_temporal_step(
    state: TemporalState,
    *,
    pts_num: int,
    pts_den: int,
    source_generation: Hashable,
    selection_generation: Hashable,
    model_generation: Hashable,
    config_generation: Hashable,
    scene_id: Hashable,
    track_id: Hashable,
    seek: bool = False,
    discontinuity: bool = False,
    restart: bool = False,
    predicted_geometry: bool = False,
) -> TemporalDecision:
    """Classify one presentation timestamp and return the next continuity state."""
    if type(pts_num) is not int:
        raise ValueError("pts_num must be an integer")
    if type(pts_den) is not int or pts_den <= 0:
        raise ValueError("pts_den must be a positive integer")
    pts = Fraction(pts_num, pts_den)
    if not state.initialized:
        pts_relation = "initial"
        reasons = ["initial"]
        if seek:
            reasons.append("seek")
        if discontinuity:
            reasons.append("discontinuity")
        if restart:
            reasons.append("restart")
    else:
        if pts > state.pts:
            pts_relation = "forward"
        elif pts == state.pts:
            pts_relation = "duplicate"
        else:
            pts_relation = "backward"

        reasons = []
        if seek:
            reasons.append("seek")
        if discontinuity:
            reasons.append("discontinuity")
        if restart:
            reasons.append("restart")
        if pts_relation == "duplicate":
            reasons.append("duplicate_pts")
        elif pts_relation == "backward":
            reasons.append("backward_pts")
        for field, reason, value in (
            ("source_generation", "source_generation", source_generation),
            ("selection_generation", "selection_generation", selection_generation),
            ("model_generation", "model_generation", model_generation),
            ("config_generation", "config_generation", config_generation),
            ("scene_id", "scene_change", scene_id),
            ("track_id", "track_change", track_id),
        ):
            if getattr(state, field) != value:
                reasons.append(reason)

    next_state = TemporalState(
        initialized=True,
        pts=pts,
        source_generation=source_generation,
        selection_generation=selection_generation,
        model_generation=model_generation,
        config_generation=config_generation,
        scene_id=scene_id,
        track_id=track_id,
    )
    return TemporalDecision(
        state=next_state,
        pts=pts,
        pts_relation=pts_relation,
        reset=bool(reasons),
        reset_reasons=tuple(reasons),
        output_authorized=not predicted_geometry,
    )
