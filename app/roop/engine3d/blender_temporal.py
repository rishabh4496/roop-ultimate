"""Stage 6 per-track temporal filtering interface."""

from typing import Protocol, Sequence

from .contracts import TrackState


class TemporalBlender(Protocol):
    def filter(self, history: Sequence[TrackState], current: TrackState) -> TrackState: ...
