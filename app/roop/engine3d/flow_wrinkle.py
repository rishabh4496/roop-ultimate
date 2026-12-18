"""Stage 5B motion-conditioned wrinkle detail interface."""

from typing import Protocol

from numpy.typing import NDArray

from .contracts import TrackState


class FlowWrinkleModel(Protocol):
    def estimate_detail(
        self, previous_rgb: NDArray, current_rgb: NDArray, previous: TrackState, current: TrackState
    ) -> NDArray: ...
