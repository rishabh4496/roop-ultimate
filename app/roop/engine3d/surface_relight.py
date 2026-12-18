"""Stage 5 surface-light estimation interface."""

from typing import Protocol

from numpy.typing import NDArray

from .contracts import Diagnostics, IdentityState, TrackState


class SurfaceRelighter(Protocol):
    def estimate(
        self, identity: IdentityState, track: TrackState, observed_rgb: NDArray
    ) -> tuple[NDArray, Diagnostics]: ...
