"""Stage 4 validated eye/gaze geometry interface."""

from typing import Protocol

from numpy.typing import NDArray

from .contracts import ModelAsset, TrackState


class EyeKinematics(Protocol):
    def solve_gaze(self, asset: ModelAsset, track: TrackState, observations: NDArray) -> NDArray: ...
