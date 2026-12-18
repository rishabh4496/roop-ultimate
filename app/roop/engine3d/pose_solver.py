"""Stage 3 pose-fitting interface; never fit from a swapped render."""

from typing import Mapping, Protocol

from numpy.typing import NDArray

from .contracts import Calibration, Diagnostics, ModelAsset, TrackState


class PoseSolver(Protocol):
    def solve(
        self,
        asset: ModelAsset,
        calibration: Calibration,
        observed_landmarks: Mapping[str, NDArray],
        prior: TrackState | None,
    ) -> tuple[TrackState, Diagnostics]: ...
