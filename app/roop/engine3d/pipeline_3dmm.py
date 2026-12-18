"""Stage 7 integration contract; this protocol is not imported by the app path."""

from typing import Protocol

from numpy.typing import NDArray

from .contracts import Calibration, Diagnostics, IdentityState, RenderBuffers, TrackState


class Pipeline3DMM(Protocol):
    def render(
        self,
        frame_rgb: NDArray,
        source_identity: IdentityState,
        target_track: TrackState,
        calibration: Calibration,
    ) -> tuple[RenderBuffers, Diagnostics]: ...
