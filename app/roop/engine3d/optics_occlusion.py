"""Stage 6B camera optics and foreground-occluder interface."""

from typing import Protocol

from numpy.typing import NDArray

from .contracts import Calibration, RenderBuffers


class OpticsOcclusion(Protocol):
    def apply(
        self, buffers: RenderBuffers, calibration: Calibration, foreground_opacity: NDArray
    ) -> RenderBuffers: ...
