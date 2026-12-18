"""Stage 2B observed-atlas baking interface."""

from typing import Mapping, Protocol, Sequence

from numpy.typing import NDArray

from .contracts import Calibration, IdentityState, ModelAsset


class UVBaker(Protocol):
    def bake(
        self,
        asset: ModelAsset,
        calibration: Calibration,
        observations: Sequence[Mapping[str, NDArray]],
    ) -> IdentityState: ...
