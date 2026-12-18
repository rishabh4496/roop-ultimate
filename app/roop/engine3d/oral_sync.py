"""Stage 3B audio-to-mouth motion interface; timestamps are seconds."""

from typing import Protocol, Sequence

from numpy.typing import NDArray


class OralSynchronizer(Protocol):
    def solve(
        self, phoneme_events: Sequence[tuple[float, str]], frame_pts_s: NDArray
    ) -> tuple[NDArray, NDArray]: ...
