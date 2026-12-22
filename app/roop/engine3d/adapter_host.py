"""Runs one optional-engine job under the rules every engine must keep. No optional engine is installed today."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from ..applied_face import validate_swap_output
from ..degrade import swallowed as _swallowed
from .capabilities import CapabilityRegistry
from .contracts import EngineAdapter, EngineFrame


class EngineUnavailable(RuntimeError):
    """The requested engine may not run. Nothing else is started in its place."""


@dataclass(frozen=True, slots=True)
class AdapterResult:
    frame: EngineFrame
    status: str                      # "applied" | "abstain"
    reason: str | None = None


def run_adapter(adapter: EngineAdapter | None, registry: CapabilityRegistry, name: str,
                capability: Mapping[str, Any], config: Mapping[str, Any],
                frames: Iterable[tuple[EngineFrame, NDArray]], *,
                cancelled: Callable[[], bool] = lambda: False) -> Iterator[AdapterResult]:
    """Yield one result per (frame, protected mask), in order, until `cancelled`.

    A frame the engine fails on, or returns for another frame or time, comes back as the untouched plate.
    Protected pixels are always the plate's own. The engine is closed on every way out.
    """
    ok, reason = registry.supports(name, **capability)
    if not ok:
        raise EngineUnavailable(f"{name}: {reason}")
    if adapter is None:
        raise EngineUnavailable(f"{name}: no adapter is installed")
    try:
        adapter.prepare(config)
        for frame, protected in frames:
            if cancelled():
                return
            protected = np.asarray(protected)
            if protected.dtype != np.bool_ or protected.shape != frame.image.shape[:2]:
                raise ValueError("protected must be a boolean mask of the frame's size")
            given = frame.image.copy()          # its own copy: a view would lead back to the plate
            given.flags.writeable = False
            try:
                out = adapter.render(EngineFrame(frame.frame_id, frame.pts_num, frame.pts_den, given))
            except Exception as exc:
                _swallowed("roop/engine3d/adapter_host.py:render", exc, "the frame keeps the original picture")
                yield AdapterResult(frame, "abstain", f"engine_error:{type(exc).__name__}")
                continue
            if cancelled():
                return
            if not isinstance(out, EngineFrame):
                yield AdapterResult(frame, "abstain", "not_a_frame")
                continue
            if (out.frame_id, out.pts_num, out.pts_den) != (frame.frame_id, frame.pts_num, frame.pts_den):
                yield AdapterResult(frame, "abstain", "frame_or_pts_mismatch")
                continue
            decision = validate_swap_output(out.image, expected_shape=frame.image.shape,
                                            output_generation=0, current_generation=0)
            if not decision.paste:
                yield AdapterResult(frame, "abstain", decision.fallback_reason)
                continue
            image = np.array(out.image, dtype=frame.image.dtype)
            image[protected] = frame.image[protected]
            yield AdapterResult(EngineFrame(frame.frame_id, frame.pts_num, frame.pts_den, image), "applied")
    finally:
        adapter.close()
