"""Turns Stage 2 tracking output into the 3DMM pose solver's inputs (numpy only).

Nothing in the production render calls engine3d yet; this is a tested adapter for when it does.

Camera axes are x right, y down, z forward, as in projection.py. Angles are what
face_util.solve_pose_5pt returns (degrees): +yaw turns the nose to the image right, +pitch tilts the
face down, +roll turns the head counter-clockwise in the image.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .pose_solver import LandmarkObservation

ANCHOR_COUNT = 24


def rotation(yaw: float, pitch: float, roll: float) -> NDArray[np.float64]:
    """Camera-space rotation of solve_pose_5pt angles: its exact inverse, pinned by a test."""
    y, p, r = np.deg2rad((yaw, pitch, -roll))
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    turn = np.array(((cy, 0.0, -sy), (0.0, 1.0, 0.0), (sy, 0.0, cy)))
    tilt = np.array(((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp)))
    spin = np.array(((cr, -sr, 0.0), (sr, cr, 0.0), (0.0, 0.0, 1.0)))
    return spin @ tilt @ turn


def rotation_step(before: Sequence[float] | None, now: Sequence[float] | None) -> NDArray[np.float64] | None:
    """Camera-space step from one measured pose to the next, or None if either is not finite.

    A step, not the absolute angles: a constant offset in the head frame (measured = true @ offset)
    cancels here. An offset added to the angle values does not cancel exactly.
    """
    if before is None or now is None:
        return None
    b = np.asarray(before, dtype=np.float64).reshape(3)
    n = np.asarray(now, dtype=np.float64).reshape(3)
    if not (np.isfinite(b).all() and np.isfinite(n).all()):
        return None
    return rotation(*n) @ rotation(*b).T


def landmark_observations(names: Sequence[str | None], points: NDArray, visible: NDArray,
                          placed: NDArray | None = None,
                          detector_confidence: float = 1.0) -> dict[str, LandmarkObservation]:
    """Stage 2's 24 tracked points as solver observations, keyed by the asset's landmark names.

    The solver multiplies visibility by (1 - occlusion_opacity). The tracker measures one of them, so
    occlusion_opacity stays 0. Hidden points stay in the dict with zero weight and the solver drops them. ``placed`` is trust in the tracked position (default 1).
    """
    names = list(names)
    xy = np.asarray(points, dtype=np.float64)
    vis = np.asarray(visible, dtype=np.float64)
    trust = np.ones(ANCHOR_COUNT) if placed is None else np.asarray(placed, dtype=np.float64)
    if len(names) != ANCHOR_COUNT or xy.shape != (ANCHOR_COUNT, 2) or vis.shape != (ANCHOR_COUNT,) \
            or trust.shape != (ANCHOR_COUNT,):
        raise ValueError("expected 24 names, points (24,2), visible (24,) and placed (24,)")
    for values in (vis, trust):
        if np.any(np.isfinite(values) & ((values < 0.0) | (values > 1.0))):
            raise ValueError("visible and placed must be in 0..1")
    keep = np.isfinite(xy).all(axis=1) & np.isfinite(vis) & np.isfinite(trust)
    return {
        name: LandmarkObservation(
            xy=xy[index].copy(), detector_confidence=float(detector_confidence), map_confidence=1.0,
            visibility=float(vis[index]), occlusion_opacity=0.0,
            track_confidence=float(trust[index]))
        for index, name in enumerate(names) if name is not None and keep[index]
    }


def flow_evidence(shape: tuple[int, int], visible_share: float | NDArray,
                  in_front_before: NDArray | None = None,
                  in_front_now: NDArray | None = None) -> dict[str, NDArray]:
    """Keyword inputs for forward_backward_confidence from Stage 2's per-pixel evidence.

    A non-finite visible share is no track evidence (0). A missing in-front mask means nothing
    stands in front, which Stage 2 measured, so it is zeros and not unknown.
    """
    share = np.asarray(visible_share, dtype=np.float64)
    track = np.where(np.isfinite(share), np.clip(share, 0.0, 1.0), 0.0)
    return {
        "track_confidence": np.broadcast_to(track, shape).copy(),
        "occ_prev": np.zeros(shape) if in_front_before is None else np.asarray(in_front_before, dtype=np.float64),
        "occ_cur": np.zeros(shape) if in_front_now is None else np.asarray(in_front_now, dtype=np.float64),
    }
