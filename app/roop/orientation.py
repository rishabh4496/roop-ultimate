"""Roll estimation, hysteresis quarter-turn selection, and track continuity."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Tuple

import numpy as np

from roop.observation_geometry import (
    inverse_rotate_box,
    rotate_box,
    rotate_point,
    rotated_dimensions,
)

ENABLED = True

_ACTION_DEGREES = {
    "rotate_clockwise": 90,
    "rotate_180": 180,
    "rotate_anticlockwise": 270,
}

_HYSTERESIS_MARGIN = 9.0
_QUARTER_CUTOFF = 45.0
_HALF_CUTOFF = 135.0


def rotation_degrees(action: Optional[str]) -> Optional[int]:
    """Map a rotation action name to clockwise degrees matching observation_geometry."""
    return _ACTION_DEGREES.get(action)


def wrap180(deg: float) -> float:
    """Wrap an angle in degrees into ``(-180, 180]``."""
    v = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if v == -180.0 else v


def angdiff(a: float, b: float) -> float:
    """Signed shortest angular difference ``a - b`` in degrees."""
    return wrap180(float(a) - float(b))


def _field(face: Any, name: str) -> Any:
    if isinstance(face, dict):
        return face.get(name)
    return getattr(face, name, None)


def _roll_from_axis(dx: float, dy: float) -> Optional[float]:
    if not (math.isfinite(dx) and math.isfinite(dy)) or math.hypot(dx, dy) < 1e-6:
        return None
    return float(math.degrees(math.atan2(dx, dy)))


def roll_from_kps(kps: Any) -> Optional[float]:
    """Roll in degrees from 5-point keypoints (0 = chin down, +90 = chin toward +x)."""
    if kps is None:
        return None
    try:
        arr = np.asarray(kps, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] < 2 or not np.isfinite(arr[:5, :2]).all():
        return None
    eye_mid = 0.5 * (arr[0, :2] + arr[1, :2])
    mouth_mid = 0.5 * (arr[3, :2] + arr[4, :2])
    return _roll_from_axis(float(mouth_mid[0] - eye_mid[0]), float(mouth_mid[1] - eye_mid[1]))


def _roll_from_lm68(lm68: Any) -> Optional[float]:
    if lm68 is None:
        return None
    try:
        arr = np.asarray(lm68, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < 68 or arr.shape[1] < 2 or not np.isfinite(arr[:68, :2]).all():
        return None
    # Prefer the nose-bridge (27) -> chin (8) midline: immune to far-eye yaw errors.
    mid = _roll_from_axis(float(arr[8, 0] - arr[27, 0]), float(arr[8, 1] - arr[27, 1]))
    if mid is not None:
        return mid
    eye_mid = 0.5 * (arr[36:42, :2].mean(axis=0) + arr[42:48, :2].mean(axis=0))
    mouth_mid = 0.5 * (arr[48, :2] + arr[54, :2])
    return _roll_from_axis(float(mouth_mid[0] - eye_mid[0]), float(mouth_mid[1] - eye_mid[1]))


def roll_from_face(face: Any) -> Optional[float]:
    """Roll in degrees from a face object/dict, preferring 68-point midline over 5-point kps."""
    if face is None:
        return None
    roll = _roll_from_lm68(_field(face, "landmark_3d_68"))
    if roll is not None:
        return roll
    return roll_from_kps(_field(face, "kps"))


def action_for_roll(roll_deg: Optional[float], prev_action: Optional[str] = None) -> Optional[str]:
    """Pick the quarter-turn action that stands a rolled face upright, with hysteresis."""
    if roll_deg is None or not math.isfinite(float(roll_deg)):
        return None
    r = wrap180(roll_deg)
    lo = _QUARTER_CUTOFF - _HYSTERESIS_MARGIN
    hi = _HALF_CUTOFF + _HYSTERESIS_MARGIN
    hi_exit = _HALF_CUTOFF - _HYSTERESIS_MARGIN

    if prev_action == "rotate_clockwise" and lo <= r <= hi:
        return "rotate_clockwise"
    if prev_action == "rotate_anticlockwise" and -hi <= r <= -lo:
        return "rotate_anticlockwise"
    if prev_action == "rotate_180" and abs(r) >= hi_exit:
        return "rotate_180"

    ar = abs(r)
    if ar <= _QUARTER_CUTOFF:
        return None
    if ar > _HALF_CUTOFF:
        return "rotate_180"
    return "rotate_clockwise" if r > 0.0 else "rotate_anticlockwise"


def residual_roll(roll_deg: float, action: Optional[str]) -> float:
    """Residual roll in ``(-180, 180]`` remaining after applying ``action``."""
    deg = rotation_degrees(action)
    if deg is None:
        return wrap180(roll_deg)
    # Applying a clockwise quarter-turn rotates chin-toward-+x (+90) back to down (0).
    return wrap180(float(roll_deg) - float(deg))


def resolve_track_rolls(faces: Iterable[Any]) -> None:
    """Assign ``rotation_action`` sequentially across faces using hysteresis."""
    prev_action: Optional[str] = None
    for face in faces:
        roll = roll_from_face(face)
        action = action_for_roll(roll, prev_action=prev_action)
        prev_action = action
        if isinstance(face, dict):
            face["rotation_action"] = action
        else:
            setattr(face, "rotation_action", action)


class RollTrack:
    """Temporal roll continuity filter that coasts through 180-degree detector flips."""

    def __init__(self, max_coast: int = 35, gate_deg: float = 60.0) -> None:
        self.max_coast = max(0, int(max_coast))
        self.gate_deg = float(gate_deg)
        self.roll: Optional[float] = None
        self.rate: float = 0.0
        self.coasts: int = 0

    def update(self, kps: Any) -> Tuple[Optional[float], bool]:
        obs = roll_from_kps(kps)
        if self.roll is None:
            if obs is None:
                return None, False
            self.roll = obs
            self.rate = 0.0
            self.coasts = 0
            return self.roll, True

        pred = wrap180(self.roll + self.rate)
        if obs is not None and abs(angdiff(obs, pred)) <= self.gate_deg:
            step = angdiff(obs, self.roll)
            self.rate = step
            self.roll = obs
            self.coasts = 0
            return self.roll, True

        if self.coasts < self.max_coast:
            self.coasts += 1
            self.roll = pred
            return self.roll, False

        if obs is not None:
            self.roll = obs
            self.rate = 0.0
            return self.roll, True
        return self.roll, False


__all__ = [
    "ENABLED",
    "RollTrack",
    "action_for_roll",
    "angdiff",
    "inverse_rotate_box",
    "resolve_track_rolls",
    "residual_roll",
    "roll_from_face",
    "roll_from_kps",
    "rotate_box",
    "rotate_point",
    "rotated_dimensions",
    "rotation_degrees",
    "wrap180",
]
