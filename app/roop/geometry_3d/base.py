"""What the parts of the 3D scaffold hand to each other. Conventions: docs/ICT_SCAFFOLD.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Camera:
    f: float
    cx: float
    cy: float

    @classmethod
    def of(cls, width: int, height: int) -> "Camera":
        """shortcut: a guessed lens (about 45 degrees); depth is only good for comparing heads in one picture."""
        return cls(1.2 * max(width, height), width / 2.0, height / 2.0)

    def matrix(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1]], np.float64)

    def project(self, points: np.ndarray) -> np.ndarray:
        """Camera space (N, 3) to pixels (N, 2)."""
        return points[:, :2] / points[:, 2:3] * self.f + (self.cx, self.cy)


@dataclass(frozen=True, slots=True)
class HeadFit:
    R: np.ndarray            # (3, 3) model to camera
    t: np.ndarray            # (3,) centimetres
    alpha: np.ndarray        # (100,) identity
    beta: np.ndarray         # (53,) expression, 0..1
    camera: Camera
    error: float             # median distance of the 68 points, as a share of the face width


@dataclass(frozen=True, slots=True)
class Raster:
    """One head seen through a box of the picture. Arrays are (rows, columns); 0 or -1 where nothing is hit."""

    depth: np.ndarray        # float32 camera z in centimetres, 0 = nothing
    normal: np.ndarray       # float32 (rows, columns, 3), camera space, unit length, towards the camera has z < 0
    face: np.ndarray         # int32 triangle, -1 = nothing
    bary: np.ndarray         # float32 (rows, columns, 3), perspective correct
