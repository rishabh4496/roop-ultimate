"""Read-only preview geometry for the V3 inspector.

The 3DMM pipeline is isolated and no application route publishes its fitted
state, so this endpoint always returns the deterministic built-in fallback.
It uses NumPy only: it never loads an asset, starts a fit, or takes a GPU lock.
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np
from fastapi import APIRouter

router = APIRouter()


def _feature_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    def g(cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
        return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))

    return (
        0.055 * g(0.0, -0.72, 0.24, 0.12)       # chin
        + 0.042 * (g(-0.34, -0.03, 0.17, 0.13) + g(0.34, -0.03, 0.17, 0.13))  # cheeks
        + 0.10 * (g(-0.22, 0.37, 0.17, 0.065) + g(0.22, 0.37, 0.17, 0.065))  # brows
        - 0.11 * (g(-0.22, 0.25, 0.13, 0.085) + g(0.22, 0.25, 0.13, 0.085))  # sockets
        + 0.055 * (g(-0.22, 0.205, 0.10, 0.027) + g(0.22, 0.205, 0.10, 0.027))  # lids
        + 0.15 * g(0.0, 0.035, 0.075, 0.25)  # bridge
        + 0.22 * g(0.0, -0.185, 0.12, 0.10)  # nose tip
        + 0.075 * (g(-0.115, -0.245, 0.065, 0.06) + g(0.115, -0.245, 0.065, 0.06))  # alae
        - 0.04 * (g(-0.075, -0.292, 0.035, 0.024) + g(0.075, -0.292, 0.035, 0.024))  # nostrils
        + 0.075 * g(0.0, -0.385, 0.19, 0.035)  # upper lip
        - 0.065 * g(0.0, -0.421, 0.18, 0.016)  # lip seam
        + 0.075 * g(0.0, -0.463, 0.18, 0.038)  # lower lip
    )


def _front_surface(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Approximate a human face on the front half of the ellipsoid."""
    extent = np.maximum(1e-8, 1.0 - (y / 1.1) ** 2)
    rx = 0.76 * np.sqrt(extent) * (0.91 + 0.09 * np.clip((y + 0.9) / 0.7, 0.0, 1.0))
    rz = 0.59 * np.sqrt(extent)
    front = np.sqrt(np.clip(1.0 - (x / rx) ** 2, 0.0, 1.0))
    return rz * front + _feature_height(x, y) * np.clip(front, 0.0, 1.0) ** 1.25


def _landmarks() -> np.ndarray:
    points: list[tuple[float, float]] = []
    points.extend((0.58 * math.cos(a), -0.05 - 0.72 * math.sin(a))
                  for a in np.linspace(math.pi, 0.0, 17))
    points.extend(zip(np.linspace(-0.42, -0.08, 5), (0.36, 0.40, 0.405, 0.39, 0.35)))
    points.extend(zip(np.linspace(0.08, 0.42, 5), (0.35, 0.39, 0.405, 0.40, 0.36)))
    points.extend((0.0, y) for y in (0.27, 0.18, 0.09, 0.0))
    points.extend((x, y) for x, y in ((-0.15, -0.24), (-0.09, -0.285), (0.0, -0.305),
                                      (0.09, -0.285), (0.15, -0.24)))
    points.extend((x, y) for x, y in ((-0.35, 0.22), (-0.30, 0.27), (-0.22, 0.285),
                                      (-0.15, 0.26), (-0.13, 0.22), (-0.20, 0.205)))
    points.extend((x, y) for x, y in ((0.13, 0.22), (0.15, 0.26), (0.22, 0.285),
                                      (0.30, 0.27), (0.35, 0.22), (0.20, 0.205)))
    points.extend((0.25 * math.cos(a), -0.42 + 0.085 * math.sin(a))
                  for a in np.linspace(math.pi, -math.pi, 12, endpoint=False))
    points.extend((0.14 * math.cos(a), -0.425 + 0.038 * math.sin(a))
                  for a in np.linspace(math.pi, -math.pi, 8, endpoint=False))
    xy = np.asarray(points, dtype=np.float64)
    z = _front_surface(xy[:, 0], xy[:, 1])
    return np.column_stack((xy[:, 0], xy[:, 1], z))


@lru_cache(maxsize=1)
def _mesh_preview() -> dict[str, object]:
    segments, rows = 48, 40
    ys = np.linspace(-0.965, 0.965, rows, dtype=np.float64)
    theta = np.arange(segments, dtype=np.float64) * (2.0 * math.pi / segments)
    y_grid, theta_grid = np.meshgrid(ys, theta, indexing="ij")
    extent = np.maximum(1e-8, 1.0 - (y_grid / 1.1) ** 2)
    rx = 0.76 * np.sqrt(extent) * (0.91 + 0.09 * np.clip((y_grid + 0.9) / 0.7, 0.0, 1.0))
    rz = 0.59 * np.sqrt(extent)
    x = rx * np.sin(theta_grid)
    z = rz * np.cos(theta_grid)
    z += _feature_height(x, y_grid) * np.clip(np.cos(theta_grid), 0.0, 1.0) ** 1.25
    rings = np.stack((x, y_grid, z), axis=-1).reshape((-1, 3))
    vertices = np.vstack((rings, (0.0, -1.0, 0.0), (0.0, 1.0, 0.0)))

    faces: list[tuple[int, int, int]] = []
    for row in range(rows - 1):
        for col in range(segments):
            a = row * segments + col
            b = row * segments + (col + 1) % segments
            c = (row + 1) * segments + col
            d = (row + 1) * segments + (col + 1) % segments
            faces.extend(((a, b, c), (b, d, c)))
    bottom, top = rows * segments, rows * segments + 1
    for col in range(segments):
        nxt = (col + 1) % segments
        faces.append((bottom, nxt, col))
        a = (rows - 1) * segments + col
        b = (rows - 1) * segments + nxt
        faces.append((top, a, b))

    triangles = np.asarray(faces, dtype=np.int32)
    points = vertices[triangles]
    face_normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-12)

    landmarks = _landmarks()
    digest = hashlib.sha256(vertices.tobytes() + triangles.tobytes()).hexdigest()
    return {
        "vertices": vertices.astype(np.float32).tolist(),
        "faces": triangles.tolist(),
        "normals": normals.astype(np.float32).tolist(),
        "poseEuler": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        "shCoeffs": [0.78, 0.09, -0.11, 0.03, 0.0, -0.025, 0.0, 0.0, 0.01],
        "landmarks3d": landmarks.astype(np.float32).tolist(),
        "sourceHash": digest,
        "mode": "fallback",
    }


@router.get("/api/v2/engine3d/mesh-preview")
def mesh_preview() -> dict[str, object]:
    """Return a cached deterministic fallback; no real 3DMM snapshot is published."""
    return _mesh_preview()
