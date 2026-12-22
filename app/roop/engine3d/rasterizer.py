"""Deterministic CPU z-buffer rasterizer for calibrated camera-space meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .contracts import Calibration
from .projection import pixel_center_rays, triangle_pixels


@dataclass(frozen=True, slots=True)
class SurfaceRaster:
    """Per-pixel geometry buffers; uncovered values use NaN / -1 sentinels."""

    alpha: NDArray
    coverage: NDArray
    camera_z: NDArray
    face_id: NDArray
    uv: NDArray
    normal: NDArray
    view_direction: NDArray
    barycentric: NDArray
    confidence: NDArray


def rasterize_mesh(
    vertices_camera: object,
    normals_camera: object,
    triangles: object,
    uv: object,
    uv_faces: object,
    calibration: Calibration,
    image_size: tuple[int, int],
    *,
    z_near: float,
) -> SurfaceRaster:
    """Rasterize camera-space triangles with perspective-correct attributes.

    ``image_size`` is ``(width, height)`` in crop/output pixel coordinates. Invalid
    and degenerate faces are omitted; malformed array shapes or indices are errors.
    """
    vertices = np.asarray(vertices_camera)
    normals = np.asarray(normals_camera)
    faces = np.asarray(triangles)
    texcoords = np.asarray(uv)
    texfaces = np.asarray(uv_faces)
    if vertices.dtype.kind != "f" or vertices.dtype.itemsize < 4 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_camera must be FP32/FP64 [N,3]")
    if normals.dtype.kind != "f" or normals.dtype.itemsize < 4 or normals.shape != vertices.shape:
        raise ValueError("normals_camera must be FP32/FP64 [N,3]")
    if faces.dtype.kind not in "iu" or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("triangles must be integer [F,3]")
    if texcoords.dtype.kind != "f" or texcoords.dtype.itemsize < 4 or texcoords.ndim != 2 or texcoords.shape[1] != 2:
        raise ValueError("uv must be FP32/FP64 [U,2]")
    if texfaces.dtype.kind not in "iu" or texfaces.shape != faces.shape:
        raise ValueError("uv_faces must be integer [F,3]")
    if (np.any(faces < 0) or np.any(faces >= len(vertices)) or
            np.any(texfaces < 0) or np.any(texfaces >= len(texcoords))):
        raise ValueError("triangle and UV-face indices must address their arrays")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size must contain positive width and height")
    near = float(z_near)
    if not np.isfinite(near) or near <= 0:
        raise ValueError("z_near must be finite and positive")
    dtype = np.result_type(vertices.dtype, normals.dtype, texcoords.dtype, np.float32)
    camera_z = np.full((height, width), np.inf, dtype=dtype)
    face_id = np.full((height, width), -1, dtype=np.int32)
    out_uv = np.full((height, width, 2), np.nan, dtype=dtype)
    out_normal = np.full((height, width, 3), np.nan, dtype=dtype)
    out_view = np.full((height, width, 3), np.nan, dtype=dtype)
    out_bary = np.full((height, width, 3), np.nan, dtype=dtype)
    confidence = np.zeros((height, width), dtype=dtype)

    rays = pixel_center_rays(calibration, (width, height))
    for fid, (vids, uids) in enumerate(zip(faces, texfaces)):
        pos = vertices[vids]
        nrm = normals[vids]
        tex = texcoords[uids]
        if not (np.isfinite(pos).all() and np.isfinite(nrm).all() and np.isfinite(tex).all()):
            continue
        rows, columns, depth, weights = triangle_pixels(pos, rays, calibration, near)
        nearer = depth < camera_z[rows, columns]
        if not nearer.any():
            continue
        at = rows[nearer], columns[nearer]
        weights = weights[nearer]
        nr = weights @ nrm
        lengths = np.linalg.norm(nr, axis=-1, keepdims=True)
        view = -(weights @ pos)
        camera_z[at] = depth[nearer]
        face_id[at] = fid
        out_uv[at] = weights @ tex
        out_normal[at] = np.divide(nr, lengths, out=np.zeros_like(nr), where=lengths > 0)
        out_bary[at] = weights
        out_view[at] = view / np.linalg.norm(view, axis=-1, keepdims=True)
        confidence[at] = 1.0

    coverage = face_id >= 0
    alpha = coverage.astype(dtype)
    camera_z[~coverage] = np.nan
    return SurfaceRaster(alpha, coverage, camera_z, face_id, out_uv, out_normal, out_view, out_bary, confidence)
