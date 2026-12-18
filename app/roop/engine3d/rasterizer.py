"""Deterministic CPU z-buffer rasterizer for calibrated camera-space meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .contracts import Calibration
from .projection import project_camera_points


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


def _clip_attributes(points: NDArray, attrs: NDArray, z_near: float) -> tuple[NDArray, NDArray]:
    """Sutherland-Hodgman clip positions and linearly attached vertex attributes."""
    near_inside = points[:, 2] > z_near
    if near_inside.all():
        return points, attrs
    if not near_inside.any():
        return points[:0], attrs[:0]
    # The point clipper uses nextafter so projected intersections satisfy strict Z > near.
    clip_z = np.nextafter(np.asarray(z_near, dtype=points.dtype), np.asarray(np.inf, dtype=points.dtype)).item()
    out_points: list[NDArray] = []
    out_attrs: list[NDArray] = []
    for i in range(3):
        j = (i + 1) % 3
        a, b = points[i], points[j]
        aa, ab = attrs[i], attrs[j]
        ia, ib = a[2] > z_near, b[2] > z_near
        if ia:
            out_points.append(a)
            out_attrs.append(aa)
        if ia != ib:
            t = (clip_z - a[2]) / (b[2] - a[2])
            out_points.append(a + t * (b - a))
            out_attrs.append(aa + t * (ab - aa))
    return np.asarray(out_points), np.asarray(out_attrs)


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

    for fid, (vids, uids) in enumerate(zip(faces, texfaces)):
        pos = vertices[vids]
        nrm = normals[vids]
        tex = texcoords[uids]
        if not (np.isfinite(pos).all() and np.isfinite(nrm).all() and np.isfinite(tex).all()):
            continue
        source_bary = np.eye(3, dtype=dtype)
        attrs = np.concatenate((nrm.astype(dtype, copy=False), tex.astype(dtype, copy=False),
                                source_bary, pos.astype(dtype, copy=False)), axis=1)
        clipped_pos, clipped_attrs = _clip_attributes(pos.astype(dtype, copy=False), attrs, near)
        if len(clipped_pos) < 3:
            continue
        # Each clipped polygon is fan-triangulated; original geometry face id is retained.
        for k in range(1, len(clipped_pos) - 1):
            cp = clipped_pos[[0, k, k + 1]]
            ca = clipped_attrs[[0, k, k + 1]]
            projected = project_camera_points(cp, calibration, near)
            if not projected.valid.all():
                continue
            p = projected.pixels
            x0, y0 = p[0]
            x1, y1 = p[1]
            x2, y2 = p[2]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            scale = max(float(np.max(np.abs(p))), 1.0)
            if not np.isfinite(area) or abs(area) <= np.finfo(dtype).eps * scale * scale * 8:
                continue
            xmin = max(0, int(np.ceil(np.min(p[:, 0]) - 0.5)))
            xmax = min(width - 1, int(np.floor(np.max(p[:, 0]) - 0.5)))
            ymin = max(0, int(np.ceil(np.min(p[:, 1]) - 0.5)))
            ymax = min(height - 1, int(np.floor(np.max(p[:, 1]) - 0.5)))
            if xmin > xmax or ymin > ymax:
                continue
            yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
            px, py = xx + 0.5, yy + 0.5
            b0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / area
            b1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / area
            b2 = 1.0 - b0 - b1
            sb = np.stack((b0, b1, b2), axis=-1)
            inside = np.all(sb >= -1e-10, axis=-1)
            invz = 1.0 / cp[:, 2]
            denom = np.sum(sb * invz, axis=-1)
            inside &= np.isfinite(denom) & (denom > 0)
            z = np.divide(1.0, denom, out=np.full_like(denom, np.inf), where=denom > 0)
            region_z = camera_z[ymin:ymax + 1, xmin:xmax + 1]
            update = inside & (z < region_z)
            if not update.any():
                continue
            weights = (sb * invz) / denom[..., None]
            pixel_attrs = np.einsum("...i,ij->...j", weights, ca)
            nr = pixel_attrs[..., :3]
            lengths = np.linalg.norm(nr, axis=-1, keepdims=True)
            nr = np.divide(nr, lengths, out=np.zeros_like(nr), where=lengths > 0)
            view = -pixel_attrs[..., 8:11]
            view_length = np.linalg.norm(view, axis=-1, keepdims=True)
            view = np.divide(view, view_length, out=np.zeros_like(view), where=view_length > 0)
            region_z[update] = z[update]
            face_id[ymin:ymax + 1, xmin:xmax + 1][update] = fid
            out_uv[ymin:ymax + 1, xmin:xmax + 1][update] = pixel_attrs[..., 3:5][update]
            out_normal[ymin:ymax + 1, xmin:xmax + 1][update] = nr[update]
            out_bary[ymin:ymax + 1, xmin:xmax + 1][update] = pixel_attrs[..., 5:8][update]
            out_view[ymin:ymax + 1, xmin:xmax + 1][update] = view[update]
            confidence[ymin:ymax + 1, xmin:xmax + 1][update] = 1.0

    coverage = face_id >= 0
    alpha = coverage.astype(dtype)
    camera_z[~coverage] = np.nan
    return SurfaceRaster(alpha, coverage, camera_z, face_id, out_uv, out_normal, out_view, out_bary, confidence)
