"""Stage 4 CPU eye/lid clearance reference.

The solver operates only on explicit geometry and is not qualified for
production anatomy. Lid triangles are rechecked against the analytic eye
surface after vertex projection; a failed triangle check rolls back the mesh.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from .mesh_collision import check_triangle_mesh_collision


@dataclass(frozen=True, slots=True)
class EyeClearanceResult:
    """Corrected mesh and explicit triangle-level clearance verdict.

    ``collisions`` contains indices into ``lid_triangles`` for faces whose
    normalized distance to the corneal ellipsoid is within the requested
    conservative clearance band. A failed final check returns the original
    vertices in ``vertices_H`` (safe rollback), while retaining those indices.
    """

    vertices_H: NDArray
    valid: bool
    collisions: tuple[int, ...]
    reason: str | None = None


def _invalid(vertices: NDArray | None, reason: str) -> EyeClearanceResult:
    return EyeClearanceResult(vertices, False, (), reason)


def _point_triangle_distance_squared(point: NDArray, triangle: NDArray) -> float:
    """Squared minimum distance to a closed triangle (including its edges)."""
    a, b, c = triangle
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = float(ab @ ap), float(ac @ ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return float(ap @ ap)
    bp = point - b
    d3, d4 = float(ab @ bp), float(ac @ bp)
    if d3 >= 0.0 and d4 <= d3:
        return float(bp @ bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        delta = point - (a + v * ab)
        return float(delta @ delta)
    cp = point - c
    d5, d6 = float(ab @ cp), float(ac @ cp)
    if d6 >= 0.0 and d5 <= d6:
        return float(cp @ cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        delta = point - (a + w * ac)
        return float(delta @ delta)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        delta = point - (b + w * (c - b))
        return float(delta @ delta)
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    delta = point - (a + ab * v + ac * w)
    return float(delta @ delta)


def _validate_inputs(vertices_H, eye_center_H, eye_rotation, lid_vertex_indices,
                     lid_triangles, eye_radius_m, clearance_m, corneal_radii):
    try:
        vertices = np.asarray(vertices_H, dtype=np.float64)
        center = np.asarray(eye_center_H, dtype=np.float64)
        rotation = np.asarray(eye_rotation, dtype=np.float64)
        raw_lids = np.asarray(lid_vertex_indices)
        raw_faces = np.asarray(lid_triangles)
        radius = float(eye_radius_m)
        clearance = float(clearance_m)
        radii = (np.full(3, radius, dtype=np.float64) if corneal_radii is None
                 else np.asarray(corneal_radii, dtype=np.float64))
    except (TypeError, ValueError, OverflowError):
        return None, None, None, None, None, None, "inputs_not_numeric"
    if vertices.ndim != 2 or vertices.shape[1:] != (3,):
        return None, None, None, None, None, None, "vertices_shape"
    if center.shape != (3,) or rotation.shape != (3, 3):
        return None, None, None, None, None, None, "eye_transform_shape"
    if not np.isfinite(vertices).all() or not np.isfinite(center).all():
        return None, None, None, None, None, None, "vertices_or_center_non_finite"
    if not np.isfinite(rotation).all():
        return None, None, None, None, None, None, "eye_rotation_non_finite"
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6, rtol=1e-6):
        return None, None, None, None, None, None, "eye_rotation_not_proper"
    if not math.isfinite(radius) or radius <= 0.0:
        return None, None, None, None, None, None, "eye_radius_invalid"
    if radii.shape != (3,) or not np.isfinite(radii).all() or np.any(radii <= 0.0):
        return None, None, None, None, None, None, "corneal_radii_invalid"
    if not math.isfinite(clearance) or clearance < 0.0:
        return None, None, None, None, None, None, "clearance_invalid"
    if raw_lids.ndim == 1 and raw_lids.size == 0:
        raw_lids = raw_lids.astype(np.intp)
    if raw_lids.ndim != 1 or raw_lids.dtype.kind not in "iu" or raw_lids.dtype.kind == "b":
        return None, None, None, None, None, None, "lid_indices_not_integer_vector"
    if raw_faces.ndim == 1 and raw_faces.size == 0:
        raw_faces = np.empty((0, 3), dtype=np.intp)
    if raw_faces.ndim != 2 or raw_faces.shape[1:] != (3,) or raw_faces.dtype.kind not in "iu" or raw_faces.dtype.kind == "b":
        return None, None, None, None, None, None, "lid_triangles_invalid"
    lids = raw_lids.astype(np.intp, copy=False)
    faces = raw_faces.astype(np.intp, copy=False)
    if np.any(lids < 0) or np.any(lids >= len(vertices)):
        return None, None, None, None, None, None, "lid_index_out_of_range"
    if len(np.unique(lids)) != len(lids):
        return None, None, None, None, None, None, "lid_indices_not_unique"
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        return None, None, None, None, None, None, "lid_triangle_index_out_of_range"
    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
        return None, None, None, None, None, None, "lid_triangle_repeated_index"
    return vertices, center, rotation, lids, faces, radii, None


def solve_eye_clearance(
    vertices_H: NDArray,
    eye_center_H: NDArray,
    eye_rotation: NDArray,
    lid_vertex_indices: NDArray,
    lid_triangles: NDArray,
    eye_radius_m: float,
    *,
    clearance_m: float = 0.0007,
    corneal_radii: NDArray | None = None,
) -> EyeClearanceResult:
    """Project explicit lid vertices outside a spherical/ellipsoidal cornea.

    ``eye_rotation`` maps the eye-local frame into head frame H. An optional
    ``corneal_radii`` gives positive local ellipsoid semi-axes; omitting it uses
    ``eye_radius_m`` on all three axes. Only listed lid vertices are movable.
    The one-ring adjacency is taken from the supplied lid triangles, and
    correction smoothing is restricted to explicitly listed lid vertices and
    their edges in those triangles. A lid vertex at the eye center has no
    defined radial direction and invalidates the solve; no canonical axis is
    guessed. Triangle validation uses the transformed unit-ellipsoid metric
    and a conservative clearance band ``clearance_m / min(radii)``.
    """
    vertices, center, rotation, lids, faces, radii, reason = _validate_inputs(
        vertices_H, eye_center_H, eye_rotation, lid_vertex_indices,
        lid_triangles, eye_radius_m, clearance_m, corneal_radii,
    )
    if reason:
        try:
            original = np.asarray(vertices_H, dtype=np.float64).copy()
        except (TypeError, ValueError, OverflowError):
            original = None
        return _invalid(original, reason)
    original = vertices.copy()
    if not len(lids):
        return EyeClearanceResult(original, True, (), None)

    # Head-frame row vectors transform to eye-local coordinates with R.
    eye_local = (vertices[lids] - center) @ rotation
    euclidean_norms = np.linalg.norm(eye_local, axis=1)
    near_zero = max(1e-12, float(np.max(radii)) * 1e-12)
    if not np.isfinite(euclidean_norms).all() or np.any(euclidean_norms <= near_zero):
        return EyeClearanceResult(original, False, (), "lid_vertex_near_eye_center")

    # Preserve each physical ray while placing its endpoint just outside the
    # ellipsoid, then smoothly average correction vectors over supplied edges.
    ray_directions = eye_local / euclidean_norms[:, None]
    surface_distance = 1.0 / np.linalg.norm(ray_directions / radii, axis=1)
    target_distance = np.maximum(euclidean_norms, surface_distance + float(clearance_m))
    projected_local = ray_directions * target_distance[:, None]
    displacement_local = projected_local - eye_local

    lid_position = {int(vertex): pos for pos, vertex in enumerate(lids)}
    neighbors = [set() for _ in range(len(lids))]
    for face in faces:
        for a, b in ((int(face[0]), int(face[1])), (int(face[1]), int(face[2])), (int(face[2]), int(face[0]))):
            ia, ib = lid_position.get(a), lid_position.get(b)
            if ia is not None and ib is not None:
                neighbors[ia].add(ib)
                neighbors[ib].add(ia)
    smoothed = displacement_local.copy()
    for i, adjacent in enumerate(neighbors):
        if adjacent:
            # Equal one-ring smoothing, retaining the original correction to
            # avoid moving an unprojected neighbor into a new radial direction.
            smoothed[i] = 0.5 * displacement_local[i] + 0.5 * displacement_local[sorted(adjacent)].mean(axis=0)
    candidate = original.copy()
    candidate[lids] = (eye_local + smoothed) @ rotation.T + center

    # Reproject after smoothing so each explicitly permitted vertex still
    # satisfies its radial clearance; all other mesh vertices remain unchanged.
    candidate_local = (candidate[lids] - center) @ rotation
    candidate_norms = np.linalg.norm(candidate_local, axis=1)
    candidate_direction = candidate_local / candidate_norms[:, None]
    candidate_surface = 1.0 / np.linalg.norm(candidate_direction / radii, axis=1)
    candidate_radius = np.maximum(candidate_norms, candidate_surface + float(clearance_m))
    candidate[lids] = (candidate_direction * candidate_radius[:, None]) @ rotation.T + center

    self_collision = check_triangle_mesh_collision(
        candidate, faces, clearance=0.0, exclude_shared_vertices=True,
    )
    if not self_collision.valid:
        return EyeClearanceResult(original, False, (), "lid_mesh_invalid")
    if len(faces):
        face_points = (candidate[faces] - center) @ rotation
        # Transforming an ellipsoid to the unit sphere makes the triangle
        # surface-distance query a point-to-triangle distance to its origin.
        normalized_faces = face_points / radii
        threshold = 1.0 + float(clearance_m) / float(np.min(radii))
        collision_indices = tuple(
            i for i, tri in enumerate(normalized_faces)
            if _point_triangle_distance_squared(np.zeros(3), tri) <= threshold * threshold
        )
    else:
        collision_indices = ()
    if collision_indices:
        return EyeClearanceResult(original, False, collision_indices, "lid_triangles_intersect_eye_surface")
    if self_collision.intersections:
        affected = tuple(sorted({face for pair in self_collision.intersections for face in pair}))
        return EyeClearanceResult(original, False, affected, "lid_triangles_self_intersect")
    return EyeClearanceResult(candidate, True, (), None)
