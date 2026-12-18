"""Validated triangle topology, cotangent stiffness, and pinned harmonic masks.

All topology work is CPU-side. Sparse FP64 factorization is intended for an
asset's offline mask bake; posed normals use the supplied FP32-or-better mesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .contracts import BarycentricMap, ModelAsset


class TopologyError(ValueError):
    """The supplied mesh cannot safely support the requested operation."""


@dataclass(frozen=True, slots=True)
class CotangentLaplacian:
    vertex_count: int
    triangles: NDArray
    edge_vertices: NDArray
    edge_weights: NDArray
    laplacian: Any
    boundary_edges: NDArray
    face_areas: NDArray
    face_normals: NDArray


@dataclass(frozen=True, slots=True)
class TopologyReport:
    vertex_normals: NDArray
    face_normals: NDArray
    face_areas: NDArray
    edge_vertices: NDArray
    boundary_edges: NDArray
    component_ids: NDArray
    component_count: int
    winding_consistent: bool
    euler_characteristic: int


@dataclass(frozen=True, slots=True)
class HarmonicMaskResult:
    mask: NDArray
    used_uniform_fallback: bool
    unanchored_components: int
    relative_residual: float
    edge_weights: NDArray


def _validate_mesh(vertices: object, triangles: object) -> tuple[NDArray, NDArray, np.dtype]:
    V = np.asarray(vertices)
    F = np.asarray(triangles)
    if V.dtype.kind != "f" or V.dtype.itemsize < 4:
        raise TypeError("vertices must use FP32 or FP64")
    if not np.isfinite(V).all():
        raise TopologyError("vertices must be finite")
    if V.ndim != 2 or V.shape[1] != 3 or V.shape[0] == 0:
        raise TopologyError("vertices must have shape [N,3] with N > 0")
    if F.dtype.kind not in "iu" or F.ndim != 2 or F.shape[1] != 3 or F.shape[0] == 0:
        raise TopologyError("triangles must be a non-empty integer [F,3] array")
    if np.any(F < 0) or np.any(F >= V.shape[0]):
        raise TopologyError("triangle index is outside the vertex array")
    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise TopologyError("triangle repeats a vertex index")
    return V, F.astype(np.int64, copy=False), V.dtype


def _face_geometry(vertices: object, triangles: object, *, area_epsilon: float = 0.0) -> tuple[NDArray, NDArray]:
    V, F, output_dtype = _validate_mesh(vertices, triangles)
    if not np.isfinite(area_epsilon) or area_epsilon < 0.0:
        raise ValueError("area_epsilon must be finite and non-negative")
    V64 = V.astype(np.float64, copy=False)
    edge_a = V64[F[:, 1]] - V64[F[:, 0]]
    edge_b = V64[F[:, 2]] - V64[F[:, 0]]
    cross = np.cross(edge_a, edge_b)
    double_area = np.linalg.norm(cross, axis=1)
    if not np.isfinite(double_area).all() or np.any(double_area <= area_epsilon):
        raise TopologyError("zero-area or numerically degenerate triangle")
    return (0.5 * double_area).astype(output_dtype), (cross / double_area[:, None]).astype(output_dtype)


def face_geometry(vertices: object, triangles: object, *, area_epsilon: float = 0.0) -> tuple[NDArray, NDArray]:
    """Return triangle areas and oriented unit normals; reject zero-area faces."""
    return _face_geometry(vertices, triangles, area_epsilon=area_epsilon)


def vertex_normals(vertices: object, triangles: object, *, area_epsilon: float = 0.0) -> NDArray:
    """Area-weight and normalize incident face normals on the current mesh."""
    V, F, output_dtype = _validate_mesh(vertices, triangles)
    areas, normals = _face_geometry(V, F, area_epsilon=area_epsilon)
    accumulated = np.zeros(V.shape, dtype=np.float64)
    contributions = normals.astype(np.float64) * areas.astype(np.float64)[:, None]
    for corner in range(3):
        np.add.at(accumulated, F[:, corner], contributions)
    lengths = np.linalg.norm(accumulated, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0.0):
        raise TopologyError("mesh contains a vertex without a valid incident normal")
    return (accumulated / lengths[:, None]).astype(output_dtype)


def _canonical_edges(triangles: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    directed = np.concatenate((triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (2, 0)]), axis=0)
    canonical = np.sort(directed, axis=1)
    unique, inverse, counts = np.unique(canonical, axis=0, return_inverse=True, return_counts=True)
    directions = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    direction_sums = np.zeros(unique.shape[0], dtype=np.int64)
    np.add.at(direction_sums, inverse, directions)
    if np.any(counts > 2):
        raise TopologyError("non-manifold edge has more than two incident faces")
    winding_consistent = not np.any((counts == 2) & (direction_sums != 0))
    return unique.astype(np.int64, copy=False), counts, np.asarray(winding_consistent)


def _components(vertex_count: int, edges: NDArray, active: NDArray | None = None) -> tuple[NDArray, int]:
    parent = np.arange(vertex_count, dtype=np.int64)
    rank = np.zeros(vertex_count, dtype=np.int8)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    if active is None:
        active = np.ones(edges.shape[0], dtype=bool)
    for (left, right), enabled in zip(edges, active):
        if not enabled:
            continue
        a, b = find(int(left)), find(int(right))
        if a == b:
            continue
        if rank[a] < rank[b]:
            a, b = b, a
        parent[b] = a
        if rank[a] == rank[b]:
            rank[a] += 1
    roots = np.array([find(i) for i in range(vertex_count)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels, int(labels.max()) + 1


def _sparse_laplacian(vertex_count: int, edges: NDArray, weights: NDArray) -> Any:
    try:
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError("SciPy is required for sparse topology and harmonic-mask solves") from exc
    left, right = edges[:, 0], edges[:, 1]
    rows = np.concatenate((left, right, left, right))
    columns = np.concatenate((right, left, left, right))
    data = np.concatenate((-weights, -weights, weights, weights)).astype(np.float64, copy=False)
    return sparse.coo_matrix((data, (rows, columns)), shape=(vertex_count, vertex_count), dtype=np.float64).tocsr()


def build_cotangent_laplacian(
    vertices: object,
    triangles: object,
    *,
    negative_policy: str = "retain",
    degenerate_policy: str = "raise",
    area_epsilon: float = 0.0,
) -> CotangentLaplacian:
    """Build symmetric half-cotangent weights; boundary edges have one half-term.

    ``negative_policy='retain'`` is the geometry stiffness. The semantic mask
    path clamps negatives and uses a positive normalized fallback when that
    clamp disconnects free vertices from all pins.
    """
    if negative_policy not in ("retain", "clamp"):
        raise ValueError("negative_policy must be 'retain' or 'clamp'")
    if degenerate_policy not in ("raise", "remove"):
        raise ValueError("degenerate_policy must be 'raise' or 'remove'")
    V = np.asarray(vertices)
    F = np.asarray(triangles)
    if V.dtype.kind != "f" or V.dtype.itemsize < 4 or V.ndim != 2 or V.shape[1] != 3:
        raise TopologyError("vertices must be an FP32-or-better [N,3] array")
    if F.dtype.kind not in "iu" or F.ndim != 2 or F.shape[1] != 3:
        raise TopologyError("triangles must be an integer [F,3] array")
    if np.any(F < 0) or np.any(F >= V.shape[0]):
        raise TopologyError("triangle index is outside the vertex array")
    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise TopologyError("triangle repeats a vertex index")
    V64 = V.astype(np.float64, copy=False)
    F64 = F.astype(np.int64, copy=False)
    if not np.isfinite(V64).all() or not np.isfinite(area_epsilon) or area_epsilon < 0.0:
        raise TopologyError("vertices and area_epsilon must be finite")
    face_a = V64[F64[:, 1]] - V64[F64[:, 0]]
    face_b = V64[F64[:, 2]] - V64[F64[:, 0]]
    cross = np.cross(face_a, face_b)
    double_area = np.linalg.norm(cross, axis=1)
    degenerate = ~np.isfinite(double_area) | (double_area <= area_epsilon)
    if np.any(degenerate) and degenerate_policy == "raise":
        raise TopologyError("zero-area or numerically degenerate triangle")
    valid_faces = ~degenerate
    if not np.any(valid_faces):
        raise TopologyError("mesh has no non-degenerate triangle")
    valid_F = F64[valid_faces]
    valid_cross = cross[valid_faces]
    valid_area2 = double_area[valid_faces]
    face_areas = 0.5 * valid_area2
    face_normals = valid_cross / valid_area2[:, None]

    # Each triangle contributes half its opposite angle cotangent to each edge.
    edge_parts: list[NDArray] = []
    weight_parts: list[NDArray] = []
    for opposite in range(3):
        first = (opposite + 1) % 3
        second = (opposite + 2) % 3
        origin = V64[valid_F[:, opposite]]
        a = V64[valid_F[:, first]] - origin
        b = V64[valid_F[:, second]] - origin
        cotangent = np.einsum("ij,ij->i", a, b) / valid_area2
        edge = np.sort(valid_F[:, (first, second)], axis=1)
        edge_parts.append(edge)
        weight_parts.append(0.5 * cotangent)
    contributions = np.concatenate(weight_parts)
    directed_edges = np.concatenate(edge_parts, axis=0)
    unique_edges, inverse, incidence = np.unique(directed_edges, axis=0, return_inverse=True, return_counts=True)
    if np.any(incidence > 2):
        raise TopologyError("non-manifold edge has more than two incident faces")
    weights = np.zeros(unique_edges.shape[0], dtype=np.float64)
    np.add.at(weights, inverse, contributions)
    if not np.isfinite(weights).all():
        raise TopologyError("cotangent edge weights are non-finite")
    if negative_policy == "clamp":
        weights = np.maximum(weights, 0.0)
    matrix = _sparse_laplacian(V.shape[0], unique_edges, weights)
    return CotangentLaplacian(
        vertex_count=V.shape[0],
        triangles=valid_F,
        edge_vertices=unique_edges,
        edge_weights=weights,
        laplacian=matrix,
        boundary_edges=unique_edges[incidence == 1],
        face_areas=face_areas,
        face_normals=face_normals,
    )


def analyze_topology(
    asset_or_vertices: ModelAsset | object,
    triangles: object | None = None,
    *,
    uv: object | None = None,
    uv_faces: object | None = None,
    area_epsilon: float = 0.0,
    require_consistent_winding: bool = True,
) -> TopologyReport:
    """Validate actual geometry/UV indexing, winding, components, and normals."""
    if isinstance(asset_or_vertices, ModelAsset):
        if triangles is not None or uv is not None or uv_faces is not None:
            raise ValueError("when passing ModelAsset, omit separate mesh arrays")
        vertices = asset_or_vertices.T_bar
        triangles = asset_or_vertices.triangles
        uv = asset_or_vertices.uv
        uv_faces = asset_or_vertices.uv_faces
    else:
        vertices = asset_or_vertices
        if triangles is None:
            raise ValueError("triangles are required")
    V, F, _ = _validate_mesh(vertices, triangles)
    if uv is not None or uv_faces is not None:
        if uv is None or uv_faces is None:
            raise TopologyError("uv and uv_faces must be supplied together")
        uv_array = np.asarray(uv)
        uv_triangles = np.asarray(uv_faces)
        if uv_array.dtype.kind != "f" or uv_array.ndim != 2 or uv_array.shape[1] != 2:
            raise TopologyError("uv must have shape [U,2]")
        if not np.isfinite(uv_array).all():
            raise TopologyError("uv coordinates must be finite")
        if uv_triangles.dtype.kind not in "iu" or uv_triangles.shape != F.shape:
            raise TopologyError("uv_faces must be an integer [F,3] array independent of geometry indices")
        if np.any(uv_triangles < 0) or np.any(uv_triangles >= uv_array.shape[0]):
            raise TopologyError("uv_faces index is outside the uv array")
    system = build_cotangent_laplacian(V, F, area_epsilon=area_epsilon)
    edges, counts, winding_consistent = _canonical_edges(system.triangles)
    if require_consistent_winding and not bool(winding_consistent):
        raise TopologyError("adjacent faces have inconsistent winding")
    labels, component_count = _components(V.shape[0], edges)
    areas, face_normals = _face_geometry(V, F, area_epsilon=area_epsilon)
    normals = vertex_normals(V, F, area_epsilon=area_epsilon)
    if np.any(np.bincount(F.reshape(-1), minlength=V.shape[0]) == 0):
        raise TopologyError("mesh contains a vertex with no incident face")
    return TopologyReport(
        vertex_normals=normals,
        face_normals=face_normals,
        face_areas=areas,
        edge_vertices=edges,
        boundary_edges=edges[counts == 1],
        component_ids=labels,
        component_count=component_count,
        winding_consistent=bool(winding_consistent),
        euler_characteristic=int(V.shape[0] - edges.shape[0] + F.shape[0]),
    )


def barycentric_landmarks(vertices: object, triangles: object, mapping: BarycentricMap) -> NDArray:
    """Evaluate a validated face-index/barycentric landmark map on current geometry."""
    V, F, output_dtype = _validate_mesh(vertices, triangles)
    if np.any(mapping.face_indices >= F.shape[0]):
        raise TopologyError("barycentric landmark references an invalid geometry face")
    selected = F[mapping.face_indices]
    corners = V[selected].astype(np.float64, copy=False)
    barycentric = np.asarray(mapping.barycentric, dtype=np.float64)
    positions = np.einsum("li,lic->lc", barycentric, corners)
    if not np.isfinite(positions).all():
        raise TopologyError("barycentric landmark positions are non-finite")
    return positions.astype(output_dtype)


def _integer_indices(name: str, values: object, vertex_count: int) -> NDArray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an integer index array")
    array = array.reshape(-1).astype(np.int64, copy=False)
    if np.any(array < 0) or np.any(array >= vertex_count):
        raise ValueError(f"{name} index is outside the mesh")
    if np.unique(array).size != array.size:
        raise ValueError(f"{name} must not contain duplicate indices")
    return array


def solve_harmonic_mask(
    vertex_count: int,
    edge_vertices: object,
    cotangent_weights: object,
    *,
    B0: object,
    B1: object,
) -> HarmonicMaskResult:
    """Solve pinned Laplace weights in FP64; unanchored components stay protected."""
    if not isinstance(vertex_count, (int, np.integer)) or vertex_count <= 0:
        raise ValueError("vertex_count must be a positive integer")
    edges = np.asarray(edge_vertices)
    weights = np.asarray(cotangent_weights, dtype=np.float64)
    if edges.dtype.kind not in "iu" or edges.ndim != 2 or edges.shape[1] != 2:
        raise TopologyError("edge_vertices must be an integer [E,2] array")
    if weights.shape != (edges.shape[0],) or not np.isfinite(weights).all():
        raise TopologyError("cotangent_weights must be finite with shape [E]")
    edges = edges.astype(np.int64, copy=False)
    if np.any(edges < 0) or np.any(edges >= vertex_count) or np.any(edges[:, 0] == edges[:, 1]):
        raise TopologyError("edge index is invalid")
    edges = np.sort(edges, axis=1)
    edges, inverse = np.unique(edges, axis=0, return_inverse=True)
    summed_weights = np.zeros(edges.shape[0], dtype=np.float64)
    np.add.at(summed_weights, inverse, weights)
    weights = summed_weights
    pins_zero = _integer_indices("B0", B0, vertex_count)
    pins_one = _integer_indices("B1", B1, vertex_count)
    if np.intersect1d(pins_zero, pins_one).size:
        raise ValueError("B0 and B1 must be disjoint")
    pinned = np.zeros(vertex_count, dtype=bool)
    pinned[pins_zero] = True
    pinned[pins_one] = True
    pin_values = np.zeros(vertex_count, dtype=np.float64)
    pin_values[pins_one] = 1.0

    clamped = np.maximum(weights, 0.0)
    geometry_labels, _ = _components(vertex_count, edges)
    positive_labels, positive_count = _components(vertex_count, edges, clamped > 0.0)
    positive_has_pin = np.bincount(positive_labels[pinned], minlength=positive_count) if np.any(pinned) else np.zeros(positive_count, dtype=np.int64)
    positive_has_free = np.bincount(positive_labels[~pinned], minlength=positive_count) if np.any(~pinned) else np.zeros(positive_count, dtype=np.int64)
    geometry_has_pin = np.bincount(geometry_labels[pinned], minlength=int(geometry_labels.max()) + 1) if np.any(pinned) else np.zeros(int(geometry_labels.max()) + 1, dtype=np.int64)
    disconnected_free = np.zeros(vertex_count, dtype=bool)
    for vertex in np.flatnonzero(~pinned):
        component = positive_labels[vertex]
        if positive_has_free[component] and not positive_has_pin[component] and geometry_has_pin[geometry_labels[vertex]]:
            disconnected_free[vertex] = True
    use_fallback = bool(np.any(disconnected_free))
    if use_fallback:
        degree = np.bincount(edges.reshape(-1), minlength=vertex_count).astype(np.float64)
        denominators = np.sqrt(degree[edges[:, 0]] * degree[edges[:, 1]])
        effective_weights = 1.0 / denominators
    else:
        effective_weights = clamped

    positive_labels, positive_count = _components(vertex_count, edges, effective_weights > 0.0)
    component_has_pin = np.bincount(positive_labels[pinned], minlength=positive_count) if np.any(pinned) else np.zeros(positive_count, dtype=np.int64)
    free_component_counts = np.bincount(positive_labels[~pinned], minlength=positive_count) if np.any(~pinned) else np.zeros(positive_count, dtype=np.int64)
    unanchored = (free_component_counts > 0) & (component_has_pin == 0)
    unanchored_count = int(np.count_nonzero(unanchored))
    active_free = (~pinned) & ~unanchored[positive_labels]

    laplacian = _sparse_laplacian(vertex_count, edges, effective_weights)
    active_indices = np.flatnonzero(active_free)
    pin_indices = np.flatnonzero(pinned)
    mask64 = pin_values.copy()
    relative_residual = 0.0
    if active_indices.size:
        L_ii = laplacian[active_indices][:, active_indices].tocsr()
        rhs = -np.asarray(laplacian[active_indices][:, pin_indices] @ pin_values[pin_indices]).reshape(-1)
        try:
            from scipy.sparse.linalg import spsolve
        except ImportError as exc:
            raise RuntimeError("SciPy is required for sparse harmonic-mask solves") from exc
        solution = np.asarray(spsolve(L_ii, rhs), dtype=np.float64).reshape(-1)
        if not np.isfinite(solution).all():
            raise TopologyError("harmonic mask solve returned non-finite values")
        lhs = np.asarray(L_ii @ solution).reshape(-1)
        residual = lhs - rhs
        denominator = max(float(np.linalg.norm(lhs, ord=np.inf)),
                          float(np.linalg.norm(rhs, ord=np.inf)),
                          np.finfo(np.float64).tiny)
        relative_residual = float(np.linalg.norm(residual, ord=np.inf) / denominator)
        if relative_residual > 1e-8:
            raise TopologyError(f"harmonic mask relative residual {relative_residual:.3g} exceeds 1e-8")
        if np.any(solution < -1e-8) or np.any(solution > 1.0 + 1e-8):
            raise TopologyError("harmonic mask solution is outside [0,1]")
        # Round-off only; do not conceal an invalid or poorly conditioned solve.
        mask64[active_indices] = np.clip(solution, 0.0, 1.0)
    mask64[pins_zero] = 0.0
    mask64[pins_one] = 1.0
    if not np.isfinite(mask64).all() or np.any(mask64 < 0.0) or np.any(mask64 > 1.0):
        raise TopologyError("harmonic mask must be finite and in [0,1]")
    return HarmonicMaskResult(
        mask=mask64.astype(np.float32),
        used_uniform_fallback=use_fallback,
        unanchored_components=unanchored_count,
        relative_residual=relative_residual,
        edge_weights=effective_weights,
    )


def harmonic_mask(
    vertices: object,
    triangles: object,
    *,
    B0: object,
    B1: object,
    area_epsilon: float = 0.0,
) -> HarmonicMaskResult:
    """Bake intrinsic semantic pins over positive clamped cotangent weights."""
    system = build_cotangent_laplacian(
        vertices, triangles, negative_policy="retain", degenerate_policy="remove",
        area_epsilon=area_epsilon,
    )
    return solve_harmonic_mask(
        system.vertex_count, system.edge_vertices, system.edge_weights, B0=B0, B1=B1
    )
