"""Deterministic CPU triangle-mesh collision and clearance checks.

This is a numerical reference helper for synthetic geometry; it makes no claim
about production anatomy or the quality of any source mesh.
"""

from dataclasses import dataclass
import heapq
import itertools
import math

import numpy as np


@dataclass(frozen=True)
class CollisionReport:
    valid: bool
    intersections: tuple[tuple[int, int], ...]
    minimum_distance: float
    reason: str | None = None


def _invalid(reason: str) -> CollisionReport:
    return CollisionReport(False, (), math.inf, reason)


def _validated_mesh(vertices_xyz, triangles, label):
    try:
        vertices = np.asarray(vertices_xyz, dtype=np.float64)
        raw_faces = np.asarray(triangles)
    except (TypeError, ValueError, OverflowError):
        return None, None, f"{label}_not_numeric"
    if vertices.ndim == 1 and vertices.size == 0:
        vertices = vertices.reshape((0, 3))
    if raw_faces.ndim == 1 and raw_faces.size == 0:
        raw_faces = raw_faces.reshape((0, 3))
    if vertices.ndim != 2 or vertices.shape[1:] != (3,):
        return None, None, f"{label}_vertices_shape"
    if raw_faces.ndim != 2 or raw_faces.shape[1:] != (3,):
        return None, None, f"{label}_triangles_shape"
    if not np.isfinite(vertices).all():
        return None, None, f"{label}_vertices_non_finite"
    if raw_faces.size:
        if raw_faces.dtype.kind not in "iu" or raw_faces.dtype.kind == "b":
            return None, None, f"{label}_indices_not_integer"
        if np.any(raw_faces < 0) or np.any(raw_faces >= len(vertices)):
            return None, None, f"{label}_index_out_of_range"
    faces = raw_faces.astype(np.intp, copy=False)
    if len(faces):
        points = vertices[faces]
        edges1 = points[:, 1] - points[:, 0]
        edges2 = points[:, 2] - points[:, 0]
        edges3 = points[:, 2] - points[:, 1]
        area2 = np.linalg.norm(np.cross(edges1, edges2), axis=1)
        edge_scale = np.maximum.reduce((
            np.linalg.norm(edges1, axis=1),
            np.linalg.norm(edges2, axis=1),
            np.linalg.norm(edges3, axis=1),
        ))
        coord_scale = np.max(np.abs(points), axis=(1, 2))
        area_tol = np.finfo(np.float64).eps * edge_scale * np.maximum(edge_scale, coord_scale) * 64.0
        if np.any(area2 <= area_tol):
            return None, None, f"{label}_degenerate_triangle"
    return vertices, faces, None


def _segment_segment_distance(p1, q1, p2, q2):
    """Closest distance of two closed 3D segments (including zero-length edges)."""
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a, b, c = float(u @ u), float(u @ v), float(v @ v)
    d, e = float(u @ w), float(v @ w)
    denom = a * c - b * b
    eps = np.finfo(float).eps * max(a * c, np.finfo(float).tiny) * 32.0
    zero_tol = np.finfo(float).tiny
    if a <= zero_tol and c <= zero_tol:
        return float(np.linalg.norm(p1 - p2))
    if a <= zero_tol:
        s, t = 0.0, min(1.0, max(0.0, e / c))
    elif c <= zero_tol:
        t, s = 0.0, min(1.0, max(0.0, -d / a))
    else:
        s = min(1.0, max(0.0, (b * e - c * d) / denom)) if abs(denom) > eps else 0.0
        t = (b * s + e) / c
        if t < 0.0:
            t, s = 0.0, min(1.0, max(0.0, -d / a))
        elif t > 1.0:
            t, s = 1.0, min(1.0, max(0.0, (b - d) / a))
    return float(np.linalg.norm((p1 + s * u) - (p2 + t * v)))


def _point_triangle_distance(point, tri):
    """Squared-distance region tests from Real-Time Collision Detection."""
    a, b, c = tri
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = float(ab @ ap), float(ac @ ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))
    bp = point - b
    d3, d4 = float(ab @ bp), float(ac @ bp)
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return float(np.linalg.norm(point - (a + (d1 / (d1 - d3)) * ab)))
    cp = point - c
    d5, d6 = float(ab @ cp), float(ac @ cp)
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return float(np.linalg.norm(point - (a + (d2 / (d2 - d6)) * ac)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        edge = c - b
        return float(np.linalg.norm(point - (b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * edge)))
    denom = 1.0 / (va + vb + vc)
    projection = a + ab * (vb * denom) + ac * (vc * denom)
    return float(np.linalg.norm(point - projection))


def _orient2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect_2d(a, b, c, d, tol):
    o1, o2 = _orient2(a, b, c), _orient2(a, b, d)
    o3, o4 = _orient2(c, d, a), _orient2(c, d, b)
    if ((o1 > tol and o2 < -tol) or (o1 < -tol and o2 > tol)) and ((o3 > tol and o4 < -tol) or (o3 < -tol and o4 > tol)):
        return True
    def on_segment(p, q, r):
        return (abs(_orient2(p, q, r)) <= tol and
                min(p[0], q[0]) - tol <= r[0] <= max(p[0], q[0]) + tol and
                min(p[1], q[1]) - tol <= r[1] <= max(p[1], q[1]) + tol)
    return (on_segment(a, b, c) or on_segment(a, b, d) or
            on_segment(c, d, a) or on_segment(c, d, b))


def _point_in_triangle_2d(p, tri, tol):
    signs = (_orient2(tri[0], tri[1], p), _orient2(tri[1], tri[2], p), _orient2(tri[2], tri[0], p))
    return all(x >= -tol for x in signs) or all(x <= tol for x in signs)


def _coplanar_intersection(a, b, normal, scale):
    drop = int(np.argmax(np.abs(normal)))
    a2, b2 = np.delete(a, drop, axis=1), np.delete(b, drop, axis=1)
    tol = np.finfo(float).eps * max(scale, np.finfo(float).tiny) ** 2 * 128.0
    for i in range(3):
        for j in range(3):
            if _segments_intersect_2d(a2[i], a2[(i + 1) % 3], b2[j], b2[(j + 1) % 3], tol):
                return True
    return _point_in_triangle_2d(a2[0], b2, tol) or _point_in_triangle_2d(b2[0], a2, tol)


def _segment_triangle_intersection(p, q, tri, scale):
    # Möller-Trumbore segment test with scale-aware determinant tolerance.
    a, b, c = tri
    direction = q - p
    e1, e2 = b - a, c - a
    h = np.cross(direction, e2)
    det = float(e1 @ h)
    det_tol = np.finfo(float).eps * max(float(np.linalg.norm(e1) * np.linalg.norm(e2) * np.linalg.norm(direction)), np.finfo(float).tiny) * 128.0
    if abs(det) <= det_tol:
        return False
    tol = np.finfo(float).eps * 128.0
    inv = 1.0 / det
    s = p - a
    u = inv * float(s @ h)
    if u < -tol or u > 1.0 + tol:
        return False
    r = np.cross(s, e1)
    v = inv * float(direction @ r)
    if v < -tol or u + v > 1.0 + tol:
        return False
    t = inv * float(e2 @ r)
    return -tol <= t <= 1.0 + tol


def _triangles_intersect(a, b, scale):
    coordinate_scale = max(scale, float(np.max(np.abs(a))), float(np.max(np.abs(b))), np.finfo(float).tiny)
    tol_len = np.finfo(float).eps * coordinate_scale * 128.0
    na, nb = np.cross(a[1] - a[0], a[2] - a[0]), np.cross(b[1] - b[0], b[2] - b[0])
    na_len, nb_len = float(np.linalg.norm(na)), float(np.linalg.norm(nb))
    parallel = float(np.linalg.norm(np.cross(na, nb))) <= np.finfo(float).eps * 128.0 * na_len * nb_len
    coplanar = parallel and abs(float((b[0] - a[0]) @ na)) <= tol_len * na_len
    if coplanar:
        return _coplanar_intersection(a, b, na, scale)
    return any(_segment_triangle_intersection(tri[i], tri[(i + 1) % 3], other, scale)
               for tri, other in ((a, b), (b, a)) for i in range(3))


def _bbox_distance(a_min, a_max, b_min, b_max):
    gap = np.maximum(np.maximum(a_min - b_max, b_min - a_max), 0.0)
    return float(np.linalg.norm(gap))


@dataclass(frozen=True)
class _BVHNode:
    minimum: np.ndarray
    maximum: np.ndarray
    count: int
    left: "_BVHNode | None" = None
    right: "_BVHNode | None" = None
    faces: tuple[int, ...] | None = None


def _build_bvh(boxes, face_ids, leaf_size=4):
    face_ids = tuple(face_ids)
    minimum = np.min([boxes[index][0] for index in face_ids], axis=0)
    maximum = np.max([boxes[index][1] for index in face_ids], axis=0)
    if len(face_ids) <= leaf_size:
        return _BVHNode(minimum, maximum, len(face_ids), faces=face_ids)
    centers = np.asarray([(boxes[index][0] + boxes[index][1]) * 0.5 for index in face_ids])
    axis = int(np.argmax(np.ptp(centers, axis=0)))
    ordered = tuple(sorted(face_ids, key=lambda index: (float((boxes[index][0][axis] + boxes[index][1][axis]) * 0.5), index)))
    middle = len(ordered) // 2
    left = _build_bvh(boxes, ordered[:middle], leaf_size)
    right = _build_bvh(boxes, ordered[middle:], leaf_size)
    return _BVHNode(minimum, maximum, len(face_ids), left, right)


def _triangle_distance(a, b, scale):
    best = math.inf
    for point in a:
        best = min(best, _point_triangle_distance(point, b))
    for point in b:
        best = min(best, _point_triangle_distance(point, a))
    for i in range(3):
        for j in range(3):
            best = min(best, _segment_segment_distance(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]))
    if _triangles_intersect(a, b, scale):
        return 0.0
    return best


def check_triangle_mesh_collision(
    vertices_xyz,
    triangles_a,
    triangles_b=None,
    *,
    clearance=0.0,
    exclude_shared_vertices=True,
) -> CollisionReport:
    """Check triangle pairs for intersection or separation below ``clearance``.

    Face indices in the report are local to the supplied triangle arrays. When
    ``triangles_b`` is omitted, each unordered pair in the one mesh is checked.
    Pairs sharing any vertex index are omitted when ``exclude_shared_vertices``
    is true. Invalid input produces ``valid=False`` and a concise reason.
    """
    try:
        clearance = float(clearance)
    except (TypeError, ValueError, OverflowError):
        return _invalid("clearance_not_numeric")
    if not math.isfinite(clearance) or clearance < 0.0:
        return _invalid("clearance_invalid")
    if not isinstance(exclude_shared_vertices, (bool, np.bool_)):
        return _invalid("exclude_shared_vertices_not_boolean")
    vertices, faces_a, reason = _validated_mesh(vertices_xyz, triangles_a, "mesh_a")
    if reason:
        return _invalid(reason)
    if triangles_b is None:
        faces_b = faces_a
        self_mode = True
    else:
        vertices_b, faces_b, reason = _validated_mesh(vertices_xyz, triangles_b, "mesh_b")
        if reason:
            return _invalid(reason)
        self_mode = False
    points_a = vertices[faces_a] if len(faces_a) else np.empty((0, 3, 3))
    points_b = vertices[faces_b] if len(faces_b) else np.empty((0, 3, 3))
    boxes_a = [(tri.min(axis=0), tri.max(axis=0)) for tri in points_a]
    boxes_b = boxes_a if self_mode else [(tri.min(axis=0), tri.max(axis=0)) for tri in points_b]
    if not boxes_a or not boxes_b:
        return CollisionReport(True, (), math.inf, None)
    extent = float(np.max(np.ptp(vertices, axis=0))) if len(vertices) else 0.0
    scale = max(extent, np.finfo(float).tiny)
    coordinate_scale = max(scale, float(np.max(np.abs(vertices))) if vertices.size else 0.0, np.finfo(float).tiny)
    tol = np.finfo(float).eps * coordinate_scale * 128.0
    root_a = _build_bvh(boxes_a, range(len(boxes_a)))
    root_b = root_a if self_mode else _build_bvh(boxes_b, range(len(boxes_b)))

    minimum = math.inf
    hits = []
    serial = itertools.count()
    queue = []

    def push_node(a_node, b_node, same=False):
        lower_bound = _bbox_distance(a_node.minimum, a_node.maximum, b_node.minimum, b_node.maximum)
        heapq.heappush(queue, (lower_bound, next(serial), "node", a_node, b_node, same))

    def push_face(i, j):
        if self_mode:
            if i >= j:
                return
            if exclude_shared_vertices and set(map(int, faces_a[i])).intersection(map(int, faces_a[j])):
                return
            first, second = (i, j) if i < j else (j, i)
            a_box, b_box = boxes_a[first], boxes_a[second]
        else:
            if exclude_shared_vertices and set(map(int, faces_a[i])).intersection(map(int, faces_b[j])):
                return
            first, second = i, j
            a_box, b_box = boxes_a[i], boxes_b[j]
        lower_bound = _bbox_distance(a_box[0], a_box[1], b_box[0], b_box[1])
        heapq.heappush(queue, (lower_bound, next(serial), "face", first, second, False))

    push_node(root_a, root_b, self_mode)
    while queue:
        lower_bound, _, kind, first, second, same = heapq.heappop(queue)
        if (math.isfinite(minimum) and lower_bound > minimum + tol
                and lower_bound > clearance + tol):
            break
        if kind == "face":
            i, j = first, second
            a_points, b_points = points_a[i], points_a[j] if self_mode else points_b[j]
            distance = _triangle_distance(a_points, b_points, scale)
            minimum = min(minimum, distance)
            if distance <= clearance + tol:
                hits.append((int(i), int(j)))
            continue

        a_node, b_node = first, second
        if same:
            if a_node.faces is not None:
                for i, j in itertools.combinations(a_node.faces, 2):
                    push_face(i, j)
            else:
                push_node(a_node.left, a_node.left, True)
                push_node(a_node.left, a_node.right)
                push_node(a_node.right, a_node.right, True)
        elif a_node.faces is not None and b_node.faces is not None:
            for i in a_node.faces:
                for j in b_node.faces:
                    push_face(i, j)
        elif b_node.faces is None and (a_node.faces is not None or b_node.count > a_node.count):
            push_node(a_node, b_node.left)
            push_node(a_node, b_node.right)
        else:
            push_node(a_node.left, b_node)
            push_node(a_node.right, b_node)

    hits.sort()
    return CollisionReport(True, tuple(hits), minimum, None)
