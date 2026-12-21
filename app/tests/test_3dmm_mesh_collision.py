"""Focused synthetic coverage for the CPU triangle collision reference."""

import os
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import roop.engine3d.mesh_collision as mesh_collision  # noqa: E402
from roop.engine3d.mesh_collision import check_triangle_mesh_collision  # noqa: E402


def test_reports_non_coplanar_crossing_even_without_vertex_face_contact():
    vertices = np.asarray((
        (-2, -2, 0), (2, -2, 0), (0, 2, 0),
        (0, 0, -1), (0, 0, 1), (1, 1, 1),
    ), dtype=float)
    report = check_triangle_mesh_collision(vertices, ((0, 1, 2),), ((3, 4, 5),))
    assert report.valid
    assert report.intersections == ((0, 0),)
    assert report.minimum_distance == 0


def test_reports_coplanar_overlap_and_edge_touch():
    overlapping = np.asarray(((0, 0, 0), (2, 0, 0), (0, 2, 0), (1, 0, 0), (3, 0, 0), (1, 2, 0)), dtype=float)
    report = check_triangle_mesh_collision(overlapping, ((0, 1, 2),), ((3, 4, 5),))
    assert report.intersections == ((0, 0),)
    touching = np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (2, 0, 0), (1, -1, 0)), dtype=float)
    report = check_triangle_mesh_collision(touching, ((0, 1, 2),), ((3, 4, 5),))
    assert report.intersections == ((0, 0),)


def test_clearance_reports_nearest_separated_triangles_and_filters_shared_faces():
    vertices = np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0.1), (1, 0, 0.1), (0, 1, 0.1)), dtype=float)
    close = check_triangle_mesh_collision(vertices, ((0, 1, 2),), ((3, 4, 5),), clearance=0.11)
    clear = check_triangle_mesh_collision(vertices, ((0, 1, 2),), ((3, 4, 5),), clearance=0.09)
    assert close.intersections == ((0, 0),)
    assert clear.intersections == ()
    assert close.minimum_distance == pytest.approx(0.1)
    assert clear.minimum_distance == pytest.approx(0.1)

    adjacent = check_triangle_mesh_collision(
        np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), dtype=float),
        ((0, 1, 2), (1, 3, 2)),
    )
    assert adjacent.valid and adjacent.intersections == ()
    assert adjacent.minimum_distance == float("inf")


def test_self_mesh_reports_nonadjacent_intersections_deterministically():
    vertices = np.asarray((
        (-2, -2, 0), (2, -2, 0), (0, 2, 0),
        (0, 0, -1), (0, 0, 1), (1, 1, 1),
    ), dtype=float)
    faces = ((0, 1, 2), (3, 4, 5))
    report = check_triangle_mesh_collision(vertices, faces)
    assert report.intersections == ((0, 1),)
    assert report.minimum_distance == 0


def test_minimum_distance_is_reported_for_separated_aabbs_outside_clearance():
    vertices = np.asarray((
        (0, 0, 0), (1, 0, 0), (0, 1, 0),
        (3, 0, 0), (4, 0, 0), (3, 1, 0),
    ), dtype=float)
    report = check_triangle_mesh_collision(
        vertices, ((0, 1, 2),), ((3, 4, 5),), clearance=1.0,
    )
    assert report.valid and report.intersections == ()
    assert report.minimum_distance == pytest.approx(2.0)


def test_bvh_prunes_far_face_pairs_while_finding_nearest_clearance(monkeypatch):
    face_count = 64
    vertices = []
    faces_a, faces_b = [], []
    for index in range(face_count):
        x = float(index * 3)
        base = len(vertices)
        vertices.extend(((x, 0, 0), (x + 1, 0, 0), (x, 1, 0)))
        faces_a.append((base, base + 1, base + 2))
        base = len(vertices)
        vertices.extend(((x, 0, 0.5), (x + 1, 0, 0.5), (x, 1, 0.5)))
        faces_b.append((base, base + 1, base + 2))

    calls = 0
    original = mesh_collision._triangle_distance

    def counted_distance(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(mesh_collision, "_triangle_distance", counted_distance)
    report = check_triangle_mesh_collision(
        np.asarray(vertices, dtype=float), faces_a, faces_b, clearance=0.1,
    )
    assert report.valid and report.intersections == ()
    assert report.minimum_distance == pytest.approx(0.5)
    assert calls < face_count * face_count // 4


def test_empty_inputs_are_valid_and_have_no_finite_pair_distance():
    vertices = np.empty((0, 3), dtype=float)
    report = check_triangle_mesh_collision(vertices, np.empty((0, 3), dtype=int))
    assert report.valid and report.intersections == ()
    assert report.minimum_distance == float("inf") and report.reason is None


@pytest.mark.parametrize(("vertices", "faces", "reason"), (
    (np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, np.nan))), ((0, 1, 2),), "mesh_a_vertices_non_finite"),
    (np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0))), ((0, 1, 3),), "mesh_a_index_out_of_range"),
    (np.asarray(((0, 0, 0), (1, 0, 0), (2, 0, 0))), ((0, 1, 2),), "mesh_a_degenerate_triangle"),
    (np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0))), ((0.0, 1.0, 2.0),), "mesh_a_indices_not_integer"),
))
def test_rejects_invalid_mesh_data(vertices, faces, reason):
    report = check_triangle_mesh_collision(vertices, faces)
    assert not report.valid and report.intersections == ()
    assert report.minimum_distance == float("inf") and report.reason == reason


def test_rejects_invalid_clearance_and_mesh_shapes():
    vertices = np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0)), dtype=float)
    assert check_triangle_mesh_collision(vertices, ((0, 1, 2),), clearance=-1).reason == "clearance_invalid"
    assert check_triangle_mesh_collision(vertices, ((0, 1),)).reason == "mesh_a_triangles_shape"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
