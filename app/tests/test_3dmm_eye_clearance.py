import numpy as np
import pytest

from roop.engine3d.eye_clearance import solve_eye_clearance


def _solve(vertices, lids, triangles=(), **kwargs):
    return solve_eye_clearance(
        np.asarray(vertices, dtype=np.float64),
        np.zeros(3),
        np.eye(3),
        np.asarray(lids, dtype=np.int64),
        np.asarray(triangles, dtype=np.int64).reshape((-1, 3)),
        0.5,
        **kwargs,
    )


def test_projects_only_explicit_lid_vertices_and_leaves_clear_vertices_alone():
    vertices = np.array([
        [-0.1, -0.1, 0.6],
        [0.1, -0.1, 0.6],
        [0.0, 0.1, 0.6],
        [0.0, 0.0, 0.4],
        [0.0, 0.0, 0.8],
    ])

    result = _solve(vertices, [3, 4], [[0, 1, 2]])

    assert result.valid
    assert result.collisions == ()
    assert np.array_equal(result.vertices_H[[0, 1, 2]], vertices[[0, 1, 2]])
    assert np.linalg.norm(result.vertices_H[3]) == pytest.approx(0.5007)
    assert np.array_equal(result.vertices_H[4], vertices[4])


def test_aspherical_corneal_bulge_controls_radial_surface():
    result = _solve([[0.0, 0.0, 0.5]], [0], corneal_radii=[0.4, 0.4, 0.6])

    assert result.valid
    assert result.vertices_H[0, 2] == pytest.approx(0.6007)


def test_near_zero_direction_is_invalid_without_guessing_a_axis():
    vertices = np.array([[0.0, 0.0, 0.0]])

    result = _solve(vertices, [0])

    assert not result.valid
    assert result.reason == "lid_vertex_near_eye_center"
    assert np.array_equal(result.vertices_H, vertices)


def test_blink_chord_collision_rolls_back_even_after_vertex_projection():
    vertices = np.array([
        [0.2, 0.0, np.sqrt(0.12)],
        [-0.2, 0.0, np.sqrt(0.12)],
        [0.0, 0.2, np.sqrt(0.12)],
    ])

    result = _solve(vertices, [0, 1, 2], [[0, 1, 2]])

    assert not result.valid
    assert result.reason == "lid_triangles_intersect_eye_surface"
    assert result.collisions == (0,)
    assert np.array_equal(result.vertices_H, vertices)


@pytest.mark.parametrize(
    ("vertices", "lids", "triangles", "kwargs", "reason"),
    [
        ([[0.0, 0.0, np.nan]], [0], [], {}, "vertices_or_center_non_finite"),
        ([[0.0, 0.0, 0.6]], [1], [], {}, "lid_index_out_of_range"),
        ([[0.0, 0.0, 0.6]], [0], [], {"clearance_m": -0.1}, "clearance_invalid"),
        ([[0.0, 0.0, 0.6]], [0], [], {"corneal_radii": [0.4, 0.0, 0.6]}, "corneal_radii_invalid"),
    ],
)
def test_invalid_geometry_and_radii_fail_closed(vertices, lids, triangles, kwargs, reason):
    result = _solve(vertices, lids, triangles, **kwargs)

    assert not result.valid
    assert result.reason == reason
    assert result.collisions == ()


def test_radial_clearance_does_not_pull_an_already_clear_vertex_inward():
    vertex = np.array([[0.0, 0.0, 0.8]])

    result = _solve(vertex, [0])

    assert result.valid
    assert np.array_equal(result.vertices_H, vertex)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
