"""Synthetic CPU oracle tests for Stage 5 surface rasterization."""

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.contracts import Calibration  # noqa: E402
from roop.engine3d.projection import project_camera_points  # noqa: E402
from roop.engine3d.rasterizer import rasterize_mesh  # noqa: E402


def calibration(*, distortion=None, rectified=True, crop=None, size=(32, 32)):
    return Calibration(
        image_size=size,
        K=np.array(((10.0, 0.0, 16.0), (0.0, 10.0, 16.0), (0.0, 0.0, 1.0))),
        distortion=distortion,
        crop_transform=np.eye(3) if crop is None else crop,
        rectified=rectified,
        shot_id="synthetic",
        metric_quality="assumed",
        distortion_model="brown_conrady_5" if distortion is not None else None,
    )


def raster(vertices, faces=((0, 1, 2),), *, uv=None, uv_faces=None, cal=None, near=0.1):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    if uv is None:
        uv = np.array(((0., 0.), (1., 0.), (0., 1.)))
    if uv_faces is None:
        uv_faces = np.tile(np.arange(3), (len(faces), 1))
    normals = np.tile((0., 0., -1.), (len(vertices), 1))
    return rasterize_mesh(vertices, normals, faces, np.asarray(uv, dtype=np.float64),
                          np.asarray(uv_faces, dtype=np.int32), cal or calibration(), (32, 32), z_near=near)


def test_known_triangle_covers_interior_and_interpolates_attributes():
    out = raster(((-0.8, -0.8, 2.), (0.8, -0.8, 2.), (-0.8, 0.8, 2.)))
    assert out.coverage[14, 14]
    assert out.face_id[14, 14] == 0
    assert out.alpha[14, 14] == 1
    assert out.camera_z[14, 14] == pytest.approx(2.)
    np.testing.assert_allclose(out.normal[14, 14], (0, 0, -1))
    triangle = np.array(((-.8, -.8, 2.), (.8, -.8, 2.), (-.8, .8, 2.)))
    expected_view = -(out.barycentric[14, 14] @ triangle)
    expected_view /= np.linalg.norm(expected_view)
    np.testing.assert_allclose(out.view_direction[14, 14], expected_view)
    assert out.confidence[14, 14] == 1


def test_z_buffer_uses_camera_z_not_face_order_or_euclidean_range():
    vertices = ((-.8, -.8, 3.), (.8, -.8, 3.), (-.8, .8, 3.),
                (-.8, -.8, 2.), (.8, -.8, 2.), (-.8, .8, 2.))
    out = raster(vertices, ((0, 1, 2), (3, 4, 5)))
    assert out.face_id[14, 14] == 1
    assert out.camera_z[14, 14] == pytest.approx(2.)


def test_triangle_crossing_near_plane_is_clipped_and_keeps_valid_surface():
    out = raster(((-.8, -.8, .05), (.8, -.8, 1.), (-.8, .8, 1.)), near=.1)
    assert out.coverage.any()
    assert np.nanmin(out.camera_z) > .1
    assert np.all(np.isfinite(out.uv[out.coverage]))


def test_uv_faces_are_independent_at_a_geometry_seam():
    vertices = ((-.8, -.8, 2.), (.8, -.8, 2.), (-.8, .8, 2.), (.8, .8, 2.))
    tex = ((0., 0.), (1., 0.), (0., 1.), (.2, .3), (.4, .5), (.6, .7))
    out = raster(vertices, ((0, 1, 2), (1, 3, 2)), uv=tex, uv_faces=((0, 1, 2), (3, 4, 5)))
    assert out.coverage.any()
    first = out.uv[out.face_id == 0]
    second = out.uv[out.face_id == 1]
    assert first.size and second.size
    assert not np.allclose(first.mean(axis=0), second.mean(axis=0))


def test_barycentric_attribute_matches_perspective_correct_oracle():
    vertices = ((-.8, -.8, 1.), (1.6, -1.6, 2.), (-2.4, 2.4, 3.))
    cal = calibration()
    projected = project_camera_points(vertices, cal, .1).pixels
    xy = np.array((14.5, 14.5))
    mat = np.column_stack((projected, np.ones(3)))
    screen = np.linalg.solve(mat.T, (*xy, 1.))
    expected = screen / np.array((1., 2., 3.))
    expected /= expected.sum()
    out = raster(vertices, cal=cal)
    assert out.coverage[14, 14]
    np.testing.assert_allclose(out.barycentric[14, 14], expected, atol=1e-12)


def test_projection_uses_distortion_then_crop_chain():
    H = np.array(((.8, .1, 2.), (-.05, .9, 1.), (.001, 0., 1.)))
    cal = calibration(distortion=np.array((.01, -.001, .002, -.003, .0001)), rectified=False, crop=H)
    vertices = ((-.8, -.8, 2.), (.8, -.8, 2.), (-.8, .8, 2.))
    out = raster(vertices, cal=cal)
    px = project_camera_points(vertices, cal, .1).pixels
    assert out.coverage.any()
    assert px[:, 0].min() >= 0 and px[:, 1].min() >= 0
    center = np.rint(px.mean(axis=0) - 0.5).astype(int)
    assert out.coverage[center[1], center[0]]
    assert np.linalg.norm(out.view_direction[center[1], center[0]]) == pytest.approx(1.)


@pytest.mark.parametrize("vertices", (
    ((-.9, -.8, 1.2), (1.6, -1.3, 4.), (-.9, 1.4, 3.)),
    ((-.9, -.8, -.5), (1.6, -1.3, 4.), (-.9, 1.4, 3.)),  # one vertex behind the camera
))
@pytest.mark.parametrize("cal", (
    calibration(),
    calibration(distortion=np.array((-.25, .05, .001, -.001, 0.)), rectified=False),
    calibration(crop=np.array(((1., 0., 0.), (0., 1., 0.), (.02, .005, 1.)))),
    calibration(crop=np.array(((1., 0., 0.), (0., 1., 0.), (-.05, 0., 1.)))),  # horizon inside the image
))
def test_depth_and_coverage_match_exact_ray_intersections(cal, vertices):
    from scipy.optimize import fsolve

    vertices = np.array(vertices)
    out = raster(vertices, cal=cal)
    lens = replace(cal, K=np.eye(3), crop_transform=np.eye(3))
    expected = np.full((32, 32), np.nan)
    for y, x in np.ndindex(32, 32):
        q = np.linalg.inv(cal.crop_transform @ cal.K) @ (x + .5, y + .5, 1.)
        ray = q[:2] / q[2]
        if not cal.rectified:
            ray = fsolve(lambda n: project_camera_points((*n, 1.), lens, .1).pixels - ray, ray, xtol=1e-13)
        scaled = np.linalg.solve(vertices.T, (*ray, 1.))
        depth = 1. / scaled.sum()
        if depth > .1 and np.all(scaled * depth >= 0.):
            expected[y, x] = depth
    assert np.isfinite(expected).sum() > 20
    np.testing.assert_allclose(out.camera_z, expected, rtol=1e-9)


def test_degenerate_and_nonfinite_faces_are_rejected_without_poisoning_buffers():
    vertices = ((-.8, -.8, 2.), (0., 0., 2.), (.8, .8, 2.), (np.nan, 0., 2.))
    out = raster(vertices, ((0, 1, 2), (0, 3, 1)))
    assert not out.coverage.any()
    assert np.all(out.face_id == -1)
    assert np.isnan(out.camera_z).all()


def test_bad_indices_raise_instead_of_aliasing_numpy_negative_indices():
    with pytest.raises(ValueError, match="indices"):
        raster(((-.8, -.8, 2.), (.8, -.8, 2.), (-.8, .8, 2.)), ((-1, 1, 2),))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
