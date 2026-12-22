"""Unit tests for the isolated Stage 1 coordinate and raster contract."""

import os
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.contracts import Calibration  # noqa: E402
from roop.engine3d.projection import (  # noqa: E402
    CAMERA_FROM_HEAD,
    apply_homography,
    camera_depth_order,
    clip_triangle_near,
    head_rotation_to_camera,
    interpolate_perspective,
    normalize_vectors,
    origin_translation_from_pivot,
    pixel_center_rays,
    pivot_translation_from_origin,
    project_camera_points,
    projection_jacobian,
    perspective_correct_weights,
    smoothstep,
    transform_head_points,
    transform_head_points_about_pivot,
    transform_normals,
    view_direction,
)


def _calibration(*, rectified=True, distortion=None, crop=None):
    return Calibration(
        image_size=(640, 480),
        K=np.array(((100.0, 0.0, 320.0), (0.0, 200.0, 240.0), (0.0, 0.0, 1.0))),
        distortion=distortion,
        crop_transform=np.eye(3) if crop is None else crop,
        rectified=rectified,
        shot_id="synthetic-shot",
        metric_quality="assumed",
        distortion_model="brown_conrady_5" if distortion is not None else None,
    )


def test_head_camera_rotation_is_proper_and_round_trips_column_vectors():
    np.testing.assert_allclose(CAMERA_FROM_HEAD.T @ CAMERA_FROM_HEAD, np.eye(3))
    assert np.linalg.det(CAMERA_FROM_HEAD) == pytest.approx(1.0)
    Q = np.eye(3)
    R_ch = head_rotation_to_camera(Q)
    np.testing.assert_allclose(R_ch @ np.array((1.0, 2.0, 3.0)), (1.0, -2.0, -3.0))
    np.testing.assert_allclose(R_ch.T @ (R_ch @ np.array((0.4, -0.8, 1.2))), (0.4, -0.8, 1.2))


def test_frontal_surface_normal_points_toward_camera():
    R_ch = head_rotation_to_camera(np.eye(3))
    normal_C = transform_normals(np.array((0.0, 0.0, 1.0)), R_ch)
    point_C = np.array((0.0, 0.0, 2.0))
    assert float(normal_C @ view_direction(point_C)) > 0.0


def test_pivot_translation_conversions_preserve_same_transform():
    Q = np.eye(3)
    R_ch = head_rotation_to_camera(Q)
    pivot = np.array((0.2, -0.1, 0.3))
    t = np.array((0.0, 0.0, 3.0))
    vertices = np.array(((0.2, 0.1, 0.0), (-0.1, 0.4, 0.2)))
    t_p = pivot_translation_from_origin(R_ch, pivot, t)
    np.testing.assert_allclose(origin_translation_from_pivot(R_ch, pivot, t_p), t)
    np.testing.assert_allclose(
        transform_head_points(vertices, R_ch, t),
        transform_head_points_about_pivot(vertices, pivot, R_ch, t_p),
    )


def test_known_camera_point_projects_to_expected_full_frame_pixel():
    result = project_camera_points(np.array((1.0, 2.0, 4.0)), _calibration(), 0.05)
    assert bool(result.valid)
    np.testing.assert_allclose(result.pixels, (345.0, 340.0))


def test_crop_homography_and_a_times_k_recover_full_frame_pixels():
    crop = np.array(((0.5, 0.0, -10.0), (0.0, 0.75, -20.0), (0.0, 0.0, 1.0)))
    point_C = np.array((1.0, 2.0, 4.0))
    full = project_camera_points(point_C, _calibration(), 0.05).pixels
    cropped = project_camera_points(point_C, _calibration(crop=crop), 0.05).pixels
    np.testing.assert_allclose(cropped, apply_homography(full, crop))
    np.testing.assert_allclose(apply_homography(cropped, np.linalg.inv(crop)), full)


def test_brown_conrady_projection_is_consistent_and_rectified_path_is_pinhole():
    coefficients = np.array((0.1, -0.02, 0.001, -0.002, 0.0001))
    point = np.array((0.7, -0.4, 2.0))
    raw = project_camera_points(point, _calibration(rectified=False, distortion=coefficients), 0.05)
    rectified = project_camera_points(point, _calibration(rectified=True, distortion=coefficients), 0.05)

    x, y = point[:2] / point[2]
    k1, k2, p1, p2, k3 = coefficients
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    np.testing.assert_allclose(raw.pixels, (100.0 * xd + 320.0, 200.0 * yd + 240.0))
    np.testing.assert_allclose(rectified.pixels, (100.0 * x + 320.0, 200.0 * y + 240.0))
    assert not np.allclose(raw.pixels, rectified.pixels)


def test_unrectified_unknown_distortion_is_rejected():
    with pytest.raises(ValueError, match="known distortion"):
        project_camera_points(np.array((0.0, 0.0, 1.0)), _calibration(rectified=False), 0.05)


def test_points_past_the_lens_fold_are_invalid_instead_of_landing_inside_the_image():
    calibration = _calibration(rectified=False, distortion=np.array((-0.3, 0.0, 0.0, 0.0, 0.0)))
    result = project_camera_points(np.array(((0.2, 0.0, 1.0), (1.0, 0.0, 1.0), (1.7, 0.0, 1.0))), calibration, 0.05)
    np.testing.assert_array_equal(result.valid, (True, True, False))  # the fold is at r = 1/sqrt(0.9)
    assert np.isnan(result.pixels[2]).all()


def test_undistortion_finds_the_ray_inside_the_fold_under_a_projective_crop():
    calibration = Calibration(
        image_size=(46, 26), K=np.array(((27.58, 0.0, 22.0), (0.0, 27.58, 13.0), (0.0, 0.0, 1.0))),
        distortion=np.array((0.3092, 0.079, -0.0035, 0.0047, -0.028)), distortion_model="brown_conrady_5",
        crop_transform=np.array(((-1.397, 0.1356, 20.6485), (0.1431, 1.9243, 7.6929), (-0.0264, -0.0038, 1.0))),
        rectified=False, shot_id="synthetic-shot", metric_quality="assumed",
    )
    ray = pixel_center_rays(calibration, (46, 26))[0, 39]
    assert np.linalg.norm(ray[:2]) == pytest.approx(1.54, abs=0.01)
    np.testing.assert_allclose(project_camera_points(ray, calibration, 0.05).pixels, (39.5, 0.5), atol=1e-9)


def test_near_plane_points_are_marked_invalid_without_dividing_by_z():
    result = project_camera_points(
        np.array(((0.1, 0.2, 0.05), (0.1, 0.2, 1.0))), _calibration(), 0.05
    )
    np.testing.assert_array_equal(result.valid, (False, True))
    assert np.isnan(result.pixels[0]).all()
    assert np.isfinite(result.pixels[1]).all()


def test_triangle_is_clipped_at_near_plane_instead_of_dropping_vertices():
    near = 0.05
    clipped = clip_triangle_near(
        np.array(((0.0, 0.0, 0.01), (1.0, 0.0, 1.0), (0.0, 1.0, 2.0))), near
    )
    assert clipped.shape == (4, 3)
    assert np.all(clipped[:, 2] > near)
    assert np.count_nonzero(clipped[:, 2] == np.nextafter(near, np.inf)) == 2


def test_camera_depth_order_uses_z_not_euclidean_distance():
    points = np.array(((100.0, 0.0, 2.0), (0.0, 0.0, 3.0)))
    np.testing.assert_array_equal(camera_depth_order(points), (0, 1))
    assert np.linalg.norm(points[1]) < np.linalg.norm(points[0])


def test_perspective_correct_weights_depth_and_attribute_interpolation():
    bary = np.array((0.2, 0.3, 0.5))
    depths = np.array((1.0, 2.0, 4.0))
    weights, depth = perspective_correct_weights(bary, depths)
    expected = bary / depths
    expected /= expected.sum()
    np.testing.assert_allclose(weights, expected)
    assert depth == pytest.approx(1.0 / np.sum(bary / depths))
    uv = np.array(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    np.testing.assert_allclose(interpolate_perspective(bary, depths, uv), expected[1:])
    normals = np.array(((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    interpolated_normal = interpolate_perspective(bary, depths, normals, normalize=True)
    np.testing.assert_allclose(np.linalg.norm(interpolated_normal), 1.0)


@pytest.mark.parametrize(
    "calibration",
    [
        _calibration(),
        _calibration(
            rectified=False,
            distortion=np.array((0.08, -0.01, 0.001, -0.002, 0.0002)),
            crop=np.array(((1.1, 0.03, -4.0), (0.02, 0.9, 8.0), (0.0001, -0.0002, 1.0))),
        ),
    ],
)
def test_projection_jacobian_matches_finite_differences(calibration):
    point = np.array((0.3, -0.15, 2.4), dtype=np.float64)
    analytic = projection_jacobian(point, calibration, 0.05)
    numeric = np.empty((2, 3), dtype=np.float64)
    step = 1e-6
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        plus = project_camera_points(point + delta, calibration, 0.05).pixels
        minus = project_camera_points(point - delta, calibration, 0.05).pixels
        numeric[:, axis] = (plus - minus) / (2.0 * step)
    np.testing.assert_allclose(analytic, numeric, rtol=2e-6, atol=2e-6)


def test_invalid_zero_length_vectors_and_smoothstep_bounds():
    with pytest.raises(ValueError, match="non-zero"):
        normalize_vectors(np.zeros(3))
    values = smoothstep(0.0, 1.0, np.array((-1.0, 0.5, 2.0)))
    np.testing.assert_allclose(values, (0.0, 0.5, 1.0))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
