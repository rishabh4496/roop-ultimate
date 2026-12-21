"""Deterministic synthetic tests for the isolated Stage 6B optics reference."""

import hashlib
import os
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.contracts import Calibration  # noqa: E402
from roop.engine3d.optics_occlusion import (  # noqa: E402
    add_intensity_noise_difference,
    exposure_blur,
    exposure_from_shutter_angle,
    gaussian_defocus,
    intensity_noise_variance_difference,
    linearized_projected_displacement,
    projected_displacement,
    projected_motion_jacobian,
    shutter_kernel,
)
from roop.engine3d.projection import project_camera_points  # noqa: E402


def _calibration():
    return Calibration(
        image_size=(640, 480),
        K=np.array(((500.0, 0.0, 320.0), (0.0, 510.0, 240.0), (0.0, 0.0, 1.0))),
        distortion=None,
        crop_transform=np.eye(3),
        rectified=True,
        shot_id="synthetic-optics",
        metric_quality="assumed",
    )


def test_projected_jacobian_matches_finite_difference():
    calibration = _calibration()
    point = np.array((0.25, -0.12, 2.2), dtype=np.float64)
    jacobian = projected_motion_jacobian(point, calibration, 0.05)
    delta = 1e-6
    numerical = np.column_stack(
        [
            (project_camera_points(point + np.eye(3)[axis] * delta, calibration, 0.05).pixels
             - project_camera_points(point - np.eye(3)[axis] * delta, calibration, 0.05).pixels)
            / (2.0 * delta)
            for axis in range(3)
        ]
    )
    np.testing.assert_allclose(jacobian, numerical, rtol=1e-6, atol=1e-6)


def test_exact_projected_displacement_matches_endpoint_projection():
    calibration = _calibration()
    point = np.array((0.3, 0.1, 2.0))
    delta = np.array((0.2, -0.05, 0.4))
    endpoints = project_camera_points(np.stack((point, point + delta)), calibration, 0.05)
    np.testing.assert_allclose(projected_displacement(point, delta, calibration, 0.05), endpoints.pixels[1] - endpoints.pixels[0])
    cropped = Calibration(
        image_size=(640, 480),
        K=calibration.K,
        distortion=None,
        crop_transform=np.array(((0.5, 0.0, -12.0), (0.0, 0.75, 8.0), (0.0, 0.0, 1.0))),
        rectified=True,
        shot_id="synthetic-optics-crop",
        metric_quality="assumed",
    )
    previous_pixel = project_camera_points(point, calibration, 0.05).pixels
    current_pixel = project_camera_points(point + delta, cropped, 0.05).pixels
    np.testing.assert_allclose(
        projected_displacement(point, delta, calibration, 0.05, current_calibration=cropped),
        current_pixel - previous_pixel,
    )
    assert not np.allclose(
        projected_displacement(point, delta, calibration, 0.05),
        linearized_projected_displacement(point, delta, calibration, 0.05),
    )
    with pytest.raises(ValueError, match="front of z_near"):
        projected_displacement(point, (0.0, 0.0, -3.0), calibration, 0.05)


def test_shutter_angle_uses_explicit_interval_and_rejects_invalid_time():
    assert exposure_from_shutter_angle(1.0 / 24.0, 180.0) == pytest.approx(1.0 / 48.0)
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        exposure_from_shutter_angle(0.0, 180.0)


def test_constant_velocity_shutter_kernel_has_box_shutter_endpoints():
    offsets, weights = shutter_kernel((4.0, -2.0), 0.5, samples=5)
    np.testing.assert_allclose(offsets[[0, -1]], ((-1.0, 0.5), (1.0, -0.5)))
    np.testing.assert_allclose(weights, np.full(5, 0.2))
    np.testing.assert_allclose(offsets.mean(axis=0), 0.0, atol=1e-15)


def test_exposure_blur_zero_exposure_is_exact_noop():
    rgb = np.arange(60.0).reshape(4, 5, 3)
    alpha = np.linspace(0.0, 1.0, 20).reshape(4, 5)
    out_rgb, out_alpha = exposure_blur(rgb, alpha, (4.0, 0.0), 0.0, dt=0.04)
    np.testing.assert_array_equal(out_rgb, rgb)
    np.testing.assert_array_equal(out_alpha, alpha)


def test_exposure_blur_uses_constant_velocity_trajectory():
    alpha = np.zeros((7, 9), dtype=np.float64)
    alpha[3, 4] = 1.0
    premultiplied = np.repeat(alpha[..., None], 3, axis=2)
    blurred_rgb, blurred_alpha = exposure_blur(
        premultiplied, alpha, (4.0, 0.0), 0.5, dt=0.04, samples=5
    )
    offsets, weights = shutter_kernel((4.0, 0.0), 0.5, samples=5)
    expected = np.zeros_like(alpha)
    # Fractional pixel shifts use bilinear integration at both neighboring pixels.
    for offset, weight in zip(offsets, weights):
        position = 4.0 + offset[0]
        left = int(np.floor(position))
        fraction = position - left
        expected[3, left] += weight * (1.0 - fraction)
        expected[3, left + 1] += weight * fraction
    np.testing.assert_allclose(blurred_alpha, expected)
    np.testing.assert_allclose(blurred_rgb[..., 0], blurred_alpha)


def test_exposure_blur_falls_back_for_cut_occlusion_and_acceleration():
    rgb = np.ones((5, 5, 3))
    alpha = np.ones((5, 5))
    for options in (
        {"cut": True},
        {"occlusion_intersects": True},
        {"acceleration_px_per_s2": (100.0, 0.0)},
    ):
        out_rgb, out_alpha = exposure_blur(rgb, alpha, (8.0, 0.0), 0.5, **options)
        np.testing.assert_array_equal(out_rgb, rgb)
        np.testing.assert_array_equal(out_alpha, alpha)
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        exposure_blur(rgb, alpha, (1.0, 0.0), 0.1, dt=0.0)


def test_exposure_blur_does_not_add_motion_blur_to_blurrier_swap():
    rgb = np.zeros((5, 5, 3))
    alpha = np.zeros((5, 5))
    rgb[2, 2] = 1.0
    alpha[2, 2] = 1.0
    before = exposure_blur(rgb, alpha, (1.0, 0.0), 0.1, swap_blur_variance_px2=1.0)
    np.testing.assert_array_equal(before[0], rgb)
    np.testing.assert_array_equal(before[1], alpha)


def test_premultiplied_exposure_blur_has_no_black_edge():
    alpha = np.zeros((9, 9), dtype=np.float64)
    alpha[4, 4] = 1.0
    premultiplied = np.repeat(alpha[..., None], 3, axis=2)
    blurred_rgb, blurred_alpha = exposure_blur(premultiplied, alpha, (4.0, 0.0), 0.5, samples=7)
    support = blurred_alpha > 1e-8
    np.testing.assert_allclose(blurred_rgb[support] / blurred_alpha[support, None], 1.0, atol=1e-12)


def test_gaussian_defocus_requires_psd_covariance_and_skips_blurrier_swap():
    rgb = np.zeros((9, 9, 3))
    alpha = np.zeros((9, 9))
    rgb[4, 4] = 1.0
    alpha[4, 4] = 1.0
    with pytest.raises(ValueError, match="positive semidefinite"):
        gaussian_defocus(rgb, alpha, ((1.0, 2.0), (2.0, 1.0)))
    with pytest.raises(ValueError, match="symmetric"):
        gaussian_defocus(rgb, alpha, ((1.0, 0.1), (0.0, 1.0)))
    out = gaussian_defocus(rgb, alpha, np.eye(2), 2.0 * np.eye(2))
    np.testing.assert_array_equal(out[0], rgb)
    np.testing.assert_array_equal(out[1], alpha)
    assert gaussian_defocus(rgb, alpha, np.eye(2))[1].sum() == pytest.approx(1.0)


def test_intensity_noise_variance_is_nonnegative_and_intensity_dependent():
    image = np.zeros((1, 3, 3), dtype=np.float64)
    image[0, 1] = 0.5
    image[0, 2] = 1.0
    variance = intensity_noise_variance_difference(image, (0.01, 0.04), (0.0, 0.0))
    assert variance[0, 0] < variance[0, 1] < variance[0, 2]
    assert np.all(intensity_noise_variance_difference(image, (0.0, 0.0), (0.01, 0.04)) == 0.0)


def _identity_seed(project, shot, track, frame_index, pts, config):
    identity = "|".join((project, shot, track, str(frame_index), str(pts), config)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")


def test_noise_addition_is_deterministic_for_identity_and_pts():
    image = np.full((32, 32, 3), 0.5, dtype=np.float64)
    identity = ("project-a", "shot-3", "track-7", 12, 1.25, "config-v1")
    seed = _identity_seed(*identity)
    first = add_intensity_noise_difference(image, (0.01, 0.04), (0.0, 0.0), rng_seed=seed)
    second = add_intensity_noise_difference(image, (0.01, 0.04), (0.0, 0.0), rng_seed=seed)
    np.testing.assert_array_equal(first, second)
    changed_pts_seed = _identity_seed("project-a", "shot-3", "track-7", 12, 1.5, "config-v1")
    changed_pts = add_intensity_noise_difference(
        image, (0.01, 0.04), (0.0, 0.0), rng_seed=changed_pts_seed
    )
    assert not np.array_equal(first, changed_pts)
    variants = (
        ("project-b", "shot-3", "track-7", 12, 1.25, "config-v1"),
        ("project-a", "shot-4", "track-7", 12, 1.25, "config-v1"),
        ("project-a", "shot-3", "track-8", 12, 1.25, "config-v1"),
        ("project-a", "shot-3", "track-7", 13, 1.25, "config-v1"),
        ("project-a", "shot-3", "track-7", 12, 1.25, "config-v2"),
    )
    for variant in variants:
        output = add_intensity_noise_difference(
            image, (0.01, 0.04), (0.0, 0.0), rng_seed=_identity_seed(*variant)
        )
        assert not np.array_equal(first, output)
    np.testing.assert_array_equal(
        add_intensity_noise_difference(
            image, (0.0, 0.0), (0.01, 0.04), rng_seed=seed
        ),
        image,
    )
    with pytest.raises(ValueError, match="rng_seed must be a non-negative integer"):
        add_intensity_noise_difference(
            image, (0.01, 0.04), (0.0, 0.0), rng_seed=-1
        )


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
