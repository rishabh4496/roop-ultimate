"""Deterministic CPU-only Stage 4 eye-kinematics synthetic contracts."""

import os
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.contracts import Calibration  # noqa: E402
from roop.engine3d.eye_kinematics import (  # noqa: E402
    EyeKinematicsConfig,
    EyeRig,
    GazeObservations,
    solve_binocular_gaze,
)
from roop.engine3d.kinematics import so3_exp  # noqa: E402
from roop.engine3d.projection import project_camera_points  # noqa: E402


C = np.diag((1.0, -1.0, -1.0))
K = np.asarray(((800.0, 0.0, 320.0), (0.0, 810.0, 240.0), (0.0, 0.0, 1.0)))
CALIBRATION = Calibration(
    image_size=(640, 480), K=K, distortion=None, crop_transform=np.eye(3),
    rectified=True, shot_id="synthetic-eye-shot", metric_quality="calibrated",
)
Q = C.copy()
T = np.asarray((0.0, 0.0, 0.72))


def _rig(centers=None, *, offsets=None, radii=None, source_centers=None):
    centers = np.asarray(((0.032, 0.0, 0.0), (-0.032, 0.0, 0.0)) if centers is None else centers,
                         dtype=np.float64)
    pupil_offsets = np.asarray((0.012, 0.012) if offsets is None else offsets, dtype=np.float64)
    if pupil_offsets.shape == (2, 3):
        pupil_offsets = np.linalg.norm(pupil_offsets, axis=1)
    return EyeRig(
        socket_centers=centers,
        source_socket_centers=centers.copy() if source_centers is None else np.asarray(source_centers),
        local_primary_frames=np.tile(np.eye(3), (2, 1, 1)),
        pupil_offsets=pupil_offsets,
        eye_radii=np.asarray((0.012, 0.012) if radii is None else radii, dtype=np.float64),
    )


def _rotation_from_z(direction):
    """Shortest proper rotation carrying local +Z onto direction."""
    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    z = np.asarray((0.0, 0.0, 1.0))
    cross = np.cross(z, direction)
    cosine = float(np.dot(z, direction))
    if np.linalg.norm(cross) < 1e-12:
        return np.eye(3) if cosine > 0.0 else np.diag((1.0, -1.0, -1.0))
    axis = cross / np.linalg.norm(cross)
    skew = np.asarray(((0.0, -axis[2], axis[1]), (axis[2], 0.0, -axis[0]),
                       (-axis[1], axis[0], 0.0)))
    angle = np.arctan2(np.linalg.norm(cross), cosine)
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _observations(rig, fixation_camera, *, visibility=(1.0, 1.0), confidence=(1.0, 1.0), Q_=Q, t_=T):
    """Project pupils from known 3-D eye rotations aimed at one fixation."""
    Rch = np.asarray(Q_) @ C
    pupils = []
    fixations = np.asarray(fixation_camera, dtype=np.float64)
    for index, center in enumerate(rig.socket_centers):
        socket_camera = Rch @ center + t_
        fixation = fixations if fixations.shape == (3,) else fixations[index]
        gaze_camera = fixation - socket_camera
        gaze_head = Rch.T @ (gaze_camera / np.linalg.norm(gaze_camera))
        local_rotation = _rotation_from_z(gaze_head)
        pupil_offset = np.asarray((0.0, 0.0, rig.pupil_offsets[index]))
        pupil_camera = Rch @ (center + local_rotation @ pupil_offset) + t_
        pupils.append(pupil_camera)
    xy = project_camera_points(np.asarray(pupils), CALIBRATION, z_near=0.01).pixels
    return GazeObservations(pupil_xy=xy, confidence=np.asarray(confidence), visibility=np.asarray(visibility))


def _solve(rig, observations, *, eta=0.0, Q_=Q, t_=T, d_face_px=200.0,
           config=None, previous=None):
    return solve_binocular_gaze(
        rig, observations, CALIBRATION, Q_, t_, d_face_px, eta=eta,
        config=config, previous=previous,
    )


def test_forward_and_oblique_convergence_use_actual_eye_directions_and_zero_listing_torsion():
    rig = _rig()
    for fixation in (np.asarray((0.0, 0.0, 0.90)), np.asarray((0.075, -0.018, 0.90))):
        result = _solve(rig, _observations(rig, fixation))
        assert result.status == "solved"
        assert result.fixation_status == "valid"
        assert result.fixation_point_camera is not None
        np.testing.assert_allclose(result.fixation_point_camera, fixation, atol=0.008)
        assert np.max(np.linalg.norm(result.residuals_px, axis=1)) < 1.5
        assert result.diagnostics["gamma_rad"] > 0.0
        assert np.isfinite(result.rotations).all()
        np.testing.assert_allclose(np.linalg.det(result.rotations), np.ones(2), atol=1e-6)
        # Listing's plane constraint: each solved gaze has zero torsion about its
        # own local primary axis (the local +Z frame axis).
        for rotation in result.rotations:
            assert abs(rotation[0, 1] - rotation[1, 0]) < 1e-5


def test_neutral_head_forward_gaze_reaches_positive_depth_fixation_toward_camera():
    rig = _rig()
    neutral_Q = np.eye(3)
    fixation = np.asarray((0.0, 0.0, 0.40))
    observations = _observations(rig, fixation, Q_=neutral_Q)
    result = _solve(rig, observations, Q_=neutral_Q)

    assert result.status == "solved"
    assert result.fixation_status == "valid"
    assert result.fixation_point_camera is not None
    np.testing.assert_allclose(result.fixation_point_camera, fixation, atol=0.008)
    assert result.fixation_point_camera[2] > 0.05
    assert result.fixation_point_camera[2] < T[2]


def test_near_and_distant_forward_fixations_are_finite_and_distant_is_near_parallel():
    rig = _rig()
    near = _solve(rig, _observations(rig, (0.0, 0.0, 0.90)))
    far = _solve(rig, _observations(rig, (0.0, 0.0, 8.0)))
    assert near.status == far.status == "solved"
    assert np.isfinite(near.rotations).all() and np.isfinite(far.rotations).all()
    assert far.convergence_error_rad is not None
    assert near.convergence_error_rad is not None
    assert far.convergence_error_rad < near.convergence_error_rad
    assert abs(far.diagnostics["gamma_rad"]) < abs(near.diagnostics["gamma_rad"])


def test_near_parallel_rays_report_indeterminate_fixation():
    rig = _rig()
    result = _solve(rig, _observations(rig, (0.0, 0.0, 1.0e7)))
    assert result.fixation_status == "near_parallel_distant_or_indeterminate"
    assert result.status == "solved"
    assert result.fixation_point_camera is None


def test_divergent_rays_are_unknown():
    rig = _rig()
    divergent = _observations(rig, ((0.3, 0.0, 1.2), (-0.3, 0.0, 1.2)))
    result = _solve(rig, divergent)
    assert result.fixation_status == "divergent_or_backward"
    assert result.fixation_point_camera is None
def test_skew_rays_do_not_publish_a_fixation():
    rig = _rig()
    observations = _observations(rig, ((0.0, -0.08, 1.2), (0.0, 0.11, 1.8)))
    result = _solve(rig, observations)
    assert result.fixation_status == "skew_rays"
    assert result.fixation_point_camera is None




def test_one_eye_infers_gaze_but_both_hidden_remain_unknown():
    rig = _rig()
    one = _solve(rig, _observations(rig, (0.02, 0.01, 0.90), visibility=(1.0, 0.0)))
    hidden = _solve(rig, _observations(rig, (0.02, 0.01, 0.90), visibility=(0.0, 0.0)))
    assert one.status == "degraded_one_eye"
    assert one.confidence > 0.0
    assert one.fixation_status == "requires_two_observed_eyes"
    assert hidden.status == "unknown"
    assert hidden.fixation_status == "requires_two_observed_eyes"
    assert hidden.fixation_point_camera is None


def test_eye_side_order_is_explicit_and_swapped_observations_do_not_relabel_rig():
    rig = _rig()
    observations = _observations(rig, (0.055, -0.01, 0.90))
    swapped = GazeObservations(
        pupil_xy=observations.pupil_xy[::-1].copy(),
        confidence=observations.confidence[::-1].copy(),
        visibility=observations.visibility[::-1].copy(),
    )
    expected = _solve(rig, observations)
    crossed = _solve(rig, swapped)
    assert expected.status == "solved"
    assert crossed.status in ("unknown", "invalid", "solved")
    if crossed.status == "solved":
        assert np.linalg.norm(crossed.rotations - expected.rotations) > 1e-3


def test_invalid_ipd_nonfinite_observations_and_low_confidence_never_claim_solved():
    coincident = _rig(centers=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    observations = _observations(coincident, (0.0, 0.0, 0.90))
    with pytest.raises(ValueError):
        _solve(coincident, observations)

    rig = _rig()
    valid = _observations(rig, (0.0, 0.0, 0.90))
    with pytest.raises(ValueError):
        GazeObservations(
            pupil_xy=np.asarray(((np.nan, 0.0), (320.0, 240.0))),
            confidence=np.ones(2), visibility=np.ones(2),
        )
    low = _observations(rig, (0.0, 0.0, 0.90), confidence=(0.001, 0.001))
    low_result = _solve(rig, low)
    assert low_result.status == "unknown"
    assert low_result.fixation_status == "low_confidence"
    zero_confidence = _observations(rig, (0.0, 0.0, 0.90), confidence=(0.0, 0.0))
    zero_threshold = EyeKinematicsConfig(minimum_observation_confidence=0.0)
    zero_weight_result = _solve(rig, zero_confidence, config=zero_threshold)
    assert zero_weight_result.status == "unknown"
    assert zero_weight_result.fixation_status == "low_confidence"


def test_both_hidden_hold_and_decay_previous_reliable_gaze_as_unknown():
    rig = _rig()
    observed = _solve(rig, _observations(rig, (0.07, 0.03, 1.0)))
    hidden_obs = _observations(rig, (0.07, 0.03, 1.0), visibility=(0.0, 0.0))
    config = EyeKinematicsConfig(unknown_gaze_decay=0.8)
    result = _solve(rig, hidden_obs, previous=observed, config=config)

    assert observed.status == "solved"
    assert result.status == "unknown"
    assert result.fixation_status == "requires_two_observed_eyes"
    assert result.diagnostics["prior_used"] is True
    assert result.diagnostics["prior_decay"] == pytest.approx(0.8)
    expected_angles = np.asarray(observed.diagnostics["per_eye_angles_rad"]) * 0.8
    np.testing.assert_allclose(result.diagnostics["per_eye_angles_rad"], expected_angles, atol=1e-8)
    expected_rotations = np.asarray([so3_exp((alpha, phi, 0.0)) for alpha, phi in expected_angles])
    np.testing.assert_allclose(result.rotations, expected_rotations, atol=1e-8)


def test_eta_is_bounded_and_projection_returns_calibrated_crop_pixels():
    rig = _rig()
    observations = _observations(rig, (0.0, 0.0, 0.90))
    for eta in (0.0, 0.125, 0.25):
        assert _solve(rig, observations, eta=eta).status in ("solved", "degraded_one_eye")
    for eta in (-0.01, 0.25001):
        with pytest.raises((TypeError, ValueError)):
            _solve(rig, observations, eta=eta)

    point = np.asarray(((0.1, -0.05, 2.0),))
    projected = project_camera_points(point, CALIBRATION, z_near=0.01)
    np.testing.assert_allclose(projected.pixels, ((360.0, 219.75),), atol=1e-8)
    assert projected.valid.tolist() == [True]
    behind = project_camera_points(np.asarray(((0.0, 0.0, -1.0),)), CALIBRATION, z_near=0.01)
    assert behind.valid.tolist() == [False]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
