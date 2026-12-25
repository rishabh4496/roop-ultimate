"""Stage 2 adapters for the 3DMM pose solver: rotation step, observations, flow evidence."""

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
for directory in (APP_DIR, TEST_DIR):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from roop import face_util  # noqa: E402
from roop.engine3d.flow_confidence import forward_backward_confidence  # noqa: E402
from roop.engine3d.kinematics import so3_geodesic_error  # noqa: E402
from roop.engine3d.pose_solver import PoseFrame, PoseSolver, _temporal_prediction  # noqa: E402
from roop.engine3d.stage2_prior import (  # noqa: E402
    flow_evidence,
    landmark_observations,
    rotation,
    rotation_step,
)


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
from test_3dmm_pose_solver import _config, _frame_for_pose, _pose_fixture  # noqa: E402

# Nose-forward face in camera axes (x right, y down, z forward); the nose tip is nearest the camera.
NOSE_FACE = np.array((
    (0.0, 0.0, -0.10),    # nose tip
    (0.0, -0.05, 0.0),    # forehead, image-up
    (0.0, 0.06, 0.0),     # chin
    (-0.07, 0.0, 0.0),    # left cheek
    (0.07, 0.0, 0.0),     # right cheek
))
FACE_DISTANCE = 0.7
TRANSLATION = np.asarray((0.0, 0.0, 0.72))


def _image(points):
    camera = points + np.array((0.0, 0.0, FACE_DISTANCE))
    return camera[:, :2] / camera[:, 2:3]


def test_rotation_is_proper_and_has_the_right_signs():
    R = rotation(0.0, 0.0, 0.0)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
    for angles in ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0), (-25.0, 14.0, 33.0)):
        R = rotation(*angles)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)

    nose_yaw = _image(NOSE_FACE @ rotation(10.0, 0.0, 0.0).T)
    assert nose_yaw[0, 0] > 0.0                  # +yaw: nose moves to the image right
    nose_pitch = _image(NOSE_FACE @ rotation(0.0, 10.0, 0.0).T)
    assert nose_pitch[0, 1] > 0.0                # +pitch: face tilts down, nose moves down
    roll = _image(NOSE_FACE @ rotation(0.0, 0.0, 10.0).T)
    assert roll[1, 0] < 0.0 and roll[2, 0] > 0.0  # +roll: top moves left, bottom right (counter-clockwise)


@pytest.mark.parametrize("angles", ((20.0, 10.0, 15.0), (-40.0, -15.0, 30.0), (50.0, 5.0, -20.0), (0.0, 0.0, 25.0)))
def test_rotation_is_the_inverse_of_the_five_point_solver_stage_2_uses(angles):
    head = np.linalg.pinv(face_util._REF5_PINV) * (1.0, 1.0, -1.0)     # its depth grows toward the viewer
    points = (head @ rotation(*angles).T)[:, :2] * 50.0 + 300.0
    assert face_util.solve_pose_5pt(points) == pytest.approx(angles, abs=1e-6)


def test_rotation_step_maps_the_before_pose_to_the_now_pose_and_detects_non_finite_input():
    before, now = (4.0, -3.0, 1.0), (9.0, 2.0, -2.0)
    step = rotation_step(before, now)
    np.testing.assert_allclose(step @ rotation(*before), rotation(*now), atol=1e-12)

    # A constant head-frame offset D (measured = true @ D) cancels in the step.
    offset = rotation(7.0, -4.0, 3.0)
    measured_before, measured_now = rotation(*before) @ offset, rotation(*now) @ offset
    np.testing.assert_allclose(measured_now @ measured_before.T, step, atol=1e-12)

    assert rotation_step((np.nan, 0.0, 0.0), now) is None
    assert rotation_step(before, (0.0, np.inf, 0.0)) is None


def test_landmark_observations_keep_visibility_and_drop_skipped_or_non_finite_points():
    names = [f"p{index}" for index in range(24)]
    names[5] = None
    points = np.arange(48, dtype=np.float64).reshape(24, 2)
    points[7] = np.nan
    visible = np.linspace(0.0, 1.0, 24)
    observations = landmark_observations(names, points, visible, np.full(24, 0.5), detector_confidence=0.9)

    assert set(observations) == {name for index, name in enumerate(names) if name and index != 7}
    point = observations["p3"]
    np.testing.assert_array_equal(point.xy, points[3])
    assert point.visibility == pytest.approx(visible[3])
    assert point.occlusion_opacity == 0.0          # the same measurement must not count twice
    assert point.track_confidence == 0.5 and point.detector_confidence == 0.9
    with pytest.raises(ValueError):
        landmark_observations(names, points[:23], visible)
    with pytest.raises(ValueError):
        landmark_observations(names, points, visible[:23])
    with pytest.raises(ValueError):
        landmark_observations(names, points, visible * 2.0)


def test_flow_evidence_feeds_forward_backward_and_masks_what_stands_in_front():
    shape = (12, 14)
    mask = np.zeros(shape)
    mask[4:8, 5:9] = 1.0
    evidence = flow_evidence(shape, 1.0, in_front_before=mask, in_front_now=mask)
    zero_flow = np.zeros((*shape, 2))
    result = forward_backward_confidence(
        zero_flow, zero_flow, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=0.5,
        photo_confidence=1.0, innovation_confidence=1.0, **evidence)
    assert np.all(result.confidence[mask > 0] == 0.0)
    assert np.all(result.confidence[mask == 0] > 0.0)

    assert flow_evidence(shape, np.nan)["track_confidence"].max() == 0.0
    assert flow_evidence(shape, 1.7)["track_confidence"].max() == 1.0
    assert not np.any(flow_evidence(shape, 0.4)["occ_cur"])  # None means nothing stands in front


def test_pose_frame_rejects_a_rotation_step_that_is_not_a_proper_rotation():
    base = dict(track_id="track-1", frame_id=1, pts=0.1, image_size=(640, 480))
    PoseFrame(**base, rotation_step=rotation(3.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        PoseFrame(**base, rotation_step=2.0 * np.eye(3))
    with pytest.raises(ValueError):
        PoseFrame(**base, rotation_step=np.diag((1.0, 1.0, -1.0)))
    with pytest.raises(ValueError):
        PoseFrame(**base, rotation_step=np.full((3, 3), np.nan))


def _solve_pair():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    solver = PoseSolver(_config(rigid_names, jaw_names))
    before, now = (0.0, 0.0, 0.0), (6.0, 3.0, -2.0)
    first = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, rotation(*before),
                            TRANSLATION, (0.0, 0.0, 0.0), frame_id=0, pts=0.0)
    prior, _ = solver.solve(asset, target, calibration, first)
    truth = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, rotation(*now),
                            TRANSLATION, (0.0, 0.0, 0.0), frame_id=1, pts=0.1)
    return asset, rigid_names, jaw_names, target, calibration, solver, before, now, prior, truth


def test_stage2_step_limits_like_the_existing_prediction_and_is_used_without_a_second_state():
    asset, rigid_names, jaw_names, target, calibration, solver, before, now, prior, truth = _solve_pair()
    assert prior.status == "valid"
    frame = replace(truth, rotation_step=rotation_step((0.0, 0.0, 0.0), (60.0, 0.0, 0.0)))
    predicted = _temporal_prediction(frame, prior, (prior,), _config(rigid_names, jaw_names))
    assert not predicted.expired_same_track
    assert so3_geodesic_error(predicted.Q, prior.Q) == pytest.approx(0.5, abs=1e-9)


def test_stage2_rotation_step_keeps_a_mostly_hidden_frame_near_the_truth():
    asset, rigid_names, jaw_names, target, calibration, solver, before, now, prior, truth = _solve_pair()
    visible = set(rigid_names[:3])
    landmarks = {name: obs if name in visible or name in jaw_names
                 else replace(obs, visibility=0.0, occlusion_opacity=1.0)
                 for name, obs in truth.landmarks.items()}
    hidden = replace(truth, landmarks=landmarks)
    stepped = replace(hidden, rotation_step=rotation_step(before, now))
    with_step, _ = solver.solve(asset, target, calibration, stepped, prior=prior, history=(prior,))
    without, _ = solver.solve(asset, target, calibration, hidden, prior=prior, history=(prior,))
    error_with = so3_geodesic_error(rotation(*now), with_step.Q)
    error_without = so3_geodesic_error(rotation(*now), without.Q)
    assert error_with < error_without
    assert error_with < np.deg2rad(0.5)


def test_absent_rotation_step_leaves_the_solver_state_bit_identical():
    asset, rigid_names, jaw_names, target, calibration, solver, before, now, prior, truth = _solve_pair()
    default, _ = solver.solve(asset, target, calibration, truth, prior=prior, history=(prior,))
    explicit, _ = solver.solve(asset, target, calibration, replace(truth, rotation_step=None),
                               prior=prior, history=(prior,))
    for field in ("Q", "t", "covariance", "visibility"):
        np.testing.assert_array_equal(getattr(default, field), getattr(explicit, field))
    assert default.confidence == explicit.confidence and default.status == explicit.status


def test_hidden_landmarks_get_no_weight_whatever_their_position():
    asset, rigid_names, jaw_names, target, calibration, solver, before, now, prior, truth = _solve_pair()
    hidden_names = rigid_names[:5]
    corrupted = {name: replace(obs, xy=obs.xy + 300.0, visibility=0.0, occlusion_opacity=1.0)
                 if name in hidden_names else obs for name, obs in truth.landmarks.items()}
    removed = {name: obs for name, obs in truth.landmarks.items() if name not in hidden_names}
    with_junk, _ = solver.solve(asset, target, calibration, replace(truth, landmarks=corrupted),
                                prior=prior, history=(prior,))
    without, _ = solver.solve(asset, target, calibration, replace(truth, landmarks=removed),
                              prior=prior, history=(prior,))
    np.testing.assert_array_equal(with_junk.Q, without.Q)
    np.testing.assert_array_equal(with_junk.t, without.t)
