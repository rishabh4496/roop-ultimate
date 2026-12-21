"""Synthetic-only Stage 3B oral-contact pose-lock regressions."""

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

from roop.engine3d.oral_sync import LipContactFrame  # noqa: E402
from roop.engine3d.pose_solver import PoseFrame, PoseSolver  # noqa: E402
from test_3dmm_pose_solver import (  # noqa: E402
    _asset_and_names,
    _calibration,
    _config,
    _frame_for_pose,
    _target_identity,
)


def _fixture():
    asset, rigid_names, jaw_names = _asset_and_names()
    target = _target_identity(asset)
    calibration = _calibration()
    frame = _frame_for_pose(
        asset, target, rigid_names, jaw_names, calibration,
        np.eye(3), np.asarray((0.0, 0.0, 0.72)), (0.2, 0.0, 0.0),
    )
    return asset, rigid_names, jaw_names, target, calibration, frame


def _contact(asset, gap_px, confidence):
    neutral = np.asarray(asset.T_bar, dtype=np.float64)
    lower_candidates = np.flatnonzero(neutral[:, 1] < -0.025)
    upper_candidates = np.flatnonzero(neutral[:, 1] >= -0.025)
    lower = lower_candidates[np.linspace(0, len(lower_candidates) - 1, len(confidence)).astype(int)]
    upper = np.asarray([
        upper_candidates[np.argmin(np.linalg.norm(neutral[upper_candidates] - neutral[index], axis=1))]
        for index in lower
    ], dtype=np.int32)
    lower = np.asarray(lower, dtype=np.int32)
    upper_pixels = np.tile((320.0, 240.0), (len(upper), 1))
    lower_pixels = upper_pixels + np.asarray((0.0, gap_px))
    return LipContactFrame(
        upper_vertex_indices=upper,
        lower_vertex_indices=lower,
        upper_pixels=upper_pixels,
        lower_pixels=lower_pixels,
        confidence=np.asarray(confidence, dtype=np.float64),
        d_face_px=200.0,
    )


def _solve(asset, rigid_names, jaw_names, target, calibration, frame, config=None):
    solver_config = _config(rigid_names, jaw_names) if config is None else config
    return PoseSolver(solver_config).solve(asset, target, calibration, frame)


def test_none_contact_preserves_legacy_stage3_output_exactly():
    asset, rigid_names, jaw_names, target, calibration, frame = _fixture()
    # PoseFrame's legacy positional/keyword construction omits the optional field.
    legacy = _solve(asset, rigid_names, jaw_names, target, calibration, frame)
    explicit_none = _solve(asset, rigid_names, jaw_names, target, calibration, replace(frame, lip_contact=None))
    assert isinstance(frame, PoseFrame)
    np.testing.assert_array_equal(legacy[0].Q, explicit_none[0].Q)
    np.testing.assert_array_equal(legacy[0].t, explicit_none[0].t)
    np.testing.assert_array_equal(legacy[0].beta_tgt, explicit_none[0].beta_tgt)
    np.testing.assert_array_equal(legacy[0].jaw, explicit_none[0].jaw)
    assert legacy[1].residuals == explicit_none[1].residuals


def test_observed_contact_changes_only_stage_b_articulation():
    asset, rigid_names, jaw_names, target, calibration, frame = _fixture()
    baseline, _ = _solve(asset, rigid_names, jaw_names, target, calibration, frame)
    # Opposing screen-space evidence asks the articulation fit to open the synthetic jaw.
    contact = _contact(asset, 0.2, (1.0, 1.0))
    contact_config = replace(_config(rigid_names, jaw_names), lambda_lip_seal=1000.0)
    observed, _ = _solve(
        asset, rigid_names, jaw_names, target, calibration,
        replace(frame, lip_contact=contact), config=contact_config)
    np.testing.assert_array_equal(observed.Q, baseline.Q)
    np.testing.assert_array_equal(observed.t, baseline.t)
    np.testing.assert_array_equal(observed.beta_tgt, baseline.beta_tgt)
    # A nonzero jaw response proves the pair set survived contact normalization and reached Stage B.
    assert not np.allclose(observed.jaw_components, baseline.jaw_components, atol=1e-5)


def test_hidden_contact_confidence_does_not_force_lips_closed():
    asset, rigid_names, jaw_names, target, calibration, frame = _fixture()
    baseline, _ = _solve(asset, rigid_names, jaw_names, target, calibration, frame)
    hidden, _ = _solve(
        asset, rigid_names, jaw_names, target, calibration,
        replace(frame, lip_contact=_contact(asset, 0.0, (0.0, 0.0))),
    )
    np.testing.assert_array_equal(hidden.jaw_components, baseline.jaw_components)


@pytest.mark.parametrize("bad_contact", [
    pytest.param("index", id="out-of-range-vertex"),
    pytest.param("shape", id="misaligned-arrays"),
])
def test_invalid_contact_index_or_shape_is_rejected_or_degraded_safely(bad_contact):
    asset, rigid_names, jaw_names, target, calibration, frame = _fixture()
    try:
        if bad_contact == "index":
            contact = _contact(asset, 5.0, (1.0,))
            contact = replace(contact, upper_vertex_indices=contact.upper_vertex_indices + len(asset.T_bar))
        else:
            contact = LipContactFrame(
                upper_vertex_indices=np.asarray((0, 1), dtype=np.int32),
                lower_vertex_indices=np.asarray((0,), dtype=np.int32),
                upper_pixels=np.zeros((2, 2)), lower_pixels=np.zeros((1, 2)),
                confidence=np.ones(2), d_face_px=130.0,
            )
        state, diagnostics = _solve(
            asset, rigid_names, jaw_names, target, calibration, replace(frame, lip_contact=contact))
    except (ValueError, IndexError):
        return
    assert state.status == "degraded" or diagnostics.residuals.get("lip_contact_valid", 1.0) == 0.0


def test_absent_geometry_never_claims_collision_success():
    asset, rigid_names, jaw_names, target, calibration, frame = _fixture()
    # A pose frame carries observations, not separate collision surfaces.
    result = _solve(asset, rigid_names, jaw_names, target, calibration, replace(frame, lip_contact=None))
    diagnostics = result[1]
    collision = diagnostics.residuals.get("collision_success")
    assert collision is None or collision == 0.0


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
