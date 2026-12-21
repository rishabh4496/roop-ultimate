"""Synthetic-only Stage 3B lip-contact and strict pose-lock tests."""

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

from roop.engine3d.oral_sync import LipContactFrame, evaluate_lip_contact  # noqa: E402
from roop.engine3d.pose_solver import PoseSolver  # noqa: E402
from test_3dmm_pose_solver import (  # noqa: E402
    _asset_and_names,
    _calibration,
    _config,
    _frame_for_pose,
    _target_identity,
)


def test_lip_contact_oracle_distinguishes_closed_open_penetrating_and_hidden_pairs():
    upper = np.asarray(((0.0, 0.0003, 0.0), (0.01, 0.0003, 0.0)))
    lower = np.zeros((2, 3))
    lower_xy = np.asarray(((10.0, 10.0), (20.0, 20.0)))
    closed_xy = lower_xy + (0.0, 0.2)
    open_xy = lower_xy + (0.0, 6.0)
    directions = np.tile((0.0, 1.0, 0.0), (2, 1))

    closed = evaluate_lip_contact(upper, lower, closed_xy, lower_xy, directions, [1, 1], 100.0)
    opened = evaluate_lip_contact(upper, lower, open_xy, lower_xy, directions, [1, 1], 100.0)
    hidden = evaluate_lip_contact(upper, lower, closed_xy, lower_xy, directions, [0, 0], 100.0)
    penetrating = evaluate_lip_contact(
        np.asarray(((0.0, -0.001, 0.0), (0.01, -0.001, 0.0))),
        lower, closed_xy, lower_xy, directions, [1, 1], 100.0)

    assert closed.status == "valid" and np.all(closed.seal > 0.99)
    assert closed.loss == pytest.approx(0.0, abs=1e-12)
    assert np.all(opened.seal == 0.0)
    assert hidden.status == "unknown_no_visible_pairs" and hidden.loss == 0.0
    assert np.all(penetrating.signed_gap_m < 0.0) and penetrating.loss > 1.0


def test_contact_cannot_change_stage_a_pose_or_target_shape():
    asset, rigid_names, jaw_names = _asset_and_names()
    identity = _target_identity(asset)
    calibration = _calibration()
    Q = np.eye(3)
    t = np.asarray((0.0, 0.0, 0.72))
    config = _config(rigid_names, jaw_names)
    base_frame = _frame_for_pose(asset, identity, rigid_names, jaw_names, calibration,
                                 Q, t, (0.2, 0.0, 0.0))
    baseline, baseline_diagnostics = PoseSolver(config).solve(
        asset, identity, calibration, base_frame)
    assert base_frame.lip_contact is None
    assert baseline.status == "valid"
    assert baseline_diagnostics.status == "valid"

    neutral = np.asarray(identity.neutral_vertices, dtype=np.float64)
    lower_candidates = np.flatnonzero(neutral[:, 1] < -0.025)
    upper_candidates = np.flatnonzero(neutral[:, 1] >= -0.025)
    lower_indices = lower_candidates[np.linspace(0, len(lower_candidates) - 1, 4).astype(int)]
    upper_indices = np.asarray([
        upper_candidates[np.argmin(np.linalg.norm(neutral[upper_candidates] - neutral[index], axis=1))]
        for index in lower_indices
    ])
    # Close the observed pixel pairs while leaving the solver's paired geometry explicit.
    frame_with_contact = replace(base_frame, lip_contact=LipContactFrame(
        upper_vertex_indices=upper_indices,
        lower_vertex_indices=lower_indices,
        upper_pixels=np.tile((320.0, 240.0), (4, 1)),
        lower_pixels=np.tile((320.0, 240.2), (4, 1)),
        confidence=np.ones(4), d_face_px=200.0),
    )
    contact_config = replace(config, lambda_lip_seal=1000.0)
    contacted, contacted_diagnostics = PoseSolver(contact_config).solve(
        asset, identity, calibration, frame_with_contact)

    assert contacted_diagnostics.residuals["lip_collision_checked"] == 0.0
    assert contacted_diagnostics.residuals["lip_collision_valid"] == 0.0
    assert np.array_equal(contacted.Q, baseline.Q)
    assert np.array_equal(contacted.t, baseline.t)
    assert np.array_equal(contacted.beta_tgt, baseline.beta_tgt)
    assert not np.allclose(contacted.jaw_components, baseline.jaw_components, atol=1e-5)
    invalid_geometry_frame = replace(
        frame_with_contact,
        lip_contact=replace(
            frame_with_contact.lip_contact,
            lip_triangles=np.asarray(((0, 1, len(asset.T_bar) + 1),), dtype=np.int32)))
    restored, rejected_diagnostics = PoseSolver(contact_config).solve(
        asset, identity, calibration, invalid_geometry_frame)
    assert restored.status == "degraded"
    assert np.allclose(restored.jaw_components, (0.0, 0.0, 0.0))
    assert rejected_diagnostics.residuals["lip_collision_checked"] == 1.0
    assert rejected_diagnostics.residuals["lip_collision_valid"] == 0.0


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
