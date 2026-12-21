"""V4 Stage 5B flow-residual and dynamic-wrinkle CPU reference tests."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.flow_wrinkle import (  # noqa: E402
    apply_dynamic_wrinkle,
    expression_strain,
    flow_tracking_residual,
)


def test_flow_tracking_residual_is_confidence_weighted_robust_and_pose_fixed():
    current = np.array(((10.0, 0.0), (20.0, 0.0), (1000.0, 0.0)))
    fixed_goals = np.zeros_like(current)
    confidence = SimpleNamespace(
        confidence=np.array((1.0, 0.5, 0.0)),
        valid=np.array((True, True, False)),
    )
    # The third, arbitrarily large residual has no valid confidence support.
    assert flow_tracking_residual(current, fixed_goals, confidence, d_face=10.0) == pytest.approx(0.6)


def test_expression_strain_is_rigid_invariant_and_measures_compression():
    neutral = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)))
    edges = np.array(((0, 1), (1, 2)), dtype=np.int64)
    angle = 0.73
    rotation = np.array(((np.cos(angle), -np.sin(angle), 0.0),
                         (np.sin(angle), np.cos(angle), 0.0),
                         (0.0, 0.0, 1.0)))
    posed = neutral @ rotation.T + np.array((4.0, -3.0, 8.0))
    np.testing.assert_allclose(expression_strain(neutral, posed, edges), 0.0, atol=1e-14)

    compressed = neutral.copy()
    compressed[1, 0] = 0.5
    result = expression_strain(neutral, compressed, edges, edge_weights=np.array((2.0, 1.0)))
    np.testing.assert_allclose(result, (0.5, 1.0 / 3.0, 0.0))


def test_static_target_detail_cancels_at_nonzero_strain_and_unknown_baseline_disables():
    base = np.full((2, 2), 0.7)
    target = base * np.exp(0.8)
    strain = np.full((2, 2), 0.6)
    confidence = np.ones((2, 2))
    neutral_log_residual = np.log(target) - np.log(base)

    result = apply_dynamic_wrinkle(
        base, target, neutral_log_residual, strain, confidence, kappa=1.0, h_max=0.4,
        S_low=base,
    )
    np.testing.assert_array_equal(result, base)

    # Dynamic detail is measured against unshadowed S_low, while transfer is
    # applied to the partially shadow-blended base.
    low = np.full((2, 2), 0.7)
    static_target = low * np.exp(0.8)
    baseline = np.log(static_target) - np.log(low)
    shadow_confidence = 0.35
    shadowed_base = np.exp(shadow_confidence * np.log(low))
    partial_shadow = apply_dynamic_wrinkle(
        shadowed_base, static_target, baseline, strain, confidence,
        kappa=1.0, h_max=0.4, S_low=low,
    )
    np.testing.assert_array_equal(partial_shadow, shadowed_base)

    unknown = apply_dynamic_wrinkle(base, target, None, strain, confidence, kappa=1.0, h_max=0.4)
    np.testing.assert_array_equal(unknown, base)


def test_dynamic_wrinkle_transfer_is_positive_finite_and_log_bounded():
    base = np.ones((3, 2))
    target = np.full_like(base, np.e**2)
    result = apply_dynamic_wrinkle(
        base, target, np.zeros_like(base), np.full_like(base, 0.5),
        np.ones_like(base), kappa=1.0, h_max=0.2,
    )
    assert np.isfinite(result).all()
    assert (result > base).all()
    assert (result <= np.exp(0.2) + 1e-12).all()
    assert (result >= np.exp(-0.2) - 1e-12).all()


def test_invalid_edges_and_active_nonfinite_flow_are_rejected():
    vertices = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="edge index"):
        expression_strain(vertices, vertices, np.array(((0, 2),), dtype=np.int64))

    flow = np.array(((np.nan, 0.0),))
    with pytest.raises(ValueError, match="active flow"):
        flow_tracking_residual(flow, np.zeros_like(flow), np.ones(1))

    with pytest.raises(ValueError, match="matching"):
        flow_tracking_residual(np.zeros((1, 2)), np.zeros((2, 2)), np.ones(1))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
