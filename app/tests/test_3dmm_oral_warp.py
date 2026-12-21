from __future__ import annotations

import numpy as np
import pytest

from roop.engine3d.oral_warp import fit_tps_backward


def controls() -> np.ndarray:
    return np.array(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (2.0, 2.0)))


def test_identity_and_translation_are_backward_output_to_input_maps() -> None:
    points = controls()
    identity = fit_tps_backward(points, points)
    np.testing.assert_allclose(identity.map_points(points), points, atol=1e-8)

    shift = np.array((3.25, -2.5))
    translated = fit_tps_backward(points, points + shift)
    np.testing.assert_allclose(translated.map_points(points), points + shift, atol=1e-7)
    np.testing.assert_allclose(translated.map_points((1.0, 1.0)), (4.25, -1.5), atol=1e-7)


def test_affine_and_non_affine_known_warps() -> None:
    points = controls()
    affine = np.array(((1.15, 0.12), (-0.08, 0.9)))
    offset = np.array((2.0, -1.0))
    fitted = fit_tps_backward(points, points @ affine.T + offset)
    query = np.array(((0.2, 1.7), (2.5, 3.2)))
    np.testing.assert_allclose(fitted.map_points(query), query @ affine.T + offset, atol=2e-6)

    target = points.copy()
    target[-1] += (0.45, -0.35)
    curved = fit_tps_backward(points, target)
    np.testing.assert_allclose(curved.map_points(points), target, atol=1e-5)
    assert not np.allclose(curved.map_points(((1.0, 2.0),)), ((1.0, 2.0),))


def test_analytic_jacobian_matches_finite_differences() -> None:
    source = controls()
    target = source.copy()
    target[4] += (0.35, -0.2)
    warp = fit_tps_backward(source, target)
    point = np.array((1.3, 2.4))
    step = 1e-5
    numeric = np.column_stack([
        (warp.map_points(point + np.eye(2)[axis] * step) - warp.map_points(point - np.eye(2)[axis] * step)) / (2 * step)
        for axis in range(2)
    ])
    np.testing.assert_allclose(warp.jacobian(point), numeric, atol=2e-7, rtol=2e-7)


def test_grid_validation_accepts_identity_and_checks_target_domain() -> None:
    points = controls()
    warp = fit_tps_backward(points, points)
    boundary = np.array(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    valid = warp.validate_grid(boundary, np.ones((5, 5), dtype=bool))
    assert valid.valid
    assert valid.min_determinant > 0.99
    outside = warp.validate_grid(boundary, np.ones((4, 4), dtype=bool))
    assert not outside.valid
    assert outside.out_of_domain_samples > 0

    stretched = fit_tps_backward(points, points * 40.0)
    stretch_result = stretched.validate_grid(boundary)
    assert not stretch_result.valid
    assert stretch_result.reason == "jacobian stretch is outside the allowed range"


def test_grid_validation_rejects_flipped_and_folded_warps() -> None:
    points = controls()
    boundary = np.array(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    flipped = fit_tps_backward(points, points * np.array((-1.0, 1.0)))
    result = flipped.validate_grid(boundary)
    assert not result.valid
    assert result.reason == "jacobian determinant is negative or near zero"

    folded_target = points.copy()
    folded_target[0], folded_target[2] = points[2], points[0]
    folded = fit_tps_backward(points, folded_target)
    result = folded.validate_grid(boundary)
    assert not result.valid
    assert result.min_determinant <= 1e-5 or result.boundary_self_crossing


def test_degenerate_controls_loops_and_ill_conditioning_fail_closed() -> None:
    line = np.array(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)))
    with pytest.raises(ValueError, match="collinear"):
        fit_tps_backward(line, line)
    with pytest.raises(ValueError, match="repeated"):
        fit_tps_backward(np.array(((0, 0), (1, 0), (0, 1), (0, 0))), np.array(((0, 0), (1, 0), (0, 1), (0, 0))))

    pts = controls()
    with pytest.raises(ValueError, match="positive"):
        fit_tps_backward(pts, pts, regularization=0)
    with pytest.raises(ValueError, match="condition"):
        fit_tps_backward(pts, pts, condition_limit=1.01)

    bow_tie = np.array(((0.0, 0.0), (4.0, 4.0), (0.0, 4.0), (4.0, 0.0)))
    square = np.array(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    with pytest.raises(ValueError, match="simple|non-degenerate polygon"):
        fit_tps_backward(pts, pts, output_loop_xy=bow_tie, target_loop_xy=square)
    with pytest.raises(ValueError, match="same vertex order"):
        fit_tps_backward(pts, pts, output_loop_xy=square, target_loop_xy=square[::-1])


def test_invalid_grid_thresholds_and_boundary_fail_closed() -> None:
    warp = fit_tps_backward(controls(), controls())
    with pytest.raises(ValueError, match="ordered polygon"):
        warp.validate_grid(((0, 0), (1, 0)))
    with pytest.raises(ValueError, match="thresholds"):
        warp.validate_grid(((0, 0), (1, 0), (0, 1)), min_singular=2, max_singular=1)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
