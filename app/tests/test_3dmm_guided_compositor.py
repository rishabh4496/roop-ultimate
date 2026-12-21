from __future__ import annotations

import numpy as np
import pytest

from roop.engine3d.guided_compositor import composite_protected, refine_occluder_alpha


def test_composite_applies_fractional_occlusion_once() -> None:
    target = np.zeros((1, 1, 3), dtype=np.float32)
    candidate = np.ones_like(target)
    result = composite_protected(target, candidate, np.ones((1, 1)), np.full((1, 1), 0.25))
    np.testing.assert_allclose(result, 0.75, atol=0.0)


def test_composite_preserves_protected_pixels_exactly() -> None:
    target = np.array([[[0.1234567, 0.7, 0.2], [0.3, 0.4, 0.5]]], dtype=np.float32)
    candidate = np.full_like(target, 0.99)
    support = np.array([[1.0, 0.0]])
    opacity = np.array([[1.0, 0.0]])
    result = composite_protected(target, candidate, support, opacity)
    np.testing.assert_array_equal(result[0, 0], target[0, 0])
    np.testing.assert_array_equal(result[0, 1], target[0, 1])


def test_thin_seed_and_hard_trimap_are_preserved_and_unknown_is_conservative() -> None:
    guide = np.zeros((7, 7), dtype=np.float32)
    guide[:, 4:] = 1.0
    coarse = np.zeros_like(guide)
    coarse[3, 3] = 0.4
    trimap = np.full_like(guide, 0.5)
    trimap[3, 3] = 1.0
    trimap[0, 0] = 0.0
    refined = refine_occluder_alpha(guide, coarse, radius=2, epsilon=1e-4, trimap=trimap)
    assert refined[3, 3] == 1.0
    assert refined[0, 0] == 0.0
    assert refined[3, 2] >= coarse[3, 2]
    assert refined[3, 3] >= coarse[3, 3]


def test_refiner_uses_masked_normalized_windows_and_fails_closed_on_invalid_support() -> None:
    guide = np.zeros((5, 5), dtype=np.float32)
    alpha = np.zeros_like(guide)
    alpha[2, 2] = 1.0
    valid = np.ones_like(guide, dtype=bool)
    valid[:, :2] = False
    guide[:, :2] = np.nan
    alpha[:, :2] = np.nan
    result = refine_occluder_alpha(guide, alpha, radius=1, epsilon=1e-3, valid_mask=valid)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:, :2], 1.0)
    assert 0.0 <= result[2, 2] <= 1.0


def test_refiner_without_any_support_is_fully_protective() -> None:
    guide = np.ones((3, 4), dtype=np.float32)
    alpha = np.zeros_like(guide)
    result = refine_occluder_alpha(guide, alpha, radius=1, epsilon=1e-4,
                                   valid_mask=np.zeros_like(guide, dtype=bool))
    np.testing.assert_array_equal(result, np.ones_like(result))


def test_compositor_invalid_support_and_no_support_copy_target_exactly() -> None:
    target = np.array([[[0.125, 0.25, 0.5], [0.75, 0.4, 0.2], [0.2, 0.3, 0.4]]], dtype=np.float32)
    candidate = np.array([[[1.0, 1.0, 1.0], [np.nan, 0.0, 0.0], [1.0, 1.0, 1.0]]], dtype=np.float32)
    support = np.array([[0.0, 1.0, np.nan]])
    opacity = np.array([[0.0, 0.0, 0.0]])
    result = composite_protected(target, candidate, support, opacity)
    np.testing.assert_array_equal(result, target)


def test_compositor_rejects_integer_code_values_for_linear_light_images() -> None:
    target = np.zeros((1, 1, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="floating-point dtypes"):
        composite_protected(target, np.ones_like(target), np.ones((1, 1)), np.zeros((1, 1)))


def test_array_shapes_and_guided_filter_parameters_are_validated() -> None:
    with pytest.raises(ValueError, match=r"same \(H, W\)"):
        refine_occluder_alpha(np.zeros((2, 2)), np.zeros((2, 3)), radius=1, epsilon=1e-3)
    with pytest.raises(ValueError, match="radius"):
        refine_occluder_alpha(np.zeros((2, 2)), np.zeros((2, 2)), radius=-1, epsilon=1e-3)
    with pytest.raises(ValueError, match="epsilon"):
        refine_occluder_alpha(np.zeros((2, 2)), np.zeros((2, 2)), radius=1, epsilon=0.0)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
