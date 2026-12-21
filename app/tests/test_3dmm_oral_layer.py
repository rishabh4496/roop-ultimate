"""Synthetic-only tests for the Stage 3B oral-layer sampler."""

import os
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.oral_layer import sample_oral_layer  # noqa: E402


class _OffsetWarp:
    def __init__(self, dx=0.0, dy=0.0):
        self.dx = dx
        self.dy = dy

    def map_points(self, points):
        result = np.asarray(points, dtype=float).copy()
        result[:, 0] += self.dx
        result[:, 1] += self.dy
        return result


class _MappedWarp:
    def __init__(self, mapped):
        self.mapped = np.asarray(mapped, dtype=float)

    def map_points(self, points):
        assert len(points) == len(self.mapped)
        return self.mapped


def _grid(height, width):
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    return np.stack((x, y), axis=-1).astype(float)


def test_identity_warp_samples_linear_rgb_at_pixel_centers():
    image = np.arange(3 * 4 * 3, dtype=float).reshape(3, 4, 3) / 40
    result = sample_oral_layer(image, _grid(3, 4), _OffsetWarp(), np.ones((3, 4)))
    assert result.valid.all()
    assert np.array_equal(result.alpha, np.ones((3, 4)))
    assert np.allclose(result.premultiplied_rgb, image)


def test_translation_warp_samples_corresponding_target_coordinates():
    image = np.zeros((3, 4, 3), dtype=float)
    image[..., 0] = np.arange(4)[None, :] / 4
    image[..., 1] = np.arange(3)[:, None] / 3
    grid = _grid(2, 3)
    result = sample_oral_layer(image, grid, _OffsetWarp(dx=1, dy=1), np.ones((2, 3)))
    assert result.valid.all()
    assert np.allclose(result.premultiplied_rgb[..., 0], image[1:3, 1:4, 0])
    assert np.allclose(result.premultiplied_rgb[..., 1], image[1:3, 1:4, 1])


def test_fractional_sample_multiplies_output_alpha_once():
    image = np.full((2, 2, 3), 0.8, dtype=float)
    grid = np.asarray([[[0.5, 0.5]]])
    result = sample_oral_layer(image, grid, _OffsetWarp(), np.asarray([[0.25]]))
    assert result.valid.tolist() == [[True]]
    assert result.alpha.item() == pytest.approx(0.25)
    assert np.allclose(result.premultiplied_rgb[0, 0], (0.2, 0.2, 0.2))


def test_domain_mask_must_cover_each_contributing_neighbor_without_black_bleed():
    image = np.ones((2, 2, 3), dtype=float)
    mask = np.ones((2, 2), dtype=bool)
    mask[0, 1] = False
    grid = np.asarray([[[0.25, 0.0]]])
    result = sample_oral_layer(image, grid, _OffsetWarp(), np.ones((1, 1)), mask)
    assert not result.valid.item()
    assert result.alpha.item() == 0
    assert np.array_equal(result.premultiplied_rgb, np.zeros((1, 1, 3)))


def test_exact_border_samples_are_valid_but_out_of_bounds_and_nan_are_transparent():
    image = np.full((2, 3, 3), 0.6, dtype=float)
    grid = np.asarray([[[2, 1], [2.0001, 1], [0, 0]]], dtype=float)
    mapped = np.asarray(((2, 1), (2.0001, 1), (np.nan, 0)), dtype=float)
    result = sample_oral_layer(image, grid, _MappedWarp(mapped), np.ones((1, 3)))
    assert result.valid.tolist() == [[True, False, False]]
    assert result.alpha.tolist() == [[1, 0, 0]]
    assert np.allclose(result.premultiplied_rgb[0, 0], (0.6, 0.6, 0.6))
    assert np.array_equal(result.premultiplied_rgb[0, 1:], np.zeros((2, 3)))


def test_nonfinite_target_neighbor_invalidates_sample_without_poisoning_output():
    image = np.ones((2, 2, 3), dtype=float)
    image[0, 1, 0] = np.nan
    grid = np.asarray([[[0.5, 0.0], [0.0, 1.0]]])
    result = sample_oral_layer(image, grid, _OffsetWarp(), np.ones((1, 2)))
    assert result.valid.tolist() == [[False, True]]
    assert np.array_equal(result.premultiplied_rgb[0, 0], np.zeros(3))
    assert np.allclose(result.premultiplied_rgb[0, 1], (1, 1, 1))


def test_sampler_rejects_malformed_shapes_and_out_of_range_inputs():
    image = np.ones((2, 2, 3), dtype=float)
    grid = _grid(2, 2)
    alpha = np.ones((2, 2))
    with pytest.raises(ValueError):
        sample_oral_layer(image[..., :2], grid, _OffsetWarp(), alpha)
    with pytest.raises(ValueError):
        sample_oral_layer(image, grid[..., :1], _OffsetWarp(), alpha)
    with pytest.raises(ValueError):
        sample_oral_layer(image, grid, _OffsetWarp(), np.full((2, 2), 1.1))
    with pytest.raises(ValueError):
        sample_oral_layer(image, grid, _OffsetWarp(), alpha, np.ones((3, 2)))
    with pytest.raises(ValueError):
        sample_oral_layer(np.full((2, 2, 3), -0.1), grid, _OffsetWarp(), alpha)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
