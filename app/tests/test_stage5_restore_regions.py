"""Stage 5 per-region restorer weights (roop/restore_regions.py)."""
import types

import numpy as np

from roop import restore_regions as rr

# 5-point template at 512 (arcface 112 scaled): left eye, right eye, nose, left / right mouth corner
KPS = np.array([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]]) * (512 / 112.0)


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    swap = rng.integers(60, 190, (512, 512, 3), dtype=np.uint8)
    restored = np.clip(swap.astype(np.int16) + rng.integers(-40, 41, swap.shape), 0, 255).astype(np.uint8)
    return restored, swap


def _at(img, pt):
    x, y = int(round(pt[0])), int(round(pt[1]))
    return img[y - 3:y + 4, x - 3:x + 4].astype(np.float32)


def test_neutral_weights_return_the_restored_crop_itself():
    restored, swap = _pair()
    assert rr.weight_map(restored.shape, KPS, (1.0, 1.0, 1.0)) is None
    assert rr.apply(restored, swap, KPS, (1.0, 1.0, 1.0)) is restored


def test_defaults_read_from_globals_are_neutral_and_clamped():
    # An empty environment: a live-settings test earlier in the run may have exported ROOP_RESTORE_*.
    assert rr.weights_from(types.SimpleNamespace(), {}) == (1.0, 1.0, 1.0)
    g = types.SimpleNamespace(restore_eye_weight=2.0, restore_mouth_weight=-1, restore_skin_weight='nan')
    assert rr.weights_from(g, {}) == (1.0, 0.0, 1.0)


def test_the_environment_wins_over_globals():
    g = types.SimpleNamespace(restore_eye_weight=0.2, restore_mouth_weight=0.3, restore_skin_weight=0.4)
    env = {'ROOP_RESTORE_EYE_WEIGHT': '1.0', 'ROOP_RESTORE_SKIN_WEIGHT': '0.5'}
    assert rr.weights_from(g, env) == (1.0, 0.3, 0.5)


def test_skin_zero_gives_the_swap_on_the_cheek_and_the_restorer_on_the_eyes():
    restored, swap = _pair(1)
    out = rr.apply(restored, swap, KPS, (1.0, 1.0, 0.0))
    cheek = (KPS[0] + KPS[3]) / 2 + np.array([-40.0, 0.0])      # outside every region
    assert np.abs(_at(out, cheek) - _at(swap, cheek)).max() <= 1
    assert np.abs(_at(out, KPS[0]) - _at(restored, KPS[0])).max() <= 1
    assert np.abs(_at(out, KPS[1]) - _at(restored, KPS[1])).max() <= 1
    mouth = (KPS[3] + KPS[4]) / 2
    assert np.abs(_at(out, mouth) - _at(restored, mouth)).max() <= 1


def test_mouth_weight_scales_only_the_mouth_residual():
    restored, swap = _pair(2)
    out = rr.apply(restored, swap, KPS, (1.0, 0.5, 1.0))
    mouth = (KPS[3] + KPS[4]) / 2
    want = swap.astype(np.float32) + 0.5 * (restored.astype(np.float32) - swap)
    assert np.abs(_at(out, mouth) - _at(want, mouth)).max() <= 1
    assert np.abs(_at(out, KPS[0]) - _at(restored, KPS[0])).max() <= 1


def test_map_is_feathered_not_a_step():
    wmap = rr.weight_map((512, 512, 3), KPS, (1.0, 1.0, 0.0))[:, :, 0]
    row = wmap[int(KPS[0][1]), :int(KPS[0][0])]
    steps = np.abs(np.diff(row))
    assert steps.max() < 0.12          # the edge spreads over several pixels
    assert row.min() < 0.05 and row.max() > 0.95


def test_restored_crop_at_a_different_size_from_the_swap_crop():
    restored, swap = _pair(3)
    small = swap[::2, ::2].copy()
    out = rr.apply(restored, small, KPS, (1.0, 1.0, 0.5))
    assert out.shape == restored.shape and out.dtype == np.uint8


def test_unusable_keypoints_leave_the_crop_unchanged():
    restored, swap = _pair(4)
    bad = KPS.copy()
    bad[2, 0] = np.nan
    assert rr.apply(restored, swap, bad, (1.0, 1.0, 0.0)) is restored
    assert rr.apply(restored, swap, None, (1.0, 1.0, 0.0)) is restored


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
