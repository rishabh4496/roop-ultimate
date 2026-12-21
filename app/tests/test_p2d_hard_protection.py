"""P2D HARD_PROTECTION: exact protected-pixel equality on a composed output.

Drives `roop.compositor.protected_compose` directly with deterministic numpy inputs (no GPU, no models).

Production caveat: `protected_compose` has NO production caller. A grep of non-test code finds only its
definition. The production Stage 4 path is `ProcessMgr` -> `Stage4Layer` -> `paste_upscale` -> `laplacian_blend`
(`roop/compositor.py`), and `laplacian_blend` takes no hard-protection mask. These tests therefore prove the
protected-pixel algebra of `protected_compose` alone; they do not prove the production composite is exact.
"""
import numpy as np
import pytest

from roop.compositor import protected_compose


def _scene(seed=0, shape=(12, 16)):
    rng = np.random.default_rng(seed)
    plate = rng.integers(0, 256, size=shape + (3,), dtype=np.uint8)
    fg = rng.integers(0, 256, size=shape + (3,), dtype=np.uint8).astype(np.float32)
    hard = rng.random(shape) < 0.35
    return plate, fg, hard


def test_every_hard_protected_pixel_is_bit_identical_to_the_original_frame():
    """(1) protected_compose with alpha=1 everywhere: all hard-protected pixels equal the original plate bit for bit."""
    plate, fg, hard = _scene()
    alpha = np.ones(plate.shape[:2], np.float32)
    out = protected_compose(plate, fg, alpha, hard=hard)
    assert hard.sum() > 0
    assert out.image.dtype == plate.dtype
    assert np.array_equal(out.image[hard], plate[hard])
    assert out.restored == int(hard.sum())


def test_protected_pixels_stay_exact_even_with_fractional_alpha_and_soft_matte():
    """(3) Fractional and endpoint alpha on hard pixels still return the plate exactly (A is forced to 0 there)."""
    plate, fg, hard = _scene(seed=3)
    h, w = plate.shape[:2]
    alpha = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)
    soft = np.full((h, w), 0.25, np.float32)
    out = protected_compose(plate, fg, alpha, hard=hard, soft=soft)
    assert np.array_equal(out.image[hard], plate[hard])
    # Allowed-but-fractional pixels follow O = (1 - A) I + A F with A = alpha * (1 - soft).
    open_ = ~hard
    a = (alpha * (1.0 - soft))[open_][:, None]
    expected = np.rint((1.0 - a) * plate[open_].astype(np.float32) + a * fg[open_])
    assert np.array_equal(out.image[open_], expected.clip(0, 255).astype(np.uint8))


def test_outside_protection_inside_alpha_pixels_change():
    """(2) Pixels outside the protection with alpha=1 take the foreground; those with alpha=0 keep the plate."""
    plate = np.full((6, 6, 3), 100, np.uint8)
    fg = np.full((6, 6, 3), 200, np.float32)
    hard = np.zeros((6, 6), bool)
    hard[0] = True                       # protected row: must stay 100
    alpha = np.zeros((6, 6), np.float32)
    alpha[1:4] = 1.0                     # swap alpha: rows 1-3 (outside protection)
    out = protected_compose(plate, fg, alpha, hard=hard)
    assert (out.image[0] == 100).all()
    assert (out.image[1:4] == 200).all()           # changed, and equal to the foreground
    assert (out.image[4:] == 100).all()            # no alpha -> untouched
    assert out.contributing == 18 and out.restored == 0


def test_protected_region_with_fractional_alpha_edge_values_is_documented_formula_only_where_open():
    """(3) Documented in protected_compose: A = alpha*(1-soft) is exactly zero on hard pixels, so they keep
    the plate; open pixels blend O = (1-A) I + A F. Exact check at alpha=0.5 with integer-exact halves."""
    plate = np.full((1, 4, 3), 100, np.uint8)
    fg = np.full((1, 4, 3), 200, np.float32)
    hard = np.array([[True, False, True, False]])
    alpha = np.full((1, 4), 0.5, np.float32)
    out = protected_compose(plate, fg, alpha, hard=hard)
    assert (out.image[0, 0] == 100).all() and (out.image[0, 2] == 100).all()   # protected, alpha 0.5 ignored
    assert (out.image[0, 1] == 150).all() and (out.image[0, 3] == 150).all()   # open: 0.5*100 + 0.5*200
    assert out.contributing == 2 and out.restored == 2


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
