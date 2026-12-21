"""P3B protected-pixel algebra: exact plate preservation, NaN discipline, vacated-fill gating."""
import numpy as np
import pytest

from roop.compositor import protected_compose


def scene():
    plate = np.full((6, 6, 3), 100, np.uint8)
    fg = np.full((6, 6, 3), 200, np.uint8)
    return plate, fg, np.ones((6, 6), np.float32)


def test_hard_protected_and_outside_allowed_keep_the_plate_exactly_even_with_nan_foreground():
    plate, fg, alpha = scene()
    fg = fg.astype(np.float32)
    hard = np.zeros((6, 6), bool); hard[0] = True
    allowed = np.ones((6, 6), bool); allowed[1] = False
    fg[0] = np.nan; fg[1] = np.inf          # prohibited pixels may carry garbage; it is never read
    out = protected_compose(plate, fg, alpha, hard=hard, allowed=allowed)
    assert np.array_equal(out.image[:2], plate[:2])
    assert (out.image[2:] == 200).all()
    assert out.restored == 12 and out.contributing == 24


def test_nan_where_it_contributes_is_rejected_not_masked_by_multiplication():
    plate, fg, alpha = scene()
    fg = fg.astype(np.float32); fg[3, 3] = np.nan
    with pytest.raises(ValueError):
        protected_compose(plate, fg, alpha)
    alpha[3, 3] = 0                         # not contributing there: no error
    assert protected_compose(plate, fg, alpha).image[3, 3, 0] == 100


def test_alpha_endpoints_and_soft_attenuation():
    plate, fg, alpha = scene()
    alpha[0] = 0.0
    soft = np.zeros((6, 6), np.float32); soft[5] = 0.5
    out = protected_compose(plate, fg, alpha, soft=soft).image
    assert (out[0] == 100).all() and (out[1] == 200).all() and (out[5] == 150).all()


def test_vacated_fill_needs_permission_confidence_and_an_open_pixel():
    plate = np.full((4, 4, 3), 100, np.uint8)
    cand = np.full((4, 4, 3), 140, np.uint8)
    t = np.ones((4, 4), np.float32); s = np.zeros((4, 4), np.float32); q = np.full((4, 4), 0.5, np.float32)
    permit = np.zeros((4, 4), bool); permit[0] = True; permit[1] = True
    hard = np.zeros((4, 4), bool); hard[1] = True
    zero = np.zeros((4, 4), np.float32)
    out = protected_compose(plate, plate, zero, hard=hard, fill=(t, s, q, permit, cand))
    assert (out.image[0] == 120).all()                       # V=0.5 -> halfway to the candidate
    assert (out.image[1] == 100).all() and (out.image[2:] == 100).all()
    assert out.restored == 4 and out.contributing == 4       # only the hard row is a refusal; rows 2-3 were never permitted


def test_shape_and_non_finite_maps_are_rejected():
    plate, fg, alpha = scene()
    with pytest.raises(ValueError):
        protected_compose(plate, fg, alpha[:3])
    alpha[0, 0] = np.nan
    with pytest.raises(ValueError):
        protected_compose(plate, fg, alpha)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
