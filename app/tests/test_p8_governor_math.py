"""P8E time-based EMA and promotion hysteresis (roop/governor_math.py)."""
import math
import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import governor_math as gm  # noqa: E402


def test_alpha_matches_formula_and_rejects_bad_clock():
    assert gm.ema_alpha(1.0, 1.0) == pytest.approx(1 - math.exp(-1))
    for dt, tau in [(0, 1), (-1, 1), (1, 0), (math.nan, 1), (1, math.inf)]:
        with pytest.raises(ValueError):
            gm.ema_alpha(dt, tau)


def test_ema_moves_toward_sample_and_seeds_on_first_value():
    assert gm.ema_update(None, 10.0, 1.0, 2.0) == 10.0
    m = gm.ema_update(10.0, 20.0, 1.0, 2.0)
    assert m == pytest.approx(10.0 + (1 - math.exp(-0.5)) * 10.0)


def test_nonfinite_sample_or_nonpositive_dt_is_unknown_not_zero():
    assert gm.ema_update(5.0, math.nan, 1.0, 1.0) is None
    assert gm.ema_update(5.0, 1.0, 0.0, 1.0) is None
    assert gm.ema_update(5.0, 1.0, -2.0, 1.0) is None


def test_reduce_is_immediate_and_promotion_needs_dwell_and_cooldown():
    gate = gm.PromotionGate(low=0.2, high=0.5, dwell_s=2.0, cooldown_s=5.0, max_level=3, level=1)
    assert gate.observe(0.0, 0.1) == "reduce" and gate.level == 0
    assert gate.observe(1.0, 0.9) == "hold"  # dwell (from t=1) not met, cooldown until t=5
    assert gate.observe(5.0, 0.9) == "promote" and gate.level == 1  # dwell and cooldown both met
    assert gate.observe(7.5, 0.9) == "hold"  # new cooldown runs until t=10


def test_mid_band_resets_dwell_so_no_oscillating_promotion():
    gate = gm.PromotionGate(low=0.2, high=0.5, dwell_s=2.0, cooldown_s=0.0, max_level=3)
    gate.observe(0.0, 0.9)
    gate.observe(1.0, 0.3)  # between thresholds: dwell restarts
    assert gate.observe(2.5, 0.9) == "hold"
    assert gate.observe(4.5, 0.9) == "promote"


def test_unknown_headroom_holds_and_clock_must_not_go_backwards():
    gate = gm.PromotionGate(low=0.2, high=0.5, dwell_s=0.0, cooldown_s=0.0, max_level=2)
    assert gate.observe(0.0, None) == "hold"
    with pytest.raises(ValueError):
        gate.observe(-1.0, 0.9)


def test_promotion_is_capped_at_max_level():
    gate = gm.PromotionGate(low=0.2, high=0.5, dwell_s=0.0, cooldown_s=0.0, max_level=1)
    assert gate.observe(0.0, 0.9) == "promote"
    assert gate.observe(1.0, 0.9) == "hold"


def test_threshold_order_is_validated():
    with pytest.raises(ValueError):
        gm.PromotionGate(low=0.5, high=0.2, dwell_s=0, cooldown_s=0, max_level=1)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
