"""P8B pure byte-budget admission and lease ledger (roop/byte_budget.py)."""
import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import byte_budget as bb  # noqa: E402

GIB = 2**30


def test_admission_formula_takes_the_tighter_of_app_cap_and_device_free():
    # B-A = 100, F-R = 60 -> limit 60
    assert bb.admissible_bytes(60, cap=200, app_resident=100, device_free=80, reserve=20)
    assert not bb.admissible_bytes(61, cap=200, app_resident=100, device_free=80, reserve=20)


def test_no_headroom_refuses_any_positive_increment_and_zero_is_admitted():
    assert not bb.admissible_bytes(1, cap=100, app_resident=100, device_free=10**9, reserve=0)
    assert bb.admissible_bytes(0, cap=100, app_resident=100, device_free=0, reserve=10)


@pytest.mark.parametrize("args", [(-1, 1, 0, 1, 0), (1, 1, -1, 1, 0), (1.0, 1, 0, 1, 0), (True, 1, 0, 1, 0)])
def test_negative_float_or_bool_inputs_are_rejected(args):
    with pytest.raises((TypeError, ValueError)):
        bb.admissible_bytes(*args)


def test_overflow_bound_is_enforced():
    with pytest.raises(ValueError):
        bb.admissible_bytes(bb.MAX_BYTES + 1, 1, 0, 1, 0)


def test_host_admission_uses_same_rule():
    assert bb.host_admissible(10, host_cap=100, host_app=50, host_free=40, host_reserve=5)
    assert not bb.host_admissible(36, host_cap=100, host_app=50, host_free=40, host_reserve=5)


def test_frame_size_vectors():
    assert bb.nv12_bytes(1920, 1080) == 3_110_400
    assert bb.packed_bytes(1920, 1080, 4, 1) == 8_294_400
    assert bb.pitched_planar_bytes([2048, 1024], [1080, 540]) == 2048 * 1080 + 1024 * 540
    with pytest.raises(ValueError):
        bb.pitched_planar_bytes([1], [1, 2])


def _budget(free=10 * GIB):
    return bb.DeviceBudget(
        device_id="GPU-abc",
        app_cap={"gpu": 8 * GIB, "host": 4 * GIB},
        reserve={"gpu": GIB, "host": GIB // 2},
        base={"gpu": GIB, "host": 0},
        device_free={"gpu": free, "host": 2 * GIB},
    )


def test_lease_admits_within_budget_and_release_is_exactly_once():
    budget = _budget()
    ticket = budget.try_acquire("render", "job1", 0, {"gpu": 2 * GIB, "host": GIB}, backing_id="b0")
    assert ticket is not None and budget.leased_bytes("gpu") == 2 * GIB
    budget.release(ticket)
    assert budget.leased_bytes("gpu") == 0 and budget.live_count() == 0
    with pytest.raises(RuntimeError):
        budget.release(ticket)


def test_partial_multi_domain_lease_persists_nothing_when_one_domain_refuses():
    budget = _budget()
    # host fits, gpu does not: headroom = min(cap 8 - base 1, free 10 - reserve 1) = 7 GiB, request 8 GiB
    assert budget.try_acquire("render", "job1", 0, {"gpu": 8 * GIB, "host": GIB}, backing_id="b") is None
    assert budget.leased_bytes("host") == 0 and budget.live_count() == 0


def test_unknown_free_sensor_refuses_rather_than_speculating():
    budget = bb.DeviceBudget(device_id="GPU-abc", app_cap={"gpu": 8 * GIB}, reserve={}, base={})
    assert budget.try_acquire("render", "job1", 0, {"gpu": 1}, backing_id="b") is None


def test_unknown_domain_refuses():
    assert _budget().try_acquire("render", "job1", 0, {"vram2": 1}, backing_id="b") is None


def test_free_sensor_update_changes_admission():
    budget = _budget(free=GIB)
    assert budget.try_acquire("render", "job1", 0, {"gpu": GIB}, backing_id="b") is None
    budget.set_device_free("gpu", 10 * GIB)
    assert budget.try_acquire("render", "job1", 0, {"gpu": GIB}, backing_id="b") is not None


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
