"""P8D bytes-by-route telemetry and DLPack ownership contract (roop/transfer_telemetry.py)."""
import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import transfer_telemetry as tt  # noqa: E402


def test_telemetry_accumulates_bytes_and_counts_per_route():
    tel = tt.TransferTelemetry()
    tel.record("h2d", 100)
    tel.record("h2d", 50)
    tel.record("d2h", 7)
    assert tel.snapshot() == {"h2d": (150, 2), "d2h": (7, 1)}


@pytest.mark.parametrize("route,nbytes", [("", 1), ("h2d", -1), ("h2d", 1.5), ("h2d", True)])
def test_telemetry_rejects_bad_route_or_bytes(route, nbytes):
    with pytest.raises((TypeError, ValueError)):
        tt.TransferTelemetry().record(route, nbytes)


def _handoff(**over):
    base = dict(
        producer_device_id="GPU-abc",
        consumer_device_id="GPU-abc",
        shape=(1080, 1920, 3),
        itemsize=1,
        strides_bytes=(1920 * 3, 3, 1),
        producer_event_recorded=True,
        consumer_event_completed=True,
        capsule_consumptions=1,
    )
    base.update(over)
    return tt.DLPackHandoff(**base)


def test_clean_handoff_has_no_violations():
    assert _handoff().violations() == []


@pytest.mark.parametrize(
    "over,needle",
    [
        ({"consumer_device_id": "GPU-other"}, "device identity"),
        ({"shape": (-1, 3)}, "negative"),
        ({"itemsize": 0}, "itemsize"),
        ({"strides_bytes": (1,)}, "strides"),
        ({"producer_event_recorded": False}, "producer event"),
        ({"consumer_event_completed": False}, "consumer completion"),
        ({"capsule_consumptions": 2}, "more than once"),
    ],
)
def test_each_ownership_rule_is_enforced(over, needle):
    problems = _handoff(**over).violations()
    assert any(needle in p for p in problems), problems


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
