"""P8C half-open interval merge and E-subset-of-A coverage gate (roop/interval_algebra.py)."""
import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import interval_algebra as ia  # noqa: E402


def test_merge_sorts_and_joins_overlapping_and_touching_windows():
    assert ia.merge_half_open([(10, 20), (0, 5), (5, 8), (15, 25)]) == [(0, 8), (10, 25)]


def test_half_open_end_is_excluded_so_windows_do_not_overlap_by_one():
    passed, missing = ia.coverage_gate([5], [(0, 5)])
    assert not passed and missing == [5]
    assert ia.coverage_gate([4], [(0, 5)]) == (True, [])


def test_coverage_gate_reports_every_missed_eligible_index():
    passed, missing = ia.coverage_gate([1, 7, 3, 9], [(0, 4), (6, 8)])
    assert not passed and missing == [9]


def test_empty_eligible_set_passes_trivially_and_caller_owns_prescan_success():
    assert ia.coverage_gate([], []) == (True, [])


@pytest.mark.parametrize("bad", [(-1, 3), (3, 3), (5, 2), (1.0, 4), (True, 4)])
def test_invalid_interval_bounds_are_rejected(bad):
    with pytest.raises(ValueError):
        ia.merge_half_open([bad])


def test_negative_eligible_index_is_rejected():
    with pytest.raises(ValueError):
        ia.coverage_gate([-1], [(0, 4)])


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
