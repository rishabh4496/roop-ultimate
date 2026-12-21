"""P8F partition proof, stale-commit guard and heterogeneous dispatch (roop/segment_commit.py)."""
import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import segment_commit as sc  # noqa: E402


def test_partition_accepts_sorted_contiguous_cover_of_half_open_range():
    assert sc.check_partition(0, 30, [(10, 30), (0, 10)]) == (True, "ok")


@pytest.mark.parametrize(
    "segments,needle",
    [
        ([(0, 10), (11, 30)], "gap or overlap"),
        ([(0, 10), (9, 30)], "gap or overlap"),
        ([(1, 10), (10, 30)], "first segment"),
        ([(0, 9), (9, 29)], "last segment"),
        ([(0, 10), (10, 10), (10, 30)], "end <= start"),
        ([], "no segments"),
    ],
)
def test_partition_refuses_each_broken_shape(segments, needle):
    ok, reason = sc.check_partition(0, 30, segments)
    assert not ok and needle in reason


def test_partition_refuses_empty_or_inverted_range_and_bad_types():
    assert sc.check_partition(5, 5, [(5, 5)])[0] is False
    with pytest.raises(ValueError):
        sc.check_partition(-1, 5, [(0, 5)])
    with pytest.raises(ValueError):
        sc.check_partition(0, 5, [(0.0, 5)])


def _key(gen=1, inp="in", cfg="cfg", s=0, e=10):
    return sc.CommitKey(job_generation=gen, input_hash=inp, settings_hash=cfg, range_start=s, range_end=e)


def test_commit_once_then_second_commit_is_a_collision():
    ledger = sc.SegmentLedger(generation=1)
    ledger.reserve(_key())
    ledger.commit(_key(), "digest")
    assert ledger.committed_count() == 1
    with pytest.raises(sc.SegmentCollision):
        ledger.commit(_key(), "digest")


def test_stale_generation_can_never_reserve_or_commit():
    ledger = sc.SegmentLedger(generation=2)
    with pytest.raises(sc.StaleCommit):
        ledger.reserve(_key(gen=1))
    assert ledger.committed_count() == 0


def test_commit_requires_matching_reservation():
    ledger = sc.SegmentLedger(generation=1)
    with pytest.raises(sc.StaleCommit):
        ledger.commit(_key(), "digest")
    ledger.reserve(_key(inp="a"))
    with pytest.raises(sc.StaleCommit):
        ledger.commit(_key(inp="b"), "digest")


def test_same_range_with_different_input_is_an_explicit_collision():
    ledger = sc.SegmentLedger(generation=1)
    ledger.reserve(_key(inp="a"))
    with pytest.raises(sc.SegmentCollision):
        ledger.reserve(_key(inp="b"))


def test_predicted_completion_sums_all_terms_and_unknown_rate_is_never_assigned():
    w = sc.WorkerCost("gpu", rate_fps=100.0, startup_s=1.0, seek_s=0.5, transport_s=0.25, encode_s=2.0, wait_s=0.25)
    assert sc.predicted_completion(500, w) == pytest.approx(1 + 0.5 + 0.25 + 2 + 0.25 + 5.0)
    assert sc.predicted_completion(500, sc.WorkerCost("cpu", rate_fps=None)) is None
    assert sc.predicted_completion(500, sc.WorkerCost("cpu", rate_fps=0.0)) is None


def test_assign_chunk_picks_minimum_predicted_feasible_worker():
    fast = sc.WorkerCost("fast", rate_fps=100.0, startup_s=1.0)
    slow = sc.WorkerCost("slow", rate_fps=20.0)
    gone = sc.WorkerCost("gone", rate_fps=1000.0, feasible=False)
    assert sc.assign_chunk(500, [slow, fast, gone]) == "fast"
    assert sc.assign_chunk(500, [gone]) is None
    assert sc.assign_chunk(500, []) is None


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
