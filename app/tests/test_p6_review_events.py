"""P6C review/QC/correction event contract: validation, append-only log, queue ordering."""
import os
import sys
import unittest
from fractions import Fraction

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, APP)

from roop import review_events as re_  # noqa: E402


def _ev(seq, frame, track="t1", reason="observation_uncertainty", kind="review", gen=1, **kw):
    return re_.make_event(seq, kind, "job1", gen, frame, Fraction(1, 24), track, reason, **kw)


class EventContractTests(unittest.TestCase):
    def test_review_and_correction_valid(self):
        log = re_.append_event((), _ev(1, 10))
        log = re_.append_event(log, _ev(2, 0, kind="correction", resolution="abstain", ref_seq=1))
        self.assertEqual(len(log), 2)

    def test_malformed_refused(self):
        with self.assertRaises(ValueError):
            _ev(1, 10, reason="made_up_reason")
        with self.assertRaises(ValueError):
            _ev(1, -1)
        with self.assertRaises(ValueError):
            _ev(1, 10, kind="bogus")
        with self.assertRaises(ValueError):
            _ev(1, 10, kind="correction")  # no resolution or ref
        with self.assertRaises(ValueError):
            _ev(1, 10, resolution="abstain", ref_seq=1)  # non-correction with resolution
        with self.assertRaises(ValueError):
            re_.make_event(1, "review", "job1", 1, 0, 0.5, "t1", "track_reset")  # float timebase


class AppendOnlyTests(unittest.TestCase):
    def test_sequence_must_be_next(self):
        with self.assertRaises(ValueError):
            re_.append_event((), _ev(2, 0))

    def test_stale_generation_refused(self):
        log = re_.append_event((), _ev(1, 0, gen=2))
        with self.assertRaises(ValueError):
            re_.append_event(log, _ev(2, 0, gen=1))

    def test_correction_must_target_same_job_generation_review(self):
        log = re_.append_event((), _ev(1, 0, gen=1))
        with self.assertRaises(ValueError):
            re_.append_event(log, _ev(2, 0, gen=2, kind="correction", resolution="original", ref_seq=1))
        with self.assertRaises(ValueError):
            re_.append_event(log, _ev(2, 0, gen=1, kind="correction", resolution="original", ref_seq=9))

    def test_log_is_not_mutated(self):
        log = re_.append_event((), _ev(1, 0))
        re_.append_event(log, _ev(2, 1))
        self.assertEqual(len(log), 1)


class QueueTests(unittest.TestCase):
    def test_ordering_by_frame_then_track(self):
        log = ()
        log = re_.append_event(log, _ev(1, 30, track="b"))
        log = re_.append_event(log, _ev(2, 5, track="a"))
        log = re_.append_event(log, _ev(3, 5, track="a"))  # duplicate key, newest kept
        q = re_.review_queue(log)
        self.assertEqual([(e.frame, e.track, e.seq) for e in q], [(5, "a", 3), (30, "b", 1)])

    def test_resolved_items_leave_queue(self):
        log = re_.append_event((), _ev(1, 5))
        log = re_.append_event(log, _ev(2, 0, kind="correction", resolution="approved_selection", ref_seq=1))
        self.assertEqual(re_.review_queue(log), ())

    def test_qc_event_is_queued(self):
        log = re_.append_event((), _ev(1, 7, kind="qc", reason="export_failure"))
        self.assertEqual(len(re_.review_queue(log)), 1)


if __name__ == "__main__":
    unittest.main()
