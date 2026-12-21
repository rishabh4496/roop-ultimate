"""P6B queue transitions, exactly-once commit ledger, half-open interval validator."""
import os
import sys
import unittest
from fractions import Fraction

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, APP)

from roop import queue_transitions as qt  # noqa: E402


class TransitionTests(unittest.TestCase):
    def test_legal_happy_path(self):
        s = qt.SUBMITTED
        for t in (qt.VALIDATING, qt.QUEUED, qt.RUNNING, qt.VERIFYING, qt.COMPLETED):
            s = qt.transition(s, t)
        self.assertEqual(s, qt.COMPLETED)

    def test_completed_only_from_verifying(self):
        for src in qt.TRANSITIONS:
            if src != qt.VERIFYING and qt.COMPLETED in qt.TRANSITIONS[src]:
                self.fail(f"{src} may reach COMPLETED without verification")

    def test_illegal_and_unknown_refused(self):
        with self.assertRaises(ValueError):
            qt.transition(qt.QUEUED, qt.COMPLETED)
        with self.assertRaises(ValueError):
            qt.transition(qt.CANCELLED, qt.RUNNING)
        with self.assertRaises(ValueError):
            qt.transition("BOGUS", qt.RUNNING)

    def test_recovery_and_cancel_reachable(self):
        qt.transition(qt.RUNNING, qt.RECOVERY_REQUIRED)
        qt.transition(qt.RECOVERY_REQUIRED, qt.QUEUED)
        qt.transition(qt.RUNNING, qt.CANCEL_REQUESTED)
        qt.transition(qt.CANCEL_REQUESTED, qt.CANCELLED)


class LedgerTests(unittest.TestCase):
    def test_new_duplicate_conflict(self):
        d1 = qt.commit_digest("p", "m", "u1", "s", "j")
        ledger, out = qt.record_commit({}, "u1", d1)
        self.assertEqual(out, "new")
        ledger2, out = qt.record_commit(ledger, "u1", d1)
        self.assertEqual((out, ledger2), ("duplicate", ledger))
        d2 = qt.commit_digest("p", "m2", "u1", "s", "j")
        ledger3, out = qt.record_commit(ledger, "u1", d2)
        self.assertEqual(out, "conflict")
        self.assertEqual(ledger3["u1"], d1)

    def test_digest_is_deterministic(self):
        self.assertEqual(qt.commit_digest("p", "m", "u", "s", "j"), qt.commit_digest("p", "m", "u", "s", "j"))
        self.assertNotEqual(qt.commit_digest("p", "m", "u", "s", "j"), qt.commit_digest("p", "m", "u", "s", "k"))


class IntervalTests(unittest.TestCase):
    def test_valid_contiguous(self):
        self.assertEqual(qt.validate_intervals([(0, 5), (5, 10)], 0, 10), [])
        self.assertEqual(qt.validate_intervals([(Fraction(0), Fraction(1, 3)), (Fraction(1, 3), 1)], 0, 1), [])

    def test_gap_overlap_empty_and_bounds_refused(self):
        self.assertTrue(qt.validate_intervals([(0, 4), (5, 10)], 0, 10))  # gap
        self.assertTrue(qt.validate_intervals([(0, 6), (5, 10)], 0, 10))  # overlap
        self.assertTrue(qt.validate_intervals([(0, 0), (0, 10)], 0, 10))  # empty
        self.assertTrue(qt.validate_intervals([(1, 5), (5, 10)], 0, 10))  # wrong start
        self.assertTrue(qt.validate_intervals([(0, 5), (5, 9)], 0, 10))  # wrong end
        self.assertTrue(qt.validate_intervals([], 0, 10))

    def test_sum_of_lengths_not_enough(self):
        # lengths sum to 10 but the second interval leaves a gap at [4,5)
        self.assertTrue(qt.validate_intervals([(0, 4), (5, 11)], 0, 10))

    def test_floats_refused(self):
        self.assertTrue(qt.validate_intervals([(0.0, 5), (5, 10)], 0, 10))




class QueueAuditTests(unittest.TestCase):
    """routes_queue reports an edge outside the lifecycle table but never blocks it (observe-only)."""

    def test_illegal_edge_is_reported_and_still_applied(self):
        import routes_queue
        from unittest import mock
        job = {"state": "CANCELLED"}
        with mock.patch.object(routes_queue, "_swallowed") as reported:
            routes_queue._set_state(job, "QUEUED")
        self.assertEqual(job["state"], "QUEUED")
        reported.assert_called_once()

    def test_legal_and_same_state_edges_are_silent(self):
        import routes_queue
        from unittest import mock
        job = {"state": "QUEUED"}
        with mock.patch.object(routes_queue, "_swallowed") as reported:
            routes_queue._set_state(job, "PREPARING")
            routes_queue._set_state(job, "PROCESSING")
        self.assertEqual(job["state"], "PROCESSING")
        reported.assert_not_called()


if __name__ == "__main__":
    unittest.main()
