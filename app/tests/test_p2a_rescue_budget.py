"""P2A rescue budget: capped, reason-tagged, denials recorded as needs_review, and the
rotated rescue really stops at the cap (control: with no budget all three turns run)."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ROOP_SKIP_STARTUP", "1")

from roop.rescue_budget import REASONS, RescueBudget  # noqa: E402


class RescueBudgetTest(unittest.TestCase):

    def test_per_frame_cap_and_denial_is_needs_review(self):
        b = RescueBudget(per_frame=2)
        b.start_frame(7)
        self.assertTrue(b.request("no_detection"))
        self.assertTrue(b.request("no_detection"))
        self.assertFalse(b.request("high_roll"))
        self.assertEqual(b.needs_review, [(7, "high_roll")])
        b.start_frame(8)
        self.assertTrue(b.request("small_face"))          # a new frame gets a fresh per-frame cap

    def test_per_job_cap_spans_frames(self):
        b = RescueBudget(per_frame=5, per_job=2)
        b.start_frame(0)
        self.assertTrue(b.request("no_detection"))
        b.start_frame(1)
        self.assertTrue(b.request("no_detection"))
        b.start_frame(2)
        self.assertFalse(b.request("no_detection"))
        self.assertEqual(b.needs_review, [(2, "no_detection")])

    def test_coverage_by_reason_counts_grants_only(self):
        b = RescueBudget(per_frame=3)
        b.start_frame(0)
        b.request("no_detection")
        b.request("partial_miss")
        self.assertEqual(dict(b.granted), {"no_detection": 1, "partial_miss": 1})

    def test_unknown_reason_and_bad_caps_are_rejected(self):
        with self.assertRaises(ValueError):
            RescueBudget().request("because")
        for bad in (0, -1, True, 1.5):
            with self.subTest(per_frame=bad), self.assertRaises(ValueError):
                RescueBudget(per_frame=bad)
        self.assertIn("no_detection", REASONS)

    def test_max_concurrent_lease_cap_and_bounded_review(self):
        b = RescueBudget(per_frame=5, max_concurrent=1, max_review=2)
        b.start_frame(0)
        self.assertTrue(b.acquire_lease("no_detection"))
        self.assertFalse(b.acquire_lease("high_roll"))       # blocked by concurrent lease
        b.release_lease()
        self.assertTrue(b.acquire_lease("partial_miss"))
        self.assertFalse(b.acquire_lease("border_clip"))
        self.assertFalse(b.acquire_lease("small_face"))
        self.assertEqual(len(b.needs_review), 2)
        self.assertEqual(b.dropped_review_count, 1)
        self.assertEqual(b.needs_review, [(0, "border_clip"), (0, "small_face")])


class RescueBudgetRefundTest(unittest.TestCase):

    def test_refund_returns_one_slot_and_never_more_than_was_granted(self):
        b = RescueBudget(per_frame=1, per_job=5)
        b.refund("no_detection")                          # nothing granted yet: a no-op
        self.assertTrue(b.request("no_detection"))
        self.assertFalse(b.request("no_detection"))       # frame cap reached
        b.refund("no_detection")
        self.assertEqual(b.granted["no_detection"], 0)
        self.assertTrue(b.request("no_detection"))        # the slot is usable again
        b.refund("no_detection")
        b.refund("no_detection")                          # second refund exceeds the grants
        self.assertEqual((b._frame_used, b._job_used), (0, 0))


class RotatedRescueBudgetTest(unittest.TestCase):

    def test_a_turn_that_raises_gives_its_slot_back_but_a_clean_miss_does_not(self):
        from roop import face_util
        frame = np.zeros((8, 8, 3), np.uint8)

        def run(effect):
            budget = RescueBudget(per_frame=1)
            with mock.patch.object(face_util, "_rotated_pass", side_effect=effect):
                face_util._rescue_rotated(frame, budget=budget, reason="no_detection")
            return budget

        self.assertEqual(run(RuntimeError("transient")).granted["no_detection"], 0)
        self.assertEqual(run(lambda *a: []).granted["no_detection"], 1)

    def test_budget_of_one_runs_one_turn_and_control_runs_three(self):
        from roop import face_util
        frame = np.zeros((8, 8, 3), np.uint8)
        calls = []

        def fake_pass(frame_, angle, rotated, known, w, h):
            calls.append(angle)
            return []

        with mock.patch.object(face_util, "_rotated_pass", side_effect=fake_pass):
            face_util._rescue_rotated(frame, budget=RescueBudget(per_frame=1), reason="no_detection")
            self.assertEqual(calls, ["clockwise"])
            calls.clear()
            face_util._rescue_rotated(frame)                 # control: no budget, all three turns
            self.assertEqual(calls, ["clockwise", "anticlockwise", "180"])


class RescueBudgetHardeningTest(unittest.TestCase):

    def test_review_queue_is_bounded_and_drops_are_counted(self):
        b = RescueBudget(per_frame=1, max_review=2)
        b.start_frame(0)
        self.assertTrue(b.request("no_detection"))
        for reason in ("high_roll", "border_clip", "small_face"):
            self.assertFalse(b.request(reason))
        self.assertEqual(b.review_dropped, 1)                # oldest denial pushed out, and counted
        self.assertEqual(b.needs_review, [(0, "border_clip"), (0, "small_face")])

    def test_release_without_a_lease_is_counted_not_hidden(self):
        b = RescueBudget(per_frame=5, max_concurrent=1)
        b.release_lease()                                    # nothing held: an underflow
        self.assertEqual(b.lease_underflows, 1)
        self.assertTrue(b.acquire_lease("no_detection"))
        b.release_lease()                                    # matched release: no new underflow
        self.assertEqual(b.lease_underflows, 1)

if __name__ == "__main__":
    unittest.main()
