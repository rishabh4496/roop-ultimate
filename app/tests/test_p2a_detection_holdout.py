"""P2A holdout metrics: one-to-one matching, zero denominators unavailable, Wilson interval.
These test the arithmetic only; no detector result or holdout number is produced here."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.detection_holdout import iou, match_one_to_one, precision, recall, wilson_interval  # noqa: E402


class HoldoutMetricsTest(unittest.TestCase):

    def test_duplicate_detection_of_one_face_is_a_false_positive(self):
        truth = [(0, 0, 10, 10)]
        cands = [(0, 0, 10, 10), (0.5, 0.5, 10.5, 10.5)]
        tp, fp, fn = match_one_to_one(cands, truth, 0.5)
        self.assertEqual((tp, fp, fn), (1, 1, 0))               # control: plain counting would say 2 TP

    def test_disjoint_boxes_never_match_even_at_threshold_zero(self):
        self.assertEqual(match_one_to_one([(0, 0, 10, 10)], [(50, 50, 60, 60)], 0.0), (0, 1, 1))

    def test_two_faces_each_matched_once(self):
        truth = [(0, 0, 10, 10), (20, 0, 30, 10)]
        cands = [(20, 0, 30, 10), (0, 0, 10, 10), (50, 50, 60, 60)]
        self.assertEqual(match_one_to_one(cands, truth, 0.5), (2, 1, 0))

    def test_zero_denominators_are_unavailable_not_zero(self):
        self.assertIsNone(precision(0, 0))
        self.assertIsNone(recall(0, 0))
        self.assertEqual(precision(0, 3), 0.0)
        self.assertEqual(recall(2, 2), 0.5)

    def test_iou_of_identical_and_disjoint_boxes(self):
        self.assertEqual(iou((0, 0, 2, 2), (0, 0, 2, 2)), 1.0)
        self.assertEqual(iou((0, 0, 2, 2), (5, 5, 7, 7)), 0.0)

    def test_wilson_interval_known_value_and_empty(self):
        lo, hi = wilson_interval(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertIsNone(wilson_interval(0, 0))

    def test_rejects_malformed_boxes_and_bounds(self):
        with self.assertRaises(ValueError):
            match_one_to_one([(0, 0, 0, 10)], [], 0.5)          # validates even when one side empty
        with self.assertRaises(ValueError):
            match_one_to_one([], [(0, 0, 10, 10)], 1.5)
        with self.assertRaises(ValueError):
            wilson_interval(3, 2)
        with self.assertRaises(ValueError):
            wilson_interval(1, 2, z=0.0)
        with self.assertRaises(ValueError):
            precision(True, 0)


class HoldoutInputHardeningTest(unittest.TestCase):

    def test_counts_must_be_plain_integers(self):
        for bad in (3.0, float("inf"), True):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                precision(bad, 0)
            with self.subTest(value=bad), self.assertRaises(ValueError):
                recall(1, bad)

    def test_string_coordinates_are_rejected_not_parsed(self):
        with self.assertRaises(ValueError):
            iou("1234", (0, 0, 2, 2))
        with self.assertRaises(ValueError):
            iou(("1", "2", "3", "4"), (0, 0, 2, 2))
        with self.assertRaises(ValueError):
            match_one_to_one([("0", "0", "10", "10")], [], 0.5)

if __name__ == "__main__":
    unittest.main()
