"""A degenerate (collinear) profile fit must fall back to the 5-point similarity, never raise into the render."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

from roop import face_analyser, geometric_alignment as ga  # noqa: E402


class ProfileFallbackTest(unittest.TestCase):
    def test_collinear_anchor_fit_falls_back_instead_of_raising(self):
        frame = np.full((240, 240, 3), 128, np.uint8)
        kps = np.array([[100, 100], [140, 102], [120, 125], [105, 150], [135, 151]], np.float32)

        def degenerate(*a, **k):
            raise ValueError("degenerate similarity fit: collinear points")
        solver = ga.PoseAwareAlignmentSolver()
        with mock.patch.object(face_analyser, "profile_stable_anchor_alignment", degenerate):
            result = solver.align_face(frame, kps, yaw_degrees=80.0, pitch_degrees=0.0,
                                       roll_degrees=0.0, crop_size=128)
        crop, forward, inverse, meta = result
        self.assertEqual(crop.shape[:2], (128, 128))
        self.assertTrue(np.isfinite(forward).all() and np.isfinite(inverse).all())

    def test_the_collinear_fit_itself_abstains(self):
        line = np.array([[0, 0], [1, 1], [2, 2]], np.float32)
        dst = np.array([[0, 0], [1, 0], [2, 0]], np.float32)
        with self.assertRaises(ValueError):
            face_analyser.weighted_umeyama_alignment(line, dst)


if __name__ == "__main__":
    unittest.main()
