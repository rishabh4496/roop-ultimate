"""Crop consumer (P2B): the production align_crop, given visibility weights, must put the
rendered landmarks where the template expects them. Measured on pixels, not on the solver."""

import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ROOP_SKIP_STARTUP", "1")

import roop.globals  # noqa: E402,F401
from roop.face_util import align_crop, swap_template_points  # noqa: E402


def _dot_centroid(crop, centre, radius=4):
    """Intensity-weighted centroid of the bright dot near ``centre`` in the crop."""
    x0, y0 = int(round(centre[0])) - radius, int(round(centre[1])) - radius
    patch = crop[max(0, y0):y0 + 2 * radius + 1, max(0, x0):x0 + 2 * radius + 1].astype(np.float64)
    ys, xs = np.mgrid[max(0, y0):max(0, y0) + patch.shape[0], max(0, x0):max(0, x0) + patch.shape[1]]
    total = patch.sum()
    if total <= 0:
        return None
    return np.array([(xs * patch).sum() / total, (ys * patch).sum() / total])


class CropConsumerTest(unittest.TestCase):

    def setUp(self):
        dst = swap_template_points(112, "arcface")
        # Frame-space landmarks: the crop template, scaled and moved into a 300x300 frame.
        self.true_kps = ((dst - dst.mean(0)) * 3.0 + [150.0, 150.0]).astype(np.float32)
        self.dst = dst
        self.image = np.zeros((300, 300), np.uint8)
        for (x, y) in self.true_kps:
            cv2.circle(self.image, (int(round(x)), int(round(y))), 2, 255, -1)

    def _rendered_error(self, kps, weights):
        crop, M = align_crop(self.image, kps, 112, mode="arcface", weights=weights)
        errors = []
        for i, expected in enumerate(self.dst):
            got = _dot_centroid(crop, expected)
            self.assertIsNotNone(got, f"no rendered dot near template point {i}")
            errors.append(float(np.linalg.norm(got - expected)))
        return max(errors), M

    def test_weighted_crop_renders_landmarks_at_the_template(self):
        kps = self.true_kps.astype(np.float32).copy()
        kps[1] += [-22.0, 20.0]                                 # right eye keypoint on an occluder
        weights = np.ones(5, np.float32)
        weights[1] = 0.05
        worst, M = self._rendered_error(kps, weights)
        self.assertLess(worst, 1.5, "rendered landmarks must land within 1.5 px of the template")
        self.assertEqual(M.shape, (2, 3))

    def test_control_unweighted_crop_misplaces_the_landmarks(self):
        kps = self.true_kps.astype(np.float32).copy()
        kps[1] += [-22.0, 20.0]
        worst, _ = self._rendered_error(kps, None)
        self.assertGreater(worst, 3.0, "control: without weights the occluded keypoint must show up in the crop")

    def test_clean_keypoints_unchanged_by_weights(self):
        kps = self.true_kps.astype(np.float32)
        worst, _ = self._rendered_error(kps, np.ones(5, np.float32))
        self.assertLess(worst, 1.5)


if __name__ == "__main__":
    unittest.main()
