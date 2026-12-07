"""The flow chain's anchor defers its corner search to the first step, bit-exactly.

`FlowCoaster.anchor` runs on every detected face of every Stage 2 frame; the
corners it found were read only when the detector then missed a frame. Live on
a 720p scan the search was 42% of the in-order consumer thread. It now runs at
the first `step` on a copy of the same ROI. These tests hold the deferred
schedule to the eager one (`DEFER_CORNERS = False`) on every field a step
returns and on the cloud and crop it carries forward, over random faces that
include ROIs clipped by the frame edge (the case that must stay eager).
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.flow_coast import FlowCoaster, MIN_INLIERS   # noqa: E402

H, W = 720, 1280


def _texture(rng):
    img = rng.integers(0, 255, (H, W), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _face(rng, centre, size, n=106):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rx, ry = 0.42 * size, 0.5 * size
    ring = np.stack([centre[0] + rx * np.cos(t), centre[1] + ry * np.sin(t)], 1)
    inner = centre + rng.uniform(-0.6, 0.6, (n // 3, 2)) * [rx, ry]
    lm = np.concatenate([ring[:n - len(inner)], inner]).astype(np.float32)
    lm += rng.normal(0, 0.3, lm.shape).astype(np.float32)        # sub-pixel, like a real net
    bb = np.array([lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max()], np.float32)
    return lm, bb


def _move(img, dx, dy, deg, centre):
    m = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), deg, 1.0)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _pair():
    eager = FlowCoaster()
    eager.DEFER_CORNERS = False
    return eager, FlowCoaster()


def _same(a, b):
    if a is None or b is None:
        return a is b
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


class DeferredAnchorEquivalenceTest(unittest.TestCase):

    def _assert_results_equal(self, ra, rb, ctx):
        self.assertEqual(ra is None, rb is None, ctx)
        if ra is None:
            return
        for f in ('consistent', 'n_points', 'n_inliers', 'inlier_ratio', 'reason', 'survival'):
            self.assertEqual(getattr(ra, f), getattr(rb, f), f'{ctx}: {f}')
        self.assertTrue(ra.median_residual == rb.median_residual
                        or (np.isinf(ra.median_residual) and np.isinf(rb.median_residual)), ctx)
        for f in ('landmarks', 'kps', 'bbox', 'transform'):
            self.assertTrue(_same(getattr(ra, f), getattr(rb, f)), f'{ctx}: {f}')

    def _assert_state_equal(self, a, b, ctx):
        self.assertEqual(a.anchored, b.anchored, ctx)
        if a._pts is not None or b._pts is not None:
            self.assertTrue(_same(a._pts, b._pts), f'{ctx}: cloud')
        self.assertTrue(_same(a._crop, b._crop), f'{ctx}: crop')
        self.assertEqual(a._origin, b._origin, ctx)
        self.assertEqual(a._crop_hw, b._crop_hw, ctx)
        self.assertEqual(a._scale, b._scale, ctx)

    def test_random_faces_step_identically(self):
        rng = np.random.default_rng(20261207)
        deferred = clipped = 0
        for case in range(160):
            img = _texture(rng)
            size = float(rng.uniform(60, 520))
            # a quarter of the faces sit on (or over) a frame edge: the ROI is clipped there
            if case % 4 == 0:
                centre = np.array([rng.choice([rng.uniform(-0.2, 0.45), rng.uniform(0.55, 1.2)]) * size,
                                   rng.uniform(0.3, 0.7) * H], np.float32)
                if case % 8 == 0:
                    centre[0] = W - centre[0]
            else:
                centre = np.array([rng.uniform(0.25, 0.75) * W, rng.uniform(0.3, 0.7) * H], np.float32)
            lm, bb = _face(rng, centre, size)
            kps = lm[:5].copy()
            a, b = _pair()
            ok_a = a.anchor(img, bb, lm, kps)
            ok_b = b.anchor(img, bb, lm, kps)
            self.assertEqual(ok_a, ok_b, f'case {case}')
            if not ok_b:
                continue
            if b._pending is not None:
                deferred += 1
            else:
                clipped += 1
            prev, frame_c = img, centre
            for step in range(4):
                dx, dy, deg = rng.normal(0, 3.0), rng.normal(0, 3.0), rng.normal(0, 2.0)
                nxt = _move(prev, dx, dy, deg, frame_c)
                ra, rb = a.step(nxt), b.step(nxt)
                ctx = f'case {case} step {step}'
                self._assert_results_equal(ra, rb, ctx)
                self._assert_state_equal(a, b, ctx)
                if ra is None or not ra.consistent:
                    break
                prev, frame_c = nxt, frame_c + (dx, dy)
        # the test must exercise both schedules, or it proves nothing about the one it is for
        self.assertGreater(deferred, 60)
        self.assertGreater(clipped, 5)

    def test_reanchor_before_any_step_discards_the_deferred_search(self):
        rng = np.random.default_rng(7)
        img0, img1 = _texture(rng), _texture(rng)
        lm0, bb0 = _face(rng, np.array([500.0, 360.0], np.float32), 240.0)
        lm1, bb1 = _face(rng, np.array([520.0, 350.0], np.float32), 250.0)
        a, b = _pair()
        for c in (a, b):
            self.assertTrue(c.anchor(img0, bb0, lm0, lm0[:5]))
            self.assertTrue(c.anchor(img1, bb1, lm1, lm1[:5]))      # the pre-pass's every-frame case
        nxt = _move(img1, 2.0, -1.5, 1.0, (520.0, 350.0))
        self._assert_results_equal(a.step(nxt), b.step(nxt), 'reanchored')
        self._assert_state_equal(a, b, 'reanchored')

    def test_kps_only_base_still_decides_at_anchor_time(self):
        # five points: whether the anchor holds depends on the corners found, so it is not deferred
        rng = np.random.default_rng(11)
        img = _texture(rng)
        _, bb = _face(rng, np.array([640.0, 360.0], np.float32), 260.0)
        # eyes, nose, mouth corners: a hull with an interior, like a detector's five points
        kps = np.array([[590, 320], [690, 320], [640, 370], [600, 420], [680, 420]], np.float32)
        b = FlowCoaster()
        self.assertTrue(b.anchor(img, bb, None, kps))
        self.assertIsNone(b._pending)
        self.assertGreater(len(b._pts), len(kps))
        self.assertGreaterEqual(len(b._pts), MIN_INLIERS)
        flat = np.full((H, W), 128, np.uint8)                       # no corners anywhere
        self.assertFalse(FlowCoaster().anchor(flat, bb, None, kps))

    def test_failed_step_clears_a_deferred_anchor(self):
        rng = np.random.default_rng(5)
        img = _texture(rng)
        lm, bb = _face(rng, np.array([640.0, 360.0], np.float32), 240.0)
        b = FlowCoaster()
        self.assertTrue(b.anchor(img, bb, lm, lm[:5]))
        self.assertTrue(b.anchored)
        r = b.step(_texture(np.random.default_rng(99)))            # unrelated picture: no rigid motion
        self.assertFalse(r.consistent)
        self.assertFalse(b.anchored)
        self.assertIsNone(b._pending)
        self.assertIsNone(b.step(img))


if __name__ == '__main__':
    unittest.main()
