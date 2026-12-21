"""P2B gates: collinear/sparse/negative-scale abstention, provenance of imputed points,
and the AlignmentQualification record. Each positive case has a control that would fail
without the gate."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.visibility_alignment import (AlignmentQualification, Observation, apply,  # noqa: E402
                                       compose_similarity, qualify_alignment,
                                       reconstruct_keypoints, sample_probability,
                                       weighted_similarity)

TEMPLATE = np.array([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7],
                     [41.5, 92.4], [70.7, 92.2]], np.float32)


def _kps(cx=300.0, cy=240.0):
    return ((TEMPLATE - TEMPLATE.mean(0)) * 3.0 + [cx, cy]).astype(np.float32)


class DegeneracyGateTest(unittest.TestCase):

    def test_collinear_support_abstains(self):
        line = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], float)
        dst = line * 2 + 5
        self.assertIsNone(weighted_similarity(line, dst))
        # control: the same points with a non-collinear spread do fit
        bent = line.copy()
        bent[2, 1] = 1.0
        self.assertIsNotNone(weighted_similarity(bent, bent * 2 + 5))

    def test_negative_scale_abstains(self):
        line = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], float)
        reversed_target = (np.array([[4, 0], [3, 0], [2, 0], [1, 0], [0, 0]], float) * 2 + 5)
        self.assertIsNone(weighted_similarity(line, reversed_target))

    def test_sparse_weight_abstains(self):
        k = _kps()
        w = np.array([1.0, 1.0, 0.0, 0.0, 0.0], np.float32)     # only two points carry weight
        self.assertIsNone(weighted_similarity(k, TEMPLATE, w))
        self.assertIsNotNone(weighted_similarity(k, TEMPLATE, np.ones(5, np.float32)))

    def test_non_finite_or_negative_weight_abstains(self):
        k = _kps()
        self.assertIsNone(weighted_similarity(k, TEMPLATE, np.array([1, 1, np.nan, 1, 1], np.float32)))
        self.assertIsNone(weighted_similarity(k, TEMPLATE, np.array([1, 1, -1, 1, 1], np.float32)))


class ProvenanceTest(unittest.TestCase):

    def test_rebuilt_points_are_flagged_predicted_and_default_return_is_unchanged(self):
        k0 = _kps()
        lm0 = np.concatenate([k0, np.random.default_rng(3).uniform(-60, 60, (101, 2)) + [300, 240]]).astype(np.float32)
        M = compose_similarity(1.02, 4.0, np.array([7.0, -5.0]))
        k = apply(M, k0).astype(np.float32)
        lm = apply(M, lm0).astype(np.float32)
        w = np.ones(5, np.float32)
        w[1] = 0.05
        k[1] += [-22.0, 20.0]                                   # eye keypoint on the occluder
        wl = np.ones(len(lm), np.float32)
        plain = reconstruct_keypoints(k, w, lm, wl, Observation(k0, lm0))
        self.assertEqual(len(plain), 3)
        got, w2, n, predicted = reconstruct_keypoints(k, w, lm, wl, Observation(k0, lm0), provenance=True)
        self.assertEqual(n, 1)
        self.assertEqual(predicted.tolist(), [False, True, False, False, False])
        self.assertAlmostEqual(float(w2[1]), 0.6, places=5)

    def test_no_prior_marks_nothing_predicted(self):
        k = _kps()
        w = np.array([0.05, 1, 1, 1, 1], np.float32)
        _, _, n, predicted = reconstruct_keypoints(k, w, np.zeros((106, 2)), np.ones(106), None, provenance=True)
        self.assertEqual(n, 0)
        self.assertFalse(predicted.any())


class QualificationTest(unittest.TestCase):

    def test_measured_fit_is_qualified_with_small_residual(self):
        k = _kps()
        q = qualify_alignment(k, np.ones(5, np.float32), TEMPLATE)
        self.assertIsInstance(q, AlignmentQualification)
        self.assertFalse(q.fallback)
        self.assertEqual(q.reason, "qualified")
        self.assertEqual(q.visible_support, 5)
        self.assertLess(q.residual_median_px, 1e-2)
        self.assertGreater(q.scale, 0.0)
        self.assertIsNotNone(q.matrix)

    def test_predicted_points_never_count_as_measured_support(self):
        k = _kps()
        w = np.array([1, 1, 0.6, 1, 1], np.float32)            # point 2 was rebuilt
        predicted = np.array([False, False, True, False, False])
        q = qualify_alignment(k, w, TEMPLATE, predicted=predicted)
        self.assertEqual(q.visible_support, 4)
        self.assertEqual(q.predicted_support, 1)
        # control: without the flag the same point is counted as measured
        self.assertEqual(qualify_alignment(k, w, TEMPLATE).visible_support, 5)

    def test_sparse_support_falls_back_with_matrix_none(self):
        k = _kps()
        w = np.array([1, 1, 0.05, 0.05, 0.05], np.float32)
        q = qualify_alignment(k, w, TEMPLATE)
        self.assertTrue(q.fallback)
        self.assertIsNone(q.matrix)
        self.assertEqual(q.reason, "sparse visible support")

    def test_collinear_measured_points_fall_back(self):
        line = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], np.float32) * 10 + 100
        q = qualify_alignment(line, np.ones(5, np.float32), TEMPLATE)
        self.assertTrue(q.fallback)
        self.assertIsNone(q.matrix)
        self.assertIn("degenerate", q.reason)

    def test_mismatched_weight_shape_abstains(self):
        k = _kps()
        self.assertIsNone(weighted_similarity(k, TEMPLATE, np.ones(3, np.float32)))

    def test_dense_landmarks_preserve_support_floor(self):
        k = _kps()
        rng = np.random.default_rng(11)
        pts = np.concatenate([k, rng.uniform(-60, 60, (101, 2)) + [300, 240]]).astype(np.float32)
        M = compose_similarity(0.5, 10.0, np.array([12.0, -8.0]))
        dst = apply(M, pts)
        # Uniform positive weights normalize to 1/n (~0.00943 at n=106), above the scaled 0.05/n floor.
        w = np.full(len(pts), 0.002, np.float32)
        got = weighted_similarity(pts, dst, w)
        self.assertIsNotNone(got)
        np.testing.assert_allclose(got, M, atol=1e-3)

    def test_collinear_dst_and_nonfinite_coords_abstain(self):
        k = _kps()
        collinear_dst = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], float)
        self.assertIsNone(weighted_similarity(k, collinear_dst))
        bad_src = k.copy()
        bad_src[0, 0] = np.nan
        self.assertIsNone(weighted_similarity(bad_src, TEMPLATE))
        bad_dst = TEMPLATE.copy()
        bad_dst[0, 1] = np.inf
        self.assertIsNone(weighted_similarity(k, bad_dst))
        q = qualify_alignment(k, np.array([1, 1, np.inf, 1, 1], float), TEMPLATE)
        self.assertTrue(q.fallback)
        self.assertEqual(q.reason, "non-finite input")

    def test_kinematic_clamp_wraps_angle_across_seam(self):
        from roop.visibility_alignment import KinematicClamp, decompose
        clamp = KinematicClamp()
        clamp.update(compose_similarity(1.0, 179.0, np.zeros(2)), 0.0)
        clamp.update(compose_similarity(1.0, -180.0, np.zeros(2)), 0.0)
        out = clamp.update(compose_similarity(1.0, -170.0, np.zeros(2)), 0.8)
        _, ang, _ = decompose(out)
        self.assertAlmostEqual(ang, -177.5, places=5)

    def test_sar_sanitization_and_int_lmk_in_umeyama_and_align_crop(self):
        from roop.face_analyser import weighted_umeyama_alignment
        from roop.face_util import align_crop, estimate_norm
        k = _kps()
        for bad_sar in (float("inf"), float("-inf"), float("nan"), 0.0, -1.5):
            with self.subTest(sar=bad_sar):
                M = weighted_umeyama_alignment(k, TEMPLATE, sar=bad_sar)
                self.assertTrue(np.all(np.isfinite(M)))
                self.assertGreater(float(M[0, 0]), 0.0)
        with self.assertRaises(ValueError):
            weighted_umeyama_alignment(k, TEMPLATE, weights=np.array([1, 1, float("inf"), 1, 1]))
        with self.assertRaises(ValueError):
            weighted_umeyama_alignment(k, TEMPLATE[:3])
        k_bad = k.copy()
        k_bad[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            weighted_umeyama_alignment(k_bad, TEMPLATE)
        # int-dtype landmarks with non-unit SAR and explicit sar/predicted on align_crop
        k_int = np.round(k).astype(np.int32)
        M_sar = estimate_norm(k_int, 112, "arcface", sar=1.5, weights=np.ones(5))
        self.assertTrue(np.all(np.isfinite(M_sar)))
        img = np.zeros((320, 480, 3), np.uint8)
        pred = np.array([False, False, True, False, False])
        wts = np.array([1, 1, 0.6, 1, 1], np.float32)
        crop, M_crop = align_crop(img, k_int, 112, "arcface", sar=1.5, weights=wts, predicted=pred)
        self.assertEqual(crop.shape, (112, 112, 3))
        np.testing.assert_allclose(M_crop, estimate_norm(k_int, 112, "arcface", sar=1.5, weights=wts, predicted=pred), atol=1e-5)


class DegenerateFitTest(unittest.TestCase):

    def test_collinear_landmarks_raise_instead_of_scale_one(self):
        from roop.face_analyser import weighted_umeyama_alignment
        line = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], float)
        with self.assertRaises(ValueError):
            weighted_umeyama_alignment(line, line * 2 + 5)
        three = np.array([[0, 0], [1, 1], [2, 2]], float)      # profile 3-point anchor, collinear
        with self.assertRaises(ValueError):
            weighted_umeyama_alignment(three, TEMPLATE[:3])
        with self.assertRaises(ValueError):
            weighted_umeyama_alignment(np.zeros((5, 2)), TEMPLATE)  # coincident points
        # control: the same call on non-collinear points still fits
        M = weighted_umeyama_alignment(_kps(), TEMPLATE)
        self.assertGreater(float(M[0, 0]), 0.0)


class SampleProbabilityGuardTest(unittest.TestCase):

    def test_one_pixel_wide_or_tall_map_samples_without_error(self):
        row = np.array([[0.2, 0.8, 0.5]], np.float32)           # 1 x 3
        col = row.T.copy()                                       # 3 x 1
        self.assertAlmostEqual(float(sample_probability(row, np.array([[1.0, 0.0]]))[0]), 0.8, places=5)
        self.assertAlmostEqual(float(sample_probability(col, np.array([[0.0, 2.0]]))[0]), 0.5, places=5)
        one = np.array([[0.7]], np.float32)                      # 1 x 1
        self.assertAlmostEqual(float(sample_probability(one, np.array([[0.0, 0.0]]))[0]), 0.7, places=5)
        self.assertEqual(float(sample_probability(one, np.array([[3.0, 0.0]]))[0]), 0.0)  # off-map

    def test_non_finite_point_is_treated_as_occluded(self):
        p = np.zeros((10, 10), np.float32)
        v = sample_probability(p, np.array([[np.nan, 4.0], [4.0, np.inf], [4.0, 4.0]]))
        self.assertEqual(v.tolist(), [1.0, 1.0, 0.0])

    def test_empty_map_raises(self):
        with self.assertRaises(ValueError):
            sample_probability(np.zeros((0, 4), np.float32), np.array([[0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
