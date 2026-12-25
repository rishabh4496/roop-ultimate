"""Phase 3 GIL reductions must return exactly what they replace.

Each helper below took the place of a NumPy expression on Stage 3's per-face path. Stage 3 is bound by the
interpreter lock (py-spy --gil: held ~88% of Stage 3), so these remove GIL-held work; they are only acceptable if they are
bit-for-bit the same as the code they replaced, which is what this file pins.
"""
import unittest

import numpy as np


def _reference_cosine(emb1, emb2):
    """The pre-Phase-3 roop.utilities.compute_cosine_distance, verbatim."""
    if emb1 is None or emb2 is None:
        return 1.0
    u = np.asarray(emb1, dtype=np.float32)
    v = np.asarray(emb2, dtype=np.float32)
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-7 or nv < 1e-7:
        return 1.0
    dot = float(np.dot(u, v))
    return max(0.0, min(2.0, 1.0 - (dot / (nu * nv))))


class CosineDistanceIsBitIdentical(unittest.TestCase):
    def test_random_pairs_float32_float64_and_strided(self):
        from roop.utilities import compute_cosine_distance
        rng = np.random.default_rng(7)
        a = rng.standard_normal((3000, 512)).astype(np.float32)
        a *= rng.uniform(1e-3, 40.0, (3000, 1)).astype(np.float32)
        b = rng.standard_normal((3000, 512)).astype(np.float32)
        b[::5] = a[::5] + 1e-3 * b[::5]                 # near-identical pairs, distance ~0
        b[1::5] = -a[1::5]                              # opposite pairs, distance ~2 (clamped)
        for x, y in zip(a, b):
            self.assertEqual(compute_cosine_distance(x, y), _reference_cosine(x, y))
        for x, y in zip(a[:300].astype(np.float64), b[:300]):
            self.assertEqual(compute_cosine_distance(x, y), _reference_cosine(x, y))
        wide = rng.standard_normal((200, 1024)).astype(np.float32)
        for row in wide:                                 # non-contiguous views
            x, y = row[::2], row[1::2]
            self.assertEqual(compute_cosine_distance(x, y), _reference_cosine(x, y))
        for x, y in zip(a[:50].tolist(), b[:50].tolist()):   # plain lists
            self.assertEqual(compute_cosine_distance(x, y), _reference_cosine(x, y))

    def test_degenerate_inputs(self):
        from roop.utilities import compute_cosine_distance
        z = np.zeros(512, np.float32)
        v = np.ones(512, np.float32)
        for x, y in ((None, v), (v, None), (z, v), (v, z), (z, z), (v * 1e-9, v)):
            self.assertEqual(compute_cosine_distance(x, y), _reference_cosine(x, y))


class ParserClassLookupIsBitIdentical(unittest.TestCase):
    def test_matches_isin_for_every_label_dtype(self):
        from roop.processors.Mask_RealityUX import (
            _in_classes, _NONFACE_OPAQUE, _NONFACE_OPAQUE_LUT, _MATTE_PROTECT, _MATTE_PROTECT_LUT)
        rng = np.random.default_rng(3)
        logits = rng.standard_normal((19, 128, 128)).astype(np.float32)
        maps = [
            logits.argmax(0),                                         # what BiSeNet's RunLabels returns
            logits.argmax(0).astype(np.uint8),
            rng.integers(0, 1000, (64, 64)),                          # past the table: clips to 255 -> 0
            rng.integers(-5, 30, (64, 64)),                           # negative: must take np.isin
            rng.integers(0, 30, (64, 64)).astype(np.float32),         # non-integer dtype: np.isin
            np.zeros((0, 0), np.int64),
        ]
        for labels in maps:
            for ids, lut in ((_NONFACE_OPAQUE, _NONFACE_OPAQUE_LUT), (_MATTE_PROTECT, _MATTE_PROTECT_LUT)):
                want = np.isin(labels, ids).astype(np.float32)
                got = _in_classes(labels, ids, lut)
                self.assertEqual(got.dtype, want.dtype)
                self.assertEqual(got.shape, want.shape)
                self.assertTrue(np.array_equal(got.view(np.uint32), want.view(np.uint32)))

    def test_table_has_no_class_at_255(self):
        from roop.processors.Mask_RealityUX import _NONFACE_OPAQUE_LUT, _MATTE_PROTECT_LUT
        self.assertEqual(_NONFACE_OPAQUE_LUT[255], 0.0)
        self.assertEqual(_MATTE_PROTECT_LUT[255], 0.0)


class WarpGridIsTheSameGrid(unittest.TestCase):
    def test_grid_equals_meshgrid_and_is_read_only(self):
        from roop.temporal_smoother import _sampling_grid
        for h, w in ((512, 512), (96, 128), (1, 7)):
            gx, gy = _sampling_grid(h, w)
            rx, ry = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self.assertTrue(np.array_equal(gx, rx) and gx.dtype == rx.dtype)
            self.assertTrue(np.array_equal(gy, ry) and gy.dtype == ry.dtype)
            with self.assertRaises(ValueError):
                gx[0, 0] = 1.0
            self.assertIs(_sampling_grid(h, w)[0], gx)

    def test_warp_output_unchanged(self):
        import cv2
        from roop.temporal_smoother import HighFrequencyFlowStabilizer as _S
        rng = np.random.default_rng(5)
        img = rng.uniform(0, 255, (64, 80, 3)).astype(np.float32)
        flow = rng.uniform(-3, 3, (16, 20, 2)).astype(np.float32)
        got = _S._warp(img, flow, img.shape[:2])
        f = cv2.resize(flow, (80, 64), interpolation=cv2.INTER_LINEAR).copy()
        f[..., 0] *= 80.0 / 20.0
        f[..., 1] *= 64.0 / 16.0
        gx, gy = np.meshgrid(np.arange(80, dtype=np.float32), np.arange(64, dtype=np.float32))
        want = cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.assertTrue(np.array_equal(got, want))


def _reference_hist_match(face_img, orig_crop, strength):
    """The pre-Phase-3 MergerMixin.apply_hist_match, verbatim."""
    import cv2
    s = float(strength)
    if abs(s) < 1e-6:
        return face_img
    s = min(1.0, max(0.0, s))
    matched = np.empty_like(face_img)
    for c in range(3):
        src_c = face_img[:, :, c]
        src_hist = np.bincount(src_c.ravel(), minlength=256).astype(np.float64)
        ref_hist = np.bincount(orig_crop[:, :, c].ravel(), minlength=256).astype(np.float64)
        src_total, ref_total = src_hist.sum(), ref_hist.sum()
        if src_total <= 0 or ref_total <= 0:
            matched[:, :, c] = src_c
            continue
        src_cdf = np.cumsum(src_hist) / src_total
        ref_cdf = np.cumsum(ref_hist) / ref_total
        lut = np.interp(src_cdf, ref_cdf, np.arange(256, dtype=np.float64))
        matched[:, :, c] = np.rint(np.clip(lut, 0, 255)).astype(np.uint8)[src_c]
    if s >= 1.0 - 1e-6:
        return matched
    return cv2.addWeighted(matched, s, face_img, 1.0 - s, 0)


class HistMatchIsBitIdentical(unittest.TestCase):
    def _m(self):
        from roop.procmgr_merger import MergerMixin

        class _M(MergerMixin):
            pass
        return _M()

    def test_matches_the_numpy_version(self):
        m = self._m()
        rng = np.random.default_rng(11)
        cases = []
        for shape_f, shape_o in (((512, 512, 3), (512, 512, 3)), ((256, 256, 3), (512, 512, 3)),
                                 ((97, 61, 3), (40, 33, 3)), ((1, 1, 3), (1, 1, 3))):
            face = rng.integers(0, 256, shape_f, dtype=np.uint8)
            orig = rng.integers(0, 256, shape_o, dtype=np.uint8)
            cases.append((face, orig))
        flat = np.full((128, 128, 3), 77, np.uint8)                    # one level: a step CDF
        two = np.where(rng.random((128, 128, 3)) > 0.5, 3, 250).astype(np.uint8)
        dark = (rng.random((200, 180, 3)) ** 4 * 60).astype(np.uint8)  # skewed, sparse histogram
        cases += [(flat, two), (two, flat), (dark, two), (two, dark), (flat, flat)]
        for face, orig in cases:
            for s in (1.0, 0.999999, 0.65, 0.3, 1.7, 0.0):
                got = m.apply_hist_match(face, orig, s)
                want = _reference_hist_match(face, orig, s)
                self.assertEqual(got.dtype, want.dtype)
                self.assertTrue(np.array_equal(got, want), (face.shape, orig.shape, s))

    def test_inputs_off_the_fast_path_take_the_numpy_code(self):
        from roop.procmgr_merger import _hist_match_lut
        rng = np.random.default_rng(12)
        big = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
        view = big[:, ::2]                                             # not contiguous
        self.assertIsNone(_hist_match_lut(view, big))
        self.assertIsNone(_hist_match_lut(big.astype(np.float32), big))
        self.assertIsNone(_hist_match_lut(big[:, :, :2], big[:, :, :2]))
        m = self._m()
        self.assertTrue(np.array_equal(m.apply_hist_match(view, big, 1.0), _reference_hist_match(view, big, 1.0)))


class BilateralChannelMeanIsBitIdentical(unittest.TestCase):
    def test_matches_np_mean_over_channels(self):
        from roop.temporal_smoother import _mean_abs_diff_channels
        rng = np.random.default_rng(21)
        for shape in ((512, 512, 3), (256, 256, 3), (96, 128, 3), (7, 5, 3), (1, 1, 3), (513, 257, 3)):
            for scale in (1.0, 255.0, 1e-3, 3e4):
                a = (rng.random(shape, dtype=np.float32) * scale).astype(np.float32)
                b = (rng.random(shape, dtype=np.float32) * scale).astype(np.float32)
                b[::3] = a[::3]                                        # exact zeros
                want = np.mean(np.abs(a - b), axis=2)
                got = _mean_abs_diff_channels(a, b)
                self.assertEqual(got.dtype, want.dtype)
                self.assertEqual(got.shape, want.shape)
                self.assertTrue(np.array_equal(got.view(np.uint32), want.view(np.uint32)), (shape, scale))

    def test_other_layouts_fall_back(self):
        from roop.temporal_smoother import _mean_abs_diff_channels
        rng = np.random.default_rng(22)
        a64 = rng.random((32, 32, 3))
        b64 = rng.random((32, 32, 3))
        for a, b in ((a64, b64), (a64[:, :, :2].astype(np.float32), b64[:, :, :2].astype(np.float32)),
                     (a64.astype(np.float32)[:, ::2], b64.astype(np.float32)[:, ::2])):
            self.assertTrue(np.array_equal(_mean_abs_diff_channels(a, b), np.mean(np.abs(a - b), axis=2)))


if __name__ == '__main__':
    unittest.main()
