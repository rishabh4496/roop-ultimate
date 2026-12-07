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


if __name__ == '__main__':
    unittest.main()
