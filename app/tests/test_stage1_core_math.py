"""Stage 1 core math: composed warps, linear-light blending, masked colour statistics."""
import unittest

import cv2
import numpy as np

import roop.globals
from roop import hdr_color as hc
from roop import linear_blend
from roop.ProcessMgr import _compose_affine, _invert_affine
from roop.appearance_conditioning import analyze_target_appearance, skin_stats_mask
from roop.face_util import estimate_norm
from roop.procmgr_color import ColorTransferMixin
from roop.procmgr_masking import MaskingMixin
from roop.procmgr_merger import MergerMixin

# five keypoints of a rolled face, ~200 px wide, away from the frame origin
_KPS = np.array([[402.3, 301.8], [486.9, 311.2], [441.4, 357.6],
                 [404.0, 401.1], [476.5, 409.4]], np.float32)


def _ramp(h, w):
    """float32 image whose value at (x, y) is (x, y, 0): a warp of it IS the sampling position."""
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return np.dstack([xx, yy, np.zeros_like(xx)])


class ComposedWarp(unittest.TestCase):
    """M_enh_from_swap = M_enh @ inv(M_swap), as ProcessMgr's enhancer re-align builds it."""

    def test_two_step_matches_the_full_frame_reference_within_a_twentieth_of_a_pixel(self):
        frame = _ramp(720, 960)
        M_swap = estimate_norm(_KPS, 256, mode="arcface_128")
        M_enh = estimate_norm(_KPS, 512, mode="ffhq_512")
        A = _compose_affine(M_enh, _invert_affine(M_swap))

        swap = cv2.warpAffine(frame, M_swap, (256, 256), flags=cv2.INTER_LINEAR)
        composed = cv2.warpAffine(swap, A, (512, 512), flags=cv2.INTER_LINEAR)
        # The reference is the EXACT full-frame position of every enhancer pixel. A second cv2 warp
        # would carry its own 1/32 px coordinate rounding (0.062 px against the composed result).
        inverse = _invert_affine(M_enh)
        xx, yy = np.meshgrid(np.arange(512.0), np.arange(512.0))
        reference = np.dstack([inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2],
                               inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]])
        covered = cv2.warpAffine(np.ones((256, 256), np.uint8), A, (512, 512), flags=cv2.INTER_NEAREST)
        covered = cv2.erode(covered, np.ones((9, 9), np.uint8)) > 0

        self.assertGreater(covered.sum(), 50_000)
        error = np.linalg.norm(composed[..., :2] - reference, axis=2)[covered]
        self.assertLess(float(error.max()), 0.05)

    def test_torch_grid_sample_has_the_same_pixel_centres_as_cv2_inverse_map(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        frame = _ramp(720, 960)
        M = estimate_norm(_KPS, 256, mode="arcface_128")
        inv = _invert_affine(M)
        by_cv2 = cv2.warpAffine(frame, inv, (256, 256),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        crop = _ramp(256, 256)
        sx = inv[0, 0] * crop[..., 0] + inv[0, 1] * crop[..., 1] + inv[0, 2]
        sy = inv[1, 0] * crop[..., 0] + inv[1, 1] * crop[..., 1] + inv[1, 2]
        # align_corners=True: -1 and 1 are the CENTRES of the first and last pixel, as in cv2
        grid = torch.from_numpy(np.dstack([2 * sx / (960 - 1) - 1, 2 * sy / (720 - 1) - 1]).astype(np.float32))
        by_torch = torch.nn.functional.grid_sample(
            torch.from_numpy(frame).permute(2, 0, 1)[None], grid[None],
            mode="bilinear", align_corners=True)[0].permute(1, 2, 0).numpy()
        self.assertLess(float(np.abs(by_torch[..., :2] - by_cv2[..., :2]).max()), 0.05)


class LinearBlend(unittest.TestCase):
    def test_midtone_is_not_darkened(self):
        white, black = np.full((4, 4, 3), 255, np.uint8), np.zeros((4, 4, 3), np.uint8)
        half = linear_blend.blend(white, black, np.full((4, 4), 0.5, np.float32))
        self.assertEqual(int(half[0, 0, 0]), 180)  # an sRGB code-value mix gives 128

    def test_mouth_restore_blends_in_linear_light(self):
        class Mouth(MaskingMixin):
            def apply_color_transfer(self, source, target, **_):
                return source

            options = type("O", (), {"show_face_area_overlay": False})()

        frame = np.zeros((80, 80, 3), np.uint8)
        cutout = np.full((40, 40, 3), 255, np.uint8)
        out = Mouth().apply_mouth_area(frame, cutout, (20, 20, 60, 60), strength=0.5)
        self.assertGreater(int(out[40, 40, 0]), 170)

    def test_sdr_transfer_is_identity_and_hdr10_is_not_encoded_twice(self):
        sdr = hc.HdrTransform(hc.ColorSpec(transfer="bt1886", primaries="bt709", matrix="bt709"))
        self.assertTrue(sdr.identity)

        pq = hc.HdrTransform(hc.ColorSpec(transfer="pq", primaries="bt2020", matrix="bt2020nc"))
        h, w = 32, 48
        planes = np.full((3, h, w), 32768, np.uint16)
        planes[0] = np.linspace(8000, 42000, w, dtype=np.uint16)
        view = pq.to_working(planes)
        # the compositor only ever sees this 8-bit view; alpha 0 must leave the PQ master bit-exact
        alpha = np.zeros((h, w), np.float32)
        alpha[8:24, 16:32] = 0.5
        out = linear_blend.blend(np.full_like(view, 235), view, alpha)
        master, rebuilt = pq.composite(planes, view, out)
        self.assertGreater(rebuilt, 0)
        outside = alpha == 0
        for c in range(3):
            np.testing.assert_array_equal(master[c][outside], planes[c][outside])
        # and an untouched view rebuilds nothing at all
        same, n = pq.composite(planes, view, view)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(same, planes)


def _face_like(seed, base):
    rng = np.random.default_rng(seed)
    noise = rng.integers(-25, 26, (256, 256, 3))
    return np.clip(np.array(base) + noise, 0, 255).astype(np.uint8)


def _repaint_outside(image, mask, colour):
    out = image.copy()
    out[mask == 0] = colour
    return out


class MaskedColourStatistics(unittest.TestCase):
    def setUp(self):
        self.mask = skin_stats_mask((256, 256))
        self.inside = self.mask > 0
        self.source = _face_like(1, (110, 140, 190))
        self.target = _face_like(2, (80, 120, 170))
        self.other_bg = [(_repaint_outside(self.source, self.mask, c),
                          _repaint_outside(self.target, self.mask, d))
                         for c, d in (((0, 255, 0), (255, 0, 0)), ((0, 0, 0), (255, 255, 255)))]
        self._mode = getattr(roop.globals, "color_transfer_mode", "rct")

    def tearDown(self):
        roop.globals.color_transfer_mode = self._mode

    def test_the_mask_is_an_eroded_inner_region(self):
        self.assertFalse(self.mask[0].any() or self.mask[-1].any() or self.mask[:, 0].any())
        self.assertGreater(float(self.inside.mean()), 0.2)
        self.assertLess(float(self.inside.mean()), 0.5)

    def test_every_transfer_mode_ignores_the_background(self):
        mixin = ColorTransferMixin()
        for mode in ("rct", "lct", "mkl", "idt"):
            roop.globals.color_transfer_mode = mode
            want = mixin.apply_color_transfer(self.source, self.target)[self.inside]
            for source, target in self.other_bg:
                got = mixin.apply_color_transfer(source, target)[self.inside]
                np.testing.assert_array_equal(got, want, err_msg=mode)

    def test_histogram_match_ignores_the_background(self):
        want = MergerMixin().apply_hist_match(self.source, self.target, 1.0)[self.inside]
        for source, target in self.other_bg:
            got = MergerMixin().apply_hist_match(source, target, 1.0)[self.inside]
            np.testing.assert_array_equal(got, want)

    def test_target_appearance_ignores_the_background(self):
        a = analyze_target_appearance(self.target)
        for _, target in self.other_bg:
            b = analyze_target_appearance(target)
            self.assertEqual(a["tier"], b["tier"])
            for key in ("p10", "p50", "p90"):
                self.assertAlmostEqual(a["luminance"][key], b["luminance"][key], delta=0.01)


if __name__ == "__main__":
    unittest.main()
