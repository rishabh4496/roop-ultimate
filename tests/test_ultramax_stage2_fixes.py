"""UltraMax audit, Stage 2: the functional / numerical / synchronisation / threading fixes.

One class per fix, each asserting the defect the audit (docs/audit/ultramax_audit.md)
named and the property that now holds:

- IOBinding validity: the graphed device route returns THIS call's output, also with
  many threads on one slot and across a pool (real ORT CUDA session, a tiny model).
- No host synchronisation inside the GPU post-process (torch sync-debug mode = error).
- NaN / Inf / FP16 saturation never reach a pixel; out-of-range floats never wrap.
- Highlight / shadow stability of the colour transfer (no hue bend, exact luminance).
- Eye masks on the face's own landmarks (the ~33 px offset on a swapper crop), the
  template fallback unchanged, and extreme yaw.
- Linear-light, rounded mask composites (the dark matte-edge fringe).
- Device index and the TensorRT route (every GPU session through its UltraMaxCudaSlot since 2026-12-10).
- The non-CUDA (DirectML / ROCm / MPS / CPU) path never touches CUDA.

CUDA-only cases carry ``pytest.mark.gpu`` and skip without a device, so the light CI
profile (``-m "not gpu"``) runs the rest.
"""
import os
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

import roop.globals
from roop import linear_blend
from roop.face_util import estimate_norm, swap_template_points
import roop.processors.Enhance_UltraMax as UM
from roop.processors.Enhance_UltraMax import Enhance_UltraMax

try:
    import torch
    _CUDA = torch.cuda.is_available()
except ImportError:          # pragma: no cover - the light profile has torch
    torch = None
    _CUDA = False

needs_cuda = unittest.skipUnless(_CUDA, 'requires a CUDA device')

# A frontal face in a 1280x720 frame: five points in FRAME pixels.
KPS = np.array([[600.0, 300.0], [680.0, 300.0], [640.0, 345.0],
                [610.0, 390.0], [670.0, 390.0]], np.float32)


def _old_template_masks(shape):
    """The pre-2026-12-10 mask builder: both ellipses on one canvas, then one blur."""
    cls = Enhance_UltraMax
    pts = np.asarray(swap_template_points(cls._SIZE, cls.model_template), np.float32)
    sep = float(np.linalg.norm(pts[1] - pts[0]))
    ox, oy, cx, cy, k = cls._eye_params(sep)
    lift = cls._PROTECT_EYE_LIFT * sep
    outer = np.zeros(shape, np.float32)
    core = np.zeros(shape, np.float32)
    for eye in pts[:2]:
        c = (int(round(float(eye[0]))), int(round(float(eye[1] - lift))))
        cv2.ellipse(outer, c, (ox, oy), 0, 0, 360, 1.0, -1)
        cv2.ellipse(core, c, (cx, cy), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(outer, (k, k), 0), cv2.GaussianBlur(core, (k, k), 0)


def _face_in(template, size=256, kps=KPS):
    """A face object as ProcessMgr hands it to the enhancer for a crop in ``template``."""
    M = estimate_norm(kps, size, mode=template, sar=1.0)
    return types.SimpleNamespace(kps=kps, _aligned_M=M), M


# ── eye geometry (audit B2) ────────────────────────────────────────────────────
class EyeMasksFollowTheFace(unittest.TestCase):

    def setUp(self):
        self._sar = getattr(roop.globals, 'video_sar', 1.0)
        roop.globals.video_sar = 1.0

    def tearDown(self):
        roop.globals.video_sar = self._sar

    def test_template_fallback_masks_are_unchanged(self):
        """No landmarks -> the template, and the patch assembly equals the old full-canvas build."""
        new_outer, new_core = Enhance_UltraMax._eye_masks_cpu((512, 512))
        old_outer, old_core = _old_template_masks((512, 512))
        self.assertLess(float(np.abs(new_outer - old_outer).max()), 1e-5)
        self.assertLess(float(np.abs(new_core - old_core).max()), 1e-5)

    def test_swapper_crop_places_the_eyes_on_the_swapper_template(self):
        """The default (enhancer_align off): an arcface 256 crop. The masks used to sit at
        the FFHQ eyes, ~33 px lower than the eyes in this crop."""
        face, _ = _face_in('arcface')
        geom = Enhance_UltraMax._face_geometry(face, 256)
        self.assertIsNotNone(geom)
        eyes, sep = geom
        want = np.asarray(swap_template_points(512, 'arcface'), np.float32)[:2]
        ffhq = np.asarray(swap_template_points(512, 'ffhq_512'), np.float32)[:2]
        self.assertLess(float(np.abs(eyes - want).max()), 4.0)   # 5-point LSQ residual
        self.assertGreater(float(ffhq[:, 1].mean() - want[:, 1].mean()), 25.0)
        # The face is larger in the arcface crop, so the ellipses grow with it -- by the
        # ratio of the two crops' similarity SCALES (whole face), not of the eye gaps,
        # so a yawed face's foreshortened eye gap cannot shrink the masks.
        s_arc = np.sqrt(abs(np.linalg.det(estimate_norm(KPS, 512, mode='arcface', sar=1.0)[:, :2])))
        s_ffhq = np.sqrt(abs(np.linalg.det(estimate_norm(KPS, 512, mode='ffhq_512', sar=1.0)[:, :2])))
        self.assertAlmostEqual(sep / Enhance_UltraMax._template_geometry()[1], s_arc / s_ffhq, delta=0.01)
        self.assertGreater(sep, Enhance_UltraMax._template_geometry()[1])
        outer, _ = Enhance_UltraMax._eye_masks_cpu((512, 512), geom)
        lift = Enhance_UltraMax._PROTECT_EYE_LIFT * sep
        for e in want:
            x, y = int(round(e[0])), int(round(e[1] - lift))
            self.assertGreater(float(outer[y, x]), 0.99, 'mask not on the eye')
        # And the old (FFHQ) centre below the eye is now outside the core of the band.
        self.assertLess(float(outer[int(ffhq[0, 1]) + 20, int(ffhq[0, 0])]), 0.5)

    def test_ffhq_crop_matches_the_template(self):
        face, _ = _face_in('ffhq_512')
        eyes, sep = Enhance_UltraMax._face_geometry(face, 256)
        t_eyes, t_sep = Enhance_UltraMax._template_geometry()
        self.assertLess(float(np.abs(eyes - t_eyes).max()), 4.0)   # 5-point LSQ residual only
        self.assertAlmostEqual(sep, t_sep, delta=0.5)

    def test_bad_inputs_fall_back_to_the_template(self):
        good, M = _face_in('arcface')
        for face in (None,
                     types.SimpleNamespace(kps=KPS, _aligned_M=None),
                     types.SimpleNamespace(kps=None, _aligned_M=M),
                     types.SimpleNamespace(kps=np.full((5, 2), np.nan), _aligned_M=M),
                     types.SimpleNamespace(kps=KPS, _aligned_M=np.full((2, 3), np.inf)),
                     types.SimpleNamespace(kps=KPS[:3], _aligned_M=M),
                     types.SimpleNamespace(kps=KPS, _aligned_M=M * 10.0)):  # 10x scale: implausible
            self.assertIsNone(Enhance_UltraMax._face_geometry(face, 256))
        self.assertIsNotNone(Enhance_UltraMax._face_geometry(good, 256))

    def test_extreme_yaw_keeps_both_eyes_and_a_bounded_union(self):
        """A ~75 degree turn: the eyes are close together; the size follows the face scale,
        not the foreshortened separation, and the union of overlapping feathers stays <= 1."""
        kps = KPS.copy()
        kps[0, 0], kps[1, 0], kps[2, 0] = 640.0, 662.0, 700.0
        face, _ = _face_in('arcface', kps=kps)
        geom = Enhance_UltraMax._face_geometry(face, 256)
        self.assertIsNotNone(geom)
        outer, core = Enhance_UltraMax._eye_masks_cpu((512, 512), geom)
        self.assertTrue(np.isfinite(outer).all() and np.isfinite(core).all())
        self.assertLessEqual(float(outer.max()), 1.0)
        self.assertGreater(float(outer.max()), 0.99)
        restored = np.full((512, 512, 3), 200, np.uint8)
        source = np.full((512, 512, 3), 40, np.uint8)
        out = Enhance_UltraMax._protect_swapped_eyes(restored, source, geom)
        self.assertEqual(out.dtype, np.uint8)

    def test_eye_at_the_crop_border_is_clipped_not_wrapped(self):
        eyes = np.array([[3.0, 5.0], [508.0, 509.0]], np.float32)
        outer, core = Enhance_UltraMax._eye_masks_cpu((512, 512), (eyes, 126.0))
        self.assertGreater(float(outer[0, 0]), 0.5)
        self.assertGreater(float(outer[511, 511]), 0.0)
        self.assertEqual(float(outer[256, 256]), 0.0)

    @pytest.mark.gpu
    @needs_cuda
    def test_landmark_eye_ops_cpu_and_cuda_agree(self):
        face, _ = _face_in('arcface')
        geom = Enhance_UltraMax._face_geometry(face, 256)
        rng = np.random.default_rng(11)
        source = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        restored = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        cpu = Enhance_UltraMax._protect_swapped_eyes(restored, source, geom)
        gpu = Enhance_UltraMax._protect_swapped_eyes_gpu(
            torch.from_numpy(restored).cuda().float(), torch.from_numpy(source).cuda().float(), geom)
        gpu = gpu.round().to(torch.uint8).cpu().numpy()
        d = np.abs(cpu.astype(int) - gpu.astype(int))
        # Exact .5 ties reached through different float operation orders may round apart:
        # at most 1 level, on a handful of the 262,144 pixels (measured: 0 or 1 pixel).
        self.assertLessEqual(int(d.max()), 1)
        self.assertLessEqual(int((d > 0).sum()), 4)


@pytest.mark.gpu
@needs_cuda
class RebalanceScoresMatchOpenCV(unittest.TestCase):
    """The CUDA rebalance scored apertures with the 4-neighbour Laplacian; the CPU with
    cv2.Laplacian(ksize=3) = [[2,0,2],[0,-8,0],[2,0,2]]. Now one kernel."""

    def test_kernel_is_opencvs(self):
        d = np.zeros((7, 7), np.float32)
        d[3, 3] = 1
        np.testing.assert_array_equal(cv2.Laplacian(d, cv2.CV_32F, ksize=3)[2:5, 2:5],
                                      np.array(Enhance_UltraMax._LAPLACIAN_K3, np.float32))

    def test_fires_identically_on_both_paths(self):
        for seed in (1, 2, 3, 4):
            rng = np.random.default_rng(seed)
            img = np.full((512, 512, 3), 120, np.uint8)
            img[200:280, 150:240] = rng.integers(0, 256, (80, 90, 3))
            img[220:260, 300:340] = rng.integers(100, 140, (40, 40, 3))
            cpu = Enhance_UltraMax._rebalance_eye_detail(img)
            self.assertFalse(np.array_equal(cpu, img))
            gpu = Enhance_UltraMax._rebalance_eye_detail_gpu(torch.from_numpy(img).cuda().float())
            gpu = gpu.round().to(torch.uint8).cpu().numpy()
            self.assertLessEqual(int(np.abs(cpu.astype(int) - gpu.astype(int)).max()), 1)

    def test_balanced_eyes_come_back_unchanged(self):
        img = np.full((512, 512, 3), 120, np.uint8)
        t = torch.from_numpy(img).cuda().float()
        self.assertTrue(torch.equal(Enhance_UltraMax._rebalance_eye_detail_gpu(t), t))


# ── the GPU post-process: no syncs, NaN / Inf / range safety (audit B3) ──────
def _processor():
    p = Enhance_UltraMax()
    p.devicename = 'cuda'
    p.in_dtype = np.float16
    return p


@pytest.mark.gpu
@needs_cuda
class GpuPostProcessHasNoHostSync(unittest.TestCase):

    def test_post_chain_runs_with_sync_debug_mode_error(self):
        p = _processor()
        rng = np.random.default_rng(5)
        src = torch.from_numpy(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).cuda().float()
        raw = torch.from_numpy(rng.uniform(-1, 1, (3, 512, 512)).astype(np.float16)).cuda()
        face, _ = _face_in('arcface')
        geom = Enhance_UltraMax._face_geometry(face, 256)
        p._post_gpu(raw, src, geom)            # warm every cache (patches, kernels, blurs)
        p._post_gpu(raw, src, None)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode('error')
        try:
            restored, flags = p._post_gpu(raw, src, geom)
            restored2, _ = p._post_gpu(raw, src, None)
        finally:
            torch.cuda.set_sync_debug_mode('default')
        self.assertEqual(tuple(restored.shape), (512, 512, 3))
        self.assertEqual(flags.cpu().tolist(), [False, False])


@pytest.mark.gpu
@needs_cuda
class NonFiniteAndRangeSafety(unittest.TestCase):

    def setUp(self):
        self.p = _processor()
        self.src = np.full((512, 512, 3), 128, np.uint8)
        self.src[::7] = 30                       # spread, so collapse is decidable

    def _finish(self, raw_np, input_size=512, src=None):
        src = self.src if src is None else src
        st = torch.from_numpy(src).cuda().float()
        restored, flags = self.p._post_gpu(torch.from_numpy(raw_np).cuda(), st, None)
        self.assertTrue(bool(torch.isfinite(restored).all()), 'NaN reached the post chain')
        return self.p._finish_gpu(restored, flags, input_size, src)

    def test_nan_output_is_rejected_and_never_painted(self):
        raw = np.random.default_rng(1).uniform(-1, 1, (3, 512, 512)).astype(np.float16)
        raw[:, 100:110, 100:110] = np.nan
        (frame, scale), ok = self._finish(raw)
        self.assertFalse(ok)
        np.testing.assert_array_equal(frame, self.src)     # the unenhanced crop

    def test_fp16_saturation_inf_is_rejected(self):
        raw = np.random.default_rng(2).uniform(-1, 1, (3, 512, 512)).astype(np.float16)
        raw[0, 0, 0] = np.float16(np.inf)
        raw[1, 5, 5] = np.float16(-np.inf)
        (_, _), ok = self._finish(raw)
        self.assertFalse(ok)

    def test_flat_output_is_rejected(self):
        (_, _), ok = self._finish(np.zeros((3, 512, 512), np.float16))
        self.assertFalse(ok)

    def test_upsample_to_a_larger_crop_saturates_instead_of_wrapping(self):
        """A 1024 crop: bicubic overshoot past 255 used to wrap to 0 in `.to(uint8)`."""
        raw = np.where(np.indices((512, 512)).sum(0) % 2 == 0, 1.0, -1.0).astype(np.float16)
        raw = np.repeat(raw[None], 3, 0)                  # a checkerboard: maximal overshoot
        src = cv2.resize(self.src, (1024, 1024))
        os.environ['ROOP_ULTRAMAX_CHROMA'] = '1'         # raw network output, no post-ops
        try:
            st = torch.from_numpy(cv2.resize(src, (512, 512))).cuda().float()
            restored, flags = self.p._post_gpu(torch.from_numpy(raw).cuda(), st, None)
            out, ok = self.p._finish_gpu(restored, flags, 1024, src)
        finally:
            os.environ.pop('ROOP_ULTRAMAX_CHROMA', None)
        frame, scale = out
        self.assertEqual(frame.shape, (1024, 1024, 3))
        self.assertEqual(scale, 1)
        # Every 255 neighbour stays bright: no wrapped zeros inside the white cells.
        white = cv2.resize((raw[0] > 0).astype(np.uint8), (1024, 1024),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        core = cv2.erode(white.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.any():
            self.assertGreater(int(frame[core].min()), 100)

    def test_fidelity_is_sanitised(self):
        saved = getattr(roop.globals, 'codeformer_fidelity', 0.5)
        try:
            for bad, want in ((float('nan'), 0.5), ('x', 0.5), (None, 0.5), (7.0, 1.0),
                              (-3.0, 0.0), (0.55, 0.55)):
                roop.globals.codeformer_fidelity = bad
                self.assertAlmostEqual(Enhance_UltraMax._fidelity(), want)
        finally:
            roop.globals.codeformer_fidelity = saved


# ── colour: highlight / shadow stability ───────────────────────────────────
@pytest.mark.gpu
@needs_cuda
class LuminanceTransferIsGamutSafe(unittest.TestCase):

    @staticmethod
    def _y(t):
        return 0.114 * t[..., 0] + 0.587 * t[..., 1] + 0.299 * t[..., 2]

    def test_identical_to_the_old_transfer_where_nothing_clips(self):
        from roop.processors.enhance_common import luma_only_recolour_tensor
        rng = np.random.default_rng(3)
        src = torch.from_numpy(rng.integers(60, 190, (64, 64, 3)).astype(np.float32)).cuda()
        res = (src + torch.from_numpy(rng.uniform(-20, 20, (64, 64, 1)).astype(np.float32)).cuda())
        new = Enhance_UltraMax._luma_transfer_gpu(res, src, 0.0)
        old = luma_only_recolour_tensor(res, src, 0.0)
        self.assertLess(float((new - old).abs().max()), 1e-3)

    def test_highlights_and_shadows_keep_luminance_and_hue(self):
        src = torch.tensor([[[250., 240., 235.], [12., 20., 45.], [255., 255., 255.], [0., 0., 0.]]],
                           device='cuda')
        res = src.clone()
        res[0, 0] += 30.0        # brighter than white can hold
        res[0, 1] -= 30.0        # darker than black can hold
        res = res.clamp(0, 255)
        out = Enhance_UltraMax._luma_transfer_gpu(res, src, 0.0)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(bool(((out >= 0) & (out <= 255)).all()))
        # Exact target luminance (the old per-channel clip missed it on both pixels).
        torch.testing.assert_close(self._y(out), self._y(res).clamp(0, 255), atol=0.05, rtol=0)
        # Hue: the chroma offsets keep their direction (only their size may shrink).
        for i in (0, 1):
            c_src = src[0, i] - self._y(src[0, i])
            c_out = out[0, i] - self._y(out[0, i])
            if float(c_out.abs().max()) > 1e-3:
                cos = float((c_src * c_out).sum() / (c_src.norm() * c_out.norm()))
                self.assertGreater(cos, 0.999)

    def test_cpu_twin_agrees(self):
        rng = np.random.default_rng(9)
        src = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        res = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        cpu = Enhance_UltraMax._luma_transfer_cpu(res, src, 0.0)
        gpu = Enhance_UltraMax._luma_transfer_gpu(torch.from_numpy(res).cuda().float(),
                                                  torch.from_numpy(src).cuda().float(), 0.0)
        gpu = gpu.round().to(torch.uint8).cpu().numpy()
        self.assertLessEqual(int(np.abs(cpu.astype(int) - gpu.astype(int)).max()), 1)


# ── linear-light, rounded composites (the matte-edge fringe) ─────────────────
class LinearLightComposite(unittest.TestCase):

    def test_round_trip_is_exact_where_the_mask_is_zero_or_one(self):
        """Every (top, base) pair of code values, uint8 and integer-valued float input."""
        v = np.arange(256, dtype=np.uint8)
        T, B = np.meshgrid(v, v)
        T3, B3 = np.repeat(T[:, :, None], 3, 2), np.repeat(B[:, :, None], 3, 2)
        ones, zeros = np.ones(T.shape, np.float32), np.zeros(T.shape, np.float32)
        for top, base in ((T3, B3), (T3.astype(np.float32), B3.astype(np.float32))):
            np.testing.assert_array_equal(linear_blend.blend(top, base, ones), T3)
            np.testing.assert_array_equal(linear_blend.blend(top, base, zeros), B3)

    def test_closer_to_exact_srgb_linear_than_the_old_mix_everywhere(self):
        v = np.arange(256, dtype=np.float64)
        T, B = np.meshgrid(v, v)
        lin = lambda c: np.where(c / 255 <= 0.04045, c / 255 / 12.92, ((c / 255 + 0.055) / 1.055) ** 2.4)
        enc = lambda y: 255 * np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
        for a in (0.25, 0.5, 0.75):
            exact = np.rint(enc(a * lin(T) + (1 - a) * lin(B)))
            old = np.rint(a * T + (1 - a) * B)
            m = np.full(T.shape, a, np.float32)
            new = linear_blend.blend(np.repeat(T[:, :, None], 3, 2).astype(np.uint8),
                                     np.repeat(B[:, :, None], 3, 2).astype(np.uint8), m)[:, :, 0]
            err_new, err_old = np.abs(new - exact), np.abs(old - exact)
            self.assertLess(err_new.mean(), 0.2 * err_old.mean())
            self.assertLessEqual(err_new.max(), 10)

    def test_mid_mix_is_not_gamma_darkened(self):
        half = np.full((1, 1), 0.5, np.float32)
        white, black = np.full((1, 1, 3), 255, np.uint8), np.zeros((1, 1, 3), np.uint8)
        # gamma 2.0: 180 (exact sRGB-linear 188, the old sRGB mix 128)
        self.assertEqual(int(linear_blend.blend(white, black, half)[0, 0, 0]), 180)
        skin, hair = np.full((1, 1, 3), 180, np.uint8), np.full((1, 1, 3), 60, np.uint8)
        # 134 (exact 137, old 120)
        self.assertEqual(int(linear_blend.blend(skin, hair, half)[0, 0, 0]), 134)

    def test_rounds_instead_of_truncating_in_the_srgb_fallback(self):
        with patch.dict(os.environ, {'ROOP_LINEAR_BLEND': '0'}):
            a, b = np.full((1, 1, 3), 101, np.uint8), np.full((1, 1, 3), 100, np.uint8)
            out = linear_blend.blend(a, b, np.full((1, 1), 0.7, np.float32))
        self.assertEqual(int(out[0, 0, 0]), 101)          # 100.7 -> 101 (the cast gave 100)

    def test_nan_and_out_of_range_inputs_are_safe(self):
        a = np.full((4, 4, 3), 200, np.uint8)
        b = np.full((4, 4, 3), 20.0, np.float32)
        b[0, 0] = np.nan
        b[1, 1] = 900.0
        m = np.full((4, 4), 0.5, np.float32)
        m[2, 2] = np.nan
        out = linear_blend.blend(a, b, m)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[2, 2, 0]), 20)           # NaN alpha keeps the base
        self.assertEqual(int(out[1, 1, 0]), 229)          # 900 clipped to 255 first
        self.assertEqual(int(out[0, 0, 0]), 141)          # NaN pixel read as 0, not painted NaN
        np.testing.assert_array_equal(b[1, 1], 900.0)     # inputs are never modified

    def test_mask_composite_uses_it(self):
        from roop.procmgr_masking import MaskingMixin
        host = types.SimpleNamespace(options=types.SimpleNamespace(show_face_masking=False))
        frame = np.full((8, 8, 3), 255, np.uint8)         # plate (kept where the mask is 1)
        target = np.zeros((8, 8, 3), np.uint8)            # swap
        mask = np.full((8, 8), 0.5, np.float32)
        out = MaskingMixin._composite_mask(host, mask, frame, target)
        self.assertEqual(int(out[0, 0, 0]), 180)


# ── the TensorRT route and the device index (audit B1, B4) ────────────────────
# Since 2026-12-10 every GPU session runs through its UltraMaxCudaSlot
# (roop/processors/ultramax_cuda_slot.py); the FixedIOSlot / ring / TRT_RING gate is gone.
class _Slot:
    """A stand-in for UltraMaxCudaSlot's device route."""
    is_cuda = True

    def __init__(self, value):
        self.value = value
        self.calls = 0
        self.fidelity = None

    def infer_cuda(self, x, fidelity_w=0.5, out_buffer=None):
        self.calls += 1
        self.fidelity = fidelity_w
        # A textured output (a flat one is, correctly, rejected as collapsed).
        g = torch.Generator(device=x.device).manual_seed(7)
        return (torch.rand((1, 3, 512, 512), generator=g, device=x.device) * 1.6 - 0.8 + self.value)


@pytest.mark.gpu
@needs_cuda
class TensorRTSessionTakesTheSlotDeviceRoute(unittest.TestCase):

    def _make(self, graphed):
        p = _processor()
        p.graphed = graphed
        p._cuda_iob_available = None
        p._dev_index = 0
        p.session = MagicMock()
        p.session.get_providers.return_value = ['TensorrtExecutionProvider', 'CUDAExecutionProvider']
        p.io_binding = MagicMock()
        p.model_inputs = [MagicMock(), MagicMock()]
        p.model_inputs[0].name, p.model_inputs[1].name = 'x', 'w'
        p.model_outputs = [MagicMock(type='tensor(float16)')]
        p.model_outputs[0].name = 'y'
        p._fake_slot = _Slot(0.2)
        return p

    def _route(self, p, src):
        with patch.object(p, '_slot', return_value=p._fake_slot):
            return p._run_cuda_postprocess(src, 512, src)

    def test_graphed_tensorrt_runs_on_the_gpu_and_counts(self):
        p = self._make(True)
        src = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        out = self._route(p, src)
        self.assertIsNotNone(out, 'a graphed TensorRT session was refused the device route')
        (frame, scale), ok = out
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (512, 512, 3))
        self.assertEqual(p._fake_slot.calls, 1)
        self.assertIs(p._cuda_iob_available, True)
        self.assertIn('CUDA slot device route, CUDA graph', p.cost_summary())

    def test_ungraphed_tensorrt_takes_the_device_route_too(self):
        """It needed ROOP_ULTRAMAX_TRT_RING=1 before the slot pool; there is no switch now."""
        p = self._make(False)
        src = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        out = self._route(p, src)
        self.assertIsNotNone(out)
        self.assertEqual(p._fake_slot.calls, 1)
        self.assertIs(p._cuda_iob_available, True)
        self.assertNotIn('CUDA graph', p.cost_summary())

    def test_the_slot_is_built_for_this_processors_device(self):
        p = self._make(False)
        p._dev_index = 3
        with patch.object(p._ultramax_slot_pool, 'get_or_create', return_value=p._fake_slot) as goc:
            p._slot(p.session)
        self.assertEqual(goc.call_args.args[1], 3)
        self.assertEqual(goc.call_args.kwargs.get('enable_cuda_graph'), False)


# ── real ORT CUDA IOBinding: tensor validity under many workers ──────────────
def _tiny_model(path):
    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, 16, 16])
    w = helper.make_tensor_value_info('w', TensorProto.FLOAT, [])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3, 16, 16])
    bias = helper.make_tensor('b', TensorProto.FLOAT, [], [0.25])
    g = helper.make_graph([helper.make_node('Mul', ['x', 'w'], ['xw']),
                           helper.make_node('Add', ['xw', 'b'], ['y'])],
                          'tiny', [x, w], [y], initializer=[bias])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 8
    onnx.save(m, path)


@pytest.mark.gpu
@needs_cuda
class FixedSlotDeviceRouteUnderManyWorkers(unittest.TestCase):
    """`FixedIOSlot.run_device_streamed`: every call gets ITS input's output -- no stale
    buffer, no torn frame -- with 8 threads hammering one slot and a 2-slot pool."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        ort = pytest.importorskip('onnxruntime')
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise unittest.SkipTest('needs the CUDA EP')
        pytest.importorskip('onnx')
        cls._dir = tempfile.mkdtemp()
        cls.model = os.path.join(cls._dir, 'tiny.onnx')
        _tiny_model(cls.model)
        cls.ort = ort

    def _slot(self, pinned=True):
        from roop.processors import graph_tune as gt
        s = self.ort.InferenceSession(self.model, providers=[('CUDAExecutionProvider', {'device_id': 0})])
        feeds = {'x': np.zeros((1, 3, 16, 16), np.float32), 'w': np.array(0.5, np.float32)}
        return gt.FixedIOSlot(s, feeds, {'y': ((1, 3, 16, 16), 'float32')}, 0, pinned=pinned)

    def test_device_route_equals_host_route(self):
        slot = self._slot()
        x = np.random.default_rng(0).uniform(-1, 1, (1, 3, 16, 16)).astype(np.float32)
        dev = slot.run_device_streamed(torch.from_numpy(x).cuda(), torch.float32)
        self.assertIsNotNone(dev)
        np.testing.assert_allclose(dev.cpu().numpy(), slot.run(x), atol=0)
        np.testing.assert_allclose(dev.cpu().numpy(), x * 0.5 + 0.25, atol=1e-6)

    def _hammer(self, slots, threads=8, calls=40):
        locks = [threading.Lock() for _ in slots]
        errors = []

        def worker(tid):
            rng = np.random.default_rng(tid)
            try:
                for i in range(calls):
                    k = (tid + i) % len(slots)
                    x = rng.uniform(-1, 1, (1, 3, 16, 16)).astype(np.float32)
                    xt = torch.from_numpy(x).cuda()
                    with locks[k]:                       # the session lease (enhance_common.exclusive)
                        y = slots[k].run_device_streamed(xt, torch.float32)
                    # Read AFTER the lease: the returned tensor must be this call's, privately.
                    got = y.cpu().numpy()
                    if not np.allclose(got, x * 0.5 + 0.25, atol=1e-6):
                        errors.append((tid, i, float(np.abs(got - (x * 0.5 + 0.25)).max())))
            except Exception as exc:     # surfaced below
                errors.append((tid, 'raised', repr(exc)))

        ts = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(120)
        self.assertFalse(any(t.is_alive() for t in ts), 'a worker hung (deadlock)')
        self.assertEqual(errors, [])

    def test_one_slot_many_workers(self):
        self._hammer([self._slot()])

    def test_pool_of_two_slots_many_workers(self):
        self._hammer([self._slot(), self._slot()])


@pytest.mark.gpu
@needs_cuda
class EachWorkerPostProcessesOnItsOwnStream(unittest.TestCase):
    """The per-face host wait must cover only that face's kernels: each worker thread gets
    its own non-default stream, reused across faces; the switch turns it off."""

    def test_distinct_non_default_streams_per_thread_and_reused(self):
        p = _processor()
        p._dev_index = 0
        seen = {}

        def worker(tid):
            ids = []
            for _ in range(2):
                with p._worker_stream():
                    ids.append(torch.cuda.current_stream().cuda_stream)
            seen[tid] = ids

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        default = torch.cuda.default_stream(0).cuda_stream
        firsts = [v[0] for v in seen.values()]
        self.assertEqual(len(set(firsts)), 3)                     # one per thread
        self.assertNotIn(default, firsts)
        self.assertTrue(all(v[0] == v[1] for v in seen.values()))  # reused, not one per face
        self.assertEqual(torch.cuda.current_stream().cuda_stream, default)  # restored on exit

    def test_release_frees_the_class_level_device_caches(self):
        """They are class-level: without the drop they outlived release_resources() (the cancel
        sign-off measured 40.7 MB still allocated after a stop; its bound is 16)."""
        img = torch.zeros((512, 512, 3), device='cuda')
        face, _ = _face_in('arcface')
        geom = Enhance_UltraMax._face_geometry(face, 256)
        Enhance_UltraMax._eye_masks_gpu(img, geom)
        Enhance_UltraMax._rebalance_masks_gpu(img, geom)
        Enhance_UltraMax._blur_gpu(img, 0.8)
        self.assertTrue(Enhance_UltraMax._eye_mask_cache and Enhance_UltraMax._patch_gpu_cache)
        Enhance_UltraMax()._release()
        for cache in (Enhance_UltraMax._eye_mask_cache, Enhance_UltraMax._rebalance_mask_cache,
                      Enhance_UltraMax._patch_gpu_cache, Enhance_UltraMax._gaussian_1d_cache,
                      Enhance_UltraMax._kernel_cache):
            self.assertEqual(len(cache), 0)

    def test_switch_off_keeps_the_current_stream(self):
        p = _processor()
        p._dev_index = 0
        with patch.dict(os.environ, {'ROOP_ULTRAMAX_WORKER_STREAM': '0'}):
            before = torch.cuda.current_stream().cuda_stream
            with p._worker_stream():
                self.assertEqual(torch.cuda.current_stream().cuda_stream, before)

    def test_cached_masks_are_complete_when_another_stream_reads_them(self):
        """Template masks are built on one worker's stream and read on another's: the
        reader waits on the builder's event, so the two results are identical."""
        Enhance_UltraMax._eye_mask_cache.clear()
        img = torch.zeros((512, 512, 3), device='cuda')
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(s1):
            built = Enhance_UltraMax._eye_masks_gpu(img)[0].clone()
        with torch.cuda.stream(s2):
            read = Enhance_UltraMax._eye_masks_gpu(img)[0].clone()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(built, read))
        self.assertGreater(float(read.max()), 0.99)


# ── the non-CUDA path (DirectML / ROCm / MPS / CPU) ─────────────────────────
def _cpu_session(out_chw):
    """A CPU-provider session with the w32 export's IO metadata; UltraMaxCudaSlot feeds it
    through ``session.run`` (``infer_numpy``)."""
    sess = MagicMock()
    sess.get_inputs.return_value = [
        types.SimpleNamespace(name='x', type='tensor(float)', shape=['batch', 3, 512, 512]),
        types.SimpleNamespace(name='w', type='tensor(float)', shape=[])]
    sess.get_outputs.return_value = [
        types.SimpleNamespace(name='y', type='tensor(float)', shape=['batch', 3, 'h', 'w'])]
    sess.get_providers.return_value = ['CPUExecutionProvider']
    sess.run.return_value = [out_chw[None]]
    return sess


class NonCudaPathNeverTouchesCuda(unittest.TestCase):

    def _cpu_processor(self, out_chw):
        p = Enhance_UltraMax()
        p.devicename = 'cpu'
        p.in_dtype = np.float32
        p._lut = ((np.arange(256, dtype=np.float32) / 127.5) - 1.0).astype(np.float32)
        p.session, p.io_binding = _cpu_session(out_chw), MagicMock()
        p.model_inputs = [MagicMock(), MagicMock()]
        p.model_inputs[0].name, p.model_inputs[1].name = 'x', 'w'
        p.model_outputs = [MagicMock()]
        p.model_outputs[0].name = 'y'
        return p

    def test_cpu_device_runs_the_cpu_chain(self):
        rng = np.random.default_rng(4)
        out_chw = np.clip(rng.normal(0.1, 0.25, (3, 512, 512)), -1, 1).astype(np.float32)
        p = self._cpu_processor(out_chw)
        face, _ = _face_in('arcface')
        crop = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)

        def _no_cuda(*a, **k):
            raise AssertionError('the CPU path touched CUDA')
        with patch.object(UM, '_TORCH_CUDA', False), \
                patch.object(Enhance_UltraMax, '_post_gpu', side_effect=_no_cuda), \
                patch.object(Enhance_UltraMax, '_run_cuda_postprocess', wraps=p._run_cuda_postprocess):
            out, scale = p.Run(None, face, crop)
        self.assertEqual(out.shape, (512, 512, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(scale, 2)
        self.assertEqual(p.session.run.call_count, 1)        # through the slot's host feed
        self.assertFalse(next(iter(p._ultramax_slot_pool._slots.values())).is_cuda)

    def test_cpu_nan_output_is_zeroed_by_the_slot_not_rejected(self):
        """KNOWN TRADE-OFF (2026-12-10, owner decision to adopt the slot verbatim): the slot's
        nan_to_num zeroes a NaN before the CPU chain's non-finite guard, which therefore no
        longer returns the unenhanced crop. Pinned so the guard is not read as live."""
        rng = np.random.default_rng(5)
        out_chw = np.clip(rng.normal(0.1, 0.25, (3, 512, 512)), -1, 1).astype(np.float32)
        out_chw[0, 0, 0] = np.nan
        p = self._cpu_processor(out_chw)
        crop = np.full((512, 512, 3), 77, np.uint8)
        with patch.object(UM, '_TORCH_CUDA', False):
            out, scale = p.Run(None, None, crop)
        self.assertFalse(np.array_equal(out, crop))
        self.assertEqual(scale, 1)


if __name__ == '__main__':
    unittest.main()
