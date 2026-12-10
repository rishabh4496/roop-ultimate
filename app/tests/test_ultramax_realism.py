"""UltraMax Stage 3: `processors/ultramax_realism.py` and its hook in `Enhance_UltraMax`.

What is pinned:
- the module: face-scale estimate from M, BGR round trip, a neutral-settings round trip,
  torch == NumPy, and no host sync inside `apply_ultramax_realism_torch`;
- the hook: the inputs it builds from the face ProcessMgr hands over (plate crop, landmarks in
  the 512 crop, target face px from `_aligned_M`), the off switches, and that the pass RUNS on
  each chain (CPU chain, CUDA device route) -- counted, and the output moves.

CUDA-only cases carry ``pytest.mark.gpu`` and skip without a device.
"""
import os
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import roop.globals
from roop.face_util import estimate_norm
import roop.processors.Enhance_UltraMax as UM
from roop.processors.Enhance_UltraMax import Enhance_UltraMax
from roop.processors import ultramax_realism as R

try:
    import torch
    _CUDA = torch.cuda.is_available()
except ImportError:          # pragma: no cover
    torch = None
    _CUDA = False

needs_cuda = unittest.skipUnless(_CUDA, 'requires a CUDA device')

KPS = np.array([[600.0, 300.0], [680.0, 300.0], [640.0, 345.0],
                [610.0, 390.0], [670.0, 390.0]], np.float32)


def _images(seed=0, size=512):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = np.stack([150 + 40 * np.sin(xx / 60), 120 + 30 * np.cos(yy / 70),
                     100 + 20 * np.sin((xx + yy) / 90)], -1)
    enh = np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)
    plate = np.clip(base * 0.9 + 10 + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    return enh, plate


def _face(size=256, plate=None):
    M = estimate_norm(KPS, size, mode='arcface')
    face = types.SimpleNamespace(kps=KPS, _aligned_M=M)
    if plate is not None:
        face.aligned_img = plate
    return face, M


class _Env:
    """Set / clear env vars and roop.globals attributes for one test, then restore them."""

    def __init__(self, env=None, glob=None):
        self.env, self.glob = env or {}, glob or {}

    def __enter__(self):
        self._env = {k: os.environ.get(k) for k in self.env}
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._glob = {k: getattr(roop.globals, k, _Env) for k in self.glob}
        for k, v in self.glob.items():
            setattr(roop.globals, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in self._glob.items():
            if v is _Env:
                delattr(roop.globals, k)
            else:
                setattr(roop.globals, k, v)


# ── the module ─────────────────────────────────────────────────────────────────
class ModuleNumerics(unittest.TestCase):

    def test_face_px_from_the_matrix(self):
        # A frame face mapped into the crop at 2x is 256 px of frame for a 512 crop.
        M = np.array([[2.0, 0.0, -100.0], [0.0, 2.0, -50.0]])
        self.assertAlmostEqual(R.estimate_target_face_px(M, 512), 256.0, places=6)
        self.assertEqual(R.estimate_target_face_px(None, 512), 512.0)
        self.assertEqual(R.compute_scale_gain(400.0), 1.0)
        self.assertEqual(R.compute_scale_gain(40.0), 0.15)

    def test_bgr_io_is_the_flipped_rgb_path(self):
        enh, plate = _images()
        e, p = enh.astype(np.float32) / 255, plate.astype(np.float32) / 255
        bgr = R.apply_ultramax_realism_numpy(e, p, bgr_io=True)
        rgb = R.apply_ultramax_realism_numpy(e[..., ::-1], p[..., ::-1], bgr_io=False)
        np.testing.assert_allclose(bgr, rgb[..., ::-1], atol=1e-6)
        self.assertTrue(np.isfinite(bgr).all())
        self.assertGreaterEqual(bgr.min(), 0.0)
        self.assertLessEqual(bgr.max(), 1.0)

    def test_neutral_settings_round_trip(self):
        """Every stage off: only sRGB -> Oklab -> sRGB, which must give the face back."""
        enh, plate = _images(1)
        e = enh.astype(np.float32) / 255
        out = R.apply_ultramax_realism_numpy(e, plate.astype(np.float32) / 255,
                                             texture_detail=0.0, grain_match=0.0,
                                             local_color=False, eye_protect=0.0)
        self.assertLess(float(np.abs(out - e).max()) * 255, 0.05)

    def test_defaults_move_the_face(self):
        enh, plate = _images(2)
        e = enh.astype(np.float32) / 255
        out = R.apply_ultramax_realism_numpy(e, plate.astype(np.float32) / 255, bgr_io=True)
        self.assertGreater(float(np.abs(out - e).mean()) * 255, 0.5)

    @pytest.mark.gpu
    @needs_cuda
    def test_torch_matches_numpy_and_never_syncs(self):
        enh, plate = _images(3)
        lm5 = np.array([[190, 236], [322, 242], [258, 316], [203, 372], [311, 370]], np.float32)
        e_t = torch.from_numpy(enh).cuda().float().permute(2, 0, 1)[None] / 255
        p_t = torch.from_numpy(plate).cuda().float().permute(2, 0, 1)[None] / 255
        kw = dict(landmarks_5=lm5, target_face_px=300.0, bgr_io=True)
        R.apply_ultramax_realism_torch(e_t, p_t, **kw)          # warm the caches
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode('error')
        try:
            out = R.apply_ultramax_realism_torch(e_t, p_t, **kw)
            R.apply_ultramax_realism_torch(e_t, p_t, target_face_px=300.0, bgr_io=True)
        finally:
            torch.cuda.set_sync_debug_mode('default')
        gpu = out[0].permute(1, 2, 0).cpu().numpy()
        cpu = R.apply_ultramax_realism_numpy(enh.astype(np.float32) / 255,
                                             plate.astype(np.float32) / 255, **kw)
        # measured 0.0009/255 max on the RTX 4070
        self.assertLess(float(np.abs(gpu - cpu).max()) * 255, 0.02)

    @pytest.mark.gpu
    @needs_cuda
    def test_torch_feature_masks_match_numpy_and_sync_free_for_novel_landmarks(self):
        enh, plate = _images(11)
        e_t = torch.from_numpy(enh).cuda().float().permute(2, 0, 1)[None] / 255
        p_t = torch.from_numpy(plate).cuda().float().permute(2, 0, 1)[None] / 255
        lm_warm = np.array([[193, 240], [319, 240], [257, 314], [201, 371], [313, 371]], np.float32)
        lm_novel = np.array([[182, 228], [328, 250], [252, 318], [198, 368], [308, 382]], np.float32)

        for got_t, want_np in zip(R._build_feature_masks_torch(512, 512, e_t.device, lm_novel),
                                  R.build_feature_masks_np(512, 512, lm_novel)):
            np.testing.assert_allclose(got_t[0, 0].cpu().numpy(), want_np, atol=1e-5)

        R.apply_ultramax_realism_torch(e_t, p_t, landmarks_5=lm_warm, target_face_px=300.0, bgr_io=True)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode('error')
        try:
            out = R.apply_ultramax_realism_torch(e_t, p_t, landmarks_5=lm_novel, target_face_px=300.0, bgr_io=True)
        finally:
            torch.cuda.set_sync_debug_mode('default')
        gpu = out[0].permute(1, 2, 0).cpu().numpy()
        cpu = R.apply_ultramax_realism_numpy(enh.astype(np.float32) / 255,
                                             plate.astype(np.float32) / 255,
                                             landmarks_5=lm_novel, target_face_px=300.0, bgr_io=True)
        self.assertLess(float(np.abs(gpu - cpu).max()) * 255, 0.02)

    def test_eye_catchlight_boosts_monotonically_without_darkening(self):
        h, w = 128, 128
        lm5 = R._canonical_landmarks_5(h, w)
        eye_m, _, _ = R.build_feature_masks_np(h, w, lm5)
        # Bright specular highlight in enh around the left eye, darker target plate
        enh = np.full((h, w, 3), 0.35, np.float32)
        cx, cy = int(round(lm5[0, 0])), int(round(lm5[0, 1]))
        enh[cy - 3 : cy + 4, cx - 3 : cx + 4] = 0.96
        tgt = np.full((h, w, 3), 0.25, np.float32)
        out_eye = R.apply_ultramax_realism_numpy(
            enh, tgt, landmarks_5=lm5, texture_detail=0.0, grain_match=0.0,
            local_color=True, eye_protect=1.0,
        )
        out_no_eye = R.apply_ultramax_realism_numpy(
            enh, tgt, landmarks_5=lm5, texture_detail=0.0, grain_match=0.0,
            local_color=True, eye_protect=0.0,
        )
        self.assertGreater(eye_m[cy, cx], 0.9)
        self.assertGreater(float(out_eye[cy, cx].mean()), float(out_no_eye[cy, cx].mean()) + 0.04)
        self.assertGreater(float(out_eye[cy, cx].mean()), 0.94)
        if _CUDA:
            out_eye_t = R.apply_ultramax_realism_torch(
                torch.from_numpy(enh).cuda().permute(2, 0, 1)[None],
                torch.from_numpy(tgt).cuda().permute(2, 0, 1)[None],
                landmarks_5=lm5, texture_detail=0.0, grain_match=0.0,
                local_color=True, eye_protect=1.0,
            )
            np.testing.assert_allclose(out_eye_t[0].permute(1, 2, 0).cpu().numpy(), out_eye, atol=1e-4)


def _full_frame_masks(h, w, lm5):
    """The original whole-frame mask build (as shipped verbatim in 882f435)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    le, re, nose, lm, rm = lm5[0], lm5[1], lm5[2], lm5[3], lm5[4]
    eye_vec = re - le
    ipd = max(float(np.hypot(eye_vec[0], eye_vec[1])), 0.12 * w)
    cos_a, sin_a = float(eye_vec[0] / ipd), float(eye_vec[1] / ipd)

    def ell(center, rx, ry, feather):
        dx, dy = xx - center[0], yy - center[1]
        u = (dx * cos_a + dy * sin_a) / max(rx, 1.0)
        v = (-dx * sin_a + dy * cos_a) / max(ry, 1.0)
        r = np.sqrt(u * u + v * v + 1e-8)
        return (1.0 - R._smoothstep_np(1.0 - feather, 1.0 + feather, r)).astype(np.float32)

    eye = np.maximum(ell(le, 0.25 * ipd, 0.14 * ipd, 0.40), ell(re, 0.25 * ipd, 0.14 * ipd, 0.40))
    bs = np.array([sin_a, -cos_a], dtype=np.float32) * (0.14 * ipd)
    eb = np.maximum(ell(le + bs * 0.4, 0.34 * ipd, 0.28 * ipd, 0.30),
                    ell(re + bs * 0.4, 0.34 * ipd, 0.28 * ipd, 0.30))
    mw = max(float(np.hypot(*(rm - lm))), 0.45 * ipd)
    mo = ell(0.5 * (lm + rm), 0.68 * mw, 0.26 * ipd, 0.30)
    no = ell(nose, 0.22 * ipd, 0.14 * ipd, 0.30)
    grain = np.clip(1.0 - np.maximum(np.maximum(eb, mo), no), 0.0, 1.0).astype(np.float32)
    r_face = np.sqrt(((xx - w * 0.5) / (0.42 * w)) ** 2 + ((yy - h * 0.5) / (0.46 * h)) ** 2)
    face = (1.0 - R._smoothstep_np(0.75, 1.05, r_face)).astype(np.float32)
    return eye, grain, face


class MaskBuildIsTheWholeFrameBuild(unittest.TestCase):
    """Each ellipse is evaluated only inside its bounding box (37 ms -> 1.3 ms per face);
    outside the box the whole-frame value is exactly 0, so the masks must be bit-identical."""

    def test_bit_identical_across_poses_and_sizes(self):
        rng = np.random.default_rng(7)
        for h, w in ((512, 512), (256, 256), (384, 512)):
            base = R._canonical_landmarks_5(h, w)
            ctr = np.array([w / 2, h / 2])
            cases = [base + rng.normal(0, 6, base.shape)]
            for ang in (-1.1, -0.4, 0.5, 1.2):                     # rolled heads
                c, s = np.cos(ang), np.sin(ang)
                cases.append((base - ctr) @ np.array([[c, -s], [s, c]]).T + ctr)
            near = base.copy(); near[1] = near[0] + 2.0             # ipd floored: non-unit axis
            same = base.copy(); same[1] = same[0]                   # ipd 0
            cases += [near, same, base + np.array([0.55 * w, -0.4 * h]),  # mostly off frame
                      (base - ctr) * 1.8 + ctr, (base - ctr) * 0.3 + ctr]
            for lm in cases:
                lm = lm.astype(np.float32)
                for got, want in zip(R.build_feature_masks_np(h, w, lm), _full_frame_masks(h, w, lm)):
                    self.assertEqual(got.dtype, np.float32)
                    self.assertTrue(np.array_equal(got, want), (h, w, lm.tolist()))


# ── the hook's inputs ──────────────────────────────────────────────────────────
class RealismContext(unittest.TestCase):

    def setUp(self):
        self.p = Enhance_UltraMax()

    def test_plate_landmarks_and_face_px_come_from_the_face(self):
        enh, plate = _images(4, size=256)
        face, M = _face(256, plate)
        with _Env(env={'ROOP_ULTRAMAX_REALISM': None, 'ROOP_ULTRAMAX_CHROMA': None}):
            ctx = self.p._realism_context(face, 256)
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx['plate'].shape, (512, 512, 3))      # resized to the 512 crop
        expect = (KPS @ M[:, :2].T + M[:, 2]) * 2.0
        np.testing.assert_allclose(ctx['landmarks_5'], expect, atol=1e-3)
        self.assertAlmostEqual(ctx['target_face_px'],
                               R.estimate_target_face_px(np.asarray(M) * 2.0, 512), places=4)
        self.assertEqual((ctx['texture_detail'], ctx['grain_match'], ctx['local_color'],
                          ctx['eye_protect']), (0.42, 0.30, True, 0.65))

    def test_globals_override_the_defaults(self):
        with _Env(env={'ROOP_ULTRAMAX_REALISM': None, 'ROOP_ULTRAMAX_CHROMA': None},
                  glob={'ultramax_texture_detail': 0.1, 'ultramax_grain_match': 'bad',
                        'ultramax_local_color': False, 'ultramax_eye_protect': 0.9}):
            ctx = self.p._realism_context(None, 512)
        self.assertEqual((ctx['texture_detail'], ctx['grain_match'], ctx['local_color'],
                          ctx['eye_protect']), (0.1, 0.30, False, 0.9))
        self.assertIsNone(ctx['plate'])
        self.assertIsNone(ctx['landmarks_5'])

    def test_a_plate_of_another_shape_is_not_used(self):
        _, plate = _images(5, size=300)
        face, _ = _face(256, plate)
        with _Env(env={'ROOP_ULTRAMAX_REALISM': None, 'ROOP_ULTRAMAX_CHROMA': None}):
            ctx = self.p._realism_context(face, 256)
        self.assertIsNone(ctx['plate'])
        self.assertIsNotNone(ctx['landmarks_5'])

    def test_off_switches(self):
        with _Env(env={'ROOP_ULTRAMAX_REALISM': '0', 'ROOP_ULTRAMAX_CHROMA': None}):
            self.assertIsNone(self.p._realism_context(None, 512))
        with _Env(env={'ROOP_ULTRAMAX_REALISM': None, 'ROOP_ULTRAMAX_CHROMA': '1'}):
            self.assertIsNone(self.p._realism_context(None, 512))


# ── the pass runs, on each chain ───────────────────────────────────────────────
def _cpu_processor(out_chw):
    p = Enhance_UltraMax()
    p.devicename = 'cpu'
    p.in_dtype = np.float32
    p._lut = ((np.arange(256, dtype=np.float32) / 127.5) - 1.0).astype(np.float32)
    sess = MagicMock()
    sess.get_inputs.return_value = [
        types.SimpleNamespace(name='x', type='tensor(float)', shape=['batch', 3, 512, 512]),
        types.SimpleNamespace(name='w', type='tensor(float)', shape=[])]
    sess.get_outputs.return_value = [
        types.SimpleNamespace(name='y', type='tensor(float)', shape=['batch', 3, 'h', 'w'])]
    sess.get_providers.return_value = ['CPUExecutionProvider']
    sess.run.return_value = [out_chw[None]]
    p.session, p.io_binding = sess, MagicMock()
    p.model_inputs = [MagicMock(), MagicMock()]
    p.model_inputs[0].name, p.model_inputs[1].name = 'x', 'w'
    p.model_outputs = [MagicMock()]
    p.model_outputs[0].name = 'y'
    return p


class PassRunsOnTheCpuChain(unittest.TestCase):

    def _run(self, realism_env):
        rng = np.random.default_rng(6)
        out_chw = np.clip(rng.normal(0.1, 0.25, (3, 512, 512)), -1, 1).astype(np.float32)
        p = _cpu_processor(out_chw)
        crop, plate = _images(7, size=256)
        face, _ = _face(256, plate)
        with _Env(env={'ROOP_ULTRAMAX_REALISM': realism_env, 'ROOP_ULTRAMAX_CHROMA': None}), \
                patch.object(UM, '_TORCH_CUDA', False), \
                patch.object(Enhance_UltraMax, '_stage7', staticmethod(lambda r, *a: r)):
            out, scale = p.Run(None, face, crop)
        return p, out

    def test_counted_and_it_moves_the_face(self):
        p_on, on = self._run(None)
        p_off, off = self._run('0')
        self.assertEqual((p_on._realism_faces, p_on._realism_swap_target), (1, 0))
        self.assertEqual(p_off._realism_faces, 0)
        self.assertEqual(on.dtype, np.uint8)
        self.assertEqual(on.shape, off.shape)
        self.assertGreater(float(np.abs(on.astype(np.int16) - off).mean()), 0.3)
        self.assertIn('realism pass on 1', p_on.cost_summary())


@pytest.mark.gpu
@needs_cuda
class PassRunsOnTheCudaChain(unittest.TestCase):

    def _processor(self):
        p = Enhance_UltraMax()
        p.devicename = 'cuda'
        p.in_dtype = np.float16
        p.session, p.io_binding = MagicMock(), MagicMock()
        p.session.get_providers.return_value = ['CUDAExecutionProvider']
        return p

    def test_device_route_runs_it_and_matches_the_cpu_pass(self):
        p = self._processor()
        slot = MagicMock()
        slot.is_cuda = True
        rng = np.random.default_rng(8)
        raw = torch.from_numpy(np.clip(rng.normal(0.1, 0.3, (1, 3, 512, 512)), -1, 1)
                               .astype(np.float32)).cuda()
        slot.infer_cuda.return_value = raw
        crop, plate = _images(9)
        face, _ = _face(512, plate)
        with _Env(env={'ROOP_ULTRAMAX_REALISM': None, 'ROOP_ULTRAMAX_CHROMA': None}):
            ctx = p._realism_context(face, 512)
            with patch.object(UM, '_TORCH_CUDA', True), patch.object(p, '_slot', return_value=slot):
                (on, _), ok = p._run_cuda_postprocess(crop, 512, crop, None, realism=ctx)
                (off, _), ok_off = p._run_cuda_postprocess(crop, 512, crop, None)
        self.assertTrue(ok and ok_off)
        self.assertEqual(p._realism_faces, 1)
        self.assertGreater(float(np.abs(on.astype(np.int16) - off).mean()), 0.3)
        # The same pass on the CPU chain's uint8 face lands within rounding of the GPU one.
        cpu = p._realism_cpu(off, crop, ctx)
        self.assertLessEqual(int(np.abs(cpu.astype(np.int16) - on).max()), 1)

    def test_a_failure_keeps_the_face(self):
        p = self._processor()
        restored = torch.full((512, 512, 3), 100.0, device='cuda')
        ctx = dict(plate=None, landmarks_5=None, target_face_px=300.0, texture_detail=0.42,
                   grain_match=0.3, local_color=True, eye_protect=0.65)
        with patch.object(UM, 'apply_ultramax_realism_torch', side_effect=RuntimeError('boom')):
            out = p._realism_gpu(restored, restored, ctx)
        self.assertIs(out, restored)
        self.assertEqual(p._realism_faces, 0)


if __name__ == '__main__':
    unittest.main()
