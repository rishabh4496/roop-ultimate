"""CPU-safe CI light-profile regression suite for the UltraMax upgrade (Stage 5).

Validates every mathematical, optical, concurrency, leak-safety, and fallback invariant
without requiring a GPU or downloaded ONNX model weights.
"""
from __future__ import annotations

import numpy as np
import pytest

from roop.processors.ultramax_cuda_slot import UltraMaxSlotPool
from roop.processors.ultramax_realism import (
    FrequencySplitEnhancerStabiliser,
    _M_LMS_TO_OKLAB,
    _M_LMS_TO_RGB,
    _M_OKLAB_TO_LMS,
    _M_RGB_TO_LMS,
    apply_ultramax_realism_numpy,
    apply_ultramax_realism_torch,
    clear_ultramax_realism_cache,
    compute_scale_gain,
    estimate_target_face_px,
    linear_alpha_blend_np,
    nyquist_prefilter_for_warpback_np,
)

try:
    import torch
except ImportError:
    torch = None


def _make_torture_plate(h: int = 256, w: int = 256):
    rng = np.random.default_rng(12345)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy = w / 512.0, h / 512.0

    illum = np.clip(0.55 + 0.22 * (1.0 - xx / w) - 0.14 * (yy / h), 0.25, 0.85)
    skin = np.stack(
        [np.clip(illum * 1.08 + 0.04, 0, 1), np.clip(illum * 0.84, 0, 1), np.clip(illum * 0.68, 0, 1)],
        axis=-1,
    )
    mole = np.exp(-((xx - 345 * sx) ** 2 + (yy - 295 * sy) ** 2) / (2.0 * (3.5 * sx) ** 2))
    skin *= 1.0 - 0.65 * mole[..., None]

    stubble_reg = (yy > 400 * sy) & (yy < 445 * sy) & (xx > 190 * sx) & (xx < 320 * sx)
    stubble = (((np.sin(xx * 2.8) * np.sin(yy * 2.8)) > 0.72).astype(np.float32)) * stubble_reg
    skin *= 1.0 - 0.45 * stubble[..., None]

    grain = rng.normal(0.0, 0.018, size=(h, w, 1)).astype(np.float32)
    tgt = np.clip(skin + grain, 0.0, 1.0)

    occluder = ((yy >= 210 * sy) & (yy <= 222 * sy) & (xx >= 120 * sx) & (xx <= 390 * sx)) | (xx < 120 * sx)
    tgt[occluder] = np.array([0.04, 0.03, 0.03], dtype=np.float32)
    valid_mask = (~occluder).astype(np.float32)

    enh = np.full((h, w, 3), [0.58, 0.50, 0.46], dtype=np.float32)
    return enh, tgt, skin, valid_mask


def test_oklab_matrices_exact_invertibility():
    m1 = np.asarray(_M_RGB_TO_LMS, dtype=np.float64)
    m1i = np.asarray(_M_LMS_TO_RGB, dtype=np.float64)
    m2 = np.asarray(_M_LMS_TO_OKLAB, dtype=np.float64)
    m2i = np.asarray(_M_OKLAB_TO_LMS, dtype=np.float64)
    assert np.max(np.abs(m1 @ m1i - np.eye(3))) < 1e-8
    assert np.max(np.abs(m2 @ m2i - np.eye(3))) < 1e-6


def test_identity_noop_pass_precision():
    rng = np.random.default_rng(7)
    img = rng.random((128, 128, 3), dtype=np.float32)
    out = apply_ultramax_realism_numpy(
        img, img, texture_detail=0.0, grain_match=0.0, local_color=False, eye_protect=0.0
    )
    assert np.max(np.abs(out - img)) < 5e-5


def test_bleed_and_occluder_halo_suppression():
    enh, tgt, skin_ref, vmask = _make_torture_plate(256, 256)
    h, w = enh.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy = w / 512.0, h / 512.0

    out_masked = apply_ultramax_realism_numpy(
        enh, tgt, valid_skin_mask=vmask, target_face_px=340.0,
        texture_detail=0.45, grain_match=0.35, local_color=True, eye_protect=0.65,
    )
    out_unmasked = apply_ultramax_realism_numpy(
        enh, tgt, valid_skin_mask=np.ones((h, w), np.float32), target_face_px=340.0,
        texture_detail=0.45, grain_match=0.35, local_color=True, eye_protect=0.65,
    )

    mole_roi = ((xx - 345 * sx) ** 2 + (yy - 295 * sy) ** 2) <= (4.5 * sx) ** 2
    ring = (((xx - 345 * sx) ** 2 + (yy - 295 * sy) ** 2) > (9 * sx) ** 2) & (
        ((xx - 345 * sx) ** 2 + (yy - 295 * sy) ** 2) <= (18 * sx) ** 2
    )
    assert abs(float(out_masked[ring].mean() - out_masked[mole_roi].mean())) < 0.005

    forehead = (yy >= 194 * sy) & (yy <= 206 * sy) & (xx >= 150 * sx) & (xx <= 360 * sx)
    err_unmasked = float(np.mean(np.abs(out_unmasked[forehead].mean(axis=0) - skin_ref[forehead].mean(axis=0))))
    err_masked = float(np.mean(np.abs(out_masked[forehead].mean(axis=0) - skin_ref[forehead].mean(axis=0))))
    assert err_masked < 0.45 * err_unmasked


def test_numerical_edge_cases_mismatched_mask_and_determinism():
    enh, tgt, _, vmask = _make_torture_plate(128, 128)
    nan_enh = enh.copy()
    nan_enh[10, 10, :] = np.nan
    nan_enh[20, 20, :] = np.inf
    small_mask = np.ones((64, 64), dtype=np.float32)  # tests auto-resize guard
    for e, t, m in [
        (np.zeros_like(enh), np.zeros_like(tgt), np.ones_like(vmask)),
        (np.ones_like(enh), np.ones_like(tgt), np.ones_like(vmask)),
        (enh, tgt, np.zeros_like(vmask)),
        (nan_enh, tgt, vmask),
        (enh, tgt, small_mask),
    ]:
        res = apply_ultramax_realism_numpy(e, t, valid_skin_mask=m)
        assert np.all(np.isfinite(res))
        assert float(res.min()) >= 0.0 and float(res.max()) <= 1.0

    r1 = apply_ultramax_realism_numpy(enh, tgt, valid_skin_mask=vmask)
    r2 = apply_ultramax_realism_numpy(enh, tgt, valid_skin_mask=vmask)
    assert np.array_equal(r1, r2)


def test_scale_adaptive_attenuation_and_affine_estimator():
    m_small = np.array([[4.5, 0.0, 0.0], [0.0, 4.5, 0.0]], dtype=np.float32)  # ~113.8 px face
    m_large = np.array([[1.2, 0.0, 0.0], [0.0, 1.2, 0.0]], dtype=np.float32)  # ~426.7 px face
    px_s = estimate_target_face_px(m_small, 512)
    px_l = estimate_target_face_px(m_large, 512)
    assert 105.0 < px_s < 120.0 and px_l > 400.0
    assert compute_scale_gain(px_s) < 0.30 and compute_scale_gain(px_l) == 1.0


def test_linear_alpha_and_nyquist_prefilter():
    fg = np.full((16, 16, 3), 0.90, dtype=np.float32)
    bg = np.full((16, 16, 3), 0.05, dtype=np.float32)
    alpha = np.full((16, 16), 0.50, dtype=np.float32)
    lin_mid = float(linear_alpha_blend_np(fg, bg, alpha).mean())
    assert lin_mid > 0.64  # avoids 0.475 dark sRGB fringe

    crop = np.random.default_rng(1).random((128, 128, 3), dtype=np.float32)
    same = nyquist_prefilter_for_warpback_np(crop, 0.98)
    assert same is crop
    down = nyquist_prefilter_for_warpback_np(crop, 0.35)
    assert down.shape == crop.shape and float(down.std()) < float(crop.std())


def test_frequency_split_stabiliser_backoff_and_track_cap():
    stab = FrequencySplitEnhancerStabiliser(alpha=0.35, split_sigma=3.0, max_tracks=4)
    rng = np.random.default_rng(9)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    base = 0.5 + 0.03 * np.sin(2 * np.pi * xx / 4.5) * np.sin(2 * np.pi * yy / 4.5)
    for t in range(10):
        frame = np.clip(np.repeat((base + rng.normal(0.0, 0.03))[..., None], 3, axis=-1), 0.0, 1.0)
        out = stab.update_numpy(frame, track_id=t % 6, wobble_backoff=1.0 if t % 2 == 0 else 0.5)
        assert out.shape == frame.shape and np.all(np.isfinite(out))
    assert len(stab._ema_low) <= 4
    # Full backoff (wobble_backoff=0.0) must return fresh frame with zero lag
    fresh = np.full((128, 128, 3), 0.8, dtype=np.float32)
    out_zero_lag = stab.update_numpy(fresh, track_id=0, wobble_backoff=0.0)
    assert float(np.max(np.abs(out_zero_lag - fresh))) < 1e-5
    stab.reset()
    assert len(stab._ema_low) == 0


def test_mock_cuda_slot_dynamic_w_nan_sanitize_and_pool_close():
    class _IO:
        def __init__(self, name, typ, shape):
            self.name, self.type, self.shape = name, typ, shape

    class _MockSession:
        def get_inputs(self):
            return [_IO("input", "tensor(float16)", [1, 3, 64, 64]), _IO("w", "tensor(double)", [1])]

        def get_outputs(self):
            return [_IO("output", "tensor(float16)", [1, 3, 64, 64])]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, out_names, feed):
            assert feed["input"].dtype == np.float16
            assert feed["w"].dtype == np.float64 and feed["w"].shape == (1,)
            out = (feed["input"].astype(np.float32) * float(feed["w"][0])).astype(np.float16)
            out[0, 0, 0, 0] = np.nan
            return [out]

    pool = UltraMaxSlotPool(max_slots=2)
    sess = _MockSession()
    slot = pool.get_or_create(sess, input_shape=(1, 3, 64, 64), output_shape=(1, 3, 64, 64))
    y1 = slot.infer_numpy(np.full((1, 3, 64, 64), 0.4, dtype=np.float32), fidelity_w=0.5)
    y2 = slot.infer_numpy(np.full((1, 3, 64, 64), 0.8, dtype=np.float32), fidelity_w=0.5)
    assert np.all(np.isfinite(y1)) and np.all(np.isfinite(y2))
    assert float(y2.mean()) > float(y1.mean()) + 0.15
    pool.close_all()
    with pytest.raises(RuntimeError):
        slot.infer_numpy(np.zeros((1, 3, 64, 64), dtype=np.float32))


@pytest.mark.skipif(torch is None, reason="PyTorch not installed")
def test_torch_numpy_parity_and_bgr_symmetry():
    enh, tgt, _, vmask = _make_torture_plate(128, 128)
    out_np = apply_ultramax_realism_numpy(enh, tgt, valid_skin_mask=vmask, target_face_px=300.0)
    out_bgr_np = apply_ultramax_realism_numpy(
        enh[..., ::-1], tgt[..., ::-1], valid_skin_mask=vmask, target_face_px=300.0, bgr_io=True
    )[..., ::-1]
    assert float(np.max(np.abs(out_np - out_bgr_np))) < 1e-6

    enh_t = torch.from_numpy(enh).permute(2, 0, 1).unsqueeze(0)
    tgt_t = torch.from_numpy(tgt).permute(2, 0, 1).unsqueeze(0)
    m_t = torch.from_numpy(vmask).unsqueeze(0).unsqueeze(0)
    out_t = apply_ultramax_realism_torch(enh_t, tgt_t, valid_skin_mask=m_t, target_face_px=300.0)
    out_bgr_t = apply_ultramax_realism_torch(
        enh_t.flip(1), tgt_t.flip(1), valid_skin_mask=m_t, target_face_px=300.0, bgr_io=True
    ).flip(1)
    assert float((out_t - out_bgr_t).abs().max().item()) < 1e-6

    out_t_np = out_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
    assert float(np.mean(np.abs(out_np - out_t_np))) < 3e-3
    assert float(np.max(np.abs(out_np - out_t_np))) < 2.5e-2
    clear_ultramax_realism_cache()


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
