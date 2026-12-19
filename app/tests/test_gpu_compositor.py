"""Parity and fallback tests for roop.gpu_compositor."""

import cv2
import numpy as np
import pytest
import torch

from roop import compositor, gpu_compositor, hdr_color, light_harmonizer


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def test_gpu_compositor_env_toggle(monkeypatch):
    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "0")
    assert gpu_compositor.is_enabled() is False
    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "1")
    assert gpu_compositor.is_enabled() is bool(torch.cuda.is_available())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_warp_camera_and_blend_gpu_matches_cpu_and_preserves_outside():
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    base = (120.0 + 35.0 * np.sin(xx / 24.0) + 25.0 * np.cos(yy / 20.0))[..., None] + np.array([8, 16, 28], np.float32)
    roi_t = np.clip(base + rng.normal(0, 2.5, (256, 256, 3)), 0, 255).astype(np.uint8)
    wb_src = np.clip(base + 10.0 * np.sin(xx / 8.0)[..., None], 0, 255).astype(np.uint8)
    plate = np.clip(cv2.GaussianBlur(roi_t.astype(np.float32), (0, 0), 1.0) + rng.normal(0, 2.0, (256, 256, 3)), 0, 255).astype(np.uint8)

    r = np.hypot(yy - 128.0, xx - 128.0) / 100.0
    alpha = np.clip(1.0 - np.clip((r - 0.55) / 0.3, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    skin_crop = (r < 0.65).astype(np.float32)
    neck_crop = ((r >= 0.65) & (r < 0.90)).astype(np.float32)
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    cpu_paste = cv2.warpAffine(wb_src, ident, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    cpu_matched = compositor.camera_match(cpu_paste, plate.astype(np.float32), skin_crop > 0.5, neck_crop > 0.5,
                                          acuity=0.6, grain=0.4, seed=7, lens=True)
    cpu_out = compositor.laplacian_blend(cpu_matched, roi_t.astype(np.float32), alpha, levels=4)

    gpu_out = gpu_compositor.warp_camera_and_blend_gpu(
        wb_src, ident, False, False,
        skin_crop, neck_crop, ident,
        plate, roi_t, alpha,
        acuity=0.6, grain=0.4, seed=7, lens=True, mode="multiband", levels=4,
    )
    assert gpu_out is not None
    assert gpu_out.dtype == np.uint8 and gpu_out.shape == (256, 256, 3)
    np.testing.assert_array_equal(gpu_out[alpha == 0], roi_t[alpha == 0])
    diff = np.abs(cpu_out.astype(np.float32) - gpu_out.astype(np.float32))
    assert diff.mean() < 1.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_undertone_and_linear_light_gpu_match_cpu(monkeypatch):
    rng = np.random.default_rng(19)
    shape = (256, 256)
    face = np.clip(110.0 + rng.normal(0, 12.0, (*shape, 3)), 10, 240).astype(np.float32)
    plate = np.clip(face * 0.85 + np.array([15.0, 5.0, -5.0], np.float32), 10, 240).astype(np.float32)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    alpha = np.clip(1.0 - np.hypot(yy - 128.0, xx - 128.0) / 96.0, 0.0, 1.0).astype(np.float32)
    labels = np.ones(shape, np.uint8)
    labels[200:, :] = 14

    g_under = gpu_compositor.undertone_continuity_gpu(face, plate, alpha, labels)
    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "0")
    c_under = light_harmonizer.undertone_continuity(face, plate, alpha, labels)
    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "1")
    assert g_under is not None and np.isfinite(g_under).all()
    assert np.abs(g_under - c_under).mean() < 0.75

    skin = alpha > 0.3
    peak = hdr_color.TRANSFERS["pq"].headroom
    g_lin = gpu_compositor.linear_light_gpu(
        face, plate, alpha, skin, 0.35,
        peak=peak, shadow=True, wrinkle_regions_np=alpha * 0.5, eye_weight_np=alpha * 0.2,
    )
    f_lin = hdr_color.view_to_linear(face, peak)
    p_lin = hdr_color.view_to_linear(plate, peak)
    c_lin = light_harmonizer.shading_ratio_transfer(f_lin, p_lin, skin, alpha, peak=peak)
    c_view = hdr_color.linear_to_view(c_lin, peak)
    assert g_lin is not None and g_lin.shape == face.shape and np.isfinite(g_lin).all()
    assert np.abs(g_lin - c_view).mean() < 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_crop_grade_gpu_matches_cpu_pipeline(monkeypatch):
    from types import SimpleNamespace
    from roop.mask_engine import MaskBundle
    from roop.stage4_settings import Stage4Settings, values

    rng = np.random.default_rng(42)
    shape = (256, 256)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    face = np.clip(115.0 + 30.0 * np.sin(xx / 28.0)[..., None] + rng.normal(0, 6.0, (*shape, 3)), 10, 240).astype(np.float32)
    plate = np.clip(face * 0.92 + np.array([10.0, 4.0, -4.0], np.float32), 10, 240).astype(np.float32)
    alpha = np.clip(1.0 - np.hypot(yy - 128.0, xx - 128.0) / 100.0, 0.0, 1.0).astype(np.float32)
    skin = (alpha > 0.25).astype(np.float32)
    labels = np.ones(shape, np.uint8)
    labels[195:, :] = 14
    labels[80:95, 70:105] = 4
    labels[80:95, 150:185] = 5
    bundle = MaskBundle(
        xseg=alpha, semantic=alpha, boundary=alpha,
        skin=skin, neck=(labels == 14).astype(np.float32),
        final_alpha=alpha, labels=labels,
    )
    points = np.array([[88.0, 88.0], [168.0, 88.0], [128.0, 132.0], [100.0, 178.0], [156.0, 178.0]], np.float32)
    settings = Stage4Settings.from_values(values({}))
    options = SimpleNamespace(
        skin_undertone_continuity=True,
        expression_micro_wrinkles=True,
        hdr_cast_shadow_transfer=True,
        corneal_catchlight_transfer=True,
    )

    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "1")
    out_gpu = compositor.crop_grade(face, plate, bundle, alpha, points, settings, options=options)
    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "0")
    out_cpu = compositor.crop_grade(face, plate, bundle, alpha, points, settings, options=options)
    monkeypatch.setenv("ROOP_GPU_COMPOSITOR", "1")

    assert out_gpu.dtype == np.uint8 and out_gpu.shape == (*shape, 3)
    diff = np.abs(out_gpu.astype(np.float32) - out_cpu.astype(np.float32))
    assert diff.mean() < 1.25
