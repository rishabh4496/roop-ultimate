"""Stage 6 verification gate: ROI soft hair-strand matting & eyeglass preservation."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import yaml

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import roop.globals  # noqa: E402
from roop import model_integrity, scene_detector, vram_governor  # noqa: E402
from roop.ProcessOptions import ProcessOptions  # noqa: E402
from roop.eyeglass_preserver import (  # noqa: E402
    detect_eyeglass_geometry,
    has_glasses_fast,
    preserve_eyeglasses,
)
from roop.face_util import swap_template_points  # noqa: E402
from roop.processors.Mask_FaceParser import GLASSES_CLASS  # noqa: E402
from roop.processors.Mask_HairMatte import (  # noqa: E402
    Mask_HairMatte,
    composite_hair_over_skin,
    select_matting_backend,
)
import settings  # noqa: E402
import provision_runtime  # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def _make_hair_scene(h: int = 512, w: int = 512):
    """Target with dark hair + semi-transparent wispy strands over forehead; swapped with lighter skin."""
    target = np.full((h, w, 3), (140, 170, 210), dtype=np.uint8)
    swapped = np.full((h, w, 3), (165, 195, 230), dtype=np.uint8)
    labels = np.ones((h, w), dtype=np.int64)  # skin = 1

    # Solid hair cap on top rows
    hair_bottom = int(0.28 * h)
    labels[:hair_bottom, :] = 17
    target[:hair_bottom, :] = (35, 30, 28)

    # Wispy semi-transparent strands crossing forehead band [hair_bottom : hair_bottom + 36]
    gt_alpha = np.zeros((h, w), dtype=np.float32)
    gt_alpha[:hair_bottom, :] = 1.0
    for x0 in range(int(0.2 * w), int(0.8 * w), 14):
        for dy in range(32):
            y = hair_bottom + dy
            a = max(0.0, 0.85 * (1.0 - dy / 32.0))
            for dx, weight in ((0, a), (1, a * 0.55), (-1, a * 0.45)):
                xx = min(w - 1, max(0, x0 + dx + dy // 4))
                gt_alpha[y, xx] = max(gt_alpha[y, xx], weight)
                if dy < 12:
                    labels[y, xx] = 17

    hair_color = np.array([35, 30, 28], dtype=np.float32)
    skin_color = np.array([140, 170, 210], dtype=np.float32)
    a3 = gt_alpha[..., None]
    target = np.clip(np.rint(hair_color * a3 + skin_color * (1.0 - a3)), 0, 255).astype(np.uint8)
    # Eyebrows below forehead
    labels[int(0.42 * h):int(0.45 * h), int(0.25 * w):int(0.42 * w)] = 2
    labels[int(0.42 * h):int(0.45 * h), int(0.58 * w):int(0.75 * w)] = 3
    return target, swapped, labels, gt_alpha


def _make_glasses_scene(h: int = 512, w: int = 512):
    """Target with eyeglass rims, bridge, nose-pads, subtle blue tint, and specular glare over eyes."""
    pts = swap_template_points(w, "arcface")
    left_eye, right_eye = pts[0], pts[1]
    iod = float(np.linalg.norm(right_eye - left_eye))

    skin_bgr = np.array([145, 175, 210], dtype=np.uint8)
    swapped_skin_bgr = np.array([150, 182, 220], dtype=np.uint8)
    target = np.full((h, w, 3), skin_bgr, dtype=np.uint8)
    swapped = np.full((h, w, 3), swapped_skin_bgr, dtype=np.uint8)
    labels = np.ones((h, w), dtype=np.uint8)

    # Distinct eye iris/sclera inside swapped and target
    for eye_c, col in ((left_eye, (70, 80, 95)), (right_eye, (70, 80, 95))):
        c = (int(round(eye_c[0])), int(round(eye_c[1])))
        cv2.ellipse(target, c, (18, 11), 0, 0, 360, (220, 220, 225), -1)
        cv2.circle(target, c, 8, (40, 45, 55), -1)
        cv2.ellipse(swapped, c, (18, 11), 0, 0, 360, (225, 225, 230), -1)
        cv2.circle(swapped, c, 8, col, -1)

    # Subtle cool lens tint across lens interiors
    rx, ry = int(round(0.28 * iod)), int(round(0.20 * iod))
    lens_mask_gt = np.zeros((h, w), dtype=np.uint8)
    for eye_c in (left_eye, right_eye):
        c = (int(round(eye_c[0])), int(round(eye_c[1])))
        cv2.ellipse(lens_mask_gt, c, (rx, ry), 0, 0, 360, 1, -1)
        cv2.ellipse(labels, c, (rx, ry), 0, 0, 360, GLASSES_CLASS, -1)

    tint = np.array([1.0, 0.90, 0.80], dtype=np.float32)
    target = np.where(
        lens_mask_gt[..., None] > 0,
        np.clip(np.rint(target.astype(np.float32) * tint), 0, 255).astype(np.uint8),
        target,
    )

    # Add specular lens glare streak over both eyes on target only
    glare_mask = np.zeros((h, w), dtype=np.uint8)
    for eye_c in (left_eye, right_eye):
        cx, cy = int(round(eye_c[0])), int(round(eye_c[1]))
        cv2.line(glare_mask, (cx - 14, cy - 10), (cx + 12, cy + 6), 255, 4)
    glare_soft = cv2.GaussianBlur(glare_mask.astype(np.float32) / 255.0, (5, 5), 1.2)
    target = np.clip(
        np.rint(target.astype(np.float32) * (1.0 - glare_soft[..., None]) + 252.0 * glare_soft[..., None]),
        0, 255,
    ).astype(np.uint8)

    # Crisp dark frame rims, bridge, and nose-pads on target; warped/absent on swapped
    frame_gt = np.zeros((h, w), dtype=np.uint8)
    for eye_c in (left_eye, right_eye):
        c = (int(round(eye_c[0])), int(round(eye_c[1])))
        cv2.ellipse(frame_gt, c, (rx, ry), 0, 0, 360, 1, 6)
        cv2.ellipse(labels, c, (rx, ry), 0, 0, 360, GLASSES_CLASS, 6)
    mid_y = int(round(0.5 * (left_eye[1] + right_eye[1])))
    cv2.line(frame_gt, (int(left_eye[0] + rx - 4), mid_y), (int(right_eye[0] - rx + 4), mid_y), 1, 6)
    cv2.line(labels, (int(left_eye[0] + rx - 4), mid_y), (int(right_eye[0] - rx + 4), mid_y), GLASSES_CLASS, 6)
    # Nose pads
    for nx in (int(left_eye[0] + rx - 6), int(right_eye[0] - rx + 6)):
        cv2.ellipse(frame_gt, (nx, mid_y + 16), (4, 7), 0, 0, 360, 1, -1)
        cv2.ellipse(labels, (nx, mid_y + 16), (4, 7), 0, 0, 360, GLASSES_CLASS, -1)

    target[frame_gt > 0] = (20, 20, 24)
    return target, swapped, labels.astype(np.int64), frame_gt, glare_soft, (left_eye, right_eye)


def test_defaults_and_manifest_provisioning_contract():
    cfg_yaml = yaml.safe_load((APP / "default_config.yaml").read_text(encoding="utf-8"))
    assert cfg_yaml["hair_strand_matting"] == "auto"
    assert cfg_yaml["eyeglass_preservation"] == "auto"

    probe = settings.Settings(str(APP / "__nonexistent_stage6_probe__.yaml"))
    assert probe.hair_strand_matting == "auto"
    assert probe.eyeglass_preservation == "auto"

    schema = json.loads((APP / "settings.schema.json").read_text(encoding="utf-8"))["settings"]
    assert schema["hair_strand_matting"]["default"] == "auto"
    assert schema["eyeglass_preservation"]["default"] == "auto"

    opts = ProcessOptions({}, 0.5, 1.0, "all", 0, "", None, 1, 256, False, False)
    assert opts.hair_strand_matting == "auto"
    assert opts.eyeglass_preservation == "auto"

    entry = model_integrity.lookup(model_integrity.MATANYONE_E_MODEL_FILE)
    assert entry is not None
    assert entry.file == "matanyone_e.pth"
    assert entry.required is False

    # Offline fallback returns None cleanly without raising
    with tempfile.TemporaryDirectory() as tmp:
        assert model_integrity.ensure_optional_model("matanyone_e.pth", models_dir=tmp, download=False) is None
        with patch.dict(os.environ, {"ROOP_OFFLINE": "1"}):
            assert provision_runtime.provision_matting_weights(models_dir=tmp) is False


def test_hair_strand_alpha_is_fractional_roi_bounded_and_halo_free():
    target, swapped, labels, _gt_alpha = _make_hair_scene(512, 512)
    engine = Mask_HairMatte()
    engine.Initialize({})

    import torch
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()

    # Force guided_trimap or auto (falls back cleanly offline); single-image mode (frame_idx=None)
    alpha_roi, roi_box, backend = engine.compute_roi_alpha(
        target, labels=labels, track_id=1, frame_idx=None, mode="auto")
    assert alpha_roi is not None and roi_box is not None
    assert backend in ("matanyone_e", "guided_trimap")

    x0, y0, x1, y1 = roi_box
    roi_area = (x1 - x0) * (y1 - y0)
    assert roi_area < 0.75 * 512 * 512, "Matting must stay strictly ROI-cropped around hairline"

    # Must produce continuous fractional (0, 1) strand alpha, not binary 0/1
    fractional = ((alpha_roi > 0.05) & (alpha_roi < 0.95)).sum()
    assert int(fractional) >= 40, f"Expected continuous fractional strand values, got {fractional}"

    if cuda_ok:
        peak_inc_gb = (torch.cuda.max_memory_allocated() - base_alloc) / (1024.0 ** 3)
        assert peak_inc_gb < 2.5, f"Peak incremental VRAM {peak_inc_gb:.3f} GB exceeded 2.5 GB budget"

    # Linear premultiplied compositing over swapped skin must not produce dark sRGB-gamma halos
    comp = composite_hair_over_skin(swapped, target, alpha_roi, roi_box=roi_box)
    assert comp.shape == swapped.shape and comp.dtype == np.uint8
    # Semi-transparent strand pixels (0.2 < a < 0.8) must remain brighter than pure dark hair
    # and never dip below min(hair, swapped) - tolerance.
    semi_y, semi_x = np.where((alpha_roi > 0.2) & (alpha_roi < 0.8))
    assert semi_y.size > 0
    semi_vals = comp[y0 + semi_y, x0 + semi_x].astype(np.float32)
    assert float(semi_vals.min()) >= 25.0

    # Verify 4K input is strictly ROI-cropped & never allocates 4K matting tensors
    big_target, _big_swapped, big_labels, _ = _make_hair_scene(2160, 3840)
    big_alpha, big_roi, _ = engine.compute_roi_alpha(
        big_target, labels=big_labels, frame_idx=None, mode="auto")
    assert big_alpha is not None and big_roi is not None
    bx0, by0, bx1, by1 = big_roi
    assert (bx1 - bx0) * (by1 - by0) < 0.65 * 2160 * 3840


def test_vram_tier_gating_and_guided_trimap_fallback():
    with tempfile.TemporaryDirectory() as tmp:
        fake_weights = os.path.join(tmp, "matanyone_e.pth")
        Path(fake_weights).write_bytes(b"weights")

        # 1) >= 10 GB VRAM + weights + runtime + hair overlap -> MatAnyone-E
        with patch.object(vram_governor, "query_vram_mb", return_value=(8192.0, 4096.0, 12288.0)):
            assert select_matting_backend(
                True, mode="auto", weights_path=fake_weights, runtime_available=True) == "matanyone_e"
            # No hair overlap in auto mode -> short-circuits
            assert select_matting_backend(
                False, mode="auto", weights_path=fake_weights, runtime_available=True) == "none"

        # 2) < 10 GB VRAM (RTX 3060 6 GB) -> guided_trimap fallback
        with patch.object(vram_governor, "query_vram_mb", return_value=(3500.0, 2644.0, 6144.0)):
            assert select_matting_backend(
                True, mode="auto", weights_path=fake_weights, runtime_available=True) == "guided_trimap"
            engine = Mask_HairMatte()
            target, _, labels, _ = _make_hair_scene(256, 256)
            with patch.object(engine, "_run_matanyone_roi", side_effect=AssertionError("neural matting ran")):
                alpha, roi, backend = engine.compute_roi_alpha(target, labels=labels, mode="auto")
            assert backend == "guided_trimap" and roi is not None
            assert np.isfinite(alpha).all() and np.any((alpha > 0) & (alpha < 1))

        # 3) >= 10 GB VRAM under heavy load (low free VRAM) -> guided_trimap fallback
        with patch.object(vram_governor, "query_vram_mb", return_value=(1024.0, 11264.0, 12288.0)):
            assert select_matting_backend(
                True, mode="auto", weights_path=fake_weights, runtime_available=True) == "guided_trimap"

    # 4) Missing weights -> guided_trimap fallback
    with patch.object(vram_governor, "query_vram_mb", return_value=(9000.0, 3288.0, 12288.0)), \
         patch("roop.processors.Mask_HairMatte._resolve_weights", return_value=None):
        assert select_matting_backend(
            True, mode="auto", runtime_available=True) == "guided_trimap"


@pytest.mark.gpu
def test_guided_passes_share_one_gpu_download(monkeypatch):
    import torch
    from roop.processors.Mask_HairMatte import _guided_filter_roi

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA ROI filtering")
    rng = np.random.default_rng(6)
    guide = rng.random((56, 256), dtype=np.float32)
    seed = (guide > 0.5).astype(np.float32)
    coarse, fine = (4, 1.5e-3), (2, 5e-4)
    expected = _guided_filter_roi(_guided_filter_roi(seed, guide, (coarse,)), guide, (fine,))
    download = torch.Tensor.cpu
    copies = []

    def count_download(tensor):
        copies.append(tensor.is_cuda)
        return download(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", count_download)
    result = _guided_filter_roi(seed, guide, (coarse, fine))
    assert copies == [True]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_corrupt_neural_alpha_resets_track_and_computes_guided_matte(invalid, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    torch = pytest.importorskip("torch")
    target, _, labels, _ = _make_hair_scene(256, 256)
    engine = Mask_HairMatte()
    engine.Initialize({})
    network_call = Mock(return_value=torch.stack((torch.ones((16, 16)), torch.full((16, 16), invalid))))
    engine._memory.put(7, {
        "kind": "matanyone_e", "last_frame": 10,
        "core": SimpleNamespace(device="cpu", step=network_call, output_prob_to_mask=lambda prob: prob[1]),
    })
    monkeypatch.setattr(engine, "_ensure_matanyone_model", lambda *_: object())
    monkeypatch.setattr("roop.processors.Mask_HairMatte.select_matting_backend", lambda **_: "matanyone_e")
    alpha, roi, backend = engine.compute_roi_alpha(target, labels=labels, track_id=7, frame_idx=11)
    network_call.assert_called_once()
    assert backend == "guided_trimap" and roi is not None
    assert np.isfinite(alpha).all()
    assert np.any((alpha > 0) & (alpha < 1))
    assert engine._memory.get(7)["kind"] == "guided_trimap"
    assert "core" not in engine._memory.get(7)


def test_hair_temporal_memory_and_scene_cut_reset():
    target, _swapped, labels, _ = _make_hair_scene(256, 256)
    engine = Mask_HairMatte()
    engine.Initialize({})

    # Single-image mode (frame_idx=None) does not populate temporal memory
    engine.compute_roi_alpha(target, labels=labels, track_id=7, frame_idx=None, mode="auto")
    assert engine._memory.get(7) is None

    # Video mode populates sparse per-track memory
    engine.compute_roi_alpha(target, labels=labels, track_id=7, frame_idx=10, mode="auto")
    assert engine._memory.get(7) is not None

    # scene_detector flush resets Mask_HairMatte temporal memory cleanly
    class _MgrStub:
        _hair_matte = engine
        processors = [engine]

    flushed = scene_detector.flush_pipeline_temporal_buffers(_MgrStub())
    assert flushed["hair_matte"] is True
    assert engine._memory.get(7) is None


def test_eyeglass_frame_iou_glare_and_fast_short_circuit():
    target, swapped, labels, frame_gt, glare_soft, (left_eye, right_eye) = _make_glasses_scene(512, 512)

    frame_alpha, lens_mask = detect_eyeglass_geometry(target, labels, crop_size=512)
    assert frame_alpha is not None and lens_mask is not None

    out = preserve_eyeglasses(swapped, target, labels, mode="auto", crop_size=512)
    assert out.shape == swapped.shape and out.dtype == np.uint8

    # 1) Frame structural IoU > 0.95 against ground-truth rims/bridge/nose-pads
    gt_rim = frame_gt > 0
    pred_alpha_rim = frame_alpha > 0.5
    alpha_iou = int(np.logical_and(pred_alpha_rim, gt_rim).sum()) / max(
        1, int(np.logical_or(pred_alpha_rim, gt_rim).sum()))
    assert alpha_iou > 0.95, f"Eyeglass frame structural IoU {alpha_iou:.4f} <= 0.95"

    dil = cv2.dilate(frame_gt, np.ones((3, 3), np.uint8)) > 0
    pred_rim = (out.mean(axis=2) < 60.0) & dil
    iou = int(np.logical_and(pred_rim, gt_rim).sum()) / max(1, int(np.logical_or(pred_rim, gt_rim).sum()))
    assert iou > 0.95, f"Rendered eyeglass frame structural IoU {iou:.4f} <= 0.95"

    # 2) Specular glare peaks over swapped eyes are retained while swapped iris stays intact
    glare_pts = glare_soft > 0.5
    assert float(out[glare_pts].mean()) > float(swapped[glare_pts].mean()) + 30.0
    assert float(out[glare_pts].max()) >= 225.0

    # Swapped eye center (not on glare streak) remains swapped rather than reverting to target
    for eye_c in (left_eye, right_eye):
        cx, cy = int(round(eye_c[0])), int(round(eye_c[1]))
        assert float(frame_alpha[cy, cx]) < 0.1

    # 3) Non-glasses frame short-circuits in < 0.05 ms with exact identity return
    no_glasses = np.ones((512, 512), dtype=np.int64)
    assert not has_glasses_fast(no_glasses, mode="auto")
    # Warm up
    for _ in range(20):
        res = preserve_eyeglasses(swapped, target, no_glasses, mode="auto")
        assert res is swapped
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        res = preserve_eyeglasses(swapped, target, no_glasses, mode="auto")
    per_call_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    assert res is swapped
    assert per_call_ms < 0.05, f"Non-glasses short-circuit took {per_call_ms:.4f} ms (>= 0.05 ms)"


def test_stage4_paste_upscale_integrates_hair_matte_and_eyeglasses():
    """Verify Stage4Layer carries hair_alpha and glasses_labels cleanly through paste_upscale."""
    from types import SimpleNamespace
    from roop.compositor import Stage4Layer
    from roop.mask_engine import SIZE, build_mask
    from roop.procmgr_masking import MaskingMixin
    from roop.stage4_settings import Stage4Settings, values

    target, swapped, labels, frame_gt, glare_soft, _ = _make_glasses_scene(512, 512)
    hair_tgt, hair_swp, hair_lbls, _ = _make_hair_scene(512, 512)
    # Combine hair cap onto top of glasses target/swapped/labels
    target[:160, :] = hair_tgt[:160, :]
    swapped[:160, :] = hair_swp[:160, :]
    labels[:160, :] = hair_lbls[:160, :]

    engine = Mask_HairMatte()
    engine.Initialize({})
    ha_roi, ha_box, _ = engine.compute_roi_alpha(target, labels=labels, mode="auto")
    assert ha_roi is not None and ha_box is not None

    ones = np.ones((SIZE, SIZE), np.float32)
    s4_settings = Stage4Settings.from_values(values({
        "compositing_mode": "soft_alpha",
        "stage4_color_mode": "none",
        "stage4_lighting_strength": 0.0,
        "dynamic_detail_strength": 0.0,
        "stage4_acuity_strength": 0.0,
        "stage4_grain_strength": 0.0,
    }))
    bundle = build_mask(ones, labels, ones, preserve=s4_settings.preserve - {"glasses"}, gaussian_blur=0)
    layer = Stage4Layer(
        s4_settings, bundle, bundle.final_alpha, target, target.copy(),
        options=SimpleNamespace(
            hair_strand_matting="auto",
            eyeglass_preservation="auto",
            hdr_cast_shadow_transfer=False,
            skin_undertone_continuity=False,
            corneal_catchlight_transfer=False,
            expression_micro_wrinkles=False,
            camera_lens_grain_match=False,
        ),
        hair_alpha=(ha_roi, ha_box),
        glasses_labels=labels,
    )

    class _DummyMgr(MaskingMixin):
        options = SimpleNamespace(
            blend_ratio=1.0,
            show_face_area_overlay=False,
            profile_silhouette_clamp=False,
        )

    mgr = _DummyMgr()
    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    frame_out = mgr.paste_upscale(
        swapped, swapped, M, target.copy(), 1.0, [0, 0, 0, 0, 20.0, 10.0], stage4=layer
    )
    assert frame_out.shape == target.shape and frame_out.dtype == np.uint8
    # Eyeglass glare & frame survived paste_upscale
    assert float(frame_out[glare_soft > 0.5].max()) >= 220.0
    assert float(frame_out[frame_gt > 0].mean()) < 45.0


def test_empty_eyeglass_inputs_return_none_safely():
    from roop.eyeglass_preserver import detect_eyeglass_geometry

    assert detect_eyeglass_geometry(np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0), np.uint8)) == (None, None)
    assert detect_eyeglass_geometry(np.zeros((32, 32, 3), np.uint8), None) == (None, None)
