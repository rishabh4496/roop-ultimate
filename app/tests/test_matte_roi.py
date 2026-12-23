"""The face-neighbourhood matte in ``paste_upscale`` must give the SAME frame as the full-frame matte, to within the
one thing it cannot reproduce.

The canvas is only allowed to exist because every output pixel has its full support inside it, and that part is
exact: nothing is ever non-zero outside the canvas, and everywhere the matte is interior it is identical. What is NOT
reproducible is ``cv2.warpAffine``'s fixed-point rounding of source coordinates, which shifts when the destination
origin is translated: a handful of matte-edge pixels land on the other side of a 1/32-px interpolation boundary and
differ by ONE level. So the bound asserted here is max 1 level and at most ``MAX_DIFF_PIXELS`` pixels per frame (observed
2), against a render-to-render pixel noise floor of 0.71/255 mean, 22/255 max.

The scenarios are adversarial on purpose - faces touching and leaving every frame edge, rotated and scaled crops, blend
strengths from 0 to 100, with and without a landmark hull - and the fast path must actually be TAKEN in most of them (a
spy on ``_matte_roi``), or agreement would be the full-frame path agreeing with itself.
"""
import os
import sys
import threading
import types

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

try:
    from roop.procmgr_masking import MaskingMixin
except Exception as _exc:                                            # pragma: no cover - light profile
    pytest.skip(f"production paste needs the full stack: {type(_exc).__name__}", allow_module_level=True)

CROP = 512
MAX_DIFF_PIXELS = 64


class Stub(MaskingMixin):
    def __init__(self):
        self.options = types.SimpleNamespace(show_face_area_overlay=False, blend_ratio=1.0)
        self._tls = threading.local()
        self.taken = 0
        self.refused = 0

    def _matte_roi(self, *a, **k):
        out = super()._matte_roi(*a, **k)
        self.taken += out is not None
        self.refused += out is None
        return out


def scenario(rng, w, h, cx, cy, face_px, roll_deg, blend, landmarks=True, skew=0.0):
    s = CROP * 0.8 / face_px
    th = np.deg2rad(roll_deg)
    c, sn = np.cos(th) * s, np.sin(th) * s
    lin = np.array([[c, -sn + skew], [sn, c]])
    t = np.array([CROP / 2.0, CROP / 2.0]) - lin @ np.array([cx, cy])
    M = np.hstack([lin, t[:, None]]).astype(np.float32)
    frame = (rng.random((h, w, 3)) * 90 + 80).astype(np.uint8)
    crop = (rng.random((CROP, CROP, 3)) * 70 + 90).astype(np.uint8)
    a = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lm = np.stack([cx + face_px * 0.46 * np.cos(a + th), cy + face_px * 0.55 * np.sin(a + th)], 1).astype(np.float32)
    return frame, crop, M, (lm if landmarks else None), [0, 0, 0, 0, float(blend), 10.0]


def paste(frame, crop, M, lm, offsets, env, monkeypatch):
    monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", env)
    monkeypatch.setenv("ROOP_GRAIN_MATCH", "0")                      # isolate the matte: grain is tested elsewhere
    stub = Stub()
    out = stub.paste_upscale(crop, crop, M, frame.copy(), 1, offsets, face_landmarks=lm, inplace=True,
                             track_id=1, frame_index=3)
    return out, stub


SIZES = [(1280, 720), (1920, 1080), (640, 480)]


def _cases():
    rng = np.random.default_rng(2026)
    cases = []
    for i in range(36):
        w, h = SIZES[i % len(SIZES)]
        face = float(rng.uniform(90, 330))
        # centres from well inside to hanging off the edges
        cx = float(rng.choice([rng.uniform(0.3, 0.7) * w, rng.uniform(-0.05, 0.12) * w, rng.uniform(0.88, 1.05) * w]))
        cy = float(rng.choice([rng.uniform(0.3, 0.7) * h, rng.uniform(-0.08, 0.15) * h, rng.uniform(0.85, 1.06) * h]))
        cases.append(pytest.param((w, h, cx, cy, face, float(rng.uniform(-40, 40)), float(rng.choice([0, 10, 25, 25, 50, 100])),
                                   bool(rng.random() > 0.15), float(rng.uniform(-0.1, 0.1)), 1000 + i), id=f"s{i}"))
    return cases


class TestFastPathEqualsFullFrame:
    @pytest.mark.parametrize("p", _cases())
    def test_composited_frame_is_identical(self, p, monkeypatch):
        w, h, cx, cy, face, roll, blend, lm_on, skew, seed = p
        frame, crop, M, lm, offsets = scenario(np.random.default_rng(seed), w, h, cx, cy, face, roll, blend, lm_on, skew)
        fast, fs = paste(frame, crop, M, lm, offsets, "1", monkeypatch)
        full, ls = paste(frame, crop, M, lm, offsets, "0", monkeypatch)
        assert ls.taken == 0 and ls.refused == 0                       # the control never touched the new path
        diff = np.abs(fast.astype(np.int16) - full.astype(np.int16))
        assert diff.max() <= 1, f"max difference {int(diff.max())} levels"
        assert int((diff > 0).any(axis=2).sum()) <= MAX_DIFF_PIXELS

    def test_the_fast_path_is_actually_taken(self, monkeypatch):
        taken = 0
        for p in [c.values[0] for c in _cases()]:
            w, h, cx, cy, face, roll, blend, lm_on, skew, seed = p
            frame, crop, M, lm, offsets = scenario(np.random.default_rng(seed), w, h, cx, cy, face, roll, blend, lm_on, skew)
            _, stub = paste(frame, crop, M, lm, offsets, "1", monkeypatch)
            taken += stub.taken
        assert taken >= 28, f"only {taken}/36 scenarios used the canvas; the equality above proves little"

    def test_4k_identical_and_the_canvas_is_small(self, monkeypatch):
        frame, crop, M, lm, offsets = scenario(np.random.default_rng(7), 3840, 2160, 1900, 900, 260, 12, 25)
        fast, fs = paste(frame, crop, M, lm, offsets, "1", monkeypatch)
        full, _ = paste(frame, crop, M, lm, offsets, "0", monkeypatch)
        diff = np.abs(fast.astype(np.int16) - full.astype(np.int16))
        assert fs.taken == 1 and diff.max() <= 1 and int((diff > 0).any(axis=2).sum()) <= MAX_DIFF_PIXELS


class TestRefusals:
    def _pair(self, monkeypatch, **kw):
        frame, crop, M, lm, offsets = scenario(np.random.default_rng(5), 1280, 720, 640, 360, 230, 5, 25)
        monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", "1")
        monkeypatch.setenv("ROOP_GRAIN_MATCH", "0")
        stub = Stub()
        stub.paste_upscale(crop, crop, M, frame.copy(), 1, offsets, face_landmarks=lm, inplace=True, **kw)
        return stub

    def test_compositor_model_mask_and_env_switch_refuse(self, monkeypatch):
        stub = Stub()
        assert stub._matte_roi_eligible(None, None, None, None)
        # an overlap region and other faces in the frame no longer refuse: both trims run on the canvas
        assert stub._matte_roi_eligible(object(), None, None, None)
        stub._tls.frame_faces = [object(), object()]
        assert stub._matte_roi_eligible(None, None, None, object())
        assert not stub._matte_roi_eligible(None, np.ones((4, 4)), None, None)
        assert not stub._matte_roi_eligible(None, None, types.SimpleNamespace(enabled=True), None)
        monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", "0")
        assert not stub._matte_roi_eligible(None, None, None, None)

    def test_distance_edge_mode_refuses(self, monkeypatch):
        import roop.globals as g
        monkeypatch.setattr(g, "mask_edge_mode", "distance", raising=False)
        assert not Stub()._matte_roi_eligible(None, None, None, None)

    def test_a_matte_that_reaches_the_canvas_edge_falls_back(self, monkeypatch):
        stub = Stub()
        frame, crop, M, lm, offsets = scenario(np.random.default_rng(5), 1280, 720, 640, 360, 230, 5, 25)
        ell = np.full((CROP, CROP), 255, np.uint8)
        monkeypatch.setattr(stub, "blur_area", lambda m, b: np.full_like(m, 255))     # support floods the canvas
        assert stub._matte_roi(ell, cv2.invertAffineTransform(M), frame.shape, lm, None, offsets) is None


# ── Frames with other faces in them ─────────────────────────────────────────────────────────────────────────────────
# Every frame of a two-person clip used to take the full-frame path (measured: 0 of 1,493 faces on the canvas, 72%
# refused for "other faces in the frame", 28% for an overlap region). Both trims now run on the canvas: the non-target
# protection is built for the canvas window only and the overlap ownership is multiplied in over the part it covers.

def _face(cx, cy, px, roll_deg=0.0):
    th = np.deg2rad(roll_deg)
    a = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lm = np.stack([cx + px * 0.46 * np.cos(a + th), cy + px * 0.55 * np.sin(a + th)], 1).astype(np.float32)
    kps = np.array([[cx - px * 0.18, cy - px * 0.1], [cx + px * 0.18, cy - px * 0.1], [cx, cy + px * 0.05],
                    [cx - px * 0.14, cy + px * 0.22], [cx + px * 0.14, cy + px * 0.22]], np.float32)
    bbox = np.array([cx - px * 0.5, cy - px * 0.6, cx + px * 0.5, cy + px * 0.6], np.float32)
    return types.SimpleNamespace(bbox=bbox, landmark_2d_106=lm, kps=kps)


def _multi_cases():
    rng = np.random.default_rng(77)
    out = []
    for i in range(24):
        w, h = SIZES[i % len(SIZES)]
        face = float(rng.uniform(110, 300))
        cx = float(rng.choice([rng.uniform(0.3, 0.7) * w, rng.uniform(0.0, 0.12) * w, rng.uniform(0.88, 1.0) * w]))
        cy = float(rng.choice([rng.uniform(0.3, 0.7) * h, rng.uniform(0.0, 0.15) * h, rng.uniform(0.85, 1.0) * h]))
        # neighbours from overlapping the target to clear of it; some without landmarks (bbox ellipse fallback)
        nbrs = []
        for _ in range(int(rng.integers(1, 3))):
            d = float(rng.uniform(0.45, 1.6)) * face
            ang = float(rng.uniform(0, 2 * np.pi))
            n = _face(cx + d * np.cos(ang), cy + d * np.sin(ang), float(rng.uniform(0.6, 1.3)) * face,
                      float(rng.uniform(-25, 25)))
            if rng.random() < 0.25:
                n.landmark_2d_106 = None
            nbrs.append(n)
        out.append(pytest.param((w, h, cx, cy, face, float(rng.uniform(-30, 30)),
                                 float(rng.choice([10, 25, 25, 50])), nbrs, bool(rng.random() < 0.5), 3000 + i),
                                id=f"m{i}"))
    return out


def _paste_multi(p, env, monkeypatch):
    from roop.face_overlap import build_regions
    w, h, cx, cy, face, roll, blend, nbrs, with_region, seed = p
    frame, crop, M, lm, offsets = scenario(np.random.default_rng(seed), w, h, cx, cy, face, roll, blend)
    target = _face(cx, cy, face, roll)
    target.landmark_2d_106 = lm
    region = None
    if with_region:
        regions = build_regions([target] + nbrs, frame.shape, order=list(range(len(nbrs) + 1)))
        region = None if regions is None else regions.get(0)
    monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", env)
    monkeypatch.setenv("ROOP_GRAIN_MATCH", "0")
    stub = Stub()
    stub._tls.frame_faces = [target] + nbrs
    out = stub.paste_upscale(crop, crop, M, frame.copy(), 1, offsets, face_landmarks=lm, inplace=True,
                             target_face=target, region=region, track_id=1, frame_index=3)
    return out, stub, region


class TestMultiFaceFrames:
    @pytest.mark.parametrize("p", _multi_cases())
    def test_composited_frame_is_identical(self, p, monkeypatch):
        fast, fs, _ = _paste_multi(p, "1", monkeypatch)
        full, ls, _ = _paste_multi(p, "0", monkeypatch)
        assert ls.taken == 0 and ls.refused == 0
        diff = np.abs(fast.astype(np.int16) - full.astype(np.int16))
        assert diff.max() <= 1, f"max difference {int(diff.max())} levels"
        assert int((diff > 0).any(axis=2).sum()) <= MAX_DIFF_PIXELS

    def test_the_canvas_is_taken_and_the_trims_actually_bite(self, monkeypatch):
        """Agreement proves nothing if the canvas is refused, or if neither trim changes a pixel."""
        taken = regions = bites = 0
        for p in [c.values[0] for c in _multi_cases()]:
            fast, fs, region = _paste_multi(p, "1", monkeypatch)
            taken += fs.taken
            regions += region is not None
            monkeypatch.setattr("roop.pipeline_manager.PipelineManager.protect_frame_non_targets",
                                lambda self, target_matte, **k: (target_matte, None))
            untrimmed, _, _ = _paste_multi(p if region is None else p[:8] + (False, p[9]), "1", monkeypatch)
            monkeypatch.undo()
            bites += bool(np.any(untrimmed != fast))
        assert taken >= 18, f"only {taken}/24 multi-face scenarios used the canvas"
        assert regions >= 4, f"only {regions} scenarios built an overlap region"
        assert bites >= 10, f"the trims changed the result in only {bites}/24 scenarios"

    @pytest.mark.parametrize("seed", range(40))
    def test_protection_window_equals_the_full_frame_mask(self, seed):
        from roop.enhancers.occlusion_governor import OcclusionGovernor
        rng = np.random.default_rng(seed)
        w, h = SIZES[seed % len(SIZES)]
        gov = OcclusionGovernor.__new__(OcclusionGovernor)
        for _draw in range(20):                                     # redraw until a neighbour lands on the frame
            tx, ty, tpx = float(rng.uniform(0, w)), float(rng.uniform(0, h)), float(rng.uniform(80, 320))
            target = _face(tx, ty, tpx)
            nbrs = [_face(tx + float(rng.uniform(-1.5, 1.5)) * tpx, ty + float(rng.uniform(-1.5, 1.5)) * tpx,
                          float(rng.uniform(60, 330)), float(rng.uniform(-30, 30)))
                    for _ in range(int(rng.integers(1, 4)))]
            for n in nbrs:
                if rng.random() < 0.3:
                    n.landmark_2d_106 = None
            full = gov.generate_non_target_protection_mask((h, w), nbrs, 5, target)
            if full.max() > 0:
                break
        for _ in range(6):
            x0 = int(rng.integers(0, w - 2)); y0 = int(rng.integers(0, h - 2))
            x1 = int(rng.integers(x0 + 1, min(w, x0 + 700) + 1)); y1 = int(rng.integers(y0 + 1, min(h, y0 + 700) + 1))
            part = gov.generate_non_target_protection_mask((h, w), nbrs, 5, target, window=(x0, y0, x1, y1))
            assert part.shape == (y1 - y0, x1 - x0) and part.dtype == full.dtype
            np.testing.assert_array_equal(part, full[y0:y1, x0:x1])
        assert full.max() > 0                                       # the masks compared are not empty

    @pytest.mark.parametrize("seed", range(20))
    def test_trim_canvas_equals_trim_frame(self, seed):
        from roop.face_overlap import build_regions
        rng = np.random.default_rng(100 + seed)
        w, h = SIZES[seed % len(SIZES)]
        cx, cy, px = float(rng.uniform(0, w)), float(rng.uniform(0, h)), float(rng.uniform(120, 300))
        faces = [_face(cx, cy, px), _face(cx + px * float(rng.uniform(0.4, 0.8)), cy + float(rng.uniform(-40, 40)),
                                         px * float(rng.uniform(0.8, 1.2)))]
        regions = build_regions(faces, (h, w, 3), order=[0, 1])
        if not regions:
            pytest.skip("these two faces do not compete")
        for k, region in regions.items():
            full = rng.random((h, w)).astype(np.float32)
            ref = full.copy()
            region.trim_frame(ref)
            for _ in range(5):
                x0 = int(rng.integers(0, w - 2)); y0 = int(rng.integers(0, h - 2))
                x1 = int(rng.integers(x0 + 1, w + 1)); y1 = int(rng.integers(y0 + 1, h + 1))
                canvas = full[y0:y1, x0:x1].copy()
                region.trim_canvas(canvas, x0, y0)
                np.testing.assert_array_equal(canvas, ref[y0:y1, x0:x1])



def test_protection_exception_restores_immutable_original_plate(monkeypatch):
    from roop.pipeline_manager import PipelineManager

    frame, crop, M, landmarks, offsets = scenario(
        np.random.default_rng(402), 1280, 720, 640, 360, 230, 0, 25)
    target = np.full_like(frame, 19)
    plate = np.full_like(frame, 211)
    stub = Stub()
    target_face = object()
    stub._tls.frame_faces = [target_face, object()]
    monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", "0")
    monkeypatch.setenv("ROOP_GRAIN_MATCH", "0")

    def fail_protection(*args, **kwargs):
        raise RuntimeError("synthetic protection failure")

    monkeypatch.setattr(PipelineManager, "protect_frame_non_targets", fail_protection)
    out = stub.paste_upscale(
        crop, crop, M, target, 1, offsets, face_landmarks=landmarks,
        target_face=target_face, original_plate=plate)

    np.testing.assert_array_equal(out, plate)
    assert out is not plate


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_composite_pixels_restore_original_plate(monkeypatch, bad_value):
    from roop import linear_blend

    frame, crop, M, landmarks, offsets = scenario(
        np.random.default_rng(403), 1280, 720, 640, 360, 230, 0, 25)
    target = np.full_like(frame, 19)
    plate = np.full_like(frame, 211)
    stub = Stub()
    monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", "1")
    monkeypatch.setenv("ROOP_GRAIN_MATCH", "0")
    monkeypatch.setenv("ROOP_COMPOSITING_ENGINE", "0")

    def nonfinite_blend(paste, target_roi, matte):
        return np.full(target_roi.shape, bad_value, dtype=np.float32)

    monkeypatch.setattr(linear_blend, "blend", nonfinite_blend)
    out = stub.paste_upscale(
        crop, crop, M, target, 1, offsets, face_landmarks=landmarks,
        original_plate=plate)

    changed = np.any(out != target, axis=2)
    assert changed.any(), "the synthetic face ROI should have been exercised"
    np.testing.assert_array_equal(out[changed], plate[changed])
    np.testing.assert_array_equal(out[~changed], target[~changed])



def test_nonfinite_composite_without_plate_leaves_target_untouched(monkeypatch):
    from roop import linear_blend

    frame, crop, M, landmarks, offsets = scenario(
        np.random.default_rng(404), 1280, 720, 640, 360, 230, 0, 25)
    target = np.full_like(frame, 19)
    stub = Stub()
    monkeypatch.setenv("ROOP_BLEND_ROI_MATTE", "1")
    monkeypatch.setenv("ROOP_GRAIN_MATCH", "0")
    monkeypatch.setenv("ROOP_COMPOSITING_ENGINE", "0")
    monkeypatch.setattr(
        linear_blend, "blend",
        lambda paste, target_roi, matte: np.full(target_roi.shape, np.nan, dtype=np.float32))

    out = stub.paste_upscale(
        crop, crop, M, target, 1, offsets, face_landmarks=landmarks)

    np.testing.assert_array_equal(out, target)


def test_process_face_passes_plate_to_both_paste_paths():
    with open(os.path.join(APP, "roop", "ProcessMgr.py"), encoding="utf-8") as fh:
        source = fh.read()
    assert source.count("stage4=stage4_layer, original_plate=plate,") == 2


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
