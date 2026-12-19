"""UltraMax Stage 4: frequency-split enhancer stabiliser, Nyquist-prefiltered warp-back,
linear-light composites (exact-sRGB opt-in at the paste, face-matte fill).

Each test drives the production call site (EnhancerStabilizer.apply, paste_upscale,
flush_pipeline_temporal_buffers, FaceMatte.fill, linear_blend.blend), not the helper alone.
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

from roop.processors import ultramax_realism as umr                           # noqa: E402

KPS = np.array([[180, 200], [330, 200], [256, 280], [200, 360], [312, 360]], np.float32)






# ── 1. frequency-split enhancer stabiliser ───────────────────────────────────




# ── scene cut / teardown hook ────────────────────────────────────────────────


# ── 2. Nyquist-prefiltered warp-back ────────────────────────────────────────
try:
    from roop import procmgr_masking as pm
except Exception as _exc:                                            # pragma: no cover - light profile
    pm = None


def _paste(monkeypatch, processors, env=None, scale_px=230.0, blend_ratio=1.0, roi='1'):
    if pm is None:
        pytest.skip('production paste needs the full stack')
    import roop.globals as G
    monkeypatch.setattr(G, 'warpback_prefilter', None, raising=False)
    monkeypatch.setenv('ROOP_GRAIN_MATCH', '0')
    monkeypatch.setenv('ROOP_BLEND_ROI_WARP', roi)
    monkeypatch.delenv('ROOP_PASTE_INTERP', raising=False)
    if env is None:
        monkeypatch.delenv('ROOP_WARPBACK_PREFILTER', raising=False)
    else:
        monkeypatch.setenv('ROOP_WARPBACK_PREFILTER', env)

    class Stub(pm.MaskingMixin):
        def __init__(self):
            self.options = types.SimpleNamespace(show_face_area_overlay=False, blend_ratio=blend_ratio,
                                                 processors=processors)
            self._tls = threading.local()

    rng = np.random.default_rng(4)
    frame = (rng.random((480, 640, 3)) * 90 + 80).astype(np.uint8)
    yy, xx = np.mgrid[0:512, 0:512]
    # pores/lashes at ~2.2 px period: above the destination's Nyquist once the face shrinks
    crop = np.repeat((128 + 90 * np.sin(xx / 0.7) * np.cos(yy / 0.75))[:, :, None], 3, axis=2)
    crop = np.clip(crop, 0, 255).astype(np.uint8)
    fake = np.full_like(crop, 128)
    s = 512 * 0.8 / scale_px
    M = np.array([[s, 0, 256 - s * 320], [0, s, 256 - s * 240]], np.float32)
    a = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lm = np.stack([320 + 105 * np.cos(a), 240 + 125 * np.sin(a)], 1).astype(np.float32)
    before = pm.warpback_prefilter_count()
    out = Stub().paste_upscale(fake, crop, M, frame.copy(), 1, [0, 0, 0, 0, 25.0, 10.0],
                               face_landmarks=lm, inplace=True)
    return out, pm.warpback_prefilter_count() - before


class TestWarpbackPrefilter:
    def test_non_ultramax_is_bit_unchanged(self, monkeypatch):
        out, n = _paste(monkeypatch, {'gpen': {}})
        off, _ = _paste(monkeypatch, {'ultramax': {}}, env='0')
        assert n == 0 and np.array_equal(out, off)

    def test_ultramax_downscale_is_prefiltered_and_removes_alias_energy(self, monkeypatch):
        plain, _ = _paste(monkeypatch, {'gpen': {}})
        pre, n = _paste(monkeypatch, {'ultramax': {}})
        assert n == 1
        assert pre.dtype == np.uint8 and pre.min() >= 0
        # aliasing shows as spurious mid-frequency energy inside the face; the prefilter removes most of it
        roi = (slice(200, 280), slice(280, 360))
        def hf(img):
            g = img[roi][:, :, 1].astype(np.float32)
            return float(np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.0)).mean())
        assert hf(pre) < 0.6 * hf(plain)
        # outside the face nothing moved
        assert np.array_equal(pre[:40], plain[:40])

    def test_full_frame_route_and_blend_layer(self, monkeypatch):
        roi_out, n1 = _paste(monkeypatch, {'ultramax': {}}, blend_ratio=0.85)
        full_out, n2 = _paste(monkeypatch, {'ultramax': {}}, blend_ratio=0.85, roi='0')
        assert n1 == 1 and n2 == 1
        # the two routes already disagree by up to 4 levels on ~0.15% of pixels WITHOUT the
        # prefilter (measured: gpen arm, same fixture); the prefilter must not widen that
        d = np.abs(roi_out.astype(np.int16) - full_out.astype(np.int16))
        assert d.max() <= 4 and (d > 0).mean() < 0.005

    def test_no_prefilter_without_a_real_downscale(self, monkeypatch):
        # 512 px crop -> ~470 px face: scale 0.92+, the helper is a no-op and the paste stays uint8-exact
        out, n = _paste(monkeypatch, {'ultramax': {}}, scale_px=600.0)
        ref, _ = _paste(monkeypatch, {'ultramax': {}}, env='0', scale_px=600.0)
        assert n == 0 and np.array_equal(out, ref)

    def test_env_forces_it_on_for_any_enhancer(self, monkeypatch):
        _, n = _paste(monkeypatch, {'gpen': {}}, env='1')
        assert n == 1

    def test_scale_is_the_warp_scale(self):
        if pm is None:
            pytest.skip('production paste needs the full stack')
        stub = types.SimpleNamespace(options=types.SimpleNamespace(processors={'ultramax': {}}))
        IM = cv2.invertAffineTransform(np.array([[2.0, 0, 0], [0, 2.0, 0]], np.float32))
        s = pm.MaskingMixin._warpback_prefilter_scale(stub, IM, np.zeros((512, 512, 3), np.uint8))
        assert s == pytest.approx(0.5)


# ── 3. linear-light composites ───────────────────────────────────────────────
class TestLinearLight:
    def test_exact_mode_is_the_helper_and_exact_at_0_and_1(self, monkeypatch):
        from roop import linear_blend
        monkeypatch.setenv('ROOP_LINEAR_BLEND', 'exact')
        rng = np.random.default_rng(0)
        top = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        base = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        alpha = rng.random((32, 32)).astype(np.float32)
        alpha[:8] = 0.0
        alpha[8:16] = 1.0
        out = linear_blend.blend(top, base, alpha)
        want = umr.linear_alpha_blend_np(top / 255.0, base / 255.0, alpha) * 255.0
        assert np.abs(out.astype(np.float32) - want).max() <= 0.5 + 1e-3
        assert np.array_equal(out[:8], base[:8]) and np.array_equal(out[8:16], top[8:16])

    def test_default_stays_gamma2(self, monkeypatch):
        from roop import linear_blend
        monkeypatch.delenv('ROOP_LINEAR_BLEND', raising=False)
        top = np.full((4, 4, 3), 255, np.uint8)
        base = np.zeros((4, 4, 3), np.uint8)
        out = linear_blend.blend(top, base, np.full((4, 4), 0.5, np.float32))
        assert int(out[0, 0, 0]) == 180                           # gamma 2.0 (exact sRGB would be 188)
