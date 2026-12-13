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

from roop.one_euro import EnhancerStabilizer, MaskStabilizer, _alpha          # noqa: E402
from roop.processors import ultramax_realism as umr                           # noqa: E402

KPS = np.array([[180, 200], [330, 200], [256, 280], [200, 360], [312, 360]], np.float32)


def _crop(seed, base=150.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256]
    low = base + 40 * np.sin(xx / 40.0) * np.cos(yy / 50.0)
    tex = rng.normal(0, 12, (256, 256))                      # restorer "pores": changes every frame
    img = np.clip(low + tex, 0, 255)
    return np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8)


def _band(x, sigma=3.2):
    x = x.astype(np.float32)
    low = umr._sep_blur_np(x, sigma)
    return low, x - low


# ── 1. frequency-split enhancer stabiliser ───────────────────────────────────
class TestFreqSplitStabiliser:
    def _stab(self, freq):
        # structure release / crop-shift off: the blend factor is the scalar alpha alone
        return EnhancerStabilizer(strength=0.5, release_knee=0.0, shift_beta=0.0, freq_split=freq)

    def test_off_is_the_scalar_blend(self):
        st = self._stab(False)
        a, b = _crop(1), _crop(2)
        st.apply(a, KPS, 1, track_id=7)
        out = st.apply(b, KPS, 2, track_id=7)
        alpha = max(0.15, _alpha(1, st.base_cutoff))
        want = np.clip(alpha * b.astype(np.float32) + (1 - alpha) * a.astype(np.float32), 0, 255).astype(np.uint8)
        assert np.array_equal(out, want)
        assert st._freq is None and st.release_stats['freq_split'] == 0

    def test_on_smooths_low_band_and_keeps_current_texture(self):
        st = self._stab(True)
        a, b = _crop(1, 130.0), _crop(2, 170.0)
        assert st.apply(a, KPS, 1, track_id=7) is a                 # seed passes through
        out = st.apply(b, KPS, 2, track_id=7)
        alpha = st._freq.alpha
        assert alpha == pytest.approx(max(0.15, _alpha(1, st.base_cutoff)))
        la, _ = _band(a / 255.0)
        lb, hb = _band(b / 255.0)
        want = np.clip((1 - alpha) * la + alpha * lb + hb, 0, 1) * 255
        assert np.abs(out.astype(np.float32) - want).max() <= 1.0
        # the texture is the CURRENT frame's: high band of out ~ high band of b, not a blend with a
        _, h_out = _band(out)
        _, h_b = _band(b)
        _, h_scalar = _band(np.clip(alpha * b.astype(np.float32) + (1 - alpha) * a.astype(np.float32), 0, 255))
        assert np.abs(h_out - h_b).mean() < 0.5 * np.abs(h_scalar - h_b).mean()
        assert st.release_stats['freq_split'] == 1
        assert 'frequency split' in st.summary_line()

    def test_wobble_backoff_maps_the_scalar_alpha_exactly(self):
        st = self._stab(True)
        fs = st._freq
        for a in (fs.alpha, 0.7, 0.95, 1.0):
            w = min(max((1 - a) / (1 - fs.alpha), 0.0), 1.0)
            assert fs._eff_alpha(w) == pytest.approx(a)

    def test_motion_backoff_lags_exactly_like_the_scalar_path(self):
        # a head move raises the scalar alpha (0.91 here); the split path must carry the same
        # lag in its low band -- the backoff signal arrives intact through wobble_backoff
        a, b = _crop(1, 90.0), _crop(2, 200.0)
        outs = []
        for freq in (False, True):
            st = self._stab(freq)
            st.apply(a, KPS, 1, track_id=3)
            outs.append(st.apply(b, KPS + 25.0, 2, track_id=3))
        lo_scalar, _ = _band(outs[0])
        lo_split, _ = _band(outs[1])
        assert np.abs(lo_scalar - lo_split).max() <= 1.0
        assert 5.0 < float((b.astype(np.float32) - outs[1]).mean()) < 15.0      # 0.09 x 110 levels of lag

    def test_release_map_reaches_the_low_band(self):
        fs = umr.FrequencySplitEnhancerStabiliser(alpha=0.3)
        x0 = np.full((64, 64, 3), 0.2, np.float32)
        x1 = np.full((64, 64, 3), 0.8, np.float32)
        fs.update_numpy(x0, 'k')
        m = np.zeros((64, 64, 1), np.float32)
        m[:, 32:] = 1.0                                          # right half released
        out = fs.update_numpy(x1, 'k', alpha_map=m)
        assert out[:, :20].mean() == pytest.approx(0.2 + 0.3 * 0.6, abs=1e-3)   # scalar EMA
        assert out[:, 44:].mean() == pytest.approx(0.8, abs=1e-3)              # took the current frame

    def test_reset_and_prune_drop_low_band_state(self):
        st = self._stab(True)
        st.apply(_crop(1), KPS, 1, track_id=1)
        st.apply(_crop(2), KPS, 2, track_id=1)
        assert len(st._freq._ema_low) == 1
        st.apply(_crop(3), KPS + 200, 20, track_id=2)            # t jump > max_missing: track 1 pruned
        st.apply(_crop(4), KPS + 200, 21, track_id=2)
        assert [k[0] for k in st._freq._ema_low] == [2]
        st.reset()
        assert len(st._freq._ema_low) == 0 and st.tracks == []

    def test_mask_stabiliser_never_gets_the_split(self):
        assert MaskStabilizer(strength=0.5)._freq is None

    def test_warmup_is_unchanged(self):
        assert self._stab(True).warmup_frames(0.01) == self._stab(False).warmup_frames(0.01)


class TestFreqSplitSwitch:
    def _on(self, monkeypatch, processors, env=None, glob=None):
        from roop import ProcessMgr as PM
        import roop.globals as G
        if env is None:
            monkeypatch.delenv('ROOP_ENHANCER_FREQ_SPLIT', raising=False)
        else:
            monkeypatch.setenv('ROOP_ENHANCER_FREQ_SPLIT', env)
        monkeypatch.setattr(G, 'enhancer_freq_split', glob, raising=False)
        return PM._enhancer_freq_split_enabled(types.SimpleNamespace(processors=processors))

    def test_default_is_off_even_with_ultramax(self, monkeypatch):
        """Stage 5: the split passed UltraMax's pore boil through (gate flicker 0.145 vs 0.119 without)."""
        pytest.importorskip('torch')
        assert self._on(monkeypatch, {'faceswap': {}, 'ultramax': {}}) is False
        assert self._on(monkeypatch, {'faceswap': {}, 'gpen_256_pro': {}}) is False

    def test_global_and_env_override(self, monkeypatch):
        pytest.importorskip('torch')
        assert self._on(monkeypatch, {'gpen': {}}, glob=True) is True
        assert self._on(monkeypatch, {'ultramax': {}}, glob=False) is False
        assert self._on(monkeypatch, {'ultramax': {}}, env='0', glob=True) is False
        assert self._on(monkeypatch, {'gpen': {}}, env='1') is True


# ── scene cut / teardown hook ────────────────────────────────────────────────
class TestSceneCutReset:
    def test_flush_resets_shared_and_thread_stabiliser(self):
        from roop.scene_detector import flush_pipeline_temporal_buffers
        shared = EnhancerStabilizer(strength=0.5, freq_split=True)
        mine = EnhancerStabilizer(strength=0.5, freq_split=True)
        for st in (shared, mine):
            st.apply(_crop(1), KPS, 1, track_id=1)
            st.apply(_crop(2), KPS, 2, track_id=1)
            assert st.tracks and st._freq._ema_low
        mgr = types.SimpleNamespace(enh_stabilizer=shared, _cur_enh_stab=lambda: mine)
        flushed = flush_pipeline_temporal_buffers(mgr)
        assert flushed['enhancer_stabilizer'] is True
        for st in (shared, mine):
            assert st.tracks == [] and len(st._freq._ema_low) == 0
        # the first frame after the cut is passed through, not blended with the old shot
        new = _crop(9, 60.0)
        assert shared.apply(new, KPS, 3, track_id=1) is new

    def test_flush_without_stabiliser(self):
        from roop.scene_detector import flush_pipeline_temporal_buffers
        flushed = flush_pipeline_temporal_buffers(types.SimpleNamespace(enh_stabilizer=None))
        assert flushed['enhancer_stabilizer'] is False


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

    def test_face_matte_fill_is_linear_light(self, monkeypatch):
        from roop import face_matte
        h = w = 16
        crop = np.full((h, w, 3), 200, np.uint8)                 # bright skin
        bg = np.full((h, w, 3), 20, np.uint8)                    # shadow
        a = np.full((h, w), 0.5, np.float32)
        a[:4] = 0.0
        a[4:8] = 1.0
        fm = face_matte.FaceMatte(fill_alpha=a, fill_img=bg)
        monkeypatch.delenv('ROOP_LINEAR_BLEND', raising=False)
        lin = fm.fill(crop)
        monkeypatch.setenv('ROOP_LINEAR_BLEND', '0')
        srgb = fm.fill(crop)
        assert int(srgb[10, 0, 0]) == 110                         # code-value mix: the dark seam
        assert int(lin[10, 0, 0]) > 140                           # linear light: no dark band
        assert np.array_equal(lin[:4], crop[:4]) and np.array_equal(lin[4:8], bg[4:8])
