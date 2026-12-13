"""Stage 3 addendum: roop/dense_warp.py, the dense piecewise-affine warp of the swap crop onto target geometry."""
import os
import sys

import cv2
import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

pytest.importorskip("scipy")
from roop import dense_warp as dw  # noqa: E402


def _lm68(cx=128.0, cy=135.0, sx=1.0, mouth_gap=4.0):
    """A plausible 68-point layout in a 256 crop (jaw arc, brows, nose, eyes, mouth)."""
    th = np.linspace(np.pi * 0.05, np.pi * 0.95, 17)
    jaw = np.stack([cx - 80 * sx * np.cos(th), cy - 10 + 85 * np.sin(th)], 1)
    brows = np.stack([np.r_[np.linspace(cx - 65, cx - 15, 5), np.linspace(cx + 15, cx + 65, 5)] * 1.0,
                      np.full(10, cy - 50)], 1)
    nose = np.r_[np.stack([np.full(4, cx), np.linspace(cy - 35, cy + 5, 4)], 1),
                 np.stack([np.linspace(cx - 16, cx + 16, 5), np.full(5, cy + 12)], 1)]
    eye = lambda ex: np.stack([ex + 18 * np.cos(np.linspace(0, 2 * np.pi, 6, endpoint=False)),  # noqa: E731
                               cy - 30 + 7 * np.sin(np.linspace(0, 2 * np.pi, 6, endpoint=False))], 1)
    eyes = np.r_[eye(cx - 40), eye(cx + 40)]
    mo = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    outer = np.stack([cx + 32 * np.cos(mo), cy + 45 + (10 + mouth_gap / 2) * np.sin(mo)], 1)
    mi = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    inner = np.stack([cx + 20 * np.cos(mi), cy + 45 + (mouth_gap / 2) * np.sin(mi)], 1)
    lm = np.r_[jaw, brows, nose, eyes, outer, inner]
    assert lm.shape == (68, 2)
    return lm


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8), (256, 256), interpolation=cv2.INTER_CUBIC)
    return img


def test_no_shift_is_a_no_op():
    lm = _lm68()
    img = _texture()
    r = dw.dense_piecewise_warp(img, lm, lm, force=True)
    assert not r.applied and r.reason == "small_residual"
    assert r.image is img


def test_gate_reads_yaw_and_open_mouth():
    assert dw.gate(_lm68(), 50.0) == (True, "yaw")
    assert dw.gate(_lm68(), -70.0) == (True, "yaw")
    assert dw.gate(_lm68(), 20.0)[0] is False
    assert dw.gate(_lm68(), 85.0)[0] is False
    assert dw.mouth_open_ratio(_lm68(mouth_gap=30)) > dw.MOUTH_OPEN
    assert dw.gate(_lm68(mouth_gap=30), 0.0) == (True, "mouth_open")
    r = dw.dense_piecewise_warp(_texture(), _lm68(), _lm68(sx=1.1), yaw_deg=10.0)
    assert not r.applied and r.reason == "gated"


def test_a_feature_moves_to_the_target_and_the_border_does_not():
    """Paint a dot at the swap's mouth-corner landmark; after the warp it must be at the target's."""
    s = _lm68()
    t = s.copy()
    t[48] += (6.0, 3.0)                                   # corners outward: a wider mouth
    t[54] += (-6.0, 3.0)
    t[0:17, 0] = 128 + (t[0:17, 0] - 128) * 1.06          # wider jaw
    img = np.full((256, 256, 3), 128, np.uint8)
    for p in (s[48], s[54]):
        cv2.circle(img, tuple(int(round(v)) for v in p), 2, (255, 255, 255), -1)
    r = dw.dense_piecewise_warp(img, s, t, force=True)
    assert r.applied, r.reason
    for k in (48, 54):
        x, y = np.round(t[k]).astype(int)
        assert r.image[y, x].min() > 200, k                 # the dot arrived
        x0, y0 = np.round(s[k]).astype(int)
        if np.hypot(*(t[k] - s[k])) > 4:
            assert r.image[y0, x0].max() < 200, k           # and left
    # crop border is anchored: first/last rows and columns unchanged
    np.testing.assert_array_equal(r.image[0], img[0])
    np.testing.assert_array_equal(r.image[:, 0], img[:, 0])


def test_contour_morph_zero_leaves_the_jaw_alone():
    s = _lm68()
    t = s.copy()
    t[0:17, 0] = 128 + (t[0:17, 0] - 128) * 1.08
    r = dw.dense_piecewise_warp(_texture(), s, t, force=True, contour_morph=0.0)
    assert not r.applied and r.reason == "small_residual"
    r = dw.dense_piecewise_warp(_texture(), s, t, force=True, contour_morph=1.0)
    assert r.applied


def test_a_folding_target_is_refused_or_halved_never_folded():
    s = _lm68()
    t = s.copy()
    t[36:42] += (90.0, 0.0)                                 # left eye thrown across the right eye: folds
    r = dw.dense_piecewise_warp(_texture(), s, t, force=True)
    if r.applied:
        assert r.mean_shift_px < np.linalg.norm(t - s, axis=1).mean()
    else:
        assert r.reason == "foldover"


def test_bad_landmarks_are_refused():
    s = _lm68()
    bad = s.copy()
    bad[3] = np.nan
    assert dw.dense_piecewise_warp(_texture(), s, bad, force=True).reason == "bad_landmarks"
    assert dw.dense_piecewise_warp(_texture(), None, s, force=True).reason == "no_landmarks"


def test_setting_readers_env_wins_and_defaults_are_off_and_full_snap():
    class C:
        dense_piecewise_warp = True
        swap_contour_morph = 0.4
    assert dw.enabled_from(None, {}) is False
    assert dw.enabled_from(C(), {}) is True
    assert dw.enabled_from(C(), {dw.ENV: "0"}) is False
    assert dw.contour_morph_from(None, {}) == 1.0
    assert dw.contour_morph_from(C(), {}) == 0.4
    assert dw.contour_morph_from(C(), {dw.ENV_MORPH: "3"}) == 1.0


def test_warp_swap_crop_gates_on_the_target_and_runs_the_net_twice_only_when_it_warps():
    s, t = _lm68(), _lm68()
    t[0:17, 0] = 128 + (t[0:17, 0] - 128) * 1.06

    class Net:
        calls = 0

        def get(self, img, face):
            Net.calls += 1
            face["landmark_3d_68"] = np.c_[(t if img.flags.writeable and img[0, 0, 0] == 7 else s), np.zeros(68)]

    class Tf(dict):
        bbox = np.array([40, 40, 216, 230], np.float32)
        kps = np.array([[90, 105], [166, 105], [128, 140], [100, 180], [156, 180]], np.float32)

    target_crop = np.full((256, 256, 3), 7, np.uint8)
    swap_crop = _texture()
    swap_crop[0, 0, 0] = 9
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    r = dw.warp_swap_crop(swap_crop, target_crop, Tf(), I, Net(), yaw_deg=10.0)
    assert not r.applied and r.reason == "gated" and Net.calls == 1
    r = dw.warp_swap_crop(swap_crop, target_crop, Tf(), I, Net(), yaw_deg=55.0)
    assert r.applied and Net.calls == 3 and r.maps is not None


def test_process_face_site_follows_defrontalize_and_warps_the_net_mask_too():
    src = open(os.path.join(APP, "roop", "ProcessMgr.py"), encoding="utf-8").read()
    i_def = src.index("fake_frame = defrontalize_crop(fake_frame, M_frontal)")
    i_dw = src.index("_dw.warp_swap_crop(fake_frame, aligned_img, target_face, M, _dw_model,")
    i_mask = src.index("elif p.type == 'mask':", i_def)
    assert i_def < i_dw < i_mask
    assert "self._tls.swap_model_mask = cv2.remap(" in src[i_dw:i_mask]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
