"""Stage 3: far-cheek feather on extreme profiles (roop/profile_feather.py) and its paste_upscale site."""
import os
import sys

import cv2
import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

from roop import profile_feather as pf  # noqa: E402


def _profile_face(nose_dx):
    """A 106-point-ish cloud: an ellipse of 33 contour points plus 73 interior points, kps with the nose
    shifted `nose_dx` pixels off the eye midline (positive = turned to the crop's right)."""
    th = np.linspace(0, 2 * np.pi, 33, endpoint=False)
    contour = np.stack([128 + 60 * np.cos(th), 140 + 80 * np.sin(th)], 1)
    rng = np.random.default_rng(0)
    interior = np.stack([128 + rng.uniform(-40, 40, 73), 140 + rng.uniform(-50, 50, 73)], 1)
    lm = np.concatenate([contour, interior])
    kps = np.array([[100, 110], [156, 110], [128 + nose_dx, 145], [105, 180], [151, 180]], np.float64)
    return lm, kps


def test_yaw_gain_is_zero_to_55_and_full_from_70():
    assert pf.yaw_gain(0) == 0.0 and pf.yaw_gain(55) == 0.0 and pf.yaw_gain(-54.9) == 0.0
    assert pf.yaw_gain(70) == 1.0 and pf.yaw_gain(-85) == 1.0
    assert 0.0 < pf.yaw_gain(62) < 1.0
    assert pf.yaw_gain(float("nan")) == 0.0


def test_weight_is_one_on_the_near_side_and_zero_at_the_far_edge():
    lm, kps = _profile_face(+25)                     # nose points right -> right is the far side
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    w = pf.far_cheek_weight(lm, kps, I, (256, 256), yaw_deg=75)
    assert w is not None and w.dtype == np.float32
    row = 140
    right_edge = int(np.round(lm[:33, 0].max()))
    left_edge = int(np.round(lm[:33, 0].min()))
    assert w[row, right_edge] == pytest.approx(0.0, abs=0.02)      # far silhouette: no swap alpha
    assert np.all(w[row, right_edge + 1:] == 0.0)                 # beyond it: none
    assert np.all(w[row, :left_edge + 5] == 1.0)                   # near side untouched
    assert w[row, 128] == 1.0                                      # face centre untouched
    # monotone ramp inward from the far edge
    ramp = w[row, right_edge - 12:right_edge + 1]
    assert np.all(np.diff(ramp) <= 1e-6)


def test_mirrored_turn_mirrors_the_weight():
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    lm, kps = _profile_face(+25)
    w_r = pf.far_cheek_weight(lm, kps, I, (256, 256), yaw_deg=75)
    lm_m, kps_m = lm.copy(), kps.copy()
    lm_m[:, 0] = 255 - lm_m[:, 0]
    kps_m[:, 0] = 255 - kps_m[:, 0]
    w_l = pf.far_cheek_weight(lm_m, kps_m, I, (256, 256), yaw_deg=-75)
    # within one pixel of hull rasterisation (1 px of a ~14 px ramp is ~0.07-0.1)
    d = np.abs(w_l - w_r[:, ::-1])
    assert d.max() < 0.15 and d.mean() < 0.01


def test_no_weight_below_the_yaw_gate_or_without_a_far_side():
    I = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    lm, kps = _profile_face(+25)
    assert pf.far_cheek_weight(lm, kps, I, (256, 256), yaw_deg=40) is None
    lm, kps = _profile_face(0)
    assert pf.far_cheek_weight(lm, kps, I, (256, 256), yaw_deg=75) is None
    assert pf.far_cheek_weight(None, kps, I, (256, 256), yaw_deg=75) is None


def test_apply_to_canvas_maps_crop_weight_through_IM():
    lm, kps = _profile_face(+25)
    # crop -> frame: scale 2 and offset (300, 200); the canvas sits at (280, 180)
    IM = np.array([[2, 0, 300], [0, 2, 200]], np.float64)
    M = cv2.invertAffineTransform(IM)
    lm_f = lm @ IM[:, :2].T + IM[:, 2]
    kps_f = kps @ IM[:, :2].T + IM[:, 2]
    w = pf.far_cheek_weight(lm_f, kps_f, M, (256, 256), yaw_deg=80)
    matte = np.ones((560, 560), np.float32)
    out = pf.apply_to_canvas(matte, w, IM, (280, 180))
    far_x = int(np.round(lm_f[:33, 0].max())) - 280
    y = int(140 * 2 + 200 - 180)
    assert out[y, far_x + 3] < 0.05
    assert out[y, int(128 * 2 + 300 - 280)] == pytest.approx(1.0)
    assert out[5, 5] == pytest.approx(1.0)                          # outside the crop: weight 1


def test_env_zero_disables():
    assert pf.strength({pf.ENV: "0"}) == 0.0
    assert pf.strength({}) == 1.0


def test_paste_upscale_applies_it_before_extend():
    src = open(os.path.join(APP, "roop", "procmgr_masking.py"), encoding="utf-8").read()
    i = src.index("from roop import profile_feather as _pf")
    j = src.index("# roop.face_matte: the matte above is the TARGET's hull, feathered.")
    assert i < j
    assert "_pf.apply_to_canvas(img_matte, _pf_w, IM, (mox, moy))" in src[i:j]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
