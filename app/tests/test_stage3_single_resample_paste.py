"""Stage 3: the swap crop reaches the frame through ONE resample, and the dormant swapper is aligned right."""
import os
import re
import sys

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)


def _textured_face(px, seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.integers(0, 255, (px, px, 3)).astype(np.float32), (0, 0), 1.2)
    yy, xx = np.mgrid[0:px, 0:px] / px
    base += (60 * np.sin(xx * 31) * np.cos(yy * 17))[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def _paste(crop, M, out_px, double):
    if not double:
        return cv2.warpAffine(crop, cv2.invertAffineTransform(M), (out_px, out_px),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    up = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    return cv2.warpAffine(up, cv2.invertAffineTransform(M * 2), (out_px, out_px),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def test_single_resample_is_closer_to_the_plate_than_the_old_double_pass():
    for out_px in (180, 400, 640):
        frame = _textured_face(out_px, out_px)
        M = cv2.getRotationMatrix2D((out_px / 2, out_px / 2), 7.0, 256.0 / out_px)
        M[:, 2] += 128 - out_px / 2
        crop = cv2.warpAffine(frame, M, (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        inner = np.zeros((out_px, out_px), bool)
        cv2.circle(inner.view(np.uint8), (out_px // 2, out_px // 2), int(out_px * 0.33), 1, -1)
        e_single = np.abs(_paste(crop, M, out_px, False).astype(float) - frame)[inner].mean()
        e_double = np.abs(_paste(crop, M, out_px, True).astype(float) - frame)[inner].mean()
        assert e_single < e_double, (out_px, e_single, e_double)


def test_processmgr_no_longer_pre_resizes_the_swap_crop_by_default():
    src = open(os.path.join(APP, "roop", "ProcessMgr.py"), encoding="utf-8").read()
    assert "ROOP_PASTE_SINGLE_RESAMPLE" in src
    # The pre-resize is only reachable with the switch off...
    assert re.search(r"if orig_width != upscale and not _single_resample:\s*\n(\s*#.*\n)*\s*fake_frame = cv2\.resize", src)
    # ...and the no-enhancer paste then uses scale 1.
    assert "scale_factor = 1 if _single_resample else int(upscale / orig_width)" in src


def test_dormant_swapper_fallback_template_is_the_shifted_arcface_128():
    from roop.face_util import swap_template_points
    from roop.processors.frame.face_swapper import ARCFACE_DST_128
    np.testing.assert_allclose(ARCFACE_DST_128, swap_template_points(128, "arcface"), atol=1e-4)
    src = open(os.path.join(APP, "roop", "processors", "frame", "face_swapper.py"), encoding="utf-8").read()
    i = src.index("# 4. Sub-pixel bicubic sampling")
    assert "cv2.INTER_CUBIC" in src[i:i + 400]


def test_real_paste_upscale_scale1_beats_the_old_512_scale2_call():
    """The production MaskingMixin.paste_upscale, called both ways ProcessMgr has called it."""
    import threading
    import types
    from roop.procmgr_masking import MaskingMixin

    class _Stub(MaskingMixin):
        def __init__(self):
            self.options = types.SimpleNamespace(show_face_area_overlay=False, blend_ratio=1.0)
            self._tls = threading.local()

    stub = _Stub()
    out_px, face = 720, 300
    plate = _textured_face(out_px, 9)
    s = 256 * 0.8 / face
    th = np.deg2rad(5.0)
    lin = np.array([[np.cos(th) * s, -np.sin(th) * s], [np.sin(th) * s, np.cos(th) * s]])
    t = np.array([128.0, 128.0]) - lin @ np.array([out_px / 2, out_px / 2])
    M = np.hstack([lin, t[:, None]]).astype(np.float32)
    crop = cv2.warpAffine(plate, M, (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lm = np.stack([out_px / 2 + face * 0.46 * np.cos(a), out_px / 2 + face * 0.55 * np.sin(a)], 1).astype(np.float32)
    offs = [0, 0, 0, 0, 20.0, 10.0]
    blank = np.zeros_like(plate)
    new = stub.paste_upscale(crop, crop, M, blank.copy(), 1, offs, face_landmarks=lm)
    up = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    old = stub.paste_upscale(up, up, M, blank.copy(), 2, offs, face_landmarks=lm)
    inner = np.zeros((out_px, out_px), np.uint8)
    cv2.circle(inner, (out_px // 2, out_px // 2), int(face * 0.3), 1, -1)
    inner = inner.astype(bool)
    e_new = np.abs(new.astype(float) - plate)[inner].mean()
    e_old = np.abs(old.astype(float) - plate)[inner].mean()
    assert e_new < e_old, (e_new, e_old)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
