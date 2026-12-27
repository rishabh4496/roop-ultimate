"""A model that did not run must say so, and detectors and masks must read their data as the network expects (2026-12-27)."""
import os

import numpy as np
import pytest

pytest.importorskip("cv2")


def test_dmdnet_counts_only_faces_the_network_restored():
    torch = pytest.importorskip("torch")
    from roop.processors import Enhance_DMDNet as mod

    class Face(dict):
        __getattr__ = dict.get

    rng = np.random.default_rng(0)
    face = Face(landmark_2d_106=rng.uniform(100, 400, (106, 2)).astype(np.float32), matrix=np.eye(2, 3))
    crop = np.full((512, 512, 3), 90, np.uint8)
    enhancer = mod.Enhance_DMDNet()
    enhancer.torchdevice = "cpu"

    def fails(**_):
        raise RuntimeError("boom")

    def counted(network):
        enhancer.model_dmdnet = network
        before = mod._LM_MISS["ok"]
        enhancer.Run(None, face, crop)
        return mod._LM_MISS["ok"] - before

    assert counted(lambda **_: (torch.zeros(1, 3, 512, 512), None)) == 1
    assert counted(fails) == 0
    assert counted(lambda **_: (torch.full((1, 3, 512, 512), float("nan")), None)) == 0


def test_fastsam_keeps_both_boxes_that_overlap_less_than_the_limit():
    """Two centred heads, IoU 0.39. Read as x, y, width, height their corners overlap 0.65 and the larger was dropped."""
    from roop.processors import Mask_FastSAM as mod
    boxes = np.array([[512, 512, 200, 200], [512, 512, 320, 320]], np.float32)      # cx, cy, w, h
    preds = np.concatenate([boxes, [[0.9], [0.8]], np.zeros((2, 32))], axis=1).astype(np.float32)
    preds[:, 5] = 1.0
    proto = np.zeros((1, 32, 256, 256), np.float32)
    proto[0, 0] = 10.0
    mask = mod.Mask_FastSAM._decode(None, preds.T[None], proto)
    assert (mask > 0.5).sum() == pytest.approx(320 * 320, rel=0.02)


def test_wav2lip_that_is_not_running_is_in_the_fallback_report(monkeypatch):
    from roop import degrade
    from roop.processors import Lipsync_Wav2Lip as mod

    def refuse(_path):
        raise RuntimeError("not approved")

    monkeypatch.setattr(mod, "_verified_checkpoint_path", refuse)
    degrade.reset()
    mod.Lipsync_Wav2Lip().Initialize({})
    assert [e["site"] for e in degrade.report()] == ["roop/processors/Lipsync_Wav2Lip.py:unavailable"]


def test_a_flat_foreground_map_keeps_the_frame():
    from roop.processors import Frame_Masking as mod

    class Binding:
        def bind_cpu_input(self, *_):
            pass

        def copy_outputs_to_cpu(self):
            return [np.full((1, 1, 1024, 1024), 0.3, np.float32)]

    class Named:
        name = "x"

    class Session:
        def run_with_iobinding(self, _):
            pass

    p = mod.Frame_Masking()
    p.io_binding, p.model_masking, p.model_inputs = Binding(), Session(), [Named()]
    frame = np.full((40, 60, 3), 135, np.uint8)
    assert np.array_equal(p.Run(frame), frame)


def test_interpolation_that_fails_is_shown_as_an_error(monkeypatch):
    import post_swap
    import roop.globals as g

    def refuse(*_):
        raise RuntimeError("model blocked")

    monkeypatch.setattr(g, "processing", False, raising=False)
    monkeypatch.setitem(post_swap._progress, "error", None)
    monkeypatch.setattr(post_swap.util, "is_video", lambda _path: True)
    monkeypatch.setattr(post_swap, "_refuse_hdr", lambda _path: False)
    monkeypatch.setattr(post_swap, "_interp_video_rife", refuse)
    post_swap._run_post_swap_interp(["clip.mp4"], "rife_2x")
    assert "model blocked" in post_swap._progress["error"]


def test_yoloface_is_fed_rgb_from_0_to_1():
    from roop.yoloface import YoloFaceDetector
    seen = []

    class Session:
        def run(self, _names, feed):
            seen.append(feed["x"])
            return [np.zeros((1, 20, 1), np.float32)]

    detector = YoloFaceDetector.__new__(YoloFaceDetector)
    detector.session, detector.input_name, detector.fixed_size = Session(), "x", 640
    frame = np.zeros((640, 640, 3), np.uint8)
    frame[:, :, 2] = 255                                  # a red picture, stored BGR
    detector.detect(frame)
    assert seen[0].shape == (1, 3, 640, 640) and seen[0].dtype == np.float32
    assert seen[0][0, :, 0, 0].tolist() == [1.0, 0.0, 0.0]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
