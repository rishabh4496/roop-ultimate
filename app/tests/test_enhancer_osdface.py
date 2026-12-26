"""OSDFace runs through KEEP's sidecar client: what it sends, and what it returns when the server is away."""
import io
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.processors import Enhance_KEEP as keep  # noqa: E402
from roop.processors.Enhance_OSDFace import Enhance_OSDFace  # noqa: E402


def _enhancer(monkeypatch, reply):
    sent = []

    def urlopen(request, timeout=None):
        sent.append(cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR))
        return io.BytesIO(reply(sent[-1]))
    monkeypatch.setattr(keep.urllib.request, 'urlopen', urlopen)
    enhancer = Enhance_OSDFace()
    enhancer._ready, enhancer._port = True, 1
    return enhancer, sent


def test_a_256_crop_goes_out_at_512_and_comes_back_at_scale_2(monkeypatch):
    enhancer, sent = _enhancer(monkeypatch, lambda img: cv2.imencode('.png', 255 - img)[1].tobytes())
    out, scale = enhancer.Run(None, None, np.full((256, 256, 3), (10, 20, 30), np.uint8))
    assert sent[0].shape == (512, 512, 3) and scale == 2
    assert out.shape == (512, 512, 3) and out[0, 0].tolist() == [245, 235, 225]


def test_a_failed_server_returns_the_very_face_it_was_given(monkeypatch):
    enhancer, _ = _enhancer(monkeypatch, lambda img: b'not a picture')
    face = np.zeros((256, 256, 3), np.uint8)
    out, scale = enhancer.Run(None, None, face)
    assert out is face and scale == 1


def test_the_menu_name_reaches_the_class_and_the_right_folder(monkeypatch, tmp_path, capsys):
    from roop.core import enhancer_plugin
    from roop.ProcessMgr import ProcessMgr
    assert ProcessMgr.plugins[next(iter(enhancer_plugin('OSDFace (sidecar)')))] == 'Enhance_OSDFace'
    monkeypatch.setattr(keep, 'resolve_relative_path', lambda p: str(tmp_path))
    enhancer = Enhance_OSDFace()
    enhancer.Initialize({'devicename': 'cuda'})
    assert not enhancer._ready
    assert 'sidecar_osdface/setup_sidecar.py' in capsys.readouterr().out


def test_a_crop_larger_than_the_model_keeps_its_size(monkeypatch):
    enhancer, _ = _enhancer(monkeypatch, lambda img: cv2.imencode('.png', 255 - img)[1].tobytes())
    out, scale = enhancer.Run(None, None, np.zeros((1024, 1024, 3), np.uint8))
    assert out.shape == (1024, 1024, 3) and scale == 1


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
