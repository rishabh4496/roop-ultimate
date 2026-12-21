"""Pose labels come from the detector, never a default 'Front'."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)
os.environ.setdefault("ROOP_SKIP_STARTUP", "1")

import source_gallery  # noqa: E402


def test_pose_label_uses_the_detector_yaw():
    assert source_gallery.face_pose_label({"pose": np.array([0.0, -30.0, 0.0])}) == "left"
    assert source_gallery.face_pose_label({"pose": [0.0, 2.0, 0.0]}) == "frontal"
    assert source_gallery.face_pose_label(SimpleNamespace(pose=np.array([0.0, 60.0, 0.0]))) != "frontal"


@pytest.mark.parametrize("face", [{}, {"pose": None}, {"pose": [1.0]}, SimpleNamespace(pose=None),
                                  {"pose": [0.0, float("nan"), 0.0]}])
def test_missing_or_unmeasured_pose_is_unknown_not_front(face):
    assert source_gallery.face_pose_label(face) == "unknown"


def test_source_dto_reports_observed_poses(tmp_path, monkeypatch):
    path = os.path.abspath(str(tmp_path / "ana.jpg"))
    faces = [{"pose": [0.0, -30.0, 0.0]}, {}]
    fs = SimpleNamespace(faces=faces, _source_path=path)
    monkeypatch.setattr(source_gallery.roop_globals, "INPUT_FACESETS", [fs], raising=False)
    info = source_gallery._get_source_faces_info()[0]
    assert info["poses"] == ["left", "unknown"]
    assert fs._source_id == info["id"]  # internal and reported ids agree


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
