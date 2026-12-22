"""Still frames (frame_idx=None) must swap: previews, image batches and retry_rotated.

swap_faces is run for real; only detection and the per-face paint are replaced.
"""
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import roop.ProcessMgr as procmgr                                   # noqa: E402
from roop.ProcessMgr import ProcessMgr                              # noqa: E402
from roop.face_util import rotate_anticlockwise, rotate_clockwise   # noqa: E402
from roop.track_permission import get_track_permission              # noqa: E402


class _Face(dict):
    """A detected face: a mapping (what the permission stamp expects) with a bbox."""

    def __init__(self, bbox):
        super().__init__()
        self.bbox = bbox


def _upright():
    return _Face((2, 2, 6, 6))


def _sideways():
    return _Face((1, 2, 11, 4))   # wide box: a face lying on its side


def _manager(monkeypatch, swap_mode, detect):
    m = object.__new__(ProcessMgr)
    m._tls = threading.local()
    m._dispatch_epoch = 1
    m._temporal_mode = False
    m._temporal_faces = None
    m._stab_active = False
    m._parallel_stab = False
    m.kps_stabilizer = m.enh_stabilizer = m.mask_stabilizer = None
    m.options = SimpleNamespace(swap_mode=swap_mode, selected_index=0)
    m.input_face_datas = [SimpleNamespace(faces=[object()])]
    m.target_face_datas = []
    m.face_masks = {}
    monkeypatch.setattr(procmgr, "get_all_faces", lambda frame, *a, **k: detect(frame))
    monkeypatch.setattr(procmgr, "get_first_face",
                        lambda frame, *a, **k: next(iter(detect(frame)), None))
    return m


def _paint(m):
    """Stand-in for process_face: records the call and paints one pixel of the frame it is given."""
    m.calls = []

    def fake(face_index, target_face, frame, plate=None, region=None):
        m.calls.append(face_index)
        out = frame.copy()
        out[0, 0] = 200
        return out

    m.process_face = fake


@pytest.mark.parametrize("swap_mode", ["all", "first"])
def test_still_frame_swap_reaches_process_face_and_returns_its_paint(monkeypatch, swap_mode):
    frame = np.zeros((8, 8, 3), np.uint8)
    m = _manager(monkeypatch, swap_mode, lambda f: [_upright()])
    _paint(m)

    found, out = m.swap_faces(frame, frame_idx=None)

    assert found == 1
    assert m.calls == [0]
    assert np.array_equal(out[0, 0], [200, 200, 200])


def test_retry_rotated_swaps_a_sideways_face_and_turns_the_paint_back_upright(monkeypatch):
    frame = np.zeros((6, 12, 3), np.uint8)
    # Only the turned frame shows the face upright; the original shows it on its side.
    m = _manager(monkeypatch, "all",
                 lambda f: [_upright() if f.shape[:2] == (12, 6) else _sideways()])
    _paint(m)
    m.swap_faces(frame)   # detection of the sideways face, read by retry_rotated

    out = m.retry_rotated(frame)

    turned = np.zeros((12, 6, 3), np.uint8)
    turned[0, 0] = 200
    expected = rotate_anticlockwise(turned)
    assert out.shape == frame.shape
    assert np.array_equal(out, expected)


def test_retry_rotated_does_not_advance_the_live_tracker(monkeypatch):
    # Advancing it made the next real frame look like a seek and dropped every track.
    m = _manager(monkeypatch, "all", lambda f: [_upright()])
    _paint(m)
    seen = []
    tracker = SimpleNamespace(update=lambda faces, idx: seen.append(idx) or faces,
                              coast=lambda *a, **k: [])
    m._dispatch_tracker = lambda: (tracker, True)

    m.retry_rotated(np.zeros((6, 12, 3), np.uint8))
    assert seen == []
    m.swap_faces(np.zeros((6, 12, 3), np.uint8), frame_idx=1)
    assert seen == [1]


def test_permission_from_an_earlier_still_call_is_refused_by_a_later_one(monkeypatch):
    frame = np.zeros((8, 8, 3), np.uint8)
    first, second = _upright(), _Face((0, 0, 4, 4))
    faces = [first]
    m = _manager(monkeypatch, "all", lambda f: list(faces))
    _paint(m)
    m.swap_faces(frame)
    assert get_track_permission(first) is not None

    faces[:] = [second]
    m.swap_faces(frame)
    del m.process_face   # the real method, so its permission check is what runs

    assert m.process_face(0, first, frame) is frame


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
