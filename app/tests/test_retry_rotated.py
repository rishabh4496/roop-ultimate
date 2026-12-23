import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.ProcessMgr import ProcessMgr                                 # noqa: E402


def _mgr(matching_call):
    m = ProcessMgr.__new__(ProcessMgr)
    m.calls = []
    m._tls = SimpleNamespace()

    def swap(frame, temp_frame=None, stabilize=False, frame_idx=None):
        m.calls.append(frame.shape[:2])
        assert frame_idx is None
        return (1, frame) if len(m.calls) == matching_call else (0, frame)

    m.swap_faces = swap
    return m


def test_a_face_found_on_either_turn_comes_back_upright():
    frame = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    for matching_call in (1, 2):
        m = _mgr(matching_call)
        assert np.array_equal(m.retry_rotated(frame), frame)
        assert m.calls == [(4, 2)] * matching_call


def test_no_match_on_either_turn_returns_the_original_frame():
    frame = np.zeros((2, 4, 3), np.uint8)
    m = _mgr(0)
    assert m.retry_rotated(frame) is frame
    assert len(m.calls) == 2


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
