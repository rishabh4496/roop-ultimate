"""A broken picture from the swap model is never painted: the original face stays and the review list gets it.

process_face runs for real; only the swap net is replaced.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import roop.globals                                                       # noqa: E402
import roop.ProcessMgr as procmgr                                         # noqa: E402
from roop import face_ledger                                              # noqa: E402
from roop.face_util import Face                                           # noqa: E402
from roop.ProcessMgr import ProcessMgr                                    # noqa: E402
from roop.ProcessOptions import ProcessOptions                            # noqa: E402
from roop.procmgr_runtime import AUDIT_WITHHELD, _audit, _audit_reset     # noqa: E402
from roop.quality_event import QualityStatus                              # noqa: E402

SIZE = 128
KPS = np.array([[104, 110], [152, 110], [128, 138], [108, 162], [148, 162]], np.float32)


class _Net:
    """A one-net swapper whose output is whatever `emit(blob)` returns."""
    type, processorname = 'swap', 'faceswap'
    model_output_size, model_template, embedding_mode = SIZE, 'arcface', 'normed'

    def __init__(self, emit, mask=None, denormalize=False):
        self.emit, self.mask, self.model_denormalize, self.cleared = emit, mask, denormalize, 0

    def Run(self, source, target, blob):
        return self.emit(blob)

    def take_masks(self):
        return None if self.mask is None else [self.mask]

    def set_plate_context(self, *a):
        pass

    def clear_plate_context(self):
        self.cleared += 1


class _TileNet(_Net):
    def RunBatch(self, source, target, blobs):
        return [self.emit(b) for b in blobs]


class _Batcher:
    """The cross-frame batcher's two calls, without its thread."""
    def __init__(self, net):
        self.net = net

    def submit(self, source, target, blob):
        return blob

    def wait(self, blob):
        return self.net.emit(blob)


def _good(blob):
    return np.full((3, SIZE, SIZE), 0.9, np.float32)


def _poison(value):
    def emit(blob):
        out = _good(blob)
        out[1, 60, 60] = value
        return out
    return emit


def _black(value):
    return lambda blob: np.full((3, SIZE, SIZE), value, np.float32)


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(procmgr, 'VERIFY_SWAP', False)
    monkeypatch.setattr(roop.globals, 'oral_cavity_restore', False, raising=False)

    def build(net, subsample=SIZE, steps=1):
        m = ProcessMgr(None)
        m.options = ProcessOptions({}, 0.6, 1.0, 'all', 0, '', None, steps, subsample, False, False)
        m.processors = [net]
        m.input_face_datas = [SimpleNamespace(faces=[Face(embedding=np.ones(512, np.float32), kps=KPS)])]
        m._dispatch_epoch = 1
        m._tls.frame_idx, m._tls.withheld = 5, 0
        # No mask net in this chain, so the visibility half of the permission check is not what is tested.
        m._track_permission_allows_render = lambda *a, **k: True
        return m
    _audit_reset()
    yield build
    _audit_reset()


def _run(m):
    frame = np.random.default_rng(0).integers(60, 120, (256, 256, 3), np.uint8)
    face = Face(bbox=np.array([80, 70, 176, 190], np.float32), kps=KPS.copy(), det_score=0.9)
    m._stamp_track_permission(face, 0, 5)
    before = frame.copy()
    return before, m.process_face(0, face, frame)


def _assert_refused(m, why):
    before, out = _run(m)
    assert np.array_equal(before, out)
    assert m._committed_swaps(1) == 0
    assert m._tls.unpainted_reason == face_ledger.BROKEN_OUTPUT
    assert _audit[f'{AUDIT_WITHHELD}{face_ledger.BROKEN_OUTPUT} ({why})'] == 1


def test_a_valid_output_is_painted(manager):
    m = manager(_Net(_good))
    before, out = _run(m)
    assert not np.array_equal(before, out)
    assert m._committed_swaps(1) == 1


@pytest.mark.parametrize('emit,why', [
    (_poison(np.nan), 'non_finite'), (_poison(np.inf), 'non_finite'), (_black(0.0), 'all_zero'),
    (lambda b: np.ones((3, 64, 64), np.float32), 'shape_mismatch'), (lambda b: None, 'not_array'),
])
def test_a_broken_output_keeps_the_original_face(manager, emit, why):
    net = _Net(emit)
    _assert_refused(manager(net), why)
    assert net.cleared, "the plate context would leak into this thread's next face"


def test_black_is_also_seen_from_a_model_that_answers_from_minus_one_to_one(manager):
    _assert_refused(manager(_Net(_black(-1.0), denormalize=True)), 'black')


def test_a_broken_first_step_is_not_hidden_by_a_good_second_one(manager):
    outputs = iter((_poison(np.nan), _good))
    _assert_refused(manager(_Net(lambda b: next(outputs)(b)), steps=2), 'non_finite')


def test_one_broken_tile_refuses_the_face(manager):
    outputs = iter((_good, _good, _poison(np.nan), _good))
    _assert_refused(manager(_TileNet(lambda b: next(outputs)(b)), subsample=2 * SIZE), 'non_finite')


def test_the_batched_path_is_checked_too(manager):
    net = _TileNet(_poison(np.nan))
    net.RunBatchMulti = None
    m = manager(net)
    m._swap_batcher = _Batcher(net)
    _assert_refused(m, 'non_finite')


def test_the_next_face_is_painted_after_a_refused_one(manager):
    outputs = iter((_poison(np.nan), _good))
    m = manager(_Net(lambda b: next(outputs)(b)))
    _run(m)
    before, out = _run(m)
    assert not np.array_equal(before, out)


def test_a_broken_model_mask_is_left_out_and_the_good_picture_is_painted(manager, monkeypatch):
    monkeypatch.setattr(roop.globals, 'swap_model_mask_strength', 50.0, raising=False)
    mask = np.ones((SIZE, SIZE), np.float32)
    mask[3, 3] = np.nan
    m = manager(_Net(_good, mask))
    before, out = _run(m)
    assert m._tls.swap_model_mask is None
    assert np.array_equal(out, _run(manager(_Net(_good)))[1])


def test_a_refused_face_reaches_the_review_list_and_its_neighbour_is_painted(manager):
    """Through the caller: two faces in one frame, the first answer is broken."""
    outputs = iter((_poison(np.nan), _good))
    m = manager(_Net(lambda b: next(outputs)(b)))
    plate = np.random.default_rng(0).integers(60, 120, (256, 512, 3), np.uint8)
    faces = []
    for dx in (0, 256):
        box = np.array([80 + dx, 70, 176 + dx, 190], np.float32)
        faces.append(Face(bbox=box, kps=KPS + np.float32([dx, 0]), det_score=0.9))
        m._stamp_track_permission(faces[-1], 0, 5)
    out = m._composite_faces([(0, f) for f in faces], plate, plate.copy())
    m._note_faces(faces)

    rows = m._tls.face_rows
    assert sorted(r.reason for r in rows) == sorted(('pixels changed', face_ledger.BROKEN_OUTPUT))
    for row, half in zip(rows, (np.s_[:, :256], np.s_[:, 256:])):
        broken = row.reason == face_ledger.BROKEN_OUTPUT
        assert row.status is (QualityStatus.INVALID_OUTPUT if broken else QualityStatus.APPLIED_UNVERIFIED)
        assert np.array_equal(out[half], plate[half]) is broken
        assert (row.changed == 0.0) is broken


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
