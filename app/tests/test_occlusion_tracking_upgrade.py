"""CPU-only contracts for overlap-aware detection and temporal tracking."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.association_cost import (mahalanobis_bbox, multicue_cost,
                                   prototype_update_allowed)
from roop.nms import nms_keep, soft_nms_keep
from roop.face_analyser import FaceTracker
from roop.face_util import annotate_landmark_visibility
from roop.flow_coast import FlowResult
import roop.globals
import roop.procmgr_tracking as pt
import roop.procmgr_runtime as runtime
from roop.procmgr_tracking import TrackingMixin


def _box(x, score=0.9, size=100.0):
    return [x, 0.0, x + size, size, score]


def test_soft_nms_preserves_overlapping_people_and_collapses_exact_duplicates():
    overlap = [_box(0, 0.95), _box(25, 0.9)]
    assert len(soft_nms_keep(overlap, 0.4)) == 2
    assert len(soft_nms_keep([_box(0, 0.9), _box(0, 0.8)], 0.4)) == 1


def test_soft_nms_off_keeps_the_legacy_hard_nms_answer(monkeypatch):
    monkeypatch.setattr(roop.globals, 'occlusion_soft_nms', False, raising=False)
    from roop.yoloface import _nms
    boxes = np.asarray([_box(0)[:4], _box(20)[:4]], dtype=np.float32)
    scores = np.asarray([0.95, 0.9], dtype=np.float32)
    assert _nms(boxes, scores, 0.4) == nms_keep(
        np.column_stack((boxes, scores)), 0.4, soft_nms=False)
    assert len(_nms(boxes, scores, 0.4)) == 1


def test_multicue_cost_uses_appearance_mahalanobis_and_giou_safely():
    prior = np.asarray((0.0, 0.0, 100.0, 100.0))
    near = np.asarray((5.0, 0.0, 105.0, 100.0))
    far = np.asarray((30.0, 0.0, 130.0, 100.0))
    near_motion = mahalanobis_bbox(near, prior)
    far_motion = mahalanobis_bbox(far, prior)
    assert np.isfinite(near_motion) and far_motion > near_motion
    right = multicue_cost(near, prior, 0.1, near_motion)
    wrong = multicue_cost(near, prior, 1.4, near_motion)
    assert np.isfinite(right) and right < wrong
    assert multicue_cost(near, prior, np.nan, far_motion) is not None
    assert np.isfinite(multicue_cost(near, prior, None, None))
    assert mahalanobis_bbox((0, 0, np.nan, 1), prior) is None


def test_flow_gap_default_and_explicit_environment_overrides(monkeypatch):
    monkeypatch.setattr(roop.globals, 'occlusion_gap_bridge_max', 45, raising=False)
    monkeypatch.delenv('ROOP_FLOW_MAX_GAP', raising=False)
    monkeypatch.delenv('ROOP_TEMPORAL_GAP', raising=False)
    assert runtime._configured_flow_gap() == 45
    monkeypatch.setenv('ROOP_TEMPORAL_GAP', '10')
    assert runtime._configured_flow_gap() == 10
    monkeypatch.setenv('ROOP_FLOW_MAX_GAP', '12')
    assert runtime._configured_flow_gap() == 12


def test_hungarian_tracker_keeps_ids_through_crossing_boxes():
    tracker = FaceTracker(max_age=30)
    ea, eb = np.eye(2, dtype=np.float32)
    ids = None
    for frame in range(9):
        faces = []
        for label, x, emb in (('a', 20 + 10 * frame, ea),
                              ('b', 100 - 10 * frame, eb)):
            faces.append({'label': label,
                          'bbox': np.asarray((x - 12, 64, x + 12, 96), np.float32),
                          'embedding': emb.copy()})
        faces.sort(key=lambda face: face['bbox'][0])
        tracker.update(faces, frame_index=frame)
        current = {face['label']: face['_track_id'] for face in faces}
        ids = current if ids is None else ids
        assert current == ids
        costs = tracker.association_cost_matrix(faces)
        assert np.isfinite(costs[np.isfinite(costs)]).all()


def test_prototype_update_freezes_on_occlusion_and_pairwise_overlap():
    face = {'bbox': np.asarray((0, 0, 100, 100)), 'occlusion_ratio': 0.16}
    assert not prototype_update_allowed(face)
    face['occlusion_ratio'] = 0.0
    other = {'bbox': np.asarray((40, 0, 140, 100))}
    assert not prototype_update_allowed(face, [face, other])
    assert prototype_update_allowed(face, [face, {'bbox': np.asarray((120, 0, 220, 100))}])


class _Face(dict):
    def __getattr__(self, name):
        return self.get(name)

    def __setattr__(self, name, value):
        self[name] = value


class _Options:
    stabilize_face = False
    stabilize_method = 'one_euro'
    stabilize_min_cutoff = 0.05
    stabilize_beta = 0.02


class _Mgr(TrackingMixin):
    def __init__(self):
        self.options = _Options()
        self.input_face_datas = []
        self._track_pose_source_map = {}


def _face(x):
    kps = np.asarray([[x - 30, 180], [x + 30, 180], [x, 200],
                      [x - 24, 225], [x + 24, 225]], dtype=np.float32)
    dense = np.tile(np.asarray([[x, 200]], dtype=np.float32), (106, 1))
    return _Face(bbox=np.asarray((x - 60, 140, x + 60, 260), np.float32),
                 kps=kps, landmark_2d_106=dense, embedding=np.eye(1, 4, 0, dtype=np.float32)[0],
                 det_score=0.9)


def _flow(x):
    face = _face(x)
    return FlowResult(True, face['landmark_2d_106'].copy(), face['kps'].copy(),
                      face['bbox'].copy(), np.eye(2, 3, dtype=np.float32),
                      20, 18, 0.9, 0.1, 'ok')


def _long_track():
    obs = {frame: _face(200.0) for frame in (0, 1, 2, 3, 34, 35, 36)}
    flow = {frame: _flow(200.0) for frame in range(4, 35)}
    return {'id': 1, 'obs': obs, 'emb_mean': obs[0]['embedding'],
            'emb_n': len(obs), 'flow': flow}


def test_thirty_frame_gap_is_bidirectionally_bridged_and_cut_is_not(monkeypatch):
    monkeypatch.setattr(pt, '_FLOW_COAST', True)
    monkeypatch.setattr(roop.globals, 'occlusion_gap_bridge_max', 45, raising=False)
    monkeypatch.delenv('ROOP_FLOW_MAX_GAP', raising=False)
    monkeypatch.delenv('ROOP_TEMPORAL_GAP', raising=False)
    manager = _Mgr()
    track = _long_track()
    filled = manager._build_temporal_faces([track], 45)
    assert all(filled[frame][0].get('_flow_bridged') for frame in range(4, 34))
    assert manager._flow_bridged == 30
    centres = [float(np.asarray(filled[frame][0]['bbox']).reshape(2, 2).mean())
               for frame in range(3, 35)]
    assert np.max(np.abs(np.diff(centres))) < 1.0

    manager = _Mgr()
    manager._shot_boundaries = {15}
    cut_filled = manager._build_temporal_faces([_long_track()], 45)
    assert not any(frame in cut_filled for frame in range(15, 34))
    assert not any(face.get('_flow_bridged') for faces in cut_filled.values() for face in faces)


def test_landmark_visibility_reduces_occluded_and_kinematic_outlier_points():
    face = _face(100.0)
    occluder = _Face(bbox=np.asarray((70, 150, 130, 240), np.float32),
                     kps=np.asarray([[80, 180], [120, 180], [100, 200],
                                     [80, 225], [120, 225]], np.float32),
                     det_score=0.95)
    annotate_landmark_visibility([face, occluder])
    vis = occluder['landmark_visibility']                       # the smaller box is the one behind
    assert vis.dtype == np.float32 and vis.shape == (5,)
    assert np.all((0.0 <= vis) & (vis <= 1.0))
    assert np.any(vis < 1.0) and occluder['occlusion_ratio'] > 0.15
    assert np.all(face['landmark_visibility'] == 1.0)

    turned = _face(500.0)                                       # a lone turned face is not a covered one
    turned['kps'] = turned['kps'] + np.float32([[0, 0], [0, 0], [40, 0], [0, 0], [0, 0]])
    annotate_landmark_visibility([turned])
    assert turned['landmark_visibility'].min() < 1.0 and turned['occlusion_ratio'] == 0.0

    isolated = _face(300.0)
    predicted = isolated['kps'].copy()
    predicted[2, 0] -= 80.0
    annotate_landmark_visibility([isolated], predicted_kps={0: predicted})
    assert isolated['landmark_visibility'][2] < 1.0



def test_twenty_jittered_anchors_of_one_face_leave_one_box():
    rng = np.random.default_rng(7)
    dets = []
    for _ in range(20):
        dx, dy, dw = rng.uniform(-8, 8, 3)
        dets.append([100 + dx, 100 + dy, 200 + dx + dw, 200 + dy + dw, rng.uniform(0.6, 0.95)])
    assert len(soft_nms_keep(dets, 0.2, offset=1.0)) == 1


def test_overlapping_faces_are_still_told_apart_by_appearance():
    """Two touching people trade places in one frame: position alone would hand each the other's track."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))     # test_track_lock imports by bare name
    from test_track_lock import scan, seen_face
    a, b = np.eye(2, 512, dtype=np.float32)
    frames = [[seen_face(a, x=300.0), seen_face(b, x=370.0)] for _ in range(4)]
    frames += [[seen_face(a, x=370.0), seen_face(b, x=300.0)] for _ in range(3)]
    assert not prototype_update_allowed(frames[0][0], frames[0])             # they do overlap
    tracks = scan(frames)
    assert len(tracks) == 2
    for track in tracks:
        seen = {int(np.argmax(face['embedding'])) for face in track['obs'].values()}
        assert len(seen) == 1 and len(track['obs']) == 7


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
