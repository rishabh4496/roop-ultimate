"""Synthetic collision coverage for persistent Kalman/Hungarian face tracks."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.face_analyser import FaceTracker
from roop.tracker import MOTION_GATE_CHI2_99, MOTION_GATE_DOF


def _face(label, centre_x, embedding):
    """A detector-like mapping; detections are deliberately x-sorted each frame."""
    width, height = 24.0, 32.0
    return {
        'label': label,
        'bbox': np.asarray((centre_x - width / 2, 80.0 - height / 2,
                            centre_x + width / 2, 80.0 + height / 2), dtype=np.float32),
        'embedding': np.asarray(embedding, dtype=np.float32),
    }


def _primed_tracker(max_cost=0.65):
    tracker = FaceTracker(max_age=30, max_cost=max_cost)
    embedding = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    initial = [_face('left', 40.0, embedding), _face('right', 120.0, embedding)]
    tracker.update(initial, frame_index=0)
    return tracker, [face['_track_id'] for face in initial], embedding


def test_crossing_faces_keep_their_original_track_ids():
    """Two people occupy the same box at frame five without exchanging IDs."""
    tracker = FaceTracker(max_age=30)
    identity_a = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    identity_b = np.asarray((0.0, 1.0, 0.0, 0.0), dtype=np.float32)
    stable_ids = {}

    for frame_index in range(10):
        # A travels left-to-right and B right-to-left.  At frame 5 their boxes
        # coincide exactly, so a position-only greedy sort is ambiguous.
        detections = [
            _face('A', 20.0 + 10.0 * frame_index, identity_a),
            _face('B', 120.0 - 10.0 * frame_index, identity_b),
        ]
        detections.sort(key=lambda face: float(face['bbox'][0]))
        tracked = tracker.update(detections, frame_index=frame_index)

        ids = {face['label']: face['_track_id'] for face in tracked}
        if not stable_ids:
            stable_ids = ids
        assert ids == stable_ids

        if frame_index == 5:
            costs = tracker.association_cost_matrix(tracked)
            assert costs.shape == (2, 2)
            assert costs[0, 0] != costs[0, 1]
        for track in tracker.tracks.values():
            assert np.isfinite(track.covariance).all()
            np.testing.assert_allclose(track.covariance, track.covariance.T,
                                       rtol=0.0, atol=1e-6)

    assert len(tracker.tracks) == 2
    assert all(track.state.shape == (8,) for track in tracker.tracks.values())


def test_non_spd_innovation_retires_stale_track_and_starts_new_identity():
    tracker = FaceTracker(max_age=30)
    embedding = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    first = _face('A', 40.0, embedding)
    tracker.update([first], frame_index=0)
    stale_id = first['_track_id']
    tracker.tracks[stale_id].covariance = -10.0 * np.eye(8, dtype=np.float32)

    second = _face('A', 42.0, embedding)
    returned = tracker.update([second], frame_index=1)

    assert len(returned) == 1 and returned[0] is second
    assert second['_track_id'] != stale_id
    assert stale_id not in tracker.tracks
    assert second['_track_id'] in tracker.tracks
    assert tracker.stats['retired'] == 1
    assert np.isfinite(tracker.tracks[second['_track_id']].covariance).all()
    np.testing.assert_allclose(
        tracker.tracks[second['_track_id']].covariance,
        tracker.tracks[second['_track_id']].covariance.T,
        rtol=0.0, atol=1e-6)


def test_kalman_innovation_gate_accepts_in_distribution_detection():
    tracker, track_ids, embedding = _primed_tracker()
    track = tracker.tracks[track_ids[0]]
    detection = _face('near', 42.0, embedding)
    measurement = tracker.bbox_to_measurement(detection['bbox'])

    nis = tracker._motion_innovation_squared(track, measurement)
    costs = tracker.association_cost_matrix([detection])

    assert MOTION_GATE_DOF == 4
    assert 0.0 <= nis < MOTION_GATE_CHI2_99
    assert np.isfinite(costs[0, 0])


def test_kalman_innovation_gate_leaves_extreme_motion_unmatched():
    tracker, track_ids, embedding = _primed_tracker()
    detection = _face('far', 600.0, embedding)

    assert np.isinf(tracker.association_cost_matrix([detection])[0, 0])
    returned = tracker.update([detection], frame_index=1)

    assert len(returned) == 1 and returned[0] is detection
    assert detection['_track_id'] not in track_ids


def test_missing_identity_embedding_does_not_create_a_track_match():
    tracker, track_ids, _embedding_value = _primed_tracker()
    detection = _face('no-identity', 40.0, (1.0, 0.0, 0.0, 0.0))
    del detection['embedding']

    assert np.isinf(tracker.association_cost_matrix([detection])[0, 0])
    tracker.update([detection], frame_index=1)

    assert detection['_track_id'] not in track_ids


def test_global_assignment_rejects_bad_edge_and_keeps_two_valid_pairs():
    tracker, track_ids, embedding = _primed_tracker()
    detections = [_face('left-next', 40.0, embedding),
                  _face('right-next', 120.0, embedding)]
    # Forced assignment prefers the diagonal total (.67), then drops its bad
    # edge. Explicit unmatched choices remove that edge before solving, so the
    # two valid cross pairs (.4 + .4) remain feasible.
    costs = np.asarray(((0.01, 0.40), (0.40, 0.66)), dtype=np.float32)
    with patch.object(tracker, 'association_cost_matrix', return_value=costs):
        returned = tracker.update(detections, frame_index=1)

    assert len(returned) == 2
    assert returned[0] is detections[0] and returned[1] is detections[1]
    assert detections[0]['_track_id'] == track_ids[1]
    assert detections[1]['_track_id'] == track_ids[0]


def test_invalid_and_over_threshold_edges_leave_detections_unmatched():
    tracker, old_track_ids, embedding = _primed_tracker()
    detections = [_face('next-a', 40.0, embedding), _face('next-b', 120.0, embedding)]
    costs = np.asarray(((np.nan, 0.66), (np.inf, -0.01)), dtype=np.float32)
    with patch.object(tracker, 'association_cost_matrix', return_value=costs):
        returned = tracker.update(detections, frame_index=1)

    assert len(returned) == 2
    assert returned[0] is detections[0] and returned[1] is detections[1]
    assert all(face['_track_id'] not in old_track_ids for face in detections)
    assert len(set(face['_track_id'] for face in detections)) == 2


def test_assignment_accepts_match_at_max_cost_boundary():
    tracker, track_ids, embedding = _primed_tracker(max_cost=0.65)
    detection = _face('boundary', 40.0, embedding)
    costs = np.asarray(((0.65,), (np.inf,)), dtype=np.float32)
    with patch.object(tracker, 'association_cost_matrix', return_value=costs):
        returned = tracker.update([detection], frame_index=1)

    assert len(returned) == 1 and returned[0] is detection
    assert detection['_track_id'] == track_ids[0]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`.

    Without this, `unittest` collects nothing here and reports OK; see
    tests/unittest_shim.py. pytest never calls load_tests, so it is unaffected.
    """
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())


def test_cut_flush_forgets_the_shot_but_never_reuses_a_track_id():
    from roop.scene_detector import flush_pipeline_temporal_buffers

    tracker, ids, embedding = _primed_tracker()
    tracker.stats['coasted'] = 5

    class Manager:
        def _dispatch_tracker(self):
            return tracker, True

    assert flush_pipeline_temporal_buffers(Manager())['face_tracker'] is True
    assert not tracker.tracks
    assert tracker.stats['coasted'] == 5        # run tallies survive a cut
    returned = tracker.update([_face('left', 40.0, embedding)], frame_index=1)
    assert returned[0]['_track_id'] not in ids


def test_a_backwards_seek_forgets_tracks_and_a_rerun_of_one_frame_does_not():
    tracker, ids, embedding = _primed_tracker()
    tracker.update([_face('left', 40.0, embedding)], frame_index=50)

    rerun = tracker.update([_face('left', 40.0, embedding)], frame_index=50)
    assert rerun[0]['_track_id'] == ids[0]
    sought = tracker.update([_face('left', 40.0, embedding)], frame_index=3)
    assert sought[0]['_track_id'] not in ids
    assert tracker.coast(3) == []
