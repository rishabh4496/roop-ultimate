"""The identity-confidence gate must not blink a bound person's face off frame by frame.

Reported 2026-12-12: "the swapped face flickers on and off when the target face is moving or an
object is interacting". Measured on s1.mp4 (one person, a hand sweeping across a moving face, 206
frames) with the live config (`identity_confidence_threshold: 0.7`, i.e. cosine distance 0.30):
the steady stretches read 0.20-0.29 from the captured face, every blurred / hand-covered / zooming
frame rose to 0.31-0.84, and ALL 27 frames over 0.30 were left unswapped while every frame under it
swapped: runs of 3-9 frames, 12 on/off transitions, on tracks the pre-pass had bound to the person
with means at 0.05-0.30. The gate read only the current frame's embedding.

The rule pinned here: on a face whose track is bound to the person, the bar is cleared by the frame
OR by the track's mean identity. A track whose mean misses the bar is refused exactly as before, and
the rule never removes a swap.

These drive the real `ProcessMgr.swap_faces` identity-lock branch; only the compositor (what gets
pasted) and the source resolver (which faceset a person maps to) are stubbed. No GPU, no detector.
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
for _p in (APP, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

THRESHOLD = 0.7          # the reporting user's identity_confidence_threshold
PERSON = np.array([1.0, 0.0, 0.0, 0.0])


def _at_distance(d):
    """A unit vector at cosine distance `d` from PERSON (drifting along an unused axis)."""
    cos = 1.0 - d
    return np.array([cos, 0.0, float(np.sqrt(max(0.0, 1.0 - cos * cos))), 0.0])


def _face(d_frame, track_id=7):
    from insightface.app.common import Face
    f = Face(bbox=np.array([40.0, 20.0, 88.0, 76.0], np.float32),
             kps=np.array([[55, 40], [73, 40], [64, 50], [57, 62], [71, 62]], np.float32),
             det_score=0.95, embedding=_at_distance(d_frame).astype(np.float32))
    f['_track_id'] = track_id
    return f


def _manager(face, d_track, threshold=THRESHOLD):
    from roop.ProcessMgr import ProcessMgr
    from insightface.app.common import Face
    pm = ProcessMgr(progress=MagicMock())
    pm.options = SimpleNamespace(swap_mode="selected", selected_index=0, face_distance_threshold=0.75,
                                 sources_in_person_order=False)
    pm.identity_confidence_threshold = threshold
    pm._temporal_mode = True
    pm._temporal_faces = {0: [face]}
    pm._temporal_covered = 10
    pm._track_mode = True
    mean = _at_distance(d_track).astype(np.float32)
    centre = np.array([64.0, 48.0], np.float32)
    pm._track_assignments = {0: [(centre, 0, mean)]}
    pm._track_source_map = {7: (0, mean)}
    pm.target_face_datas = [Face(embedding=PERSON.astype(np.float32))]
    pm.target_face_groups = [0]
    pm.selected_target_groups = {0}
    pm.input_face_datas = [SimpleNamespace(faces=[object()])]
    return pm


class _Run:
    """Return the faces handed to the compositor and the audit buckets hit."""

    def __call__(self, pm, frame_idx=0):
        from roop import procmgr_runtime as rt
        pasted = []

        def composite(pending, plate, temp_frame, bystanders=None):
            pasted.extend(pending)
            return temp_frame

        rt._audit_reset()
        frame = np.zeros((96, 128, 3), np.uint8)
        with patch.object(type(pm), "_composite_faces", side_effect=composite, autospec=False), \
                patch.object(type(pm), "_resolve_target_person_source", lambda self, g, r: r):
            pm.swap_faces(frame, frame_idx=frame_idx)
        return pasted, {k: v for k, v in rt._audit.items() if v}


run = _Run()


class AHardFrameOnABoundTrackIsSwapped(unittest.TestCase):

    def test_blurred_frame_carried_by_a_confident_track(self):
        """The reported case: frame at 0.45 (past the 0.30 bar), track mean at 0.05."""
        from roop.procmgr_runtime import AUDIT_CONF_BY_TRACK
        pasted, audit = run(_manager(_face(0.45), d_track=0.05))
        self.assertEqual(len(pasted), 1, audit)
        self.assertEqual(pasted[0][0], 0)
        self.assertEqual(audit.get(AUDIT_CONF_BY_TRACK), 1)
        self.assertNotIn('skipped (below identity confidence threshold)', audit)

    def test_stabilizer_warmup_cannot_change_the_next_replay_of_that_frame(self):
        face = _face(0.1)
        manager = _manager(face, d_track=0.1)
        original_kps = face.kps
        original_bbox = face.bbox
        frame = np.zeros((96, 128, 3), np.uint8)
        seen = []

        def composite(pending, plate, destination, bystanders=None):
            _, target = pending[0]
            seen.append((target.kps, target.bbox))
            # Autorotation replaces both arrays with the rotated detection's
            # mapped geometry. A second block must start from the pre-pass.
            target.kps = target.kps + 6
            target.bbox = target.bbox + 6
            return destination

        with patch.object(type(manager), "_composite_faces", side_effect=composite), \
                patch.object(type(manager), "_resolve_target_person_source", lambda self, g, r: r):
            manager.swap_faces(frame, frame_idx=0)
            manager.swap_faces(frame, frame_idx=0)

        self.assertEqual(len(seen), 2)
        for kps, bbox in seen:
            np.testing.assert_array_equal(kps, original_kps)
            np.testing.assert_array_equal(bbox, original_bbox)
        self.assertIs(face.kps, original_kps)
        self.assertIs(face.bbox, original_bbox)

    def test_the_old_frame_only_gate_refused_it(self):
        """Proves the test discriminates: with the track term off this is the flicker."""
        with patch("roop.ProcessMgr._ID_CONF_TRACK", False):
            pasted, audit = run(_manager(_face(0.45), d_track=0.05))
        self.assertEqual(pasted, [])
        self.assertGreaterEqual(audit.get('skipped (below identity confidence threshold)', 0), 1)


class TheSettingStillProtectsAgainstAWrongTrack(unittest.TestCase):

    def test_track_whose_mean_misses_the_bar_is_refused(self):
        """A bystander-like track (mean 0.45) gets no help from the track term."""
        pasted, audit = run(_manager(_face(0.45), d_track=0.45))
        self.assertEqual(pasted, [])
        self.assertGreaterEqual(audit.get('skipped (below identity confidence threshold)', 0), 1)

    def test_a_clean_frame_needs_no_track(self):
        """Under the bar on its own: swapped, and not counted as carried."""
        from roop.procmgr_runtime import AUDIT_CONF_BY_TRACK
        pasted, audit = run(_manager(_face(0.10), d_track=0.45))
        self.assertEqual(len(pasted), 1, audit)
        self.assertNotIn(AUDIT_CONF_BY_TRACK, audit)

    def test_gate_off_swaps_everything_on_the_track(self):
        pasted, _ = run(_manager(_face(0.45), d_track=0.45, threshold=0.0))
        self.assertEqual(len(pasted), 1)

    def test_one_frame_bridge_uses_the_detection_scores_of_both_anchors(self):
        import roop.globals as g
        first, last = _face(0.75), _face(0.70)
        first.det_score, last.det_score = 0.61, 0.74
        manager = _manager(first, d_track=0.05)
        track = {
            'id': 7, 'obs': {0: first, 2: last},
            'emb_mean': _at_distance(0.44).astype(np.float32), 'emb_n': 2,
        }
        manager._temporal_faces = manager._build_temporal_faces([track], gap_max=10)
        bridge, = manager._temporal_faces[1]
        self.assertTrue(bridge['_interpolated'])
        self.assertLess(bridge.det_score, 0.60)

        with patch.object(g, 'face_detector_threshold', 0.60):
            pasted, audit = run(manager, frame_idx=1)
        self.assertEqual(len(pasted), 1, audit)

    def test_low_confidence_detection_still_needs_its_own_identity_evidence(self):
        import roop.globals as g
        face = _face(0.75)
        face.det_score = 0.58
        with patch.object(g, 'face_detector_threshold', 0.60):
            pasted, audit = run(_manager(face, d_track=0.05))
        self.assertEqual(pasted, [])
        self.assertEqual(audit.get('skipped (low-confidence detection on a locked track)'), 1)

    def test_coasted_one_frame_gap_needs_agreement_from_both_directions(self):
        import roop.globals as g

        for future_shift, expected in ((0.0, 1), (35.0, 0)):
            with self.subTest(future_shift=future_shift):
                observations = {}
                for i in range(9):
                    if i == 4:
                        continue
                    face = _face(0.75)
                    face.det_score = 0.61 if i < 4 else 0.74
                    if i > 4:
                        # A hand changes the recognition crop enough that
                        # interpolation rejects the two endpoint embeddings.
                        face.embedding = face.embedding * np.array([1, 1, -1, 1], np.float32)
                        face.bbox = face.bbox + [future_shift, 0, future_shift, 0]
                        face.kps = face.kps + [future_shift, 0]
                    observations[i] = face
                manager = _manager(observations[0], d_track=0.05)
                manager._temporal_frame_shape = (96, 128, 3)
                track = {
                    'id': 7, 'obs': observations,
                    'emb_mean': _at_distance(0.44).astype(np.float32), 'emb_n': len(observations),
                }
                manager._temporal_faces = manager._build_temporal_faces([track], gap_max=10)
                coasted, = manager._temporal_faces[4]
                self.assertTrue(coasted['_coasted'])
                self.assertLess(coasted.det_score, 0.60)
                with patch.object(g, 'face_detector_threshold', 0.60):
                    pasted, audit = run(manager, frame_idx=4)
                self.assertEqual(len(pasted), expected, audit)


class AnUnselectedPersonsTrackNeverTakesTheSelectedSource(unittest.TestCase):
    """Two people, only the first selected. The scan tied track 8 to the second person; on a frame where that
    face reads close enough to the first person, it used to be served first and take their source."""

    def _pasted(self, other_source, outmatched=None):
        from insightface.app.common import Face
        selected, other = _face(0.30, track_id=7), _face(0.20, track_id=8)
        other.bbox = other.bbox + np.array([200, 0, 200, 0], np.float32)
        other.kps = other.kps + np.array([200, 0], np.float32)
        pm = _manager(selected, d_track=0.05, threshold=0.0)
        pm._temporal_faces = {0: [other, selected]}
        pm._track_assignments = {0: []}
        mean = _at_distance(0.05).astype(np.float32)
        pm._track_source_map = {7: (None, mean), 8: (other_source, mean)}
        pm.target_face_datas = pm.target_face_datas + [Face(embedding=np.array([0, 1, 0, 0], np.float32))]
        pm.target_face_groups = [0, 1]
        pm.input_face_datas = pm.input_face_datas * 2
        pm._outmatched_tracks = outmatched
        pasted, audit = run(pm)
        self.reasons = {row.track: row.reason for row in pm._tls.face_rows}
        return [(source, face['_track_id']) for source, face in pasted], audit

    def test_the_selected_person_gets_it(self):
        pasted, audit = self._pasted(other_source=1)
        self.assertEqual(pasted, [(0, 7)], audit)
        self.assertEqual(self.reasons[8], 'fallback missed (no candidate person left)')

    def test_a_track_tied_to_nobody_may_still_be_matched_by_frame(self):
        pasted, audit = self._pasted(other_source=None)
        self.assertEqual(pasted, [(0, 8)], audit)
        # ... and the loser is not reported as a possible miss, because it fits less well (0.30 against 0.20).
        self.assertEqual(audit.get("fallback missed (a closer match already has this person's source)"), 1, audit)


class ALookAlikeNeverTakesTheSourceOnOneCloserFrame(AnUnselectedPersonsTrackNeverTakesTheSelectedSource):
    """The scan bound neither of two look-alikes, but over the whole clip track 8 fits the selected person worse. On
    this frame it reads closer (0.20 against 0.30)."""
    test_the_selected_person_gets_it = test_a_track_tied_to_nobody_may_still_be_matched_by_frame = None

    def test_the_better_fitting_track_gets_it_and_a_near_tie_is_listed(self):
        from roop import face_ledger
        for gap, status in ((0.02, face_ledger.S.AMBIGUOUS_ID), (0.40, face_ledger.S.NO_TARGET)):
            with self.subTest(gap=gap):
                pasted, audit = self._pasted(other_source=None, outmatched={(8, 0): gap})
                self.assertEqual(pasted, [(0, 7)], audit)
                self.assertEqual(face_ledger.status_for(self.reasons[8]), status, self.reasons)


class TrackIdentityDistance(unittest.TestCase):

    def test_reads_both_binding_shapes(self):
        from roop.ProcessMgr import ProcessMgr
        from insightface.app.common import Face
        targets = [Face(embedding=PERSON.astype(np.float32))]
        mean = _at_distance(0.2)
        self.assertAlmostEqual(ProcessMgr._track_identity_distance((0, mean), targets), 0.2, places=5)
        self.assertAlmostEqual(ProcessMgr._track_identity_distance(((1, 2), 0, mean), targets), 0.2, places=5)

    def test_unmeasurable_is_none(self):
        from roop.ProcessMgr import ProcessMgr
        self.assertIsNone(ProcessMgr._track_identity_distance(None, []))
        self.assertIsNone(ProcessMgr._track_identity_distance((0, None), []))
        self.assertIsNone(ProcessMgr._track_identity_distance((0, _at_distance(0.2)), []))


if __name__ == "__main__":
    unittest.main()
