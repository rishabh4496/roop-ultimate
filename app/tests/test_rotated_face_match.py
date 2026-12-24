"""Autorotate must re-detect THIS face, not whichever face is leftmost in the cut.

The rotated cut is padded 45% of the face size each side, so two faces in
contact are both in it. `process_face` took the leftmost detection and
`_unrotate_face_to_parent` wrote its kps, bbox, landmarks and embedding over
the target. On d2.mp4 (2026-09-24) one woman was aligned, swapped and
enhancer-stabilized from the other's keypoints, which painted a pale
hard-edged patch across her cheek.
"""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.ProcessMgr import ProcessMgr


class _Face:
    def __init__(self, bbox, kps=None):
        self.bbox = np.asarray(bbox, np.float32)
        self.kps = None if kps is None else np.asarray(kps, np.float32)


# A 200x100 frame-space cut starting at (100, 50), turned 180 degrees.
CUT_W, CUT_H, SX, SY = 200, 100, 100, 50


def _rotated_box(frame_box):
    """Where a frame-space half-open box lands inside the 180-degree-rotated cut."""
    from roop.observation_geometry import rotate_box
    x0, y0, x1, y1 = frame_box
    return list(rotate_box((x0 - SX, y0 - SY, x1 - SX, y1 - SY), CUT_W, CUT_H, 180))


class MatchRotatedFaceTest(unittest.TestCase):
    def test_picks_the_target_not_the_leftmost_neighbour(self):
        target = _Face([110, 60, 190, 140])           # left half of the cut
        neighbour_frame = [210, 60, 290, 140]          # right half: the other person
        # Rotated 180, the NEIGHBOUR is the leftmost detection in the cut.
        in_cut = [_Face(_rotated_box(neighbour_frame)), _Face(_rotated_box(target.bbox))]
        self.assertLess(in_cut[0].bbox[0], in_cut[1].bbox[0])
        got = ProcessMgr._match_rotated_face(target, in_cut, 'rotate_180',
                                             CUT_W, CUT_H, SX, SY)
        self.assertIs(got, in_cut[1])

    def test_declines_when_nothing_in_the_cut_is_this_face(self):
        target = _Face([110, 60, 190, 140])
        only_neighbour = [_Face(_rotated_box([210, 60, 290, 140]))]
        self.assertIsNone(ProcessMgr._match_rotated_face(
            target, only_neighbour, 'rotate_180', CUT_W, CUT_H, SX, SY))

    def test_unrotate_writes_the_matched_geometry_back_exactly(self):
        target = _Face([110, 60, 190, 140], kps=np.zeros((5, 2)))
        frame_kps = np.array([[130, 90], [170, 90], [150, 105], [135, 125], [165, 125]],
                             np.float32)
        cut_kps = np.stack([CUT_W - 1 - (frame_kps[:, 0] - SX),
                            CUT_H - 1 - (frame_kps[:, 1] - SY)], axis=1)
        rot = _Face(_rotated_box(target.bbox), kps=cut_kps)
        ProcessMgr._unrotate_face_to_parent(target, rot, 'rotate_180', CUT_W, CUT_H, SX, SY)
        np.testing.assert_allclose(target.kps, frame_kps, atol=1e-4)
        np.testing.assert_allclose(target.bbox, [110, 60, 190, 140], atol=1e-4)

    def test_a_real_face_record_takes_the_embedding_of_the_turned_picture(self):
        """insightface derives `normed_embedding`, and writing it raises: every such frame stayed unswapped, but only
        when the recogniser had run on the turned cut, as it does after a resume (found 2026-12-24)."""
        from insightface.app.common import Face
        target = Face(bbox=np.array([110, 60, 190, 140], np.float32), embedding=np.ones(4, np.float32))
        rot = Face(bbox=np.array(_rotated_box([112, 62, 190, 140]), np.float32), embedding=np.arange(4, dtype=np.float32))
        ProcessMgr._unrotate_face_to_parent(target, rot, 'rotate_180', CUT_W, CUT_H, SX, SY)
        np.testing.assert_array_equal(target.embedding, np.arange(4))
        np.testing.assert_allclose(np.linalg.norm(target.normed_embedding), 1.0, atol=1e-6)


class PrepassAlignmentTest(unittest.TestCase):
    def test_a_tracked_roll_already_measured_upright_keeps_the_prepass_alignment(self):
        from insightface.app.common import Face
        import roop.globals as g
        from roop import face_util
        from roop.temporal_stabilizer import smooth_track

        frame = np.zeros((100, 100, 3), np.uint8)
        kps = np.array([[30, 40], [60, 40], [45, 54], [33, 69], [57, 69]], np.float32)
        bbox = np.array([18, 25, 72, 83], np.float32)
        action = 'rotate_clockwise'
        with patch.object(face_util, 'get_all_faces', return_value=[Face(kps=kps, bbox=bbox)]):
            target, = face_util._roi_faces_derotated(frame, action)
        smooth_track({0: target}, (), fps=30, template='arcface', size=128)
        target['_track_id'] = 2
        target['rotation_action'] = action
        mgr = ProcessMgr(progress=lambda *args: None)
        mgr._temporal_mode = True
        mgr.options = SimpleNamespace(subsample_size=128, stabilize_face=True)

        class ReachedAlignment(Exception):
            pass

        with patch.object(g, 'autorotate_faces', True), patch.object(g, 'verify_swap', False), \
                patch.object(face_util, 'get_faces_detector_only', return_value=[]) as detect, \
                patch('roop.ProcessMgr.canonicalize_face_alignment', side_effect=ReachedAlignment) as align:
            with self.assertRaises(ReachedAlignment):
                mgr.process_face(0, target, frame)

        detect.assert_not_called()
        self.assertIs(align.call_args.kwargs.get('matrix'), target['_stabilized_affine'])

    def test_a_face_placed_by_tracked_points_is_not_measured_again_but_its_turn_is_remembered(self):
        """Without the turn the check after the swap reads an upside-down face as it lies, sees the mouth on the
        forehead and undoes a good swap (d5.mp4 frame 10, 2026-12-24)."""
        from insightface.app.common import Face
        import roop.globals as g
        from roop.temporal_stabilizer import smooth_track

        kps = np.array([[60, 69], [30, 69], [45, 54], [57, 40], [33, 40]], np.float32)
        target = Face(kps=kps, bbox=np.array([18, 25, 72, 83], np.float32), _points_tracked=True)
        smooth_track({0: target}, (), fps=30, template='arcface', size=128)
        mgr = ProcessMgr(progress=lambda *args: None)
        mgr.options = SimpleNamespace(subsample_size=128)

        class ReachedAlignment(Exception):
            pass

        seen = {}

        def stop(*args, **kwargs):
            step = sys._getframe()
            while step.f_code.co_name != 'process_face':
                step = step.f_back
            seen.update(step.f_locals)
            raise ReachedAlignment

        with patch.object(g, 'autorotate_faces', True), \
                patch.object(ProcessMgr, 'rotation_action', return_value='rotate_180'), \
                patch('roop.ProcessMgr.get_all_faces', return_value=[]) as detect, \
                patch('roop.ProcessMgr.canonicalize_face_alignment', side_effect=stop) as align:
            with self.assertRaises(ReachedAlignment):
                mgr.process_face(0, target, np.zeros((100, 100, 3), np.uint8))

        detect.assert_not_called()
        self.assertIs(align.call_args.kwargs.get('matrix'), target['_stabilized_affine'])
        self.assertEqual(seen['applied_rotation_action'], 'rotate_180')

    def test_insightface_replay_uses_the_matching_smoothed_affine(self):
        from insightface.app.common import Face
        import roop.globals as g
        from roop.temporal_stabilizer import smooth_track

        kps = np.array([[30, 40], [60, 40], [45, 54], [33, 69], [57, 69]], np.float32)
        bbox = np.array([18, 25, 72, 83], np.float32)
        faces = {
            i: Face(kps=kps + offset, bbox=bbox + offset)
            for i, offset in enumerate((0, 2, 0))
        }
        smooth_track(faces, (), fps=30, template='arcface', size=128)
        target = faces[1]
        mgr = ProcessMgr(progress=lambda *args: None)
        mgr.options = SimpleNamespace(subsample_size=128)
        frame = np.zeros((100, 100, 3), np.uint8)

        class ReachedAlignment(Exception):
            pass

        with patch.object(g, 'autorotate_faces', False), patch.object(g, 'verify_swap', False), \
                patch('roop.ProcessMgr.canonicalize_face_alignment', side_effect=ReachedAlignment) as align:
            with self.assertRaises(ReachedAlignment):
                mgr.process_face(0, target, frame)

        self.assertIs(align.call_args.kwargs.get('matrix'), target['_stabilized_affine'])


if __name__ == "__main__":
    unittest.main()
