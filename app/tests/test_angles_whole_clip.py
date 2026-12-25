"""Find angles looks at the whole clip, and a head that is upside down AND seen from the side is read right."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api                                             # noqa: E402
from roop import face_util                             # noqa: E402


class FramesLookedAt(unittest.TestCase):

    def _frames(self, total, **payload):
        asked = []
        seed = SimpleNamespace(embedding=np.eye(512, dtype=np.float32)[0])
        with mock.patch.object(api, "_activate_target_from_payload", return_value=(0, "m1", None)), \
                mock.patch.object(api, "list_files_process", [SimpleNamespace(filename="clip.mp4")]), \
                mock.patch.object(api.util, "is_video", return_value=True), \
                mock.patch.object(api, "_target_person_id_for_payload", return_value="p1"), \
                mock.patch.object(api, "_target_face_indices_for_person", return_value=[0]), \
                mock.patch.object(api.roop_globals, "TARGET_FACES", [seed]), \
                mock.patch.object(api.roop_globals, "TARGET_FACE_GROUP", [0]), \
                mock.patch.object(api, "_target_faces_payload", side_effect=lambda extra=None: extra), \
                mock.patch.object(api, "get_video_frame_total", return_value=total), \
                mock.patch.object(api, "get_video_frame", side_effect=lambda path, fi: asked.append(fi)):
            api.target_auto_angles(payload)
        return asked

    def test_from_the_first_to_the_last_frame(self):
        for total in (121, 239, 300, 381, 90000):
            asked = self._frames(total)
            self.assertEqual((asked[0], asked[-1], len(asked)), (1, total, 120), total)
            self.assertLessEqual(max(np.diff(asked)) - min(np.diff(asked)), 1, total)

    def test_a_short_clip_is_read_frame_by_frame(self):
        self.assertEqual(self._frames(5), [1, 2, 3, 4, 5])
        self.assertEqual(self._frames(1), [1])


def _face(score, strength, x=100.0, roll=False):
    """Eyes above the mouth, or below it when `roll`."""
    kps = np.array([[x + 30, 40], [x + 70, 40], [x + 50, 60], [x + 35, 80], [x + 65, 80]], np.float32)
    if roll:
        kps[:, 1] = 120 - kps[:, 1]
    return SimpleNamespace(bbox=np.array([x, 10, x + 100, 110], np.float32), kps=kps, det_score=score,
                           embedding=np.full(4, strength / 2.0, np.float32), landmark_3d_68=None)


class UnsureFaceIsLookedAtUpsideDown(unittest.TestCase):

    def _run(self, faces, found):
        with mock.patch.object(face_util, "_rotated_pass", return_value=found) as turned:
            return face_util._upright_remeasure(np.zeros((200, 400, 3), np.uint8), faces), turned

    def test_the_surer_reading_wins(self):
        wrong, right, other = _face(0.8, 18), _face(1.0, 24, roll=True), _face(0.99, 24, x=280.0)
        faces, turned = self._run([wrong, other], [right])
        self.assertIs(faces[0], right)
        self.assertIs(faces[1], other)
        self.assertEqual(right._upright_rotation, "rotate_180")
        self.assertEqual([id(f) for f in turned.call_args.args[3]], [id(other)])   # never found twice

    def test_a_reading_that_is_not_clearly_better_is_dropped(self):
        for found in ([], [_face(0.82, 24, roll=True)], [_face(1.0, 19, roll=True)], [_face(1.0, 24, x=280.0, roll=True)]):
            wrong = _face(0.8, 18)
            self.assertIs(self._run([wrong], found)[0][0], wrong)

    def test_a_sure_face_costs_nothing(self):
        _, turned = self._run([_face(0.97, 24)], [])
        turned.assert_not_called()

    def test_a_failed_look_keeps_the_face(self):
        wrong = _face(0.8, 18)
        with mock.patch.object(face_util, "_rotated_pass", side_effect=RuntimeError("no")):
            self.assertIs(face_util._upright_remeasure(np.zeros((200, 400, 3), np.uint8), [wrong])[0], wrong)


if __name__ == "__main__":
    unittest.main()
