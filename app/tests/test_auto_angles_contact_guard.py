"""/api/target/auto_angles must not bank a crop that is shared with the face beside it.

The bank is the reference every identity gate measures against. When two heads touch, each
ArcFace crop contains part of the other person, so an embedding taken then is a blend. The route
reads the verdict `face_contact` stamps on each face. These drive the real route function over
one frame with the video, the detector and the persistence layer replaced by stubs, so what is
under test is the decision itself, not a source-text match.
"""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api                                             # noqa: E402
from roop import face_contact                          # noqa: E402

W, H = 120.0, 190.0


class _Face(dict):
    """A dict with attribute access, like the detector's face."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


def _profile_kps(cx, cy, facing):
    return [[cx + facing * 0.22 * W, cy - 0.10 * H], [cx + facing * 0.28 * W, cy - 0.13 * H],
            [cx + facing * 0.49 * W, cy + 0.02 * H], [cx + facing * 0.24 * W, cy + 0.25 * H],
            [cx + facing * 0.27 * W, cy + 0.22 * H]]


def _face(cx, facing, emb_axis):
    f = _Face()
    f.bbox = np.array([cx - W / 2, 10, cx + W / 2, 10 + H], np.float32)
    f.kps = np.array(_profile_kps(cx, 10 + H / 2, facing), np.float32)
    f.pose = np.array([0.0, 0.0, 0.0], np.float32)
    emb = np.zeros(512, np.float32)
    emb[emb_axis] = 1.0
    f.embedding = emb
    return f


class AutoAnglesContactGuardTest(unittest.TestCase):

    def _run(self, faces):
        """Run the route on one frame holding `faces`; return (response dict, faces banked)."""
        seed = SimpleNamespace(embedding=np.eye(512, dtype=np.float32)[0])
        banked_faces = []
        patches = [
            mock.patch.object(api, "_activate_target_from_payload", return_value=(0, "m1", None)),
            mock.patch.object(api, "list_files_process", [SimpleNamespace(filename="clip.mp4")]),
            mock.patch.object(api.util, "is_video", return_value=True),
            mock.patch.object(api, "_target_person_id_for_payload", return_value="p1"),
            mock.patch.object(api, "_target_face_indices_for_person", return_value=[0]),
            mock.patch.object(api.roop_globals, "TARGET_FACES", banked_faces),
            mock.patch.object(api.roop_globals, "TARGET_FACE_GROUP", []),
            mock.patch.object(api.roop_globals, "TARGET_FACE_PERSON_IDS", []),
            mock.patch.object(api.roop_globals, "TARGET_REFERENCE_FACE_IDS", []),
            mock.patch.object(api.ui_globals, "ui_target_thumbs", []),
            mock.patch.object(api, "get_video_frame_total", return_value=1),
            mock.patch.object(api, "get_video_frame", return_value=np.zeros((300, 700, 3), np.uint8)),
            mock.patch.object(api, "get_all_faces", return_value=faces),
            mock.patch.object(api, "_normalize_target_identity_locked"),
            mock.patch.object(api, "_save_active_target_context_locked"),
            mock.patch.object(api, "new_target_reference_face_id", return_value="ref-1"),
            mock.patch.object(api, "_target_faces_payload", side_effect=lambda extra=None: dict(extra or {})),
            mock.patch.object(api.util, "convert_to_gradio", side_effect=lambda img: img),
            mock.patch("roop.face_quality.image_quality",
                       return_value=(0.9, {"sharpness": 1.0, "face_px": 200})),
            mock.patch("roop.face_quality.blur_outlier", return_value=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        # The seed face is the person's existing angle; the route reads it, then appends accepted ones.
        api.roop_globals.TARGET_FACES.append(seed)
        api.roop_globals.TARGET_FACE_GROUP.append(0)
        api.roop_globals.TARGET_FACE_PERSON_IDS.append("p1")
        api.roop_globals.TARGET_REFERENCE_FACE_IDS.append("ref-0")
        out = api.target_auto_angles({"index": 0})
        return out, banked_faces[1:]

    def test_a_crop_shared_with_a_touching_face_is_not_banked(self):
        target = _face(100, +1, emb_axis=0)       # the person being scanned (matches the seed)
        other = _face(184, -1, emb_axis=7)        # someone else, head against theirs
        face_contact.annotate([target, other])    # precondition: this geometry really is dirty
        self.assertTrue(face_contact.unreliable(target), "fixture must produce a shared crop")

        out, banked = self._run([target, other])

        self.assertEqual(out["count"], 0)
        self.assertEqual(banked, [])
        self.assertEqual(out["rejected"].get("contact crop"), 1)

    def test_the_same_face_is_banked_once_the_other_person_steps_away(self):
        target = _face(100, +1, emb_axis=0)
        other = _face(520, -1, emb_axis=7)        # far enough that no crop overlaps

        out, banked = self._run([target, other])

        self.assertEqual(out["count"], 1, out)
        self.assertEqual(len(banked), 1)
        self.assertNotIn("contact crop", out["rejected"])


if __name__ == "__main__":
    unittest.main()
