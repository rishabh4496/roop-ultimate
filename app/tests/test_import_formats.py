"""Every picture, clip and faceset type the interfaces offer must get in, and a refused one must say why."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from io import BytesIO
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)
os.environ.setdefault("ROOP_REACT_CLIENT", "1")


def _picture(kind):
    from PIL import Image
    out = BytesIO()
    Image.new("RGB", (64, 64), (90, 120, 150)).save(out, format=kind)
    return out.getvalue()


class ImportFormatsCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import api
        import api_access
        from fastapi.testclient import TestClient
        cls.api, cls.api_access = api, api_access
        api_access.set_policy(api_access.AccessPolicy(share=False))
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        cls.api_access.set_policy(None)

    def _add_source(self, name, body, faces):
        with mock.patch.object(self.api, "extract_face_images", return_value=faces) as looked, \
                mock.patch.object(self.api, "_sources_append") as kept:
            answer = self.client.post("/api/source/add", files={"files": (name, body)}).json()
        return answer, looked.call_count, kept.call_count

    def test_every_still_picture_type_reaches_the_face_search(self):
        import numpy as np
        for name, kind in (("a.jpg", "JPEG"), ("a.jpeg", "JPEG"), ("a.png", "PNG"), ("a.webp", "WEBP"), ("a.bmp", "BMP"), ("a.tif", "TIFF")):
            with self.subTest(name):
                face = (mock.MagicMock(), np.zeros((8, 8, 3), np.uint8))
                answer, looked, kept = self._add_source(name, _picture(kind), [face])
                self.assertNotIn("errors", answer)
                self.assertNotIn("unsupported", answer)
                self.assertEqual((looked, kept), (1, 1))

    def test_a_picture_without_a_face_is_reported(self):
        answer, _, kept = self._add_source("empty.jpg", _picture("JPEG"), [])
        self.assertEqual(kept, 0)
        self.assertEqual([e["error"] for e in answer["errors"]], ["no_face"])

    def test_photos_of_one_person_become_one_face(self):
        import numpy as np
        import source_gallery as gallery
        same = np.eye(1, 512, dtype=np.float32)[0]
        faces = [type("Face", (dict,), {"__getattr__": dict.get})(normed_embedding=same, embedding=same, kps=kps) for kps in (
            [[10, 10], [50, 10], [48, 30], [15, 50], [45, 50]], [[10, 10], [50, 10], [30, 30], [15, 50], [45, 50]])]
        crops = [np.full((8, 8, 3), n, np.uint8) for n in (1, 2)]
        found = [[(face, crop)] for face, crop in zip(faces, crops)]
        with mock.patch.object(gallery, "get_image_frame", return_value=crops[0]), \
                mock.patch.object(gallery, "extract_face_images", side_effect=found), \
                mock.patch.object(gallery, "_sources_append") as kept:
            made = gallery.add_reference_folder(["a.jpg", "b.jpg"])
        self.assertEqual(len(made.faces), 2)
        self.assertEqual(int(kept.call_args.args[1][0, 0, 0]), 2)       # the frontal photo is the picture shown

    def test_a_source_picture_is_not_searched_for_more_people(self):
        import numpy as np
        import cv2
        import roop.globals
        from roop import face_util
        face = mock.MagicMock(bbox=np.array([5.0, 5, 30, 30]))
        face.__getitem__.side_effect = lambda key: face.bbox
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "0.png")
            cv2.imwrite(path, np.zeros((40, 40, 3), np.uint8))
            with mock.patch.object(roop.globals, "INPUT_FACESETS", [1, 2, 3]), \
                    mock.patch.object(face_util, "_detect_faces_raw", return_value=[face]), \
                    mock.patch.object(face_util, "_enrich_detected_faces", side_effect=lambda frame, faces: faces), \
                    mock.patch.object(face_util, "_attach_source_crops"), \
                    mock.patch.object(face_util, "_rotated_pass", return_value=[]) as turned:
                self.assertEqual(len(face_util.extract_face_images(path, (False, 0))), 1)
                turned.assert_not_called()
                face_util.extract_face_images(path, (False, 0), expected_count=None)
                turned.assert_called()

    def test_a_faceset_picture_cut_too_tight_gets_a_border(self):
        import numpy as np
        import cv2
        import source_gallery as gallery
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "0.png")
            cv2.imwrite(path, np.zeros((40, 20, 3), np.uint8))
            with mock.patch.object(gallery, "extract_face_images", side_effect=[[], ["face"]]):
                frame, faces = gallery._faceset_member(path)
        self.assertEqual((frame.shape, faces), ((80, 40, 3), ["face"]))

    def test_a_faceset_name_is_free_only_when_no_other_kind_uses_it(self):
        import routes_faceset
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(routes_faceset, "_faceset_library_dir", return_value=folder):
            open(os.path.join(folder, "oak.fsz"), "wb").close()
            self.assertEqual(os.path.basename(routes_faceset._unique_fsz_path("oak", ".fsz3d")), "oak (1).fsz3d")
            self.assertEqual(os.path.basename(routes_faceset._unique_fsz_path("elm", ".fsz3d")), "elm.fsz3d")

    def test_a_broken_cut_list_is_refused_not_a_crash(self):
        for broken in ("not json", "[1, 2]", {"tracks": [1]}):
            self.assertEqual(self.client.post("/api/timeline/import_otio", json={"otio": broken}).status_code, 400, broken)

    def test_every_uploadable_video_type_counts_as_a_video(self):
        import safe_paths
        from roop import utilities
        with tempfile.TemporaryDirectory() as folder:
            for ext in safe_paths.VIDEO_EXTS:
                path = os.path.join(folder, "clip" + ext)
                open(path, "wb").close()
                self.assertTrue(utilities.is_video(path), ext)

    def test_a_faceset_without_a_face_keeps_the_faces_on_screen(self):
        import zipfile

        import routes_facemgr as fm
        body = BytesIO()
        with zipfile.ZipFile(body, "w") as z:
            z.writestr("0.PNG", _picture("PNG"))
        names = ("fm_thumbs", "fm_images", "fm_scores", "fm_meta", "fm_faces")
        with mock.patch.multiple(fm, **{name: ["kept"] for name in names}), \
                mock.patch.object(fm, "extract_face_images", return_value=[]) as looked:
            send = lambda: self.client.post("/api/facemgr/faceset", files={"file": ("none.fsz", body.getvalue())})
            self.assertEqual(send().status_code, 400)
            self.assertEqual(looked.call_count, 1)          # a capital .PNG is read too
            self.assertEqual([getattr(fm, name) for name in names], [["kept"]] * 5)
            looked.side_effect = RuntimeError("detector failed")
            with self.assertRaises(RuntimeError):
                send()
            self.assertEqual([getattr(fm, name) for name in names], [["kept"]] * 5)


if __name__ == "__main__":
    unittest.main()
