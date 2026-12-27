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
        lists = {name: ["kept"] for name in ("fm_thumbs", "fm_images", "fm_scores", "fm_meta", "fm_faces")}
        with mock.patch.multiple(fm, **lists), mock.patch.object(fm, "extract_face_images", return_value=[]) as looked:
            r = self.client.post("/api/facemgr/faceset", files={"file": ("none.fsz", body.getvalue())})
            self.assertEqual(r.status_code, 400)
            self.assertEqual(looked.call_count, 1)          # a capital .PNG is read too
            self.assertEqual({name: getattr(fm, name) for name in lists}, lists)


if __name__ == "__main__":
    unittest.main()
