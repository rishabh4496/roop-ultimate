"""P7A upload admission and cleanup at the Face Manager route."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from io import BytesIO
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)
os.environ.setdefault("ROOP_REACT_CLIENT", "1")


def _png(width=64, height=64):
    from PIL import Image

    image = Image.new("RGB", (width, height))
    payload = BytesIO()
    image.save(payload, format="PNG")
    return payload.getvalue()


FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
NORMAL_VIDEO = {"w": 1920, "h": 1080, "fps": 30.0, "frames": 900}


class FaceManagerUploadLimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import api
        import api_access
        from fastapi.testclient import TestClient

        cls.api = api
        cls.api_access = api_access
        api_access.set_policy(api_access.AccessPolicy(share=False))
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        cls.api_access.set_policy(None)

    def setUp(self):
        import routes_facemgr as facemgr

        self.facemgr = facemgr
        facemgr.fm_files.clear()
        facemgr.fm_thumbs.clear()
        facemgr.fm_images.clear()
        facemgr.fm_scores.clear()
        facemgr.fm_meta.clear()
        facemgr.fm_faces.clear()
        facemgr.fm_mean_embedding = None

    def tearDown(self):
        self.facemgr.fm_files.clear()
        self.facemgr.fm_thumbs.clear()
        self.facemgr.fm_images.clear()
        self.facemgr.fm_scores.clear()
        self.facemgr.fm_meta.clear()
        self.facemgr.fm_faces.clear()
        self.facemgr.fm_mean_embedding = None

    def test_excessive_file_count_is_rejected_before_saving(self):
        with tempfile.TemporaryDirectory(prefix="p7a_facemgr_count_") as upload_dir:
            files = [("files", (f"face-{i}.png", BytesIO(_png()), "image/png"))
                     for i in range(33)]
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.facemgr, "extract_face_images") as extract:
                response = self.client.post("/api/facemgr/add", files=files)

            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn("too many files", response.json()["detail"])
            self.assertEqual(os.listdir(upload_dir), [])
            extract.assert_not_called()

    def test_overlimit_image_is_rejected_before_extraction_and_removed(self):
        with tempfile.TemporaryDirectory(prefix="p7a_facemgr_image_") as upload_dir:
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.facemgr, "extract_face_images") as extract:
                response = self.client.post(
                    "/api/facemgr/add",
                    files=[("files", ("too-wide.png", BytesIO(_png(16384, 1)), "image/png"))],
                )

            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn("frame side exceeds limit", response.json()["detail"])
            self.assertEqual(os.listdir(upload_dir), [])
            extract.assert_not_called()

    def test_successful_video_remains_available_to_face_manager_routes(self):
        import roop.capturer

        with tempfile.TemporaryDirectory(prefix="p7a_facemgr_video_") as upload_dir:
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch("roop.capturer._probe_video", return_value=NORMAL_VIDEO), \
                    mock.patch.object(self.facemgr.util, "detect_fps", return_value=30.0), \
                    mock.patch.object(self.facemgr, "get_video_frame_total", return_value=900):
                response = self.client.post(
                    "/api/facemgr/add",
                    files=[("files", ("clip.mp4", BytesIO(FAKE_MP4), "video/mp4"))],
                )

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["video"], os.path.basename(self.facemgr.fm_files[0]))
            self.assertEqual(response.json()["frames"], 900)
            self.assertTrue(os.path.isfile(self.facemgr.fm_files[0]))
            self.assertEqual(len(self.facemgr.fm_files), 1)

    def test_rejected_later_file_ingests_nothing_from_the_batch(self):
        with tempfile.TemporaryDirectory(prefix="p7a_facemgr_batch_") as upload_dir:
            files = [("files", ("good.png", BytesIO(_png()), "image/png")),
                     ("files", ("bad.txt", BytesIO(b"not a face"), "text/plain"))]
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.facemgr, "extract_face_images", return_value=[]) as extract:
                response = self.client.post("/api/facemgr/add", files=files)

            self.assertEqual(response.status_code, 400, response.text)
            self.assertEqual(os.listdir(upload_dir), [])
            extract.assert_not_called()
            self.assertEqual(self.facemgr.fm_files, [])
            self.assertEqual(self.facemgr.fm_thumbs, [])


if __name__ == "__main__":
    unittest.main()
