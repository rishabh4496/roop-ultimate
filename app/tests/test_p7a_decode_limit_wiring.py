"""P7A: decode ceilings are enforced at path and multipart target intake.

Oversize media is refused with HTTP 400 through the existing UploadRejected handler and
leaves no entry behind; normal media is accepted. Probing is faked, so no real video is decoded.
"""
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

# Passes safe_paths.check_magic for .mp4 (ftyp box at offset 4).
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64

NORMAL = {"w": 1920, "h": 1080, "fps": 30.0, "frames": 900}
OVERSIZE_SIDE = {"w": 16384, "h": 8, "fps": 30.0, "frames": 900}


def _png(width=16384, height=1):
    from PIL import Image

    image = Image.new("RGB", (width, height))
    payload = BytesIO()
    image.save(payload, format="PNG")
    return payload.getvalue()


class DecodeLimitWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import api
        import api_access
        from fastapi.testclient import TestClient
        cls.api = api
        api_access.set_policy(api_access.AccessPolicy(share=False))
        cls.client = TestClient(api.app)
        cls.tmp = tempfile.mkdtemp(prefix="p7a_")

    @classmethod
    def tearDownClass(cls):
        import api_access
        api_access.set_policy(None)

    def setUp(self):
        self.api.list_files_process.clear()

    def tearDown(self):
        self.api.list_files_process.clear()

    def _clip(self, name):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as fh:
            fh.write(FAKE_MP4)
        return path

    def _post(self, paths, info_by_name):
        def fake_probe(path):
            return info_by_name[os.path.basename(path)]
        with mock.patch("roop.capturer._probe_video", side_effect=fake_probe), \
                mock.patch.object(self.api, "_refresh_target_frames", lambda idx: None), \
                mock.patch.object(self.api, "_activate_target_media", lambda **kw: None):
            return self.client.post("/api/target/add_path", json={"paths": paths})

    def test_normal_media_is_accepted(self):
        clip = self._clip("normal.mp4")
        res = self._post([clip], {"normal.mp4": NORMAL})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["added"], [os.path.realpath(clip)])
        self.assertEqual(len(self.api.list_files_process), 1)

    def test_long_4k_clip_is_accepted(self):
        # 4K, two hours at 60 fps: must stay under the generous ceilings.
        clip = self._clip("long4k.mp4")
        info = {"w": 3840, "h": 2160, "fps": 60.0, "frames": 2 * 3600 * 60}
        res = self._post([clip], {"long4k.mp4": info})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(len(self.api.list_files_process), 1)

    def test_oversize_clip_is_refused_with_400_and_no_entry(self):
        clip = self._clip("huge.mp4")
        res = self._post([clip], {"huge.mp4": OVERSIZE_SIDE})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("frame side exceeds limit", res.json()["detail"])
        self.assertEqual(len(self.api.list_files_process), 0)

    def test_uploaded_oversize_clip_is_refused_with_400_and_no_entry(self):
        with tempfile.TemporaryDirectory(prefix="p7a_upload_", dir=self.tmp) as upload_dir:
            files = [("files", ("huge-upload.mp4", BytesIO(FAKE_MP4), "video/mp4"))]
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch("roop.capturer._probe_video", return_value=OVERSIZE_SIDE), \
                    mock.patch.object(self.api, "_refresh_target_frames", lambda idx: None), \
                    mock.patch.object(self.api, "_activate_target_media", lambda **kw: None):
                res = self.client.post("/api/target/add", files=files)
            self.assertEqual(res.status_code, 400, res.text)
            self.assertIn("frame side exceeds limit", res.json()["detail"])
            self.assertEqual(len(self.api.list_files_process), 0)
            self.assertEqual(os.listdir(upload_dir), [])

    def test_refusal_rolls_back_earlier_entries_in_the_same_request(self):
        good = self._clip("good.mp4")
        bad = self._clip("bad.mp4")
        res = self._post([good, bad], {"good.mp4": NORMAL, "bad.mp4": OVERSIZE_SIDE})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertEqual(len(self.api.list_files_process), 0)

    def test_unprobed_video_is_refused_before_decode(self):
        clip = self._clip("unprobed.mp4")
        res = self._post([clip], {"unprobed.mp4": None})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("media metadata missing or non-positive", res.json()["detail"])
        self.assertEqual(len(self.api.list_files_process), 0)

    def test_uploaded_source_image_is_checked_before_face_extraction(self):
        image_data = _png()
        with tempfile.TemporaryDirectory(prefix="p7a_source_", dir=self.tmp) as upload_dir:
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.api, "extract_face_images") as extract:
                res = self.client.post(
                    "/api/source/add",
                    files=[("files", ("large.png", BytesIO(image_data), "image/png"))],
                )
            self.assertEqual(os.listdir(upload_dir), [])
        self.assertEqual(res.status_code, 200, res.text)
        self.assertIn("frame side exceeds limit", res.json()["errors"][0]["message"])
        extract.assert_not_called()

    def test_source_image_with_unreadable_dimensions_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="p7a_source_bad_", dir=self.tmp) as upload_dir:
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.api, "extract_face_images") as extract:
                res = self.client.post(
                    "/api/source/add",
                    files=[("files", ("unknown-size.png", BytesIO(b"\x89PNG\r\n\x1a\n" + b"x" * 32),
                                     "image/png"))],
                )
            self.assertEqual(os.listdir(upload_dir), [])
        self.assertEqual(res.status_code, 200, res.text)
        self.assertIn("image metadata missing or invalid", res.json()["errors"][0]["message"])
        extract.assert_not_called()

    def test_source_folder_image_is_checked_before_reference_extraction(self):
        image_data = _png()
        with tempfile.TemporaryDirectory(prefix="p7a_folder_", dir=self.tmp) as upload_dir:
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.api, "add_reference_folder") as add_folder:
                res = self.client.post(
                    "/api/source/add-folder",
                    files=[("files", ("large.png", BytesIO(image_data), "image/png"))],
                )
            self.assertEqual(os.listdir(upload_dir), [])
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("frame side exceeds limit", res.json()["detail"])
        add_folder.assert_not_called()

    def test_uploaded_still_target_is_checked_before_frame_decode(self):
        image_data = _png()
        with tempfile.TemporaryDirectory(prefix="p7a_target_", dir=self.tmp) as upload_dir:
            with mock.patch("api_media.API_TEMP", upload_dir), \
                    mock.patch.object(self.api, "_refresh_target_frames") as refresh:
                res = self.client.post(
                    "/api/target/add",
                    files=[("files", ("large.png", BytesIO(image_data), "image/png"))],
                )
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("frame side exceeds limit", res.json()["detail"])
        refresh.assert_not_called()
        self.assertEqual(len(self.api.list_files_process), 0)

    def test_target_add_path_image_is_checked_before_frame_decode(self):
        image_path = os.path.join(self.tmp, "large-target.png")
        with open(image_path, "wb") as fh:
            fh.write(_png())
        with mock.patch.object(self.api, "_refresh_target_frames") as refresh:
            res = self.client.post("/api/target/add_path", json={"paths": [image_path]})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertIn("frame side exceeds limit", res.json()["detail"])
        refresh.assert_not_called()
        self.assertEqual(len(self.api.list_files_process), 0)

    def _replace_admitted_target_with_oversize_image(self, name):
        image_path = os.path.join(self.tmp, name)
        with open(image_path, "wb") as fh:
            fh.write(_png())
        self.api.list_files_process.append(self.api.ProcessEntry(image_path, 0, 0, 0))
        return image_path

    def test_preview_rechecks_limits_before_decoding_replaced_target(self):
        self._replace_admitted_target_with_oversize_image("preview-replaced.png")
        request = {"selection_state": {}, "swap_mode": "all", "request_id": "test"}
        with mock.patch.object(self.api, "_configuration_ready", return_value=True), \
                mock.patch.object(self.api, "_terms_refusal", return_value=None), \
                mock.patch.object(self.api, "_render_active", return_value=False), \
                mock.patch.object(self.api, "_normalize_mouth_custody", return_value=None), \
                mock.patch.object(self.api, "_activate_target_from_payload",
                                  return_value=(0, "target-1", None)), \
                mock.patch.object(self.api, "_canonical_processing_request", return_value=request), \
                mock.patch.object(self.api, "_update_mask_offsets_from_payload"), \
                mock.patch.object(self.api._routes_identity, "apply_identity_blend_from_payload"), \
                mock.patch.object(self.api, "_save_target_mapping_from_payload"), \
                mock.patch.object(self.api, "_selection_response_fields",
                                  return_value={"preview_signature": "sig"}), \
                mock.patch.object(self.api, "_log_normalized_selection"), \
                mock.patch.object(self.api, "get_image_frame") as decode:
            response = self.client.post("/api/preview", json={"index": 0})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("frame side exceeds limit", response.json()["detail"])
        decode.assert_not_called()

    def test_preview_sweep_rechecks_limits_before_decoding_replaced_target(self):
        self._replace_admitted_target_with_oversize_image("sweep-replaced.png")
        request = {"selection_state": {}, "swap_mode": "all", "request_id": "test"}
        with mock.patch.object(self.api, "_terms_refusal", return_value=None), \
                mock.patch.object(self.api, "_render_active", return_value=False), \
                mock.patch.object(self.api, "_check_preview_consent", return_value=(True, "ok")), \
                mock.patch.object(self.api, "_activate_target_from_payload",
                                  return_value=(0, "target-1", None)), \
                mock.patch.object(self.api, "_canonical_processing_request", return_value=request), \
                mock.patch.object(self.api, "_update_mask_offsets_from_payload"), \
                mock.patch.object(self.api._routes_identity, "apply_identity_blend_from_payload"), \
                mock.patch.object(self.api, "get_image_frame") as decode:
            response = self.api.preview_sweep({
                "index": 0, "preview_consent_id": "m" * 64})
        self.assertEqual(response.status_code, 400)
        self.assertIn("frame side exceeds limit", response.body.decode("utf-8"))
        decode.assert_not_called()

    def test_normal_still_target_passes_header_check(self):
        image_path = os.path.join(self.tmp, "normal-target.png")
        with open(image_path, "wb") as fh:
            fh.write(_png(width=1920, height=1080))
        with mock.patch.object(self.api, "_refresh_target_frames", lambda idx: None), \
                mock.patch.object(self.api, "_activate_target_media", lambda **kw: None):
            res = self.client.post("/api/target/add_path", json={"paths": [image_path]})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["added"], [os.path.realpath(image_path)])


if __name__ == "__main__":
    unittest.main()
