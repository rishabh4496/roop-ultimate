"""P7A: GIF and animated WebP targets obey the shared decode ceilings."""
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


def _animation_data(fmt: str, *, frames: int = 3, duration_ms: int = 250) -> bytes:
    from PIL import Image

    images = [Image.new("RGB", (8, 8), (index * 40, 20, 10)) for index in range(frames)]
    payload = BytesIO()
    options = {"save_all": frames > 1, "append_images": images[1:],
               "duration": duration_ms, "loop": 0}
    if fmt == "WEBP":
        options["lossless"] = True
    images[0].save(payload, format=fmt, **options)
    return payload.getvalue()


class AnimatedTargetLimitsTest(unittest.TestCase):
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
        self.tmp = tempfile.TemporaryDirectory(prefix="p7a_animated_")
        self.api.list_files_process.clear()

    def tearDown(self):
        self.api.list_files_process.clear()
        self.tmp.cleanup()

    def _submit(self, fmt: str, data: bytes, *, uploaded: bool):
        ext = ".gif" if fmt == "GIF" else ".webp"
        name = f"target{ext}"
        with mock.patch.object(self.api, "_refresh_target_frames") as refresh, \
                mock.patch.object(self.api, "_activate_target_media"):
            if uploaded:
                upload_dir = os.path.join(self.tmp.name, "uploads")
                os.makedirs(upload_dir, exist_ok=True)
                with mock.patch("api_media.API_TEMP", upload_dir):
                    response = self.client.post(
                        "/api/target/add",
                        files=[("files", (name, BytesIO(data), "image/" + ext[1:]))],
                    )
            else:
                path = os.path.join(self.tmp.name, name)
                with open(path, "wb") as file:
                    file.write(data)
                response = self.client.post("/api/target/add_path", json={"paths": [path]})
        return response, refresh

    def test_small_animated_gif_and_webp_are_accepted_for_both_routes(self):
        for fmt in ("GIF", "WEBP"):
            for uploaded in (False, True):
                with self.subTest(format=fmt, uploaded=uploaded):
                    self.api.list_files_process.clear()
                    response, refresh = self._submit(
                        fmt, _animation_data(fmt), uploaded=uploaded)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(len(self.api.list_files_process), 1)
                    refresh.assert_called_once()

    def test_frame_limit_rejects_gif_and_webp_before_refresh_for_both_routes(self):
        from roop import consent_record

        for fmt in ("GIF", "WEBP"):
            for uploaded in (False, True):
                with self.subTest(format=fmt, uploaded=uploaded):
                    self.api.list_files_process.clear()
                    with mock.patch.dict(consent_record.DECODE_LIMITS, {"max_frames": 2}):
                        response, refresh = self._submit(
                            fmt, _animation_data(fmt, frames=3), uploaded=uploaded)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertIn("frame count exceeds limit", response.json()["detail"])
                    self.assertEqual(len(self.api.list_files_process), 0)
                    refresh.assert_not_called()

    def test_duration_limit_rejects_gif_and_webp_before_refresh_for_both_routes(self):
        from roop import consent_record

        for fmt in ("GIF", "WEBP"):
            for uploaded in (False, True):
                with self.subTest(format=fmt, uploaded=uploaded):
                    self.api.list_files_process.clear()
                    with mock.patch.dict(consent_record.DECODE_LIMITS, {"max_duration_s": 0.2}):
                        response, refresh = self._submit(
                            fmt, _animation_data(fmt, frames=3, duration_ms=250), uploaded=uploaded)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertIn("duration exceeds limit", response.json()["detail"])
                    self.assertEqual(len(self.api.list_files_process), 0)
                    refresh.assert_not_called()

    def test_file_size_limit_rejects_gif_and_webp_before_refresh_for_both_routes(self):
        from roop import consent_record

        for fmt in ("GIF", "WEBP"):
            for uploaded in (False, True):
                with self.subTest(format=fmt, uploaded=uploaded):
                    self.api.list_files_process.clear()
                    with mock.patch.dict(consent_record.DECODE_LIMITS, {"max_file_bytes": 10}):
                        response, refresh = self._submit(
                            fmt, _animation_data(fmt), uploaded=uploaded)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertIn("file size exceeds limit", response.json()["detail"])
                    self.assertEqual(len(self.api.list_files_process), 0)
                    refresh.assert_not_called()

    def test_decoded_memory_limit_rejects_before_refresh_for_both_routes(self):
        from roop import consent_record

        for uploaded in (False, True):
            with self.subTest(uploaded=uploaded):
                self.api.list_files_process.clear()
                with mock.patch.dict(consent_record.DECODE_LIMITS,
                                     {"max_animated_decoded_bytes": 1}):
                    response, refresh = self._submit(
                        "WEBP", _animation_data("WEBP"), uploaded=uploaded)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("decoded animation memory exceeds limit",
                              response.json()["detail"])
                self.assertEqual(len(self.api.list_files_process), 0)
                refresh.assert_not_called()

    def test_invalid_gif_and_webp_metadata_fail_closed_for_both_routes(self):
        malformed = {
            "GIF": b"GIF89a" + b"\x00" * 48,
            "WEBP": b"RIFF\x18\x00\x00\x00WEBP" + b"\x00" * 24,
        }
        for fmt, data in malformed.items():
            for uploaded in (False, True):
                with self.subTest(format=fmt, uploaded=uploaded):
                    self.api.list_files_process.clear()
                    response, refresh = self._submit(fmt, data, uploaded=uploaded)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertIn("image metadata missing or invalid", response.json()["detail"])
                    self.assertEqual(len(self.api.list_files_process), 0)
                    refresh.assert_not_called()

    def test_static_gif_runs_the_shared_limit_check_once(self):
        from roop import consent_record

        data = _animation_data("GIF", frames=1)
        original_check = consent_record.check_decode_limits
        with mock.patch.object(consent_record, "check_decode_limits", wraps=original_check) as check:
            response, _refresh = self._submit("GIF", data, uploaded=False)
        self.assertEqual(response.status_code, 200, response.text)
        check.assert_called_once()
        self.assertEqual(check.call_args.kwargs["frames"], 1)

    def test_webp_loader_checks_memory_before_any_frame_conversion(self):
        from PIL import Image
        from roop import capturer, consent_record

        path = os.path.join(self.tmp.name, "oversize.webp")
        with open(path, "wb") as file:
            file.write(_animation_data("WEBP"))
        with mock.patch.object(capturer, "_awebp_path", None), \
                mock.patch.object(capturer, "_awebp_frames", None), \
                mock.patch.dict(consent_record.DECODE_LIMITS,
                                {"max_animated_decoded_bytes": 1}), \
                mock.patch.object(Image.Image, "convert") as convert:
            self.assertFalse(capturer._load_animated_webp(path))
            convert.assert_not_called()
            self.assertIsNone(capturer._awebp_frames)

    def test_webp_loader_preserves_under_budget_frames(self):
        from roop import capturer, consent_record

        path = os.path.join(self.tmp.name, "small.webp")
        with open(path, "wb") as file:
            file.write(_animation_data("WEBP"))
        peak = 8 * 8 * 3 * (3 + 2)
        with mock.patch.object(capturer, "_awebp_path", None), \
                mock.patch.object(capturer, "_awebp_frames", None), \
                mock.patch.dict(consent_record.DECODE_LIMITS,
                                {"max_animated_decoded_bytes": peak}):
            self.assertTrue(capturer._load_animated_webp(path))
            self.assertEqual(len(capturer._awebp_frames), 3)
            self.assertFalse((capturer._awebp_frames[0] == capturer._awebp_frames[-1]).all())


if __name__ == "__main__":
    unittest.main()
