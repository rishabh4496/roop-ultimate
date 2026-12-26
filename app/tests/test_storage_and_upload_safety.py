"""A failed save, a damaged file or a refused upload must not lose or half-change what the user had."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("ROOP_REACT_CLIENT", "1")

CUBE = b"LUT_3D_SIZE 2\n" + b"".join(b"%d %d %d\n" % (r, g, b) for b in (0, 1) for g in (0, 1) for r in (0, 1))


def _png():
    from PIL import Image
    out = BytesIO()
    Image.new("RGB", (64, 64)).save(out, format="PNG")
    return out.getvalue()


class ApiCase(unittest.TestCase):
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

    def test_text_is_refused_for_an_on_off_setting(self):
        self.assertIn("true or false", self.api._validate_settings_payload({"restore_original_mouth": "false"}))
        self.assertIsNone(self.api._validate_settings_payload({"restore_original_mouth": False}))

    def test_settings_sent_before_the_engine_is_ready_are_not_reported_as_saved(self):
        with mock.patch.object(self.api.roop_globals, "CFG", None):
            self.assertEqual(self.client.post("/api/settings", json={"max_threads": 4}).status_code, 503)

    def test_one_refused_target_leaves_the_list_and_the_disk_unchanged(self):
        before = list(self.api.list_files_process)
        kept = []
        real = self.api._save_upload
        with mock.patch.object(self.api, "_save_upload", side_effect=lambda f, **k: kept.append(real(f, **k)) or kept[-1]):
            r = self.client.post("/api/target/add", files=[("files", ("a.png", _png(), "image/png")),
                                                           ("files", ("b.png", b"not a picture", "image/png"))])
        self.assertEqual(r.status_code, 400)
        self.assertEqual(list(self.api.list_files_process), before)
        self.assertEqual(len(kept), 1)
        self.assertFalse(os.path.exists(kept[0]))

    def test_a_damaged_faceset_keeps_the_faces_on_screen(self):
        import routes_facemgr as fm
        with mock.patch.object(fm, "fm_images", ["face"]):
            with mock.patch.object(fm.util, "unzip", side_effect=ValueError("bad zip")), \
                    mock.patch.object(fm, "_save_upload", return_value="x.fsz3d"):
                r = self.client.post("/api/facemgr/faceset", files={"file": ("x.fsz3d", b"x")})
            self.assertEqual(r.status_code, 400)
            self.assertEqual(fm.fm_images, ["face"])

    def test_a_different_lut_with_the_same_name_gets_its_own_file(self):
        from roop import color_grade
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(color_grade, "LUT_DIR", folder):
            names = [self.client.post("/api/lut/upload", files={"file": ("look.cube", body)}).json()["name"]
                     for body in (CUBE, CUBE, CUBE.replace(b"1 1 1", b"1 1 0.5"))]
            self.assertEqual(names, ["look.cube", "look.cube", "look-2.cube"])
            with open(os.path.join(folder, "look.cube"), "rb") as f:
                self.assertEqual(f.read(), CUBE)


class StorageCase(unittest.TestCase):
    def test_a_damaged_settings_file_is_kept(self):
        import settings
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "config.yaml")
            with open(path, "w") as f:
                f.write("max_threads: [3\nprovider: cuda\n")
            settings.Settings(path)
            with open(path + ".damaged") as f:
                self.assertIn("provider: cuda", f.read())

    def test_the_queue_is_unchanged_when_it_cannot_be_saved(self):
        import routes_queue as q
        jobs = [{"id": "a"}, {"id": "b"}]
        state = {**q._queue, "jobs": jobs, "current": None, "running": True}
        with mock.patch.dict(q._queue, state), mock.patch.object(q, "_save", return_value=False):
            for call in (lambda: q.queue_clear({}), lambda: q.queue_remove({"id": "a"}),
                         lambda: q.queue_reorder({"ids": ["b", "a"]})):
                self.assertEqual(call().status_code, 507)
                self.assertEqual(q._queue["jobs"], jobs)
                self.assertTrue(q._queue["running"])

    def test_one_bad_project_file_does_not_hide_the_others(self):
        import project_checkpoint as pc
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pc, "PROJECTS_DIR", folder):
            for name, body in (("a" * 32, []), ("b" * 32, {"id": "b" * 32})):
                with open(os.path.join(folder, name + ".json"), "w") as f:
                    json.dump(body, f)
            self.assertEqual([p["id"] for p in pc.list_projects()], ["b" * 32])


class LutNameCase(unittest.TestCase):
    def test_ffmpeg_opens_a_lut_with_an_apostrophe_in_its_name(self):
        from roop.ffmpeg_path import ffmpeg_binary
        from roop.ffmpeg_writer import FFMPEG_VideoWriter
        from test_nvenc_writer_lut_kwargs import _cmd
        with tempfile.TemporaryDirectory() as folder:
            lut = os.path.join(folder, "Bob's look.cube")
            with open(lut, "wb") as f:
                f.write(CUBE)
            writer = FFMPEG_VideoWriter(os.path.join(folder, "o.mp4"), (64, 64), fps=25.0, lut_path=lut, lut_bake=True)
            for name, command in (("software", writer._build_cmd("libx264")), ("hardware", _cmd(lut, True))):
                with self.subTest(writer=name):
                    chain = next(a for a in command if "lut3d=" in str(a))
                    lut3d = chain[chain.index("lut3d="):].split(":interp=tetrahedral")[0]
                    run = subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:d=0.1",
                                          "-vf", lut3d, "-f", "null", "-"], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
