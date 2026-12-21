"""Regression tests for the P1C review findings."""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import install_state  # noqa: E402

spec = importlib.util.spec_from_file_location("p1c_bootstrap", APP.parent / "portable" / "bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class PortableTests(unittest.TestCase):
    def test_a_first_install_without_disk_space_is_refused(self):
        low = mock.Mock(free=1e9)
        with mock.patch.object(bootstrap.shutil, "disk_usage", return_value=low):
            with mock.patch.object(bootstrap.importlib.util, "find_spec", return_value=None):
                with self.assertRaisesRegex(SystemExit, "not enough disk space"):
                    bootstrap._require_disk_space("nvidia")
                bootstrap._require_disk_space("cpu")  # unmeasured profile: not gated
            with mock.patch.object(bootstrap.importlib.util, "find_spec", return_value=object()):
                bootstrap._require_disk_space("nvidia")  # installed already

    def test_a_broken_ffmpeg_fails_the_encode_decode_check(self):
        broken = mock.Mock(returncode=1, stderr="Unknown encoder 'libx264'")
        with mock.patch.object(bootstrap.subprocess, "run", return_value=broken):
            with self.assertRaisesRegex(SystemExit, "Unknown encoder"):
                bootstrap._smoke_ffmpeg("ffmpeg")

    @unittest.skipUnless(bootstrap.shutil.which("ffmpeg"), "no ffmpeg on PATH")
    def test_the_encode_decode_check_passes_a_real_ffmpeg(self):
        bootstrap._smoke_ffmpeg(bootstrap.shutil.which("ffmpeg"))

    def test_a_url_override_without_a_digest_is_refused_online_too(self):
        with mock.patch.dict(os.environ, {"ROOP_FFMPEG_URL": "https://example.invalid/f.zip",
                                          "ROOP_FFMPEG_SHA256": ""}):
            with self.assertRaises(SystemExit):
                bootstrap.ensure_ffmpeg(offline=False)

    def test_ffmpeg_without_ffprobe_is_not_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "ffmpeg" + bootstrap.EXE).write_bytes(b"x")
            with mock.patch.object(bootstrap, "FFMPEG_DIR", folder), \
                    mock.patch.object(bootstrap, "_ffmpeg_urls", return_value=[]):
                with self.assertRaises(SystemExit):
                    bootstrap.ensure_ffmpeg(offline=True)

    def test_an_altered_ui_build_is_rejected_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            dist = Path(folder, "dist", "assets")
            dist.mkdir(parents=True)
            Path(folder, "dist", "index.html").write_text("ok", encoding="utf-8")
            (dist / "a.js").write_text("one", encoding="utf-8")
            with mock.patch.object(bootstrap, "UI_V2", folder), \
                    mock.patch.object(bootstrap, "WHEELS", str(Path(folder, "w"))), \
                    mock.patch.object(bootstrap, "VENDOR", str(Path(folder, "v"))):
                info = {"files_sha256": bootstrap._bundle_files_sha256()}
                self.assertEqual(sorted(info["files_sha256"]), ["ui/assets/a.js", "ui/index.html"])
                with mock.patch.object(bootstrap, "bundle_info", return_value=info):
                    bootstrap.ensure_ui(offline=True)
                    (dist / "a.js").write_text("two", encoding="utf-8")
                    with self.assertRaises(RuntimeError):
                        bootstrap.ensure_ui(offline=True)


class ManifestPathTests(unittest.TestCase):
    def test_paths_outside_the_project_keep_only_the_file_name(self):
        inside = str(Path(install_state.ROOT) / "app" / "env" / "python.exe")
        self.assertEqual(install_state._portable_path(inside), "app/env/python.exe")
        self.assertEqual(install_state._portable_path(r"C:\Users\someone\py\python.exe"), "python.exe")


if __name__ == "__main__":
    unittest.main()
