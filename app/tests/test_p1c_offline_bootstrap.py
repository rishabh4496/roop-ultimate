"""Focused unit tests for P1C offline bootstrap and reproducibility guards."""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import stat
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from portable import bootstrap


class P1COfflineBootstrapTests(unittest.TestCase):
    def test_ensure_ui_offline_missing_dist_fails_closed_without_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            ui_v2 = Path(tmp) / "react-ui-v2"
            ui_v2.mkdir()
            with mock.patch.object(bootstrap, "UI_V2", str(ui_v2)), \
                    mock.patch.object(bootstrap, "WHEELS", tmp), \
                    mock.patch.object(bootstrap.subprocess, "call") as call_mock, \
                    mock.patch.object(bootstrap.shutil, "which") as which_mock:
                with self.assertRaises(SystemExit) as ctx:
                    bootstrap.ensure_ui(offline=True)
            self.assertIn("react-ui-v2/dist", str(ctx.exception))
            call_mock.assert_not_called()
            which_mock.assert_not_called()

    def test_bundle_host_mismatch_rejected(self):
        current = {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        }
        for key, bad_value in (
            ("system", "OtherOS"),
            ("machine", "other-arch"),
            ("python", "0.0.0"),
        ):
            with self.subTest(field=key):
                bad = dict(current)
                bad[key] = bad_value
                with mock.patch.object(bootstrap, "bundle_info", return_value=bad), \
                        mock.patch.object(bootstrap, "install_dependencies") as install_mock, \
                        mock.patch.object(bootstrap, "ensure_ffmpeg") as ffmpeg_mock, \
                        mock.patch.object(bootstrap, "ensure_ui") as ui_mock:
                    with self.assertRaises(SystemExit) as ctx:
                        bootstrap.main(["--offline", "--setup-only"])
                self.assertIn(key, str(ctx.exception))
                install_mock.assert_not_called()
                ffmpeg_mock.assert_not_called()
                ui_mock.assert_not_called()

    def test_failed_verify_ort_prevents_writing_deps_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = root / "app"
            rt = root / "runtime"
            wheels = root / "wheels"
            app.mkdir()
            rt.mkdir()
            wheels.mkdir()
            (app / "requirements.txt").write_text("", encoding="utf-8")
            (app / "provision_runtime.py").write_text("", encoding="utf-8")
            (wheels / "dummy.whl").write_bytes(b"")
            stamp = rt / "deps.json"
            commands = []

            def fake_call(cmd, cwd=None, env=None):
                commands.append(list(cmd))
                if any(str(part) == "verify_ort.py" for part in cmd):
                    return 2
                return 0

            with mock.patch.object(bootstrap, "APP", str(app)), \
                    mock.patch.object(bootstrap, "RT", str(rt)), \
                    mock.patch.object(bootstrap, "WHEELS", str(wheels)), \
                    mock.patch.object(bootstrap, "STAMP", str(stamp)), \
                    mock.patch.object(bootstrap, "hardware_vendor", return_value="cpu"), \
                    mock.patch.object(bootstrap, "uv_exe", return_value="uv"), \
                    mock.patch.object(bootstrap.subprocess, "call", side_effect=fake_call):
                with self.assertRaises(SystemExit):
                    bootstrap.install_dependencies(offline=True, force=True)

            self.assertFalse(stamp.exists())
            verify_cmds = [c for c in commands if any(str(p) == "verify_ort.py" for p in c)]
            self.assertEqual(len(verify_cmds), 1)
            self.assertIn("--require-extras", verify_cmds[0])
            onnxconv_cmds = [c for c in commands if bootstrap.ONNXCONVERTER_PIN in c]
            self.assertEqual(len(onnxconv_cmds), 1)

    def test_extract_binaries_handles_windows_and_posix_separators(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ffmpeg.zip"
            ffmpeg_dir = Path(tmp) / "bin"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr(r"ffmpeg\bin\ffmpeg.exe", b"win-bin")
                zf.writestr("ffmpeg/bin/ffprobe.exe", b"posix-bin")
            with mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)):
                found = bootstrap._extract_binaries(str(archive), ("ffmpeg.exe", "ffprobe.exe"))
            names = sorted(Path(p).name for p in found)
            self.assertEqual(names, ["ffmpeg.exe", "ffprobe.exe"])
            self.assertEqual((ffmpeg_dir / "ffmpeg.exe").read_bytes(), b"win-bin")
            self.assertEqual((ffmpeg_dir / "ffprobe.exe").read_bytes(), b"posix-bin")

    def test_extract_binaries_rejects_unsafe_names_links_and_oversized_members(self):
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            ffmpeg_dir = Path(tmp) / "bin"
            for unsafe in ("../ffmpeg.exe", "/ffmpeg.exe", "C:/ffmpeg.exe"):
                archive = Path(tmp) / (str(abs(hash(unsafe))) + ".zip")
                with zipfile.ZipFile(archive, "w") as zf:
                    zf.writestr(unsafe, b"binary")
                with mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)):
                    with self.assertRaises(RuntimeError):
                        bootstrap._extract_binaries(str(archive), ("ffmpeg.exe",))
                self.assertFalse((ffmpeg_dir / "ffmpeg.exe").exists())

            link_archive = Path(tmp) / "link.zip"
            link = zipfile.ZipInfo("ffmpeg.exe")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(link_archive, "w") as zf:
                zf.writestr(link, "outside.exe")
            with mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)):
                with self.assertRaises(RuntimeError):
                    bootstrap._extract_binaries(str(link_archive), ("ffmpeg.exe",))
            self.assertFalse((ffmpeg_dir / "ffmpeg.exe").exists())

            oversized = Path(tmp) / "oversized.zip"
            with zipfile.ZipFile(oversized, "w") as zf:
                zf.writestr("ffmpeg.exe", b"1234")
            with mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)), \
                    mock.patch.object(bootstrap, "_MAX_FFMPEG_BINARY_BYTES", 3):
                with self.assertRaises(RuntimeError):
                    bootstrap._extract_binaries(str(oversized), ("ffmpeg.exe",))
            self.assertFalse((ffmpeg_dir / "ffmpeg.exe").exists())
            self.assertEqual(list(ffmpeg_dir.glob("*.part")), [])

            tar_link = Path(tmp) / "link.tar"
            with tarfile.open(tar_link, "w") as tf:
                member = tarfile.TarInfo("ffprobe.exe")
                member.type = tarfile.SYMTYPE
                member.linkname = "outside.exe"
                tf.addfile(member)
            with mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)):
                with self.assertRaises(RuntimeError):
                    bootstrap._extract_binaries(str(tar_link), ("ffprobe.exe",))
            self.assertFalse((ffmpeg_dir / "ffprobe.exe").exists())

    def test_verify_sha256_accepts_match_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "archive.zip"
            payload = b"hello-roop"
            target.write_bytes(payload)
            good = hashlib.sha256(payload).hexdigest()
            bootstrap._verify_sha256(str(target), good)
            bootstrap._verify_sha256(str(target), good.upper())
            with self.assertRaises(RuntimeError) as ctx:
                bootstrap._verify_sha256(str(target), "0" * 64)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_download_hash_mismatch_deletes_temp_and_raises_runtime_error(self):
        class _FakeResponse(io.BytesIO):
            headers = {"Content-Length": "4"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "ffmpeg.zip"
            with mock.patch.object(
                bootstrap.urllib.request,
                "urlopen",
                return_value=_FakeResponse(b"data"),
            ):
                with self.assertRaises(RuntimeError):
                    bootstrap._download(
                        "https://example.invalid/ffmpeg.zip",
                        str(dest),
                        expected_sha256="0" * 64,
                    )
            self.assertFalse(dest.exists())
            self.assertFalse(Path(str(dest) + ".part").exists())

    def test_ensure_ffmpeg_offline_rejects_unverified_url_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            vendor = Path(tmp) / "vendor"
            ffmpeg_dir = Path(tmp) / "bin"
            vendor.mkdir()
            env = {"ROOP_FFMPEG_URL": "https://example.invalid/ffmpeg.zip"}
            with mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)), \
                    mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(bootstrap, "_extract_binaries") as extract_mock:
                os.environ.pop("ROOP_FFMPEG_SHA256", None)
                with self.assertRaises(SystemExit) as ctx:
                    bootstrap.ensure_ffmpeg(offline=True)
            self.assertIn("ROOP_FFMPEG_SHA256", str(ctx.exception))
            extract_mock.assert_not_called()

    def test_every_builtin_ffmpeg_url_is_an_immutable_tag_with_a_sha256_pin(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROOP_FFMPEG_URL", None)
            for system, pins in bootstrap.FFMPEG_PINS.items():
                self.assertEqual(bootstrap.FFMPEG_URLS[system], [url for url, _ in pins])
                for url, digest in pins:
                    self.assertNotIn("/download/latest/", url)
                    self.assertRegex(digest, r"^[0-9a-f]{64}$")
                    self.assertEqual(bootstrap._expected_ffmpeg_sha256(url), digest)

    def test_uv_archive_pins_agree_between_bootstrap_run_bat_and_run_sh(self):
        portable = Path(bootstrap.__file__).resolve().parent
        bat = (portable / "run.bat").read_text(encoding="ascii")
        sh = (portable / "run.sh").read_text(encoding="ascii")
        self.assertIn('set "UV_VERSION=%s"' % bootstrap.UV_VERSION, bat)
        self.assertIn("UV_VERSION=%s\n" % bootstrap.UV_VERSION, sh)
        for archive, digest in bootstrap.UV_SHA256.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            if archive == "uv-x86_64-pc-windows-msvc.zip":
                self.assertIn('set "UV_SHA256=%s"' % digest, bat)
            elif archive.endswith(".tar.gz") and "linux" in archive or "apple" in archive:
                self.assertIn("%s) UV_SHA256=%s ;;" % (archive[3:-len(".tar.gz")], digest), sh)
        for name in ("uv-x86_64-pc-windows-msvc.zip", "uv-x86_64-unknown-linux-gnu.tar.gz", "uv-aarch64-apple-darwin.tar.gz"):
            self.assertIn(name, bootstrap.UV_SHA256)

    def test_builtin_ffmpeg_archive_with_the_wrong_bytes_is_rejected_without_any_env_digest(self):
        url, _digest = bootstrap.FFMPEG_PINS["Windows"][0]
        with tempfile.TemporaryDirectory() as tmp:
            vendor = Path(tmp) / "vendor"
            vendor.mkdir()
            (vendor / Path(url).name).write_bytes(b"not the pinned archive")
            with mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "FFMPEG_DIR", str(Path(tmp) / "bin")), \
                    mock.patch.object(bootstrap.platform, "system", return_value="Windows"), \
                    mock.patch.dict(os.environ, {}, clear=False), \
                    mock.patch.object(bootstrap, "_extract_binaries") as extract_mock:
                os.environ.pop("ROOP_FFMPEG_URL", None)
                os.environ.pop("ROOP_FFMPEG_SHA256", None)
                with self.assertRaises(RuntimeError) as ctx:
                    bootstrap.ensure_ffmpeg(offline=True)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))
            extract_mock.assert_not_called()

    def test_ensure_ffmpeg_rejects_latest_url_and_bad_archive_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            vendor = Path(tmp) / "vendor"
            ffmpeg_dir = Path(tmp) / "bin"
            vendor.mkdir()
            latest_env = {
                "ROOP_FFMPEG_URL": "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg.tar.xz",
                "ROOP_FFMPEG_SHA256": "a" * 64,
            }
            with mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)), \
                    mock.patch.dict(os.environ, latest_env, clear=False), \
                    mock.patch.object(bootstrap, "_extract_binaries") as extract_mock:
                with self.assertRaises(RuntimeError) as ctx:
                    bootstrap.ensure_ffmpeg(offline=True)
            self.assertIn("latest", str(ctx.exception))
            extract_mock.assert_not_called()

            archive = vendor / "ffmpeg-8.1.2.zip"
            archive.write_bytes(b"corrupt")
            pin_env = {
                "ROOP_FFMPEG_URL": "https://example.invalid/ffmpeg-8.1.2.zip",
                "ROOP_FFMPEG_SHA256": "b" * 64,
            }
            with mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "FFMPEG_DIR", str(ffmpeg_dir)), \
                    mock.patch.dict(os.environ, pin_env, clear=False), \
                    mock.patch.object(bootstrap, "_extract_binaries") as extract_mock:
                with self.assertRaises(RuntimeError) as ctx:
                    bootstrap.ensure_ffmpeg(offline=True)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))
            extract_mock.assert_not_called()

    def test_bundle_json_wheel_hash_mismatch_rejected_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = root / "app"
            rt = root / "runtime"
            wheels = root / "wheels"
            vendor = root / "vendor"
            for d in (app, rt, wheels, vendor):
                d.mkdir()
            (app / "requirements.txt").write_text("", encoding="utf-8")
            (app / "provision_runtime.py").write_text("", encoding="utf-8")
            whl = wheels / "demo-1.0-py3-none-any.whl"
            whl.write_bytes(b"good-wheel")
            with mock.patch.object(bootstrap, "WHEELS", str(wheels)), \
                    mock.patch.object(bootstrap, "VENDOR", str(vendor)):
                recorded = bootstrap._bundle_files_sha256()
            self.assertEqual(
                recorded["wheels/demo-1.0-py3-none-any.whl"],
                hashlib.sha256(b"good-wheel").hexdigest(),
            )
            (wheels / "bundle.json").write_text(
                json.dumps({"files_sha256": recorded}),
                encoding="utf-8",
            )
            whl.write_bytes(b"tampered-wheel")

            with mock.patch.object(bootstrap, "APP", str(app)), \
                    mock.patch.object(bootstrap, "RT", str(rt)), \
                    mock.patch.object(bootstrap, "WHEELS", str(wheels)), \
                    mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "STAMP", str(rt / "deps.json")), \
                    mock.patch.object(bootstrap, "hardware_vendor", return_value="cpu"), \
                    mock.patch.object(bootstrap, "uv_exe", return_value="uv"), \
                    mock.patch.object(bootstrap.subprocess, "call") as call_mock:
                with self.assertRaises(RuntimeError) as ctx:
                    bootstrap.install_dependencies(offline=True, force=True)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))
            call_mock.assert_not_called()

    def test_offline_bundle_rejects_unlisted_wheels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app, rt, wheels, vendor = (root / name for name in ("app", "runtime", "wheels", "vendor"))
            for folder in (app, rt, wheels, vendor):
                folder.mkdir()
            (app / "requirements.txt").write_text("", encoding="utf-8")
            (app / "provision_runtime.py").write_text("", encoding="utf-8")
            listed = wheels / "listed-1.0-py3-none-any.whl"
            listed.write_bytes(b"listed wheel")
            (wheels / "unlisted-1.0-py3-none-any.whl").write_bytes(b"extra wheel")
            bundle = wheels / "bundle.json"
            bundle.write_text(json.dumps({
                "files_sha256": {"wheels/" + listed.name: hashlib.sha256(listed.read_bytes()).hexdigest()}
            }), encoding="utf-8")
            stamp = rt / "deps.json"
            stamp.write_text(json.dumps({
                "inputs": bootstrap._digest(
                    str(app / "requirements.txt"),
                    str(app / "provision_runtime.py"),
                    os.path.abspath(bootstrap.__file__),
                ),
                "vendor": "cpu",
                "python": platform.python_version(),
                "offline": True,
                "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
            }), encoding="utf-8")

            with mock.patch.object(bootstrap, "APP", str(app)), \
                    mock.patch.object(bootstrap, "RT", str(rt)), \
                    mock.patch.object(bootstrap, "WHEELS", str(wheels)), \
                    mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "STAMP", str(stamp)), \
                    mock.patch.object(bootstrap, "hardware_vendor", return_value="cpu"), \
                    mock.patch.object(bootstrap, "uv_exe", return_value="uv"), \
                    mock.patch.object(bootstrap, "run") as run_mock:
                with self.assertRaises(RuntimeError) as ctx:
                    bootstrap.install_dependencies(offline=True, force=False)
            self.assertIn("unlisted wheel", str(ctx.exception))
            run_mock.assert_not_called()

    def test_dependency_stamp_records_offline_mode_and_bundle_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app, rt, wheels, vendor = (root / name for name in ("app", "runtime", "wheels", "vendor"))
            for folder in (app, rt, wheels, vendor):
                folder.mkdir()
            (app / "requirements.txt").write_text("", encoding="utf-8")
            (app / "provision_runtime.py").write_text("", encoding="utf-8")
            wheel = wheels / "demo-1.0-py3-none-any.whl"
            wheel.write_bytes(b"demo wheel")
            bundle = wheels / "bundle.json"
            bundle.write_text(json.dumps({
                "files_sha256": {"wheels/" + wheel.name: hashlib.sha256(wheel.read_bytes()).hexdigest()}
            }), encoding="utf-8")
            bundle_digest = hashlib.sha256(bundle.read_bytes()).hexdigest()

            with mock.patch.object(bootstrap, "APP", str(app)), \
                    mock.patch.object(bootstrap, "RT", str(rt)), \
                    mock.patch.object(bootstrap, "WHEELS", str(wheels)), \
                    mock.patch.object(bootstrap, "VENDOR", str(vendor)), \
                    mock.patch.object(bootstrap, "STAMP", str(rt / "deps.json")), \
                    mock.patch.object(bootstrap, "hardware_vendor", return_value="cpu"), \
                    mock.patch.object(bootstrap, "uv_exe", return_value="uv"), \
                    mock.patch.object(bootstrap, "run", return_value=0):
                bootstrap.install_dependencies(offline=True, force=True)

            stamp = json.loads((rt / "deps.json").read_text(encoding="utf-8"))
            self.assertIs(stamp["offline"], True)
            self.assertEqual(stamp["bundle_sha256"], bundle_digest)


class P1CBundleIndexAndConstraintTests(unittest.TestCase):
    PIP = ["py", "-m", "pip", "wheel", "--wheel-dir", "W"]

    def test_no_deps_group_with_own_index_does_not_add_pypi(self):
        group = {"packages": ["torch==2.7.0", "torchvision==0.22.0", "xformers"],
                 "index_url": "https://download.pytorch.org/whl/cu128",
                 "no_deps": True}
        command = bootstrap._wheel_command(group, self.PIP)
        self.assertEqual(command[len(self.PIP):len(self.PIP) + 2],
                         ["--index-url", "https://download.pytorch.org/whl/cu128"])
        self.assertNotIn("--extra-index-url", command)
        self.assertNotIn("https://pypi.org/simple", command)
        self.assertIn("--no-deps", command)
        self.assertEqual(command[-3:], ["torch==2.7.0", "torchvision==0.22.0", "xformers"])

    def test_dependency_resolving_group_with_own_index_keeps_pypi(self):
        group = {"packages": ["foo==1.0"], "index_url": "https://example.test/simple"}
        command = bootstrap._wheel_command(group, self.PIP)
        self.assertIn("--extra-index-url", command)
        self.assertEqual(command[command.index("--extra-index-url") + 1],
                         "https://pypi.org/simple")
        self.assertNotIn("--no-deps", command)

    def test_group_without_index_is_unchanged_and_keeps_its_extra_index(self):
        group = {"packages": ["numpy==1.26.4", "https://h.test/x.whl"],
                 "extra_index_url": "https://pypi.nvidia.com/", "no_deps": False}
        command = bootstrap._wheel_command(group, self.PIP)
        self.assertEqual(command, self.PIP + ["--extra-index-url", "https://pypi.nvidia.com/",
                                              "numpy==1.26.4"])
        self.assertNotIn("--index-url", command)

    def test_constraints_record_exact_and_range_specifiers_not_bare_names(self):
        groups = [
            {"packages": ["torch==2.7.0", "xformers>=0.0.20", "onnxruntime!=1.0",
                          "numpy~=1.26", "bare", "https://h.test/a.whl",
                          "tensorrt==10.9.0.34; sys_platform == 'win32'"]},
        ]
        self.assertEqual(bootstrap._constraint_lines(groups), [
            "torch==2.7.0", "xformers>=0.0.20", "onnxruntime!=1.0", "numpy~=1.26",
            "tensorrt==10.9.0.34; sys_platform == 'win32'",
        ])

    def test_constraints_do_not_invent_versions_for_unversioned_packages(self):
        groups = [{"packages": ["xformers", "filelock"]}]
        self.assertEqual(bootstrap._constraint_lines(groups), [])


if __name__ == "__main__":
    unittest.main()
