"""Transactional installation-state tests."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import install_state


class TestInstallState(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.tempdir.name)
        self.paths = {
            "ROOT": root,
            "COMPLETE": root / ".pinokio-install-complete.json",
            "READY": root / ".pinokio-install-ready.json",
            "INCOMPLETE": root / ".pinokio-install-incomplete.json",
            "VERIFICATION": root / ".runtime-verification.json",
        }
        self.patches = [patch.object(install_state, name, value) for name, value in self.paths.items()]
        for item in self.patches:
            item.start()
        self.commit_patch = patch.object(install_state, "repository_commit", return_value="commit-test")
        self.commit_patch.start()

    def tearDown(self):
        self.commit_patch.stop()
        for item in reversed(self.patches):
            item.stop()
        self.tempdir.cleanup()

    def manifest(self):
        return {
            "schema": 3,
            "verification_passed": True,
            "installer_version": install_state.INSTALLER_VERSION,
            "python_version": "3.10",
            "python_executable": "python",
            "platform": "Windows",
            "architecture": "AMD64",
            "gpu_vendor": "nvidia",
            "gpu_name": "RTX test",
            "cuda_version": "12.8",
            "pytorch_version": "2.7.0",
            "onnxruntime_version": "1.23.2",
            "tensorrt_version": "10.9.0.34",
            "ort_provider_list": ["TensorrtExecutionProvider"],
            "tensorrt_session_test_result": "passed",
            "installation_timestamp": "now",
            "repository_commit": "commit-test",
            "dependency_verification_status": "passed",
            "runtime_verification_status": "passed",
            "binary_runtime_compatibility_status": "not_applicable",
            "binary_runtime_compatibility": {"status": "not_applicable"},
        }

    def test_begin_replaces_ready_state_and_records_stage(self):
        self.paths["COMPLETE"].write_text("old", encoding="utf-8")
        self.paths["READY"].write_text("old", encoding="utf-8")
        self.paths["VERIFICATION"].write_text("old", encoding="utf-8")
        install_state.begin("python_requirements")
        state = json.loads(self.paths["INCOMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(state["state"], "in_progress")
        self.assertEqual(state["last_stage"], "python_requirements")
        self.assertFalse(self.paths["COMPLETE"].exists())
        self.assertFalse(self.paths["READY"].exists())
        self.assertFalse(self.paths["VERIFICATION"].exists())

    def test_recover_records_interrupted_stage(self):
        install_state.begin("pytorch_gpu_runtime")
        install_state.recover()
        state = json.loads(self.paths["INCOMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["failed_stage"], "pytorch_gpu_runtime")

    def test_commit_publishes_manifest_and_ready_state_last(self):
        install_state.begin("runtime_verification")
        manifest_path = Path(self.tempdir.name) / ".runtime-verification.json"
        manifest_path.write_text(json.dumps(self.manifest()), encoding="utf-8")
        install_state.commit(str(manifest_path))
        complete = json.loads(self.paths["COMPLETE"].read_text(encoding="utf-8"))
        ready = json.loads(self.paths["READY"].read_text(encoding="utf-8"))
        self.assertEqual(complete["state"], "complete")
        self.assertEqual(complete["schema"], 3)
        self.assertEqual(ready["state"], "ready")
        self.assertFalse(self.paths["INCOMPLETE"].exists())
        self.assertFalse(manifest_path.exists())

    def test_commit_records_runtime_profile_digest_and_survives_probe_failure(self):
        install_state.begin("runtime_verification")
        manifest_path = Path(self.tempdir.name) / ".runtime-verification.json"
        manifest_path.write_text(json.dumps(self.manifest()), encoding="utf-8")
        install_state.commit(str(manifest_path))
        text = self.paths["COMPLETE"].read_text(encoding="utf-8")
        profile = json.loads(text)["runtime_profile"]
        self.assertEqual(profile["distributions"], sorted(profile["distributions"]))
        self.assertEqual(
            profile["distributions_sha256"],
            hashlib.sha256("\n".join(profile["distributions"]).encode("utf-8")).hexdigest(),
        )
        self.assertEqual(profile["gpu_name"], "RTX test")
        self.assertEqual(profile["execution_providers"], ["TensorrtExecutionProvider"])
        self.assertNotIn(json.dumps(str(Path.home()))[1:-1], text)
        # A probe that fails is recorded, and the install still commits.
        install_state.begin("runtime_verification")
        manifest_path.write_text(json.dumps(self.manifest()), encoding="utf-8")
        with patch.object(install_state, "_distribution_lines", side_effect=OSError("boom")):
            install_state.commit(str(manifest_path))
        complete = json.loads(self.paths["COMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(complete["runtime_profile"], {"error": "OSError"})
        self.assertEqual(complete["state"], "complete")

    def test_invalid_commit_keeps_installation_incomplete(self):
        install_state.begin("runtime_verification")
        manifest_path = Path(self.tempdir.name) / ".runtime-verification.json"
        manifest_path.write_text(json.dumps({"schema": 3}), encoding="utf-8")
        with self.assertRaises(install_state.InstallationStateError):
            install_state.commit(str(manifest_path))
        state = json.loads(self.paths["INCOMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["failed_stage"], "manifest_commit")
        self.assertFalse(self.paths["COMPLETE"].exists())

    def _write_valid_manifest(self):
        manifest_path = Path(self.tempdir.name) / ".runtime-verification.json"
        manifest_path.write_text(json.dumps(self.manifest()), encoding="utf-8")
        return manifest_path

    def test_commit_refuses_without_react_build_when_required(self):
        """Pinokio keeps running after a failed shell command, so the build step
        cannot be trusted to have stopped the script; commit must check."""
        install_state.begin("runtime_verification")
        manifest_path = self._write_valid_manifest()
        with self.assertRaises(install_state.InstallationStateError):
            install_state.commit(str(manifest_path), require_react_build=True)
        state = json.loads(self.paths["INCOMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(state["failed_stage"], "react_build")
        self.assertFalse(self.paths["COMPLETE"].exists())
        self.assertFalse(self.paths["READY"].exists())

    def test_commit_refuses_an_empty_react_build(self):
        dist = self.paths["ROOT"] / "react-ui-v2" / "dist"
        dist.mkdir(parents=True)
        (dist / "index.html").write_text("", encoding="utf-8")
        install_state.begin("runtime_verification")
        with self.assertRaises(install_state.InstallationStateError):
            install_state.commit(str(self._write_valid_manifest()), require_react_build=True)
        self.assertFalse(self.paths["COMPLETE"].exists())

    def test_commit_refuses_when_v3_build_is_missing(self):
        dist = self.paths["ROOT"] / "react-ui-v2" / "dist"
        dist.mkdir(parents=True)
        (dist / "index.html").write_text("<!doctype html>", encoding="utf-8")
        install_state.begin("runtime_verification")
        with self.assertRaises(install_state.InstallationStateError):
            install_state.commit(str(self._write_valid_manifest()), require_react_build=True)
        state = json.loads(self.paths["INCOMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(state["failed_stage"], "react_build")
        self.assertFalse(self.paths["COMPLETE"].exists())
        self.assertFalse(self.paths["READY"].exists())

    def test_commit_succeeds_with_react_build_when_required(self):
        for client in ("react-ui-v2", "react-ui-v3"):
            dist = self.paths["ROOT"] / client / "dist"
            dist.mkdir(parents=True)
            (dist / "index.html").write_text("<!doctype html>", encoding="utf-8")
        install_state.begin("runtime_verification")
        install_state.commit(str(self._write_valid_manifest()), require_react_build=True)
        self.assertTrue(self.paths["COMPLETE"].exists())
        self.assertTrue(self.paths["READY"].exists())
        complete = json.loads(self.paths["COMPLETE"].read_text(encoding="utf-8"))
        self.assertEqual(complete["react_build"], "react-ui-v2/dist/index.html")


if __name__ == "__main__":
    unittest.main()
