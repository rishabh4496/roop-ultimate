"""Recognition specs and fail-closed local artifact admission."""

import os
import copy
import json
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import recognition_registry as reg             # noqa: E402


class TestRegistryTable(unittest.TestCase):
    def test_every_spec_is_well_formed(self):
        for key in reg.get_registered_models():
            s = reg.get_model_spec(key)
            self.assertEqual(s.name, key)
            self.assertRegex(s.sha256, r"^[0-9a-f]{64}$", key)
            self.assertTrue(s.url.startswith("https://") and s.filename, key)
            self.assertFalse(os.path.isabs(s.filename), key)
            self.assertIn(s.color_space, ("RGB", "BGR"))
            self.assertTrue(s.description.strip(), "%s has no UI description" % key)
            self.assertEqual((len(s.input_size), len(s.mean), len(s.std)), (2, 3, 3))
            self.assertTrue(all(v > 0 for v in s.std), key)

    def test_filenames_are_safe_relative_paths(self):
        for s in reg.RECOGNITION_REGISTRY.values():
            self.assertNotIn("..", s.filename.replace("\\", "/").split("/"))

    def test_same_filename_means_same_bytes(self):
        """antelopev2/glintr100 share one file; two specs may never disagree about it."""
        seen = {}
        for s in reg.RECOGNITION_REGISTRY.values():
            self.assertEqual(seen.setdefault(s.filename, (s.sha256, s.url)), (s.sha256, s.url), s.filename)

    def test_unknown_model_names_the_valid_ones(self):
        with self.assertRaises(ValueError) as e:
            reg.get_model_spec("nope")
        self.assertIn("default", str(e.exception))

    def test_default_and_adaface_match_the_paths_the_app_reads(self):
        """Registry must reuse what is already on disk, not fork a second copy."""
        self.assertEqual(reg.get_model_spec("default").filename, "buffalo_l/w600k_r50.onnx")
        try:
            from roop import recognizer_adaface as ada
        except ImportError as e:                         # light profile: no cv2/onnxruntime
            self.skipTest(f"recognizer_adaface not importable here: {e}")
        spec = reg.get_model_spec("adaface")
        self.assertEqual(spec.filename, ada.MODEL_FILE)
        self.assertEqual(spec.url, ada.MODEL_URL)


class TestResolver(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
    def test_rights_blocked_models_are_reported_unavailable_without_fetching(self):
        import requests

        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        with mock.patch.object(requests, "get", side_effect=AssertionError("network must not be used")) as get:
            status = reg.model_status("default", models_dir)
            self.assertEqual(status["status"], "blocked")
            self.assertIn("blocked by rights status", status["reason"])
            self.assertFalse(status.get("downloaded", False))
            with self.assertRaisesRegex(RuntimeError, "blocked by rights status"):
                reg.resolve_model_path("default", models_dir)
            get.assert_not_called()

    def test_unlisted_local_file_is_never_reused_or_modified(self):
        import requests

        spec = reg.RecognitionModelSpec(
            name="t", display_name="t", url="https://example.invalid/m.onnx", filename="m.onnx",
            sha256="a" * 64)
        p = mock.patch.dict(reg.RECOGNITION_REGISTRY, {"t": spec})
        p.start()
        self.addCleanup(p.stop)
        path = os.path.join(self.dir, "m.onnx")
        with open(path, "wb") as handle:
            handle.write(b"user-supplied")
        with mock.patch.object(requests, "get", side_effect=AssertionError("network must not be used")) as get:
            with self.assertRaisesRegex(RuntimeError, "outside the repository"):
                reg.resolve_model_path("t", self.dir)
            get.assert_not_called()
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b"user-supplied")

    def test_model_directory_outside_repository_is_unavailable_without_download(self):
        status = reg.model_status("default", os.path.join(self.dir, "models"))
        self.assertEqual(status["status"], "blocked")
        self.assertIn("outside the repository", status["reason"])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "models")))

    def test_admitted_local_model_is_hashed_again_even_with_unchanged_stat(self):
        import hashlib

        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_temp = tempfile.TemporaryDirectory(dir=app_dir)
        self.addCleanup(model_temp.cleanup)
        model_dir = model_temp.name
        path = os.path.join(model_dir, "m.onnx")
        payload = b"admitted-model-bytes"
        with open(path, "wb") as handle:
            handle.write(payload)
        relative = os.path.relpath(path, os.path.dirname(app_dir)).replace(os.sep, "/")
        digest = hashlib.sha256(payload).hexdigest()
        registry_path = os.path.join(app_dir, "artifact_registry.json")
        with open(registry_path, encoding="utf-8") as handle:
            registry_data = json.load(handle)
        record = copy.deepcopy(next(row for row in registry_data["artifacts"] if row["id"] == "user-dfm"))
        record.update({
            "id": "synthetic-recognizer", "aliases": ["synthetic-recognizer-alias"],
            "publisher_revision": "synthetic-test-revision", "path": relative,
            "expected_size_bytes": len(payload), "size_status": "VERIFIED",
            "sha256": digest, "hash_status": "VERIFIED",
            "code_license": {"expression": "Apache-2.0 synthetic test license", "evidence": ["test-license"]},
            "checkpoint_grant": {"expression": "Apache-2.0 synthetic test grant", "evidence": ["test-grant"]},
            "training_data": {"provenance": "documented synthetic fixture", "conditions": "test-only"},
            "unresolved_dependencies": [],
            "permissions": {key: "allowed" for key in
                             ("personal_use", "commercial_use", "redistribution", "modification")},
            "cost_access": {"fee": "zero", "account_or_credentials": "not required",
                            "anonymous_public_access": "yes"},
            "notices": ["synthetic test notice"], "platform_qualification": "qualified",
            "test_qualification": "PASS", "requested_mode": "STRICT_FREE",
            "disposition": "STRICT_FREE", "evidence": ["test-grant", "test-qualification"],
            "retrieval_date": "2027-01-10", "license_review_date": "2027-01-10",
            "rights_evidence_status": "CURRENT",
            "test_platform": {"os": "test-os", "architecture": "x64", "hardware": "synthetic",
                              "runtime": "unit-test", "result": "PASS"},
            "code_license_text_locator": "test/LICENSE", "code_license_text_sha256": "b" * 64,
            "checkpoint_license_text_locator": "test/CHECKPOINT-LICENSE",
            "checkpoint_license_text_sha256": "c" * 64,
        })
        registry_data["artifacts"] = [row for row in registry_data["artifacts"] if row["id"] != "user-dfm"]
        registry_data["artifacts"].append(record)
        admitted_records = reg.artifact_registry.validate_registry(registry_data)
        path_admission = reg.artifact_registry.is_admitted_path
        spec = reg.RecognitionModelSpec(
            name="t", display_name="t", url="https://example.invalid/m.onnx", filename="m.onnx",
            sha256=digest)
        patch_spec = mock.patch.dict(reg.RECOGNITION_REGISTRY, {"t": spec})
        patch_records = mock.patch.object(reg.artifact_registry, "load_registry", return_value=admitted_records)
        patch_admission = mock.patch.object(
            reg.artifact_registry, "is_admitted_path",
            side_effect=lambda candidate, **kwargs: path_admission(candidate, **kwargs))
        for patcher in (patch_spec, patch_records, patch_admission):
            patcher.start()
            self.addCleanup(patcher.stop)

        self.assertEqual(reg.model_status("t", model_dir)["status"], "ready")
        self.assertEqual(reg.resolve_model_path("t", model_dir), os.path.abspath(path))

        mismatched_spec = reg.RecognitionModelSpec(
            name="t", display_name="t", url="https://example.invalid/m.onnx", filename="m.onnx",
            sha256="e" * 64)
        with mock.patch.dict(reg.RECOGNITION_REGISTRY, {"t": mismatched_spec}):
            with self.assertRaisesRegex(RuntimeError, "exact expected size and SHA-256"):
                reg.resolve_model_path("t", model_dir)

        before = os.stat(path)
        with open(path, "wb") as handle:
            handle.write(bytes(byte ^ 1 for byte in payload))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(reg.model_status("t", model_dir)["status"], "corrupt")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            reg.resolve_model_path("t", model_dir)


if __name__ == "__main__":
    unittest.main()
