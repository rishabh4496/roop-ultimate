"""The owner-local rights override: opt-in, exact bytes only, fail closed, never for release."""
import hashlib
import json
import os
import sys
import unittest
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.dirname(APP))

from roop import artifact_registry as ar  # noqa: E402
from roop import model_integrity  # noqa: E402

BYTES = b"owner approved weights"
DIGEST = hashlib.sha256(BYTES).hexdigest()


def _doc(**over):
    doc = {"schema": "roop.owner_local_rights.v1", "approved_by": "owner",
           "scope": "local_machine_only_not_for_release",
           "artifacts": [{"path": "app/models/x.onnx", "size": len(BYTES), "sha256": DIGEST}]}
    doc.update(over)
    return doc


class OwnerLocalRightsTest(unittest.TestCase):
    def _write(self, doc):
        import tempfile
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(doc, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_off_unless_the_env_names_a_file(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ar.OWNER_LOCAL_ENV, None)
            self.assertIsNone(ar.owner_local_approved(DIGEST, len(BYTES)))

    def test_exact_bytes_only(self):
        with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: self._write(_doc())}):
            self.assertIsNotNone(ar.owner_local_approved(DIGEST, len(BYTES)))
            self.assertIsNone(ar.owner_local_approved(DIGEST, len(BYTES) + 1))
            self.assertIsNone(ar.owner_local_approved("0" * 64, len(BYTES)))
            self.assertIsNone(ar.owner_local_approved(None, None))

    def test_any_defect_in_the_file_fails_closed(self):
        for bad in (_doc(approved_by="someone"), _doc(scope="release"), _doc(schema="v0"),
                    _doc(artifacts=[{"path": "p", "size": 0, "sha256": DIGEST}]),
                    _doc(artifacts=[{"path": "p", "size": 3, "sha256": DIGEST.upper()}])):
            with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: self._write(bad)}):
                self.assertIsNone(ar.owner_local_approved(DIGEST, len(BYTES)))
        with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: "no-such-file.json"}):
            self.assertIsNone(ar.owner_local_approved(DIGEST, len(BYTES)))

    def test_admission_still_hashes_the_bytes_on_disk(self):
        root = os.path.dirname(APP)
        target = os.path.join(root, "app", "models", "_owner_local_probe.onnx")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        entry = {"path": "app/models/_owner_local_probe.onnx", "size": len(BYTES), "sha256": DIGEST}
        self.addCleanup(lambda: os.path.exists(target) and os.unlink(target))
        with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: self._write(_doc(artifacts=[entry]))}):
            with open(target, "wb") as fh:
                fh.write(BYTES)
            self.assertEqual(os.path.normcase(model_integrity.require_admitted_model_file(target)),
                             os.path.normcase(target))
            with open(target, "wb") as fh:
                fh.write(b"X" * len(BYTES))                      # same size, other bytes
            with self.assertRaises(model_integrity.DownloadError):
                model_integrity.require_admitted_model_file(target)
        with open(target, "wb") as fh:
            fh.write(BYTES)
        os.environ.pop(ar.OWNER_LOCAL_ENV, None)
        with self.assertRaises(model_integrity.DownloadError):
            model_integrity.require_admitted_model_file(target)

    def test_the_model_loader_accepts_an_approved_file_the_manifest_does_not_list(self):
        from roop import utilities
        folder = os.path.join(os.path.dirname(APP), "app", "models")
        target = os.path.join(folder, "_owner_local_probe.onnx")
        os.makedirs(folder, exist_ok=True)
        self.addCleanup(lambda: os.path.exists(target) and os.unlink(target))
        entry = {"path": "app/models/_owner_local_probe.onnx", "size": len(BYTES), "sha256": DIGEST}

        def load():
            utilities.conditional_download(folder, ["https://example.invalid/_owner_local_probe.onnx"])

        self.assertIsNone(model_integrity.lookup(target))
        with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: self._write(_doc(artifacts=[entry]))}), \
                mock.patch.object(model_integrity, "repair_artifact") as network:
            with self.assertRaises(RuntimeError):
                load()                                           # approved, but not on disk
            with open(target, "wb") as fh:
                fh.write(BYTES)
            load()
            with open(target, "wb") as fh:
                fh.write(b"X" * len(BYTES))                      # same size, other bytes
            with self.assertRaises(RuntimeError):
                load()
            with open(target, "wb") as fh:
                fh.write(BYTES)
            os.environ.pop(ar.OWNER_LOCAL_ENV)                   # opt-in gone
            with self.assertRaises(RuntimeError):
                load()
            with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: self._write(_doc())}), \
                    self.assertRaises(RuntimeError):
                load()                                           # the list names another file
            network.assert_not_called()

    def test_the_sbom_generator_refuses_while_the_override_is_set(self):
        sys.path.insert(0, os.path.join(os.path.dirname(APP), "tools"))
        import gen_sbom
        with mock.patch.dict(os.environ, {ar.OWNER_LOCAL_ENV: "x.json"}), self.assertRaises(SystemExit):
            gen_sbom.main(["--requirements", "app/requirements.txt"])


if __name__ == "__main__":
    unittest.main()
