"""P7C: updater refusals and recovery, offline check, SBOM and release manifest."""
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app", _ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app import update_manager  # noqa: E402
from app import update_health  # noqa: E402

SHA_A, SHA_B = "a" * 40, "b" * 40


class _Sandbox(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.snapshots = self.root / ".update-snapshots"
        self.snapshots.mkdir()
        for name, value in (("ROOT", self.root), ("SNAPSHOT_ROOT", self.snapshots),
                            ("TRANSACTION_PATH", self.root / ".update-transaction.json")):
            patcher = mock.patch.object(update_manager, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class CurrentSourceRefusals(_Sandbox):
    """With nothing new to fetch, Pinokio still reinstalls packages: refuse that too."""

    def _apply(self, current):
        report = {"available": False, "classification": "SAFE",
                  "publisher_authentication": "NOT_REQUIRED", "current": current}
        with mock.patch.object(update_manager, "_transaction_lock", return_value=nullcontext()), \
                mock.patch.object(update_manager, "_recover_interrupted_transaction", return_value={"ok": True}), \
                mock.patch.object(update_manager, "check", return_value=report), \
                mock.patch.object(update_manager, "_create_snapshot") as snapshot:
            code = update_manager.apply()
        return code, snapshot, update_manager._read_transaction()

    def test_waiting_work_blocks_the_reinstall(self):
        code, snapshot, state = self._apply({"sha": SHA_A, "active_work": ["queue job 1 is PAUSED"]})
        self.assertNotEqual(code, 0)
        snapshot.assert_not_called()
        self.assertIsNone(state)

    def test_changed_tracked_files_block_the_reinstall(self):
        code, snapshot, state = self._apply({"sha": SHA_A, "dirty": True})
        self.assertNotEqual(code, 0)
        snapshot.assert_not_called()
        self.assertIsNone(state)


class InterruptedAtEveryBoundary(_Sandbox):
    def _git(self, head, status=""):
        def git(*args, check=True):
            if args == ("rev-parse", "HEAD"):
                return head
            if args[0] == "status":
                return status
            raise AssertionError(f"unexpected git call: {args}")
        return mock.patch.object(update_manager, "_git", side_effect=git)

    def test_before_activation_recovers_the_same_way_twice(self):
        for phase in ("PREFLIGHT", "SNAPSHOTTING", "STAGING", "ACTIVATING"):
            with self.subTest(phase=phase), self._git(SHA_A):
                update_manager._transaction(phase, current_sha=SHA_A, candidate_sha=SHA_B)
                first = update_manager.recover_interrupted_transaction()
                second = update_manager.recover_interrupted_transaction()
                self.assertEqual(first["status"], "ABORTED_PRE_ACTIVATION")
                self.assertEqual(second["status"], "ABORTED_PRE_ACTIVATION")

    def test_half_finished_activation_is_not_called_recovered(self):
        with self._git(SHA_A, status=" M app/api.py"):
            update_manager._transaction("ACTIVATING", current_sha=SHA_A, candidate_sha=SHA_B)
            with self.assertRaisesRegex(update_manager.UpdateError, "part-way"):
                update_manager.recover_interrupted_transaction()
            self.assertEqual(update_manager._read_transaction()["phase"], "ACTIVATING")


class RollbackIdentity(_Sandbox):
    def test_snapshot_records_the_rights_registry_and_rollback_checks_it(self):
        registry = self.root / "app" / "artifact_registry.json"
        registry.parent.mkdir()
        registry.write_text("{}", encoding="utf-8")
        with mock.patch.object(update_manager, "_run", return_value=None):
            snapshot = update_manager._create_snapshot({"sha": SHA_A})
        metadata = json.loads((snapshot / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["rights_registry_sha256"], update_manager._sha256_lf(registry))

        registry.write_text('{"changed": true}', encoding="utf-8")
        with mock.patch.object(update_manager, "_run", return_value=None), \
                mock.patch.object(update_manager, "_git",
                                  side_effect=lambda *a, check=True: "" if a[0] == "status" else SHA_A), \
                mock.patch.object(update_manager, "_run_health", return_value={"healthy": True}):
            result = update_manager._rollback(snapshot, SHA_A)
        self.assertFalse(result["ok"])
        self.assertIn("rights registry", result["detail"])


class LineEndingConversion(_Sandbox):
    """git's CRLF checkout must not make an unchanged file look changed."""

    def test_an_unchanged_converted_checkout_matches_its_commit(self):
        path = self.root / "app" / "requirements.txt"
        path.parent.mkdir()
        path.write_text("numpy==1.26.4\n", encoding="utf-8", newline="\n")
        for args in (["init", "-q"], ["config", "user.email", "t@example.invalid"], ["config", "user.name", "t"],
                     ["config", "core.autocrlf", "true"], ["add", "-A"], ["commit", "-qm", "a"]):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)
        path.write_bytes(b"numpy==1.26.4\r\n")  # what checkout writes on Windows
        self.assertEqual(update_manager._current_file_hashes()["app/requirements.txt"],
                         update_manager._candidate_file_hashes("HEAD")["app/requirements.txt"])


class ReleaseInputsAreGated(unittest.TestCase):
    def test_launchers_and_model_manifest_are_sensitive(self):
        for name in ("app/model_manifest.json", "install.js", "pinokio.js", "start_react.js"):
            self.assertIn(name, update_manager.SENSITIVE_FILES)


class GeneratedTypes(unittest.TestCase):
    def _source(self, script_exit):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        script = root / "react-ui-v2" / "scripts" / "types-export.mjs"
        script.parent.mkdir(parents=True)
        script.write_text(f"process.exit({script_exit})\n", encoding="utf-8")
        return root

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_current_types_pass_and_stale_types_fail(self):
        self.assertTrue(update_health._generated_types_check(self._source(0))["ok"])
        self.assertFalse(update_health._generated_types_check(self._source(1))["ok"])

    def test_missing_generator_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(update_health._generated_types_check(Path(directory))["ok"])


class CheckStaysOffline(unittest.TestCase):
    """The update check contacts the remote only when asked to."""

    def setUp(self):
        import routes_diagnostics
        self.routes = routes_diagnostics
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.record = Path(directory.name) / "last-check.json"
        self.checks = 0
        outer = self

        class Fake:
            @staticmethod
            def check():
                outer.checks += 1
                return {"classification": "SAFE", "available": False, "reasons": ["up to date"],
                        "current": {"sha": SHA_A}}

            @staticmethod
            def apply_channel_gated():
                return True

        for patcher in (mock.patch.dict(sys.modules, {"update_manager": Fake}),
                        mock.patch.object(self.routes, "_UPDATE_CHECK_RECORD", self.record),
                        mock.patch.object(self.routes, "_installed_commit",
                                          return_value={"sha": SHA_A, "date": None, "branch": "main"}),
                        mock.patch.dict(self.routes._UPDATE_CHECK_CACHE, {"at": 0.0, "value": None}),
                        mock.patch.dict("os.environ", {}, clear=False)):
            patcher.start()
            self.addCleanup(patcher.stop)
        import os
        os.environ.pop("ROOP_OFFLINE", None)

    def test_opening_the_page_does_not_contact_the_remote(self):
        result = self.routes.update_check()
        self.assertEqual(self.checks, 0)
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertIsNone(result["checked_at"])

    def test_offline_shows_the_last_recorded_check_with_its_time(self):
        live = self.routes.update_check(refresh=True)
        self.routes._UPDATE_CHECK_CACHE.update({"at": 0.0, "value": None})
        import os
        os.environ["ROOP_OFFLINE"] = "1"
        result = self.routes.update_check(refresh=True)
        self.assertEqual(self.checks, 1)
        self.assertEqual(result["checked_at"], live["checked_at"])
        self.assertEqual(result["classification"], "SAFE")
        self.assertTrue(any("offline" in reason for reason in result["reasons"]))

    def test_a_record_for_another_installed_commit_is_not_reused(self):
        self.routes.update_check(refresh=True)
        self.routes._UPDATE_CHECK_CACHE.update({"at": 0.0, "value": None})
        with mock.patch.object(self.routes, "_installed_commit",
                               return_value={"sha": SHA_B, "date": None, "branch": "main"}):
            result = self.routes.update_check()
        self.assertIsNone(result["checked_at"])
        self.assertEqual(result["classification"], "UNVERIFIED")


class _Repo(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.repo = self.base / "repo"
        files = {
            "app/requirements.txt": "numpy==1.26.4\nnot-installed-anywhere-x==9.9\n",
            "app/artifact_registry.json": json.dumps({
                "schema_version": 1,
                "artifact_defaults": {"code_license": {"expression": "UNVERIFIED"}, "disposition": "UNVERIFIED"},
                "artifacts": [{"id": "m1", "path": "app/models/m1.onnx", "sha256": "c" * 64,
                               "hash_status": "source-declared"}]}),
            "react-ui-v2/package.json": '{"name": "ui", "version": "1.0.0"}',
            "react-ui-v2/package-lock.json": json.dumps({"lockfileVersion": 3, "packages": {
                "": {"name": "ui"},
                "node_modules/@scope/dep": {"version": "2.0.0", "license": "MIT",
                                            "integrity": "sha512-" + base64.b64encode(b"x" * 64).decode()}}}),
            "react-ui/src/assets/fonts/a.woff2": "font",
            "install.js": "module.exports = {}\n",
            "update_manifest.json": json.dumps({"schema_version": 2, "compatibility": {
                "providers": ["cuda"], "runtime": {"torch": "==2.0.0"},
                "application_contract": {"project_schema": 1, "processing_contract": "segmented-video-v1"}}}),
        }
        for relative, text in files.items():
            path = self.repo / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        for args in (["init", "-q"], ["config", "user.email", "t@example.invalid"],
                     ["config", "user.name", "t"], ["config", "core.autocrlf", "false"],
                     ["remote", "add", "origin", "https://user:secret@example.invalid/org/repo.git"],
                     ["add", "-A"], ["commit", "-qm", "release"]):
            subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)


class Sbom(_Repo):
    def test_lists_locked_dependencies_and_models_without_private_paths(self):
        import gen_sbom
        sbom, mlbom = gen_sbom.build(self.repo)
        self.assertEqual(sbom["bomFormat"], "CycloneDX")
        purls = {item.get("purl") for item in sbom["components"]}
        self.assertIn("pkg:npm/%40scope/dep@2.0.0", purls)
        self.assertIn("pkg:pypi/not-installed-anywhere-x@9.9", purls)
        self.assertTrue(any(item["name"] == "a.woff2" for item in sbom["components"]))
        self.assertEqual([item["name"] for item in mlbom["components"]], ["m1"])
        self.assertEqual(mlbom["components"][0]["type"], "machine-learning-model")
        text = json.dumps([sbom, mlbom])
        self.assertNotIn("secret", text)
        self.assertNotIn(self.base.name, text)
        self.assertIn("UNVERIFIED", text)


class ReleaseManifest(_Repo):
    def setUp(self):
        super().setUp()
        import release_manifest
        from roop import provenance_v2
        self.release = release_manifest
        self.out = self.base / "release"
        self.key = self.base / "publisher.key"
        self.release.build(self.repo, self.out)
        self.release.sign(self.out, self.key)
        private = provenance_v2.Ed25519PrivateKey.from_private_bytes(self.key.read_bytes())
        public = private.public_key().public_bytes_raw()
        self.entry = {"key_id": provenance_v2.key_id_for_public_key(public),
                      "public_key": base64.b64encode(public).decode()}
        self.trust = self.base / "trust.json"
        self._trust([self.entry])

    def _trust(self, keys):
        self.trust.write_text(json.dumps({
            "schema_version": 1, "allowed_origins": ["https://example.invalid/org/repo"],
            "keys": keys}), encoding="utf-8")

    def _verify(self):
        return self.release.verify(self.out, self.repo, self.trust)

    def test_signed_release_verifies_and_covers_the_tree(self):
        result = self._verify()
        self.assertEqual(result["status"], "SAFE", result["problems"])
        manifest = json.loads((self.out / "release-manifest.json").read_text(encoding="utf-8"))
        for name in ("install.js", "react-ui-v2/package-lock.json", "app/artifact_registry.json"):
            self.assertIn(name, manifest["files"])
        self.assertEqual(manifest["device_receipts"]["rtx4070_12gb"]["candidate"], "UNVERIFIED")
        self.assertNotIn("secret", json.dumps(manifest))

    def test_changed_manifest_is_refused(self):
        path = self.out / "release-manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["files"]["install.js"] = "0" * 64
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self._verify()["status"], "MISMATCH")

    def test_unknown_and_revoked_keys_are_not_safe(self):
        self._trust([])
        self.assertEqual(self._verify()["status"], "UNVERIFIED")
        self._trust([dict(self.entry, revoked=True)])
        self.assertEqual(self._verify()["status"], "UNVERIFIED")

    def test_unsigned_release_is_not_safe(self):
        (self.out / "release-manifest.sig.json").unlink()
        self.assertEqual(self._verify()["status"], "UNVERIFIED")

    def test_replaced_sbom_is_refused(self):
        (self.out / "sbom.cdx.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self._verify()["status"], "MISMATCH")

    def test_a_checkout_with_newer_locks_is_refused(self):
        lock = self.repo / "react-ui-v2" / "package-lock.json"
        lock.write_text('{"lockfileVersion": 3, "packages": {}}', encoding="utf-8", newline="\n")
        subprocess.run(["git", "commit", "-qam", "newer lock"], cwd=self.repo, check=True, capture_output=True)
        result = self._verify()
        self.assertEqual(result["status"], "MISMATCH")

    def test_duplicate_fields_and_unknown_schema_are_refused(self):
        path = self.out / "release-manifest.json"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("{", '{"schema": "roop.release.v1",', 1), encoding="utf-8")
        self.assertEqual(self._verify()["status"], "MISMATCH")
        path.write_text('{"schema": "roop.release.v99"}', encoding="utf-8")
        self.assertEqual(self._verify()["status"], "MISMATCH")

    def test_update_signature_satisfies_the_updater(self):
        """The gate Pinokio's Update button goes through can be signed for."""
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, check=True,
                              capture_output=True, text=True).stdout.strip()
        entry = self.release.sign_update(self.repo, head, self.key)
        self.trust.write_text(json.dumps({
            "schema_version": 1, "allowed_origins": ["https://example.invalid/org/repo"],
            **entry}), encoding="utf-8")
        store = update_manager._load_trusted_key_store(self.trust)
        manifest = json.loads((self.repo / "update_manifest.json").read_text(encoding="utf-8"))
        signature = update_manager._load_candidate_signature(head, manifest, store)
        result = update_manager._verify_publisher_signature(
            manifest, signature, head, "https://example.invalid/org/repo.git", store)
        self.assertEqual(result["publisher_authentication"], "VERIFIED",
                         result["publisher_authentication_reason"])

    def test_uncommitted_changes_refuse_a_build(self):
        (self.repo / "install.js").write_text("changed\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.release.build(self.repo, self.base / "again")


def load_tests(loader, tests, pattern):
    """Keep `unittest discover` in step with pytest."""
    return tests


if __name__ == "__main__":
    unittest.main()
