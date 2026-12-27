import copy
import base64
import hashlib
import io
import json
from contextlib import nullcontext, redirect_stdout
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sys
from pathlib import Path

# `app.update_manager` is only importable when the REPOSITORY ROOT is on sys.path.
# Both documented suite commands must collect this module:
#   from app/ : python -m unittest discover -s tests -t . -p "test_*.py"
#   from root : python -m unittest discover -s app/tests -p "test_*.py"
# Only the second puts the repository root on sys.path, so under the
# app-relative command this module raised ImportError and unittest reported an
# ERROR instead of running its tests -- a whole module silently uncollected on
# one of the two commands the project documents.  Bootstrapping here makes the
# module self-sufficient under either.
# app.update_manager itself imports roop.* from app/, so app/ must be on the
# path too; otherwise this module only collects when an earlier test module
# happened to add it (it was order-dependent under pytest).
_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app import update_manager
from app import install_state


def _state():
    return {
        "python": "3.10.20",
        "platform": "win32",
        "provider": "cuda",
        "available_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "hardware": {"profile": "rtx4070_12gb", "compute_capability": "8.9"},
        "runtime": {
            "torch": "2.7.0+cu128",
            "onnxruntime": "1.23.2",
            "tensorrt": "10.9.0.34",
            "cuda": "12.8",
            "ffmpeg": "ffmpeg version 8.1.2",
        },
        "tracked_file_hashes": {
            path: f"hash-{index}" for index, path in enumerate(update_manager.SENSITIVE_FILES)
        },
        "dirty": False,
        "remote": "https://updates.example.test/roop-ultimate.git",
    }


def _manifest(state):
    return {
        "schema_version": update_manager.MANIFEST_SCHEMA_VERSION,
        "activation": "fast_forward_only",
        "compatibility": {
            "platforms": ["win32"],
            "python": {"min": "3.10", "max": "3.13"},
            "providers": ["cuda", "tensorrt", "cpu"],
            "hardware_profiles": ["rtx4070_12gb", "rtx3060_laptop_6gb"],
            "gpu_architectures": ["8.9", "8.6"],
            "application_contract": {
                "project_schema": 1,
                "processing_contract": "segmented-video-v1",
            },
            "application_requirements": {"policy": "unchanged"},
            "models": {"policy": "unchanged"},
            "runtime": {
                "torch": "==2.7.0+cu128",
                "onnxruntime": "==1.23.2",
                "tensorrt": "==10.9.0.34",
                "cuda": "==12.8",
            },
        },
        "critical_runtime_changes": [],
        "dependency_changes": [],
        "model_changes": [],
        "tracked_file_hashes": copy.deepcopy(state["tracked_file_hashes"]),
    }


class UpdateManagerTests(unittest.TestCase):
    def _publisher_fixture(self, *, remote="https://updates.example.test/roop-ultimate.git",
                           candidate="a" * 40):
        from roop import provenance_v2
        private = provenance_v2.new_signing_key()
        public = provenance_v2.public_key_bytes(private)
        key_id = provenance_v2.key_id_for_public_key(public)
        manifest = _manifest(_state())
        signer = provenance_v2.Ed25519PrivateKey.from_private_bytes(private)
        signature = signer.sign(update_manager._candidate_commit_binding(manifest, candidate))
        signature_doc = {"schema_version": 1, "algorithm": "Ed25519", "key_id": key_id,
                         "candidate_sha": candidate,
                         "manifest_sha256": hashlib.sha256(
                             provenance_v2._canonical(manifest)).hexdigest(),
                         "signature": base64.b64encode(signature).decode("ascii")}
        trusted = {"allowed_origins": frozenset({"https://updates.example.test/roop-ultimate"}),
                   "keys": {key_id: public}, "revoked_keys": frozenset(),
                   "release_signatures": (signature_doc,)}
        current = _state()
        current["remote"] = remote
        return manifest, signature_doc, trusted, current

    def test_explicit_compatible_manifest_is_safe(self):
        state = _state()
        result = update_manager.evaluate_manifest(_manifest(state), "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertEqual(result["publisher_authentication"], "UNVERIFIED")
        report = update_manager._text_report(result)
        self.assertIn("Publisher authentication: UNVERIFIED", report)
        self.assertIn("apply also requires verified publisher authentication", report)

    def test_trusted_ed25519_signature_and_allowlisted_https_origin_admit_candidate(self):
        manifest, signature_doc, trusted, current = self._publisher_fixture()
        result = update_manager.evaluate_manifest(
            manifest, "a" * 40, current, current["tracked_file_hashes"],
            signature_doc=signature_doc, trusted_store=trusted)
        self.assertEqual(result["publisher_authentication"], "VERIFIED")
        self.assertEqual(result["publisher_origin_authentication"], "VERIFIED")
        self.assertEqual(result["classification"], "SAFE", "\\n".join(result["reasons"]))

        copied = dict(signature_doc, candidate_sha="c" * 40)
        copied_result = update_manager.evaluate_manifest(
            manifest, "c" * 40, current, current["tracked_file_hashes"],
            signature_doc=copied, trusted_store=trusted)
        self.assertEqual(copied_result["publisher_authentication"], "UNVERIFIED")

    def test_publisher_signature_tampering_unknown_and_revoked_keys_fail_closed(self):
        manifest, signature_doc, trusted, current = self._publisher_fixture()
        changed = copy.deepcopy(manifest)
        changed["dependency_changes"] = ["tampered"]
        invalid = update_manager.evaluate_manifest(
            changed, "a" * 40, current, current["tracked_file_hashes"],
            signature_doc=signature_doc, trusted_store=trusted)
        self.assertEqual(invalid["publisher_authentication"], "UNVERIFIED")

        unknown_doc = dict(signature_doc, key_id="ed25519-unknown")
        unknown = update_manager.evaluate_manifest(
            manifest, "a" * 40, current, current["tracked_file_hashes"],
            signature_doc=unknown_doc, trusted_store=trusted)
        self.assertEqual(unknown["publisher_authentication"], "UNVERIFIED")
        self.assertIn("unknown", unknown["publisher_authentication_reason"])

        revoked = dict(trusted, keys={}, revoked_keys=frozenset({signature_doc["key_id"]}))
        revoked_result = update_manager.evaluate_manifest(
            manifest, "a" * 40, current, current["tracked_file_hashes"],
            signature_doc=signature_doc, trusted_store=revoked)
        self.assertEqual(revoked_result["publisher_authentication"], "UNVERIFIED")
        self.assertIn("revoked", revoked_result["publisher_authentication_reason"])

        wrong_sha = update_manager.evaluate_manifest(
            manifest, "c" * 40, current, current["tracked_file_hashes"],
            signature_doc=signature_doc, trusted_store=trusted)
        self.assertEqual(wrong_sha["publisher_authentication"], "UNVERIFIED")
        self.assertIn("candidate SHA", wrong_sha["publisher_authentication_reason"])

    def test_publisher_requires_exact_allowlisted_https_origin(self):
        manifest, signature_doc, trusted, current = self._publisher_fixture()
        for remote in ("http://updates.example.test/roop-ultimate.git",
                       "https://updates.example.test/other.git",
                       "https://user@updates.example.test/roop-ultimate.git"):
            current["remote"] = remote
            result = update_manager.evaluate_manifest(
                manifest, "a" * 40, current, current["tracked_file_hashes"],
                signature_doc=signature_doc, trusted_store=trusted)
            self.assertEqual(result["publisher_authentication"], "UNVERIFIED", remote)
            self.assertEqual(result["publisher_origin_authentication"], "UNVERIFIED", remote)

    def test_candidate_report_does_not_contact_unallowlisted_remote(self):
        state = _state()
        state.update({"branch": "main", "sha": "a" * 40,
                      "remote": "http://updates.example.test/roop-ultimate.git"})
        with mock.patch.object(update_manager, "_load_trusted_key_store", return_value={
                "allowed_origins": frozenset({"https://updates.example.test/roop-ultimate"}),
                "keys": {}, "revoked_keys": frozenset()}), \
                mock.patch.object(update_manager, "_run") as run:
            result = update_manager._candidate_report(state)
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertIn("remote was not contacted", result["reasons"][0])
        run.assert_not_called()

    def test_external_trust_store_requires_allowlist_and_stays_outside_repo(self):
        with tempfile.TemporaryDirectory() as directory:
            trust_path = Path(directory).resolve() / "trusted-keys.json"
            trust_path.write_text(json.dumps({"schema_version": 1, "allowed_origins": [], "keys": []}),
                                  encoding="utf-8")
            with mock.patch.dict(update_manager.os.environ,
                                 {update_manager.TRUSTED_KEY_STORE_ENV: str(trust_path)}):
                with self.assertRaisesRegex(update_manager.UpdateError, "allowed_origins"):
                    update_manager._load_trusted_key_store()

        with tempfile.TemporaryDirectory(dir=update_manager.ROOT, prefix=".test-trust-") as local_dir:
            inside_repo = Path(local_dir) / "trusted-keys.json"
            inside_repo.write_text(json.dumps({"schema_version": 1,
                                               "allowed_origins": ["https://x.test/repo"], "keys": []}),
                                   encoding="utf-8")
            with mock.patch.dict(update_manager.os.environ,
                                 {update_manager.TRUSTED_KEY_STORE_ENV: str(inside_repo)}):
                with self.assertRaisesRegex(update_manager.UpdateError, "outside the update tree"):
                    update_manager._load_trusted_key_store()

    def test_external_trust_store_key_drives_real_signature_verification(self):
        from roop import provenance_v2
        private = provenance_v2.new_signing_key()
        public = provenance_v2.public_key_bytes(private)
        key_id = provenance_v2.key_id_for_public_key(public)
        state = _state()
        manifest = _manifest(state)
        candidate = "a" * 40
        signer = provenance_v2.Ed25519PrivateKey.from_private_bytes(private)
        signature = signer.sign(update_manager._candidate_commit_binding(manifest, candidate))
        signature_doc = {"schema_version": 1, "algorithm": "Ed25519", "key_id": key_id,
                         "candidate_sha": candidate,
                         "manifest_sha256": hashlib.sha256(
                             provenance_v2._canonical(manifest)).hexdigest(),
                         "signature": base64.b64encode(signature).decode("ascii")}
        with tempfile.TemporaryDirectory() as directory:
            trust_path = Path(directory).resolve() / "trusted-keys.json"
            trust_path.write_text(json.dumps({
                "schema_version": 1,
                "allowed_origins": ["https://updates.example.test/roop-ultimate"],
                "keys": [{"key_id": key_id,
                          "public_key": base64.b64encode(public).decode("ascii"),
                          "revoked": False}],
                "release_signatures": [signature_doc],
            }), encoding="utf-8")
            state["remote"] = "https://updates.example.test/roop-ultimate.git"
            with mock.patch.dict(update_manager.os.environ,
                                 {update_manager.TRUSTED_KEY_STORE_ENV: str(trust_path)}):
                store = update_manager._load_trusted_key_store()
            loaded_signature = update_manager._load_candidate_signature(candidate, manifest, store)
            result = update_manager.evaluate_manifest(
                manifest, candidate, state, state["tracked_file_hashes"],
                signature_doc=loaded_signature, trusted_store=store)
        self.assertEqual(result["publisher_authentication"], "VERIFIED")
        self.assertEqual(result["classification"], "SAFE", "\n".join(result["reasons"]))

    def test_detached_release_attestation_binds_real_git_commit_and_tag(self):
        from roop import provenance_v2
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            repo = base / "release-repo"
            repo.mkdir()
            env = {key: value for key, value in update_manager.os.environ.items()
                   if not key.startswith("GIT_CONFIG_")}

            def git(*args):
                result = subprocess.run(["git", "-C", str(repo), *args], env=env,
                                        capture_output=True, text=True, check=True)
                return result.stdout.strip()

            git("init")
            state = _state()
            manifest = _manifest(state)
            (repo / update_manager.MANIFEST_PATH).write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8")
            (repo / "release-code.py").write_text("release = 1\n", encoding="utf-8")
            git("add", ".")
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=Release Test",
                            "-c", "user.email=release@example.test", "commit", "-m", "release one"],
                           env=env, capture_output=True, text=True, check=True)
            first_sha = git("rev-parse", "HEAD")
            git("tag", "v5-release-one")

            (repo / "release-code.py").write_text("release = 2\n", encoding="utf-8")
            git("add", ".")
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=Release Test",
                            "-c", "user.email=release@example.test", "commit", "-m", "release two"],
                           env=env, capture_output=True, text=True, check=True)
            second_sha = git("rev-parse", "HEAD")
            git("tag", "v5-release-two")
            self.assertNotEqual(first_sha, second_sha)
            self.assertEqual(git("rev-parse", "v5-release-one"), first_sha)

            private = provenance_v2.new_signing_key()
            public = provenance_v2.public_key_bytes(private)
            key_id = provenance_v2.key_id_for_public_key(public)
            signer = provenance_v2.Ed25519PrivateKey.from_private_bytes(private)
            claim = {
                "schema_version": 1, "algorithm": "Ed25519", "key_id": key_id,
                "candidate_sha": first_sha,
                "manifest_sha256": hashlib.sha256(provenance_v2._canonical(manifest)).hexdigest(),
            }
            claim["signature"] = base64.b64encode(
                signer.sign(update_manager._candidate_commit_binding(manifest, first_sha))).decode("ascii")
            trust_path = base / "trusted-release-store.json"
            trust_path.write_text(json.dumps({
                "schema_version": 1,
                "allowed_origins": ["https://updates.example.test/roop-ultimate"],
                "keys": [{"key_id": key_id, "public_key": base64.b64encode(public).decode("ascii")}],
                "release_signatures": [claim],
            }), encoding="utf-8")
            with mock.patch.dict(update_manager.os.environ,
                                 {update_manager.TRUSTED_KEY_STORE_ENV: str(trust_path)}):
                trusted = update_manager._load_trusted_key_store()
            committed_manifest = json.loads(git("show", f"{first_sha}:{update_manager.MANIFEST_PATH}"))
            detached = update_manager._load_candidate_signature(first_sha, committed_manifest, trusted)
            current = dict(state, remote="https://updates.example.test/roop-ultimate.git")
            valid = update_manager.evaluate_manifest(
                committed_manifest, first_sha, current, current["tracked_file_hashes"],
                signature_doc=detached, trusted_store=trusted)
            copied = update_manager._load_candidate_signature(second_sha, committed_manifest, trusted)
            invalid = update_manager.evaluate_manifest(
                committed_manifest, second_sha, current, current["tracked_file_hashes"],
                signature_doc=copied, trusted_store=trusted)
        self.assertEqual(valid["publisher_authentication"], "VERIFIED")
        self.assertEqual(valid["classification"], "SAFE", "\n".join(valid["reasons"]))
        self.assertIsNone(copied)
        self.assertEqual(invalid["publisher_authentication"], "UNVERIFIED")

    def test_unknown_provider_is_not_safe(self):
        state = _state()
        state["provider"] = None
        result = update_manager.evaluate_manifest(_manifest(state), "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertTrue(any("provider" in item for item in result["reasons"]))

    def test_critical_runtime_change_requires_review(self):
        state = _state()
        manifest = _manifest(state)
        manifest["critical_runtime_changes"] = ["onnxruntime 1.24"]
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")

    def test_provider_mismatch_is_incompatible(self):
        state = _state()
        manifest = _manifest(state)
        manifest["compatibility"]["providers"] = ["cpu"]
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "INCOMPATIBLE")

    def test_provider_unavailable_in_current_onnx_runtime_is_incompatible(self):
        state = _state()
        state["available_providers"] = ["CPUExecutionProvider"]
        result = update_manager.evaluate_manifest(_manifest(state), "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "INCOMPATIBLE")

    def test_cuda_mismatch_is_incompatible(self):
        state = _state()
        state["runtime"]["cuda"] = "12.4"
        result = update_manager.evaluate_manifest(_manifest(state), "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "INCOMPATIBLE")

    def test_missing_mandatory_hardware_profile_is_incompatible(self):
        state = _state()
        manifest = _manifest(state)
        manifest["compatibility"]["hardware_profiles"] = ["rtx4070_12gb"]
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "INCOMPATIBLE")

    def test_missing_mandatory_gpu_architecture_is_incompatible(self):
        state = _state()
        manifest = _manifest(state)
        manifest["compatibility"]["gpu_architectures"] = ["8.9"]
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "INCOMPATIBLE")

    def test_missing_model_policy_is_unverified(self):
        state = _state()
        manifest = _manifest(state)
        del manifest["compatibility"]["models"]
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")

    def test_sensitive_dependency_change_requires_review(self):
        state = _state()
        manifest = _manifest(state)
        candidate = copy.deepcopy(state["tracked_file_hashes"])
        candidate["app/requirements.txt"] = "new-hash"
        manifest["tracked_file_hashes"] = candidate
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, candidate)
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertTrue(any("requirements.txt" in item for item in result["reasons"]))

    def test_persisted_work_requires_review(self):
        state = _state()
        state["active_work"] = ["project demo is PAUSED"]
        result = update_manager.evaluate_manifest(_manifest(state), "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertTrue(any("PAUSED" in item for item in result["reasons"]))

    def test_schema_1_manifest_is_unverified(self):
        # Schema 1 bound identity to a source_commit no committed file can
        # satisfy; the checker does not accept it.
        state = _state()
        manifest = _manifest(state)
        manifest["schema_version"] = 1
        manifest["source_commit"] = "a" * 40
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")

    def test_manifest_hash_not_in_candidate_tree_is_unverified(self):
        # The identity binding: every declared hash must be the fetched tree's.
        state = _state()
        manifest = _manifest(state)
        manifest["tracked_file_hashes"]["app/requirements.txt"] = "not-the-tree"
        result = update_manager.evaluate_manifest(manifest, "a" * 40,
                                                   state, state["tracked_file_hashes"])
        self.assertEqual(result["classification"], "UNVERIFIED")
        self.assertTrue(any("requirements.txt" in item for item in result["reasons"]))

    def test_invalid_manifest_is_unverified(self):
        result = update_manager.evaluate_manifest(None, "a" * 40, _state())
        self.assertEqual(result["classification"], "UNVERIFIED")

    def test_snapshot_contains_git_identity_and_config_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "app" / "config.yaml"
            config.parent.mkdir()
            config.write_text("provider: cuda\n", encoding="utf-8")
            current = _state()
            current["sha"] = "a" * 40
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "_run", return_value=None):
                snapshot = update_manager._create_snapshot(current)
            metadata = __import__("json").loads(
                (snapshot / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["prior_commit"], "a" * 40)
            self.assertTrue((snapshot / "config.yaml").is_file())
            self.assertEqual(metadata["files"]["app/config.yaml"]["sha256"],
                             update_manager._sha256_file(config))

    def test_apply_does_not_report_success_before_post_health(self):
        candidate = "b" * 40
        report = {"available": True, "classification": "SAFE", "publisher_authentication": "VERIFIED",
                  "candidate_ref": "origin/main", "candidate_sha": candidate,
                  "current": {"sha": "a" * 40}}
        fake_snapshot = Path("snapshot-under-test")
        health_failure = {"healthy": False, "checks": [{"name": "inference", "ok": False}]}
        with mock.patch.object(update_manager, "_read_transaction", return_value=None), \
                mock.patch.object(update_manager, "_recover_interrupted_transaction", return_value={"ok": True}), \
                mock.patch.object(update_manager, "check", return_value=report), \
                mock.patch.object(update_manager, "_transaction"), \
                mock.patch.object(update_manager, "_run_health",
                                  side_effect=[{"healthy": True}, health_failure]), \
                mock.patch.object(update_manager, "_create_snapshot", return_value=fake_snapshot), \
                mock.patch.object(update_manager, "_stage_candidate", return_value={"health": {"healthy": True}}), \
                mock.patch.object(update_manager, "_record_snapshot"), \
                mock.patch.object(update_manager, "_rollback", return_value={"ok": True, "detail": "restored"}) as rollback_mock, \
                mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                mock.patch.object(update_manager, "_git", side_effect=["a" * 40, "", "b" * 40, "b" * 40]):
            result = update_manager.apply()
        self.assertEqual(result, 3)
        rollback_mock.assert_called_once_with(fake_snapshot, "a" * 40)

    def test_unexpected_post_activation_error_rolls_back_and_emits_failure_marker(self):
        candidate = "b" * 40
        report = {"available": True, "classification": "SAFE", "publisher_authentication": "VERIFIED",
                  "candidate_ref": "origin/main", "candidate_sha": candidate,
                  "current": {"sha": "a" * 40}}
        snapshot = Path("snapshot-under-test")
        output = io.StringIO()
        with mock.patch.object(update_manager, "_read_transaction", return_value=None), \
                mock.patch.object(update_manager, "_recover_interrupted_transaction", return_value={"ok": True}), \
                mock.patch.object(update_manager, "check", return_value=report), \
                mock.patch.object(update_manager, "_transaction"), \
                mock.patch.object(update_manager, "_run_health",
                                  side_effect=[{"healthy": True}, RuntimeError("unexpected health crash")]), \
                mock.patch.object(update_manager, "_create_snapshot", return_value=snapshot), \
                mock.patch.object(update_manager, "_stage_candidate", return_value={"health": {"healthy": True}}), \
                mock.patch.object(update_manager, "_record_snapshot"), \
                mock.patch.object(update_manager, "_rollback", return_value={"ok": True, "detail": "restored"}) as rollback_mock, \
                mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                mock.patch.object(update_manager, "_git", side_effect=["a" * 40, "", candidate, candidate]), \
                redirect_stdout(output):
            result = update_manager.apply()
        self.assertEqual(result, 3)
        self.assertIn("[update] FAIL", output.getvalue())
        rollback_mock.assert_called_once_with(snapshot, "a" * 40)

    def test_interrupted_post_activation_transaction_rolls_back_once(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot_root = root / "snapshots"
            snapshot = snapshot_root / "update"
            snapshot.mkdir(parents=True)
            transaction_path = root / ".update-transaction.json"
            backup_ref = "refs/roop-update-backups/test"
            (snapshot / "snapshot.json").write_text(
                __import__("json").dumps({"schema_version": 1, "prior_commit": prior,
                                           "backup_ref": backup_ref, "files": {}, "absent_files": []}),
                encoding="utf-8")
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", snapshot_root), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path):
                update_manager._transaction("POST_UPDATE_HEALTH", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(snapshot))

                def git(*args, check=True):
                    if args == ("rev-parse", "HEAD"):
                        return candidate
                    if args == ("rev-parse", backup_ref):
                        return prior
                    raise AssertionError(f"unexpected git call: {args}")

                with mock.patch.object(update_manager, "_git", side_effect=git), \
                        mock.patch.object(update_manager, "_rollback",
                                          return_value={"ok": True, "detail": "restored"}) as rollback_mock, \
                        mock.patch.object(update_manager, "_record_snapshot"):
                    first = update_manager.recover_interrupted_transaction()
                    second = update_manager.recover_interrupted_transaction()
            self.assertTrue(first["ok"])
            self.assertEqual(first["status"], "ROLLED_BACK")
            self.assertEqual(second["status"], "ROLLED_BACK")
            rollback_mock.assert_called_once_with(snapshot, prior)

    def test_interrupted_transaction_refuses_snapshot_outside_owned_root(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot_root = root / "snapshots"
            snapshot_root.mkdir()
            transaction_path = root / ".update-transaction.json"
            outside_snapshot = root / "not-an-updater-snapshot"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", snapshot_root), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path):
                update_manager._transaction("POST_UPDATE_HEALTH", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(outside_snapshot))
                with mock.patch.object(update_manager, "_git", return_value=candidate), \
                        mock.patch.object(update_manager, "_rollback") as rollback_mock:
                    with self.assertRaises(update_manager.UpdateError):
                        update_manager.recover_interrupted_transaction()
                rollback_mock.assert_not_called()

    def test_non_safe_apply_candidate_emits_failure_marker(self):
        output = io.StringIO()
        with mock.patch.object(update_manager, "_read_transaction", return_value=None), \
                mock.patch.object(update_manager, "_recover_interrupted_transaction", return_value={"ok": True}), \
                mock.patch.object(update_manager, "check", return_value={
                    "available": True, "classification": "UNVERIFIED", "reasons": ["unknown key"]}), \
                redirect_stdout(output):
            result = update_manager.apply()
        self.assertEqual(result, 2)
        self.assertIn("[update] FAIL", output.getvalue())

    def test_apply_refuses_unsigned_candidate_even_when_compatibility_is_safe(self):
        output = io.StringIO()
        report = {"available": True, "classification": "SAFE",
                  "publisher_authentication": "UNVERIFIED",
                  "candidate_sha": "b" * 40, "current": {"sha": "a" * 40}}
        with mock.patch.object(update_manager, "_read_transaction", return_value=None), \
                mock.patch.object(update_manager, "_recover_interrupted_transaction", return_value={"ok": True}), \
                mock.patch.object(update_manager, "check", return_value=report), \
                mock.patch.object(update_manager, "_create_snapshot") as snapshot_mock, \
                redirect_stdout(output):
            result = update_manager.apply()
        self.assertEqual(result, 2)
        self.assertIn("publisher authentication is unverified", output.getvalue())
        snapshot_mock.assert_not_called()

    def test_stage_refuses_a_staging_root_outside_repository(self):
        candidate = "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "repo"
            root.mkdir()
            outside = Path(directory).resolve() / "outside-staging"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "STAGING_ROOT", outside), \
                    mock.patch.object(update_manager, "_run") as run_mock:
                with self.assertRaises(update_manager.UpdateError):
                    update_manager._stage_candidate(candidate, candidate, root)
            run_mock.assert_not_called()

    def test_stage_refuses_a_symlinked_staging_root(self):
        candidate = "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "repo"
            outside = Path(directory).resolve() / "outside-staging"
            root.mkdir()
            outside.mkdir()
            link = root / ".update-staging"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"directory symlinks are unavailable in this environment: {exc}")
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "STAGING_ROOT", link), \
                    mock.patch.object(update_manager, "_run") as run_mock:
                with self.assertRaises(update_manager.UpdateError):
                    update_manager._stage_candidate(candidate, candidate, root)
            run_mock.assert_not_called()

    def test_manifest_integrity_is_the_gated_question(self):
        # Valid = evaluable by any machine: schema, activation and every hash
        # equal to the fetched tree. Compatibility with THIS machine is not
        # part of it, so a foreign provider still reads as gated.
        state = _state()
        manifest = _manifest(state)
        self.assertTrue(update_manager.manifest_integrity(manifest, state["tracked_file_hashes"])["valid"])
        stale = copy.deepcopy(state["tracked_file_hashes"])
        stale["torch.js"] = "tree-moved-on"
        verdict = update_manager.manifest_integrity(manifest, stale)
        self.assertFalse(verdict["valid"])
        self.assertTrue(verdict["present"])
        self.assertTrue(any("torch.js" in item for item in verdict["problems"]))
        missing = update_manager.manifest_integrity(None, stale)
        self.assertEqual((missing["present"], missing["valid"]), (False, False))

    def test_report_names_an_ungated_newer_commit(self):
        """Remote ahead, no manifest at the candidate: the report must say a
        newer commit EXISTS and that it is not gated -- with its date -- rather
        than collapsing to an anonymous UNVERIFIED."""
        state = _state()
        state.update({"branch": "main", "sha": "a" * 40, "remote": "https://example/repo",
                      "date": "2026-09-01T00:00:00+00:00"})
        candidate = "b" * 40

        def fake_run(command, cwd=None, check=True, timeout=None):
            if command[:2] == ["git", "ls-remote"]:
                return mock.Mock(returncode=0, stdout=f"{candidate}\trefs/heads/main\n")
            if command[:2] == ["git", "fetch"]:
                return mock.Mock(returncode=0, stdout="")
            if command[:3] == ["git", "rev-parse", "--verify"]:
                return mock.Mock(returncode=0, stdout=f"{candidate}\n")
            if command[:2] == ["git", "merge-base"]:
                return mock.Mock(returncode=0, stdout="")
            raise AssertionError(f"unexpected command {command}")

        with mock.patch.object(update_manager, "_load_trusted_key_store", return_value={
                "allowed_origins": frozenset({"https://example/repo"}),
                "keys": {}, "revoked_keys": frozenset()}), \
                mock.patch.object(update_manager, "_run", side_effect=fake_run), \
                mock.patch.object(update_manager, "_load_candidate_manifest", return_value=None), \
                mock.patch.object(update_manager, "_candidate_file_hashes", return_value={}), \
                mock.patch.object(update_manager, "_commit_date", return_value="2026-09-21T12:00:00+00:00"):
            report = update_manager._candidate_report(state)
        self.assertTrue(report["available"])
        self.assertEqual(report["classification"], "UNVERIFIED")
        self.assertEqual(report["candidate_sha"], candidate)
        self.assertEqual(report["candidate_date"], "2026-09-21T12:00:00+00:00")
        self.assertFalse(report["candidate_manifest"]["present"])
        self.assertFalse(report["candidate_manifest"]["valid"])

    def test_candidate_report_binds_checks_to_sha_after_remote_ref_moves(self):
        state = _state()
        state.update({"branch": "main", "sha": "a" * 40, "remote": "https://example/repo"})
        advertised_sha, fetched_sha = "b" * 40, "c" * 40
        seen = []

        def fake_run(command, cwd=None, check=True, timeout=None):
            if command[:2] == ["git", "ls-remote"]:
                return mock.Mock(returncode=0, stdout=f"{advertised_sha}\trefs/heads/main\n")
            if command[:2] == ["git", "fetch"]:
                return mock.Mock(returncode=0, stdout="")
            if command[:3] == ["git", "rev-parse", "--verify"]:
                return mock.Mock(returncode=0, stdout=f"{fetched_sha}\n")
            if command[:2] == ["git", "merge-base"]:
                self.assertEqual(command[-1], fetched_sha)
                return mock.Mock(returncode=0, stdout="")
            raise AssertionError(f"unexpected command {command}")

        def manifest_for(reference):
            seen.append(("manifest", reference))
            return None

        def hashes_for(reference):
            seen.append(("hashes", reference))
            return {}

        with mock.patch.object(update_manager, "_load_trusted_key_store", return_value={
                "allowed_origins": frozenset({"https://example/repo"}),
                "keys": {}, "revoked_keys": frozenset()}), \
                mock.patch.object(update_manager, "_run", side_effect=fake_run), \
                mock.patch.object(update_manager, "_load_candidate_manifest", side_effect=manifest_for), \
                mock.patch.object(update_manager, "_load_candidate_signature", return_value=None), \
                mock.patch.object(update_manager, "_candidate_file_hashes", side_effect=hashes_for), \
                mock.patch.object(update_manager, "_commit_date", side_effect=lambda ref: str(ref)):
            report = update_manager._candidate_report(state)
        self.assertEqual(report["candidate_sha"], fetched_sha)
        self.assertEqual(report["candidate_ref"], fetched_sha)
        self.assertEqual(report["candidate_date"], fetched_sha)
        self.assertEqual(seen, [("manifest", fetched_sha), ("hashes", fetched_sha)])

    def test_apply_stages_and_activates_the_reported_immutable_sha(self):
        prior, candidate = "a" * 40, "b" * 40
        manifest, signature_doc, trusted, current = self._publisher_fixture(candidate=candidate)
        current["sha"] = prior
        report = update_manager.evaluate_manifest(
            manifest, candidate, current, current["tracked_file_hashes"],
            signature_doc=signature_doc, trusted_store=trusted)
        self.assertEqual(report["classification"], "SAFE", "\n".join(report["reasons"]))
        report.update({"available": True, "candidate_ref": candidate,
                       "candidate_sha": candidate, "current": current})
        snapshot = Path("snapshot-under-test")
        stage = mock.Mock(return_value={"health": {"healthy": True}})
        run_calls = []

        def fake_run(command, cwd=None, check=True, timeout=None):
            run_calls.append(command)
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(update_manager, "_read_transaction", return_value=None), \
                mock.patch.object(update_manager, "_recover_interrupted_transaction", return_value={"ok": True}), \
                mock.patch.object(update_manager, "check", return_value=report), \
                mock.patch.object(update_manager, "_transaction"), \
                mock.patch.object(update_manager, "_run_health", return_value={"healthy": True}), \
                mock.patch.object(update_manager, "_create_snapshot", return_value=snapshot), \
                mock.patch.object(update_manager, "_stage_candidate", stage), \
                mock.patch.object(update_manager, "_record_snapshot"), \
                mock.patch.object(update_manager, "_run", side_effect=fake_run), \
                mock.patch.object(update_manager, "_git", side_effect=[prior, "", candidate, candidate]):
            result = update_manager.apply()
        self.assertEqual(result, 0)
        stage.assert_called_once_with(candidate, candidate, update_manager.ROOT)
        self.assertIn(["git", "merge", "--ff-only", candidate], run_calls)

    def _write_recovery_snapshot(self, root, prior, files, snapshots):
        snapshot = root / "snapshots" / "snapshot"
        snapshot.mkdir(parents=True)
        for relative, contents in snapshots.items():
            path = snapshot / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        metadata = {"schema_version": 1, "prior_commit": prior,
                    "backup_ref": "refs/roop-update-backups/test", "files": files, "absent_files": []}
        (snapshot / "snapshot.json").write_text(__import__("json").dumps(metadata), encoding="utf-8")
        return snapshot

    def _assert_recovery_refuses_snapshot(self, root, prior, candidate, snapshot):
        transaction_path = root / ".update-transaction.json"
        with mock.patch.object(update_manager, "ROOT", root), \
                mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path):
            update_manager._transaction("POST_UPDATE_STEPS", current_sha=prior,
                                        candidate_sha=candidate, snapshot=str(snapshot))

            def git(*args, check=True):
                if args == ("rev-parse", "HEAD"):
                    return candidate
                if args == ("rev-parse", "refs/roop-update-backups/test"):
                    return prior
                raise AssertionError(f"unexpected git call: {args}")

            with mock.patch.object(update_manager, "_git", side_effect=git), \
                    mock.patch.object(update_manager, "_rollback") as rollback_mock:
                with self.assertRaises(update_manager.UpdateError):
                    update_manager.recover_interrupted_transaction()
                rollback_mock.assert_not_called()

    def test_recovery_rejects_snapshot_traversal_before_rollback(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(
                root, prior, {"app/config.yaml": {"snapshot": "../escape", "sha256": "0" * 64}}, {})
            self._assert_recovery_refuses_snapshot(root, prior, candidate, snapshot)

    def test_transaction_reader_rejects_unknown_phase_schema_and_required_fields(self):
        cases = (
            {"schema_version": 2, "phase": "HEALTHY", "updated_at": "now"},
            {"schema_version": 1, "phase": "FUTURE_PHASE", "updated_at": "now"},
            {"schema_version": 1, "phase": "HEALTHY"},
            {"schema_version": True, "phase": "HEALTHY", "updated_at": "now"},
        )
        for state in cases:
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                path = Path(directory).resolve() / ".update-transaction.json"
                path.write_text(json.dumps(state), encoding="utf-8")
                with mock.patch.object(update_manager, "TRANSACTION_PATH", path):
                    with self.assertRaises(update_manager.UpdateError):
                        update_manager._read_transaction()

    def test_recovery_rejects_corrupted_snapshot_hash_before_rollback(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(
                root, prior, {"app/config.yaml": {"snapshot": "config.yaml", "sha256": "0" * 64}},
                {"config.yaml": b"provider: cuda\n"})
            self._assert_recovery_refuses_snapshot(root, prior, candidate, snapshot)

    def test_pinokio_post_step_failure_emits_marker_and_attempts_rollback(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(root, prior, {}, {})
            transaction_path = root / ".update-transaction.json"
            output = io.StringIO()
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path):
                update_manager._transaction("POST_UPDATE_STEPS", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(snapshot))

                def git(*args, check=True):
                    if args == ("rev-parse", "HEAD"):
                        return candidate
                    if args == ("rev-parse", "refs/roop-update-backups/test"):
                        return prior
                    raise AssertionError(f"unexpected git call: {args}")

                with mock.patch.object(update_manager, "_git", side_effect=git), \
                        mock.patch.object(update_manager, "_rollback",
                                          return_value={"ok": True, "detail": "restored"}) as rollback_mock, \
                        mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                        redirect_stdout(output):
                    result = update_manager.fail_post_update("react build", environment_mutated=True)
                self.assertEqual(update_manager._read_transaction()["phase"], "RECOVERY_REQUIRED")
            self.assertEqual(result, 3)
            self.assertIn("[update] FAIL", output.getvalue())
            self.assertIn("source rollback succeeded", output.getvalue())
            self.assertIn("Python/Node environment changes were not rolled back", output.getvalue())
            snapshot_metadata = __import__("json").loads(
                (snapshot / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(snapshot_metadata["environment_rollback"], "NOT_PERFORMED")
            rollback_mock.assert_called_once_with(snapshot, prior)

    def test_interrupted_package_mutation_rolls_back_source_but_requires_repair(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(root, prior, {}, {})
            transaction_path = root / ".update-transaction.json"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path):
                update_manager._transaction(
                    "POST_UPDATE_MUTATION", current_sha=prior, candidate_sha=candidate,
                    snapshot=str(snapshot), environment_mutation_started=True)

                def git(*args, check=True):
                    if args == ("rev-parse", "HEAD"):
                        return candidate
                    if args == ("rev-parse", "refs/roop-update-backups/test"):
                        return prior
                    raise AssertionError(f"unexpected git call: {args}")

                with mock.patch.object(update_manager, "_git", side_effect=git), \
                        mock.patch.object(update_manager, "_rollback",
                                          return_value={"ok": True, "detail": "restored"}) as rollback_mock, \
                        mock.patch.object(update_manager, "_record_snapshot"):
                    result = update_manager.recover_interrupted_transaction()
                    state = update_manager._read_transaction()
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"], "RECOVERY_REQUIRED")
            self.assertEqual(state["source_rollback"], "SUCCEEDED")
            self.assertEqual(state["environment_rollback"], "NOT_PERFORMED")
            self.assertIn("repair-complete", state["recovery_action"])
            rollback_mock.assert_called_once_with(snapshot, prior)

    def test_post_update_mutation_marker_is_durable_before_install_step(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(root, prior, {}, {})
            transaction_path = root / ".update-transaction.json"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_git", return_value=candidate):
                update_manager._transaction("POST_UPDATE_STEPS", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(snapshot))
                self.assertEqual(update_manager.post_update_mutation_started(), 0)
                state = update_manager._read_transaction()
            self.assertEqual(state["phase"], "POST_UPDATE_MUTATION")
            self.assertTrue(state["environment_mutation_started"])

    def test_repair_complete_clears_recovery_only_after_install_and_health_proof(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(root, prior, {}, {})
            for client in ("react-ui-v2", "react-ui", "react-ui-v3"):
                build = root / client / "dist" / "index.html"
                build.parent.mkdir(parents=True)
                build.write_text("ready", encoding="utf-8")
            transaction_path = root / ".update-transaction.json"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_git", return_value=prior), \
                    mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                    mock.patch.object(update_manager, "_run_health", return_value={"healthy": True}), \
                    mock.patch.object(update_manager, "_validate_snapshot", return_value={}), \
                    mock.patch.object(update_manager, "_record_snapshot"):
                update_manager._transaction("RECOVERY_REQUIRED", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(snapshot),
                                            source_rollback="SUCCEEDED",
                                            environment_rollback="NOT_PERFORMED")
                self.assertEqual(update_manager.repair_complete(), 0)
                state = update_manager._read_transaction()
                self.assertEqual(update_manager.repair_complete(), 3)
                self.assertEqual(update_manager.repair_complete(if_needed=True), 0)
            self.assertEqual(state["phase"], "HEALTHY")
            self.assertEqual(state["recovered_from"], "RECOVERY_REQUIRED")

    def test_repair_complete_keeps_runtime_fenced_when_health_fails(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(root, prior, {}, {})
            for client in ("react-ui-v2", "react-ui", "react-ui-v3"):
                build = root / client / "dist" / "index.html"
                build.parent.mkdir(parents=True)
                build.write_text("ready", encoding="utf-8")
            transaction_path = root / ".update-transaction.json"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_git", return_value=prior), \
                    mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                    mock.patch.object(update_manager, "_run_health", return_value={"healthy": False}), \
                    mock.patch.object(update_manager, "_validate_snapshot", return_value={}), \
                    mock.patch.object(update_manager, "_record_snapshot"):
                update_manager._transaction("RECOVERY_REQUIRED", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(snapshot),
                                            source_rollback="SUCCEEDED",
                                            environment_rollback="NOT_PERFORMED")
                self.assertEqual(update_manager.repair_complete(), 3)
                state = update_manager._read_transaction()
            self.assertEqual(state["phase"], "RECOVERY_REQUIRED")

    def test_repair_complete_requires_the_v3_build_before_health(self):
        prior, candidate = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = self._write_recovery_snapshot(root, prior, {}, {})
            for client in ("react-ui-v2", "react-ui"):
                build = root / client / "dist" / "index.html"
                build.parent.mkdir(parents=True)
                build.write_text("ready", encoding="utf-8")
            transaction_path = root / ".update-transaction.json"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_git", return_value=prior), \
                    mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                    mock.patch.object(update_manager, "_run_health", return_value={"healthy": True}) as health, \
                    mock.patch.object(update_manager, "_validate_snapshot", return_value={}), \
                    mock.patch.object(update_manager, "_record_snapshot"):
                update_manager._transaction("RECOVERY_REQUIRED", current_sha=prior,
                                            candidate_sha=candidate, snapshot=str(snapshot),
                                            source_rollback="SUCCEEDED",
                                            environment_rollback="NOT_PERFORMED")
                self.assertEqual(update_manager.repair_complete(), 3)
                health.assert_not_called()
                state = update_manager._read_transaction()
            self.assertEqual(state["phase"], "RECOVERY_REQUIRED")

    def test_package_failure_without_snapshot_persists_recovery_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            transaction_path = root / ".update-transaction.json"
            output = io.StringIO()
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", root / "snapshots"), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_run", return_value=mock.Mock(returncode=0)), \
                    redirect_stdout(output):
                result = update_manager.fail_post_update(
                    "npm ci", environment_mutated=True)
                state = update_manager._read_transaction()
            self.assertEqual(result, 3)
            self.assertEqual(state["phase"], "RECOVERY_REQUIRED")
            self.assertEqual(state["source_rollback"], "UNAVAILABLE")
            self.assertEqual(state["environment_rollback"], "NOT_PERFORMED")
            self.assertIn("trusted install/repair is required", output.getvalue())

    def test_process_lock_rejects_overlapping_update_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_path = Path(directory).resolve() / ".transaction.lock"
            child_code = (
                "import sys,time; from pathlib import Path; "
                f"sys.path.insert(0, {str(_ROOT / 'app')!r}); "
                "from update_manager import _transaction_lock; "
                "exec('with _transaction_lock(Path(sys.argv[1])):\\n print(\"LOCKED\", flush=True); time.sleep(1.5)')"
            )
            child = subprocess.Popen([sys.executable, "-c", child_code, str(lock_path)],
                                     cwd=str(_ROOT), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), "LOCKED")
                with self.assertRaises(update_manager.UpdateError):
                    with update_manager._transaction_lock(lock_path):
                        pass
                child.wait(timeout=5)
                self.assertEqual(child.returncode, 0, child.stderr.read())
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)

    def test_apply_channel_gated_reads_update_js(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "update.js").write_text('message: ["python update_manager.py sync"]', encoding="utf-8")
            with mock.patch.object(update_manager, "ROOT", root):
                self.assertFalse(update_manager.apply_channel_gated())
            (root / "update.js").write_text('message: ["python update_manager.py apply"]', encoding="utf-8")
            with mock.patch.object(update_manager, "ROOT", root):
                self.assertTrue(update_manager.apply_channel_gated())
            (root / "update.js").unlink()
            with mock.patch.object(update_manager, "ROOT", root):
                self.assertIsNone(update_manager.apply_channel_gated())


class SyncBranchTests(unittest.TestCase):
    def test_legacy_sync_cli_is_hard_disabled(self):
        output = io.StringIO()
        with mock.patch.object(update_manager, "_git") as git_mock, redirect_stdout(output):
            result = update_manager.main(["sync"])
        self.assertEqual(result, 2)
        self.assertIn("[update] FAIL sync is disabled", output.getvalue())
        git_mock.assert_not_called()

    def test_pinokio_update_uses_gated_apply_and_stops_on_failure(self):
        text = (Path(update_manager.ROOT) / "update.js").read_text(encoding="utf-8")
        apply = text[text.index("python update_manager.py apply"):]
        apply = apply[:apply.index("}, {")]
        self.assertIn(r'event: "/\\[update\\] FAIL/"', apply)
        self.assertIn("break: true", apply)
        self.assertNotIn("python update_manager.py sync", text)
        self.assertLess(text.index("python update_manager.py apply"),
                        text.index("python install_state.py begin --stage update"))

    def test_refused_update_preserves_ready_install_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            complete = root / ".pinokio-install-complete.json"
            ready = root / ".pinokio-install-ready.json"
            incomplete = root / ".pinokio-install-incomplete.json"
            complete.write_text("{}", encoding="utf-8")
            ready.write_text("{}", encoding="utf-8")
            refused = {"available": True, "classification": "UNVERIFIED",
                       "publisher_authentication": "UNVERIFIED",
                       "reasons": ["trusted publisher not provisioned"]}
            with mock.patch.object(install_state, "COMPLETE", complete), \
                    mock.patch.object(install_state, "READY", ready), \
                    mock.patch.object(install_state, "INCOMPLETE", incomplete), \
                    mock.patch.object(install_state, "_manifest_valid", return_value=True), \
                    mock.patch.object(update_manager, "_transaction_lock", return_value=nullcontext()), \
                    mock.patch.object(update_manager, "_read_transaction", return_value=None), \
                    mock.patch.object(update_manager, "_recover_interrupted_transaction",
                                      return_value={"ok": True}), \
                    mock.patch.object(update_manager, "check", return_value=refused):
                install_state.check_ready()
                result = update_manager.apply()
                install_state.check_ready()
            self.assertEqual(result, 2)
            self.assertTrue(complete.is_file())
            self.assertTrue(ready.is_file())
            self.assertFalse(incomplete.exists())

    def test_already_current_update_enters_valid_noop_post_steps_transaction(self):
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshots = root / ".update-snapshots"
            snapshot = snapshots / "current-release"
            snapshot.mkdir(parents=True)
            transaction_path = root / ".update-transaction.json"
            complete = root / ".pinokio-install-complete.json"
            ready = root / ".pinokio-install-ready.json"
            incomplete = root / ".pinokio-install-incomplete.json"
            complete.write_text("{}", encoding="utf-8")
            ready.write_text("{}", encoding="utf-8")
            report = {"available": False, "classification": "SAFE",
                      "publisher_authentication": "NOT_REQUIRED",
                      "current": {"sha": sha, "dirty": False}}
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", snapshots), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_transaction_lock", return_value=nullcontext()), \
                    mock.patch.object(update_manager, "_recover_interrupted_transaction",
                                      return_value={"ok": True}), \
                    mock.patch.object(update_manager, "check", return_value=report), \
                    mock.patch.object(update_manager, "_create_snapshot", return_value=snapshot), \
                    mock.patch.object(update_manager, "_record_snapshot"), \
                    mock.patch.object(install_state, "ROOT", root), \
                    mock.patch.object(install_state, "COMPLETE", complete), \
                    mock.patch.object(install_state, "READY", ready), \
                    mock.patch.object(install_state, "INCOMPLETE", incomplete), \
                    mock.patch.object(install_state, "repository_commit", return_value=sha), \
                    mock.patch.object(install_state, "_manifest_valid", return_value=True):
                install_state.check_ready()
                result = update_manager.apply()
                transaction = update_manager._read_transaction()
                install_state.check_ready()
                self.assertEqual(result, 0)
                self.assertEqual(transaction["phase"], "POST_UPDATE_STEPS")
                self.assertEqual(transaction["current_sha"], sha)
                self.assertEqual(transaction["candidate_sha"], sha)
                self.assertTrue(transaction["no_source_update"])

                # Pinokio reaches InstallState only after the gated no-op apply
                # succeeds; the same transaction then admits its mutation fence.
                install_state.begin("update")
                with mock.patch.object(update_manager, "_owned_snapshot_root", return_value=snapshots), \
                        mock.patch.object(update_manager, "_validate_snapshot", return_value={}), \
                        mock.patch.object(update_manager, "_git", return_value=sha):
                    self.assertEqual(update_manager.post_update_mutation_started(), 0)
                transaction = update_manager._read_transaction()
                self.assertEqual(transaction["phase"], "POST_UPDATE_MUTATION")
                self.assertTrue(transaction["environment_mutation_started"])
                self.assertTrue(incomplete.is_file())
                self.assertFalse(ready.exists())

                with mock.patch.object(update_manager, "_owned_snapshot_root", return_value=snapshots), \
                        mock.patch.object(update_manager, "_validate_snapshot", return_value={}), \
                        mock.patch.object(update_manager, "_run_health", return_value={"healthy": True}), \
                        mock.patch.object(update_manager, "_record_snapshot"), \
                        mock.patch.object(update_manager, "_git", return_value=sha):
                    self.assertEqual(update_manager.finalize_post_update(), 0)
                self.assertEqual(update_manager._read_transaction()["phase"], "HEALTHY")

    def test_interrupted_noop_package_mutation_remains_recovery_required(self):
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshots = root / ".update-snapshots"
            snapshot = snapshots / "current-release"
            snapshot.mkdir(parents=True)
            transaction_path = root / ".update-transaction.json"
            with mock.patch.object(update_manager, "ROOT", root), \
                    mock.patch.object(update_manager, "SNAPSHOT_ROOT", snapshots), \
                    mock.patch.object(update_manager, "TRANSACTION_PATH", transaction_path), \
                    mock.patch.object(update_manager, "_transaction_lock", return_value=nullcontext()), \
                    mock.patch.object(update_manager, "_owned_snapshot_root", return_value=snapshots), \
                    mock.patch.object(update_manager, "_validate_snapshot", return_value={}), \
                    mock.patch.object(update_manager, "_record_snapshot"), \
                    mock.patch.object(update_manager, "_git", return_value=sha):
                update_manager._transaction("POST_UPDATE_MUTATION", current_sha=sha,
                                             candidate_sha=sha, snapshot=str(snapshot),
                                             environment_mutation_started=True, no_source_update=True)
                result = update_manager.recover_interrupted_transaction()
                state = update_manager._read_transaction()
            self.assertEqual(result["status"], "RECOVERY_REQUIRED")
            self.assertEqual(state["phase"], "RECOVERY_REQUIRED")
            self.assertEqual(state["source_rollback"], "SUCCEEDED")
            self.assertEqual(state["environment_rollback"], "NOT_PERFORMED")

    def test_every_finite_pinokio_step_has_success_and_failure_events(self):
        text = (Path(update_manager.ROOT) / "update.js").read_text(encoding="utf-8")
        shell_steps = text.count('method: "shell.run"')
        self.assertEqual(text.count(r'event: "/\\[update\\] STEP_OK '), shell_steps)
        self.assertEqual(text.count(r'event: "/\\[update\\] FAIL/"'), shell_steps)
        self.assertEqual(text.count("python -c \\\"print('[update] STEP_OK"), shell_steps)
        mutation_start = text.index("python update_manager.py post-mutation-start")
        first_package_change = text.index("uv pip install -r requirements.txt")
        self.assertLess(mutation_start, first_package_change)

    def test_pinokio_post_mutation_failures_mark_environment_recovery_required(self):
        text = (Path(update_manager.ROOT) / "update.js").read_text(encoding="utf-8")
        mutated_commands = (
            "uv pip install -r requirements.txt",
            "python provision_runtime.py",
            "uv pip install numpy==1.26.4",
            "uv pip install --no-deps sam2",
            "uv pip install --no-deps git+https://github.com/google-deepmind/tapnet.git@",
            "uv pip install --no-deps onnxconverter-common",
            "npm ci --no-audit --no-fund",
            "npm run build",
            "python verify_ort.py",
            "python install_state.py commit",
        )
        for command in mutated_commands:
            lines = [line for line in text.splitlines() if command in line]
            self.assertTrue(lines, f"Pinokio update command missing: {command}")
            self.assertTrue(all("post-fail --environment-mutated" in line for line in lines),
                            f"{command} failure does not record environment recovery state")

if __name__ == "__main__":
    unittest.main()
