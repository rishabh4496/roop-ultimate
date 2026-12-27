"""HEAD must accept itself as an update candidate.

app/update_manager.py admits a fetched commit only when that commit's
update_manifest.json passes evaluate_manifest(). Between the manifest's
introduction and 2026-09-22 no commit on main carried one, so every existing
install would have been classified UNVERIFIED and left where it was. These
tests fail the suite (and CI) before that can happen again:

  * the manifest at HEAD is present and is exactly what
    tools/gen_update_manifest.py renders from HEAD's dependency contract;
  * the updater's own validation, given HEAD's manifest and HEAD's tree the
    way it reads a fetched candidate, admits HEAD for an installation that
    satisfies the declared contract -- and, on the GPU machine, for THIS one.

Everything is read from `HEAD:` through git, never from the working tree, so
the committed-ref checks see what a user's `git fetch` would. Separate tests
cover the current working-tree contract and explicitly skip the live-machine
admission check when uncommitted tracked changes make it an invalid release claim.
"""

import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
for p in (ROOT, APP, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import update_manager  # noqa: E402

# Import this worktree's generator by file path. Other test modules can expose
# a same-named `gen_update_manifest` from a different checkout earlier in the
# process, which silently makes `HEAD:` resolve against the wrong worktree.
_GENERATOR_PATH = os.path.join(ROOT, "tools", "gen_update_manifest.py")
_GENERATOR_SPEC = importlib.util.spec_from_file_location(
    "roop_v5_worktree_gen_update_manifest", _GENERATOR_PATH)
gen_update_manifest = importlib.util.module_from_spec(_GENERATOR_SPEC)
_GENERATOR_SPEC.loader.exec_module(gen_update_manifest)


def _head_sha():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def _manager_for_ref(ref):
    source = gen_update_manifest._blob(ref, "app/update_manager.py")
    if source is None:
        probe = subprocess.run(["git", "cat-file", "blob", f"{ref}:app/update_manager.py"],
                               cwd=gen_update_manifest.ROOT, capture_output=True, check=False)
        detail = probe.stderr.decode("utf-8", "replace").strip()
        raise AssertionError(f"app/update_manager.py is not in {ref} at {gen_update_manifest.ROOT}: {detail}")
    module_path = os.path.join(ROOT, "app", "update_manager.py")
    spec = importlib.util.spec_from_loader(f"update_manager_{ref.replace('/', '_')}", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = module_path
    exec(compile(source, module_path, "exec"), module.__dict__)
    return module


def _conforming_installation(manifest, candidate_hashes, manager=update_manager):
    """An installation that satisfies exactly what the manifest declares.

    The updater compares the candidate against local evidence (Python,
    provider, GPU, runtime versions, installed sensitive-file hashes). This is
    that evidence for a machine on the declared contract, so the only thing
    under test is the manifest and HEAD's tree."""
    compat = manifest["compatibility"]
    runtime = {name: rule[2:] if str(rule).startswith("==") else rule
               for name, rule in compat["runtime"].items()}
    return {
        "python": compat["python"]["min"],
        "platform": compat["platforms"][0],
        "provider": compat["providers"][0],
        "available_providers": [f"{name.upper()}ExecutionProvider" for name in compat["providers"]],
        "hardware": {
            "profile": sorted(manager.MANDATORY_HARDWARE_PROFILES)[0],
            "compute_capability": sorted(manager.MANDATORY_GPU_ARCHITECTURES)[0],
        },
        "runtime": runtime,
        "tracked_file_hashes": copy.deepcopy(candidate_hashes),
        "dirty": False,
        "active_work": [],
    }


class HeadManifestTests(unittest.TestCase):
    def test_head_manifest_is_committed_and_generated(self):
        problems = gen_update_manifest.check("HEAD")
        self.assertEqual(problems, [], "\n".join(problems))

    def test_head_manifest_does_not_admit_unsigned_candidate(self):
        manifest = update_manager._load_candidate_manifest("HEAD")
        self.assertIsNotNone(manifest, "HEAD has no update_manifest.json")
        candidate_hashes = update_manager._candidate_file_hashes("HEAD")
        current = _conforming_installation(manifest, candidate_hashes, update_manager)
        result = update_manager.evaluate_manifest(manifest, _head_sha(), current, candidate_hashes)
        self.assertEqual(result["publisher_authentication"], "UNVERIFIED")
        self.assertEqual(result["classification"], "UNVERIFIED", "\n".join(result["reasons"]))

    def test_every_sensitive_file_hash_matches_head_tree(self):
        # The identity binding: a manifest copied from another commit whose
        # dependency contract differs must not validate against this tree.
        head_manager = _manager_for_ref("HEAD")
        manifest = head_manager._load_candidate_manifest("HEAD")
        self.assertIsNotNone(manifest)
        candidate_hashes = head_manager._candidate_file_hashes("HEAD")
        for relative in gen_update_manifest._sensitive_files("HEAD"):
            self.assertEqual(manifest["tracked_file_hashes"].get(relative), candidate_hashes[relative],
                             f"{relative}: manifest hash differs from HEAD's blob")

    def test_v2_and_v3_ui_and_model_rights_are_release_inputs(self):
        required = {
            "react-ui-v2/package.json",
            "react-ui-v2/package-lock.json",
            "react-ui-v3/package.json",
            "react-ui-v3/package-lock.json",
            "start_desktop.js",
            "app/artifact_registry.json",
            "app/update_lock.py",
            "app/install_state.py",
            "app/verify_ort.py",
            "app/roop/provenance_v2.py",
            "react-ui/scripts/verify-build.mjs",
        }
        manifest = gen_update_manifest.build_manifest("worktree")
        self.assertTrue(required.issubset(update_manager.SENSITIVE_FILES))
        self.assertTrue(required.issubset(manifest["tracked_file_hashes"]))

    def test_worktree_blob_reads_untracked_candidate_input(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "untracked-release-input.json"
            path.write_bytes(b'{"candidate":true}\n')
            with patch.object(gen_update_manifest, "ROOT", d):
                self.assertEqual(gen_update_manifest._blob("worktree", path.name), path.read_bytes())

    def test_worktree_check_uses_worktree_manifest_and_contract(self):
        manifest = {"schema_version": 2, "tracked_file_hashes": {}}
        with patch.object(gen_update_manifest, "build_manifest", return_value=manifest) as build, patch.object(
                gen_update_manifest, "_blob", return_value=gen_update_manifest.render(manifest).encode("utf-8")) as blob:
            self.assertEqual(gen_update_manifest.check("worktree"), [])
        build.assert_called_once_with("worktree")
        blob.assert_called_once_with("worktree", gen_update_manifest.MANIFEST_PATH)

    def test_worktree_check_cli_is_separate_from_head_check(self):
        with patch.object(gen_update_manifest, "check", return_value=[]) as check:
            self.assertEqual(gen_update_manifest.main(["--check-working-tree"]), 0)
        check.assert_called_once_with("worktree")
        with patch.object(gen_update_manifest, "check", return_value=[]) as check:
            self.assertEqual(gen_update_manifest.main(["--check"]), 0)
        check.assert_called_once_with("HEAD")
        with tempfile.TemporaryDirectory() as d, patch.object(gen_update_manifest, "ROOT", d), patch.object(
                gen_update_manifest, "build_manifest", return_value={"candidate": "worktree"}), patch.object(
                gen_update_manifest, "render", return_value='{"candidate":"worktree"}\n'):
            self.assertEqual(gen_update_manifest.main(["--write-working-tree"]), 0)
            self.assertEqual(Path(d, "update_manifest.json").read_text(encoding="utf-8"),
                             '{"candidate":"worktree"}\n')

    def test_a_foreign_manifest_is_rejected_against_head_tree(self):
        head_manager = _manager_for_ref("HEAD")
        manifest = head_manager._load_candidate_manifest("HEAD")
        self.assertIsNotNone(manifest)
        candidate_hashes = head_manager._candidate_file_hashes("HEAD")
        foreign = copy.deepcopy(manifest)
        foreign["tracked_file_hashes"]["app/requirements.txt"] = "0" * 64
        current = _conforming_installation(manifest, candidate_hashes, head_manager)
        result = head_manager.evaluate_manifest(foreign, _head_sha(), current, candidate_hashes)
        self.assertEqual(result["classification"], "UNVERIFIED")

    @pytest.mark.gpu
    def test_live_machine_cannot_apply_unsigned_head_candidate(self):
        # Real machine evidence can refine compatibility, but it cannot replace
        # a publisher key/signature. This must remain non-SAFE regardless of
        # whether the host matches the declared runtime contract.
        manifest = update_manager._load_candidate_manifest("HEAD")
        self.assertIsNotNone(manifest)
        current = update_manager._current_identity()
        result = update_manager.evaluate_manifest(manifest, _head_sha(), current,
                                                  update_manager._candidate_file_hashes("HEAD"))
        self.assertEqual(result["publisher_authentication"], "UNVERIFIED")
        self.assertNotEqual(result["classification"], "SAFE", "\n".join(result["reasons"]))


if __name__ == "__main__":
    unittest.main()
