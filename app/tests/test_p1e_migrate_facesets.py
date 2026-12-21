"""Tests for P1E non-destructive legacy .fsz -> .fsz3d (2D wrapper) migrator."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import zipfile
from collections import namedtuple
from pathlib import Path
from typing import Dict, Optional

import pytest

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = WORKTREE_ROOT / "scripts" / "migrate_facesets_to_fsz3d.py"
sys.path.insert(0, str(WORKTREE_ROOT / "app"))
from roop import faceset_v2

_SPEC = importlib.util.spec_from_file_location("migrate_facesets_to_fsz3d", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
migrator = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(migrator)

_FAKE_PNG_A = b"\x89PNG\r\n\x1a\n" + b"FAKE_PNG_DATA_ALPHA_0123456789"
_FAKE_PNG_B = b"\x89PNG\r\n\x1a\n" + b"FAKE_PNG_DATA_BETA_9876543210"
_DiskUsage = namedtuple("usage", ["total", "used", "free"])


def _write_fsz(
    path: Path,
    images: Optional[Dict[str, bytes]] = None,
    metadata: Optional[dict] = None,
    extra_members: Optional[Dict[str, bytes]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in (images or {"face0.png": _FAKE_PNG_A}).items():
            zf.writestr(name, data)
        if metadata is not None:
            zf.writestr("metadata.json", json.dumps(metadata, sort_keys=True))
        for name, data in (extra_members or {}).items():
            zf.writestr(name, data)
    return path


def _metadata(*members: str, **extra) -> dict:
    return {"schema": faceset_v2.FORMAT_NAME, "version": faceset_v2.FORMAT_VERSION,
            "sources": [{"reference_member": member} for member in members], **extra}


def _make_junction(link_path: Path, target_path: Path) -> bool:
    if os.name != "nt":
        try:
            os.symlink(str(target_path), str(link_path), target_is_directory=True)
            return True
        except OSError:
            return False
    res = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and os.path.lexists(str(link_path))


def _assert_invariant(report: dict) -> None:
    counts = report["counts"]
    assert report["invariant_ok"] is True
    assert counts["discovered"] == counts["valid"] + counts["invalid"] + counts["excluded"]
    den = report["denominators"]
    disc = counts["discovered"]
    val = counts["valid"]
    assert den["valid_of_discovered"] == f"{val}/{disc}"
    assert den["invalid_of_discovered"] == f"{counts['invalid']}/{disc}"
    assert den["excluded_of_discovered"] == f"{counts['excluded']}/{disc}"


def test_dry_run_is_default_and_non_destructive(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "alice.fsz", {"a.png": _FAKE_PNG_A})
    report_file = tmp_path / "dry_report.json"

    code = migrator.main(["--dir", str(faces), "--report", str(report_file)])
    assert code == 0
    assert report_file.exists()

    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["mode"] == "dry-run"
    assert report["geometry_tier"] == "none"
    assert report["scope"] == "local-only"
    assert report["counts"]["valid"] == 1
    assert report["counts"]["planned"] == 1
    assert report["counts"]["converted_2d"] == 0
    assert report["disk_check"]["ok"] is True
    _assert_invariant(report)

    # Strictly no side effects inside target dir.
    assert src.exists()
    assert not (faces / "alice.fsz3d").exists()
    assert not (faces / "_backup_v2").exists()
    assert not (faces / ".fsz3d_migration_state.json").exists()


def test_inventory_exclusions_and_invalid_archives(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    _write_fsz(faces / "good.fsz", {"face.png": _FAKE_PNG_A})
    _write_fsz(faces / "good_v2.fsz", {"face.png": _FAKE_PNG_B}, metadata=_metadata("face.png"))

    # Excluded items.
    _write_fsz(faces / "_backup_v2" / "old.fsz")
    _write_fsz(faces / "alice_backup_v2.fsz")
    _write_fsz(faces / ".hidden.fsz")
    (faces / "temp.fsz.tmp").write_bytes(b"tmp")
    (faces / "partial.part").write_bytes(b"part")
    (faces / "notes.txt").write_text("hello", encoding="utf-8")
    (faces / "already.fsz3d").write_bytes(b"placeholder")
    hidden_dir = faces / ".cache"
    hidden_dir.mkdir()
    _write_fsz(hidden_dir / "ignored.fsz")

    # Invalid archives.
    (faces / "corrupt.fsz").write_bytes(b"not a zip archive")
    _write_fsz(faces / "nopng.fsz", images={"readme.txt": b"no image"})
    _write_fsz(faces / "slip.fsz", extra_members={"../escape.png": _FAKE_PNG_A})
    _write_fsz(faces / "has_manifest.fsz", extra_members={"fsz3d_manifest.json": b"{}"})

    code, report = migrator.run_migration(str(faces), mode="dry-run")
    assert code == 0
    _assert_invariant(report)
    assert report["counts"]["valid"] == 2
    assert report["counts"]["invalid"] == 4

    excluded_reasons = {row["relative_path"]: row["reason"] for row in report["excluded"]}
    assert excluded_reasons["_backup_v2"] == "backup_dir"
    assert excluded_reasons[".cache"] == "hidden_dir"
    assert excluded_reasons["alice_backup_v2.fsz"] == "backup_file"
    assert excluded_reasons[".hidden.fsz"] == "hidden_or_temp"
    assert excluded_reasons["temp.fsz.tmp"] == "hidden_or_temp"
    assert excluded_reasons["partial.part"] == "hidden_or_temp"
    assert excluded_reasons["notes.txt"] == "non_fsz"
    assert excluded_reasons["already.fsz3d"] == "already_fsz3d"

    invalid_reasons = {row["relative_path"]: row["reason"] for row in report["invalid"]}
    assert invalid_reasons["corrupt.fsz"] == "invalid_zip"
    assert invalid_reasons["nopng.fsz"] == "no_root_png"
    assert invalid_reasons["slip.fsz"].startswith("unsafe_zip_member:")
    assert invalid_reasons["has_manifest.fsz"] == "reserved_manifest_collision"


def test_rejects_root_and_entry_junction_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_fsz(outside / "secret.fsz")

    root_link = tmp_path / "root_junction"
    if _make_junction(root_link, outside):
        with pytest.raises(ValueError, match="symlink/junction/reparse"):
            migrator.run_migration(str(root_link), mode="dry-run")
        assert migrator.main(["--dir", str(root_link)]) == 2

        faces = tmp_path / "faces"
        faces.mkdir()
        _write_fsz(faces / "local.fsz")
        nested_link = faces / "escape_dir"
        assert _make_junction(nested_link, outside)
        code, report = migrator.run_migration(str(faces), mode="apply")
        assert code == 0
        _assert_invariant(report)
        excluded_reasons = {row["relative_path"]: row["reason"] for row in report["excluded"]}
        assert excluded_reasons["escape_dir"] == "symlink_or_reparse_escape"
        assert not (outside / "secret.fsz3d").exists()
        assert (faces / "local.fsz3d").exists()
    else:
        pytest.skip("Junction/symlink creation unavailable in this environment")


def test_disk_space_check_aborts_apply_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    _write_fsz(faces / "alice.fsz", {"face.png": _FAKE_PNG_A * 100})

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10_000, 9_900, 100))

    code, report = migrator.run_migration(str(faces), mode="apply")
    assert code == 2
    assert report["error"] == "insufficient_disk_space"
    assert report["disk_check"]["ok"] is False
    assert not (faces / "_backup_v2").exists()
    assert not (faces / "alice.fsz3d").exists()
    assert not (faces / ".fsz3d_migration_state.json").exists()


def test_apply_creates_verified_backup_and_honest_2d_fsz3d(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    metadata = _metadata("face0.png", "face1.png")
    src = _write_fsz(faces / "alice.fsz", {"face0.png": _FAKE_PNG_A, "face1.png": _FAKE_PNG_B}, metadata=metadata)
    orig_bytes = src.read_bytes()
    orig_sha, _ = migrator.sha256_file(src)

    report_path = tmp_path / "apply_report.json"
    code, report = migrator.run_migration(str(faces), mode="apply", report_path=str(report_path))
    assert code == 0
    _assert_invariant(report)
    assert report["counts"]["converted_2d"] == 1
    assert report["counts"]["backed_up"] == 1
    assert report["counts"]["failed"] == 0
    assert report["denominators"]["converted_2d_of_valid"] == "1/1"

    # Original is strictly untouched.
    assert src.read_bytes() == orig_bytes

    # Unique backup matches original SHA-256 byte-for-byte.
    backups = list((faces / "_backup_v2").glob("*.fsz"))
    assert len(backups) == 1
    backup_sha, _ = migrator.sha256_file(backups[0])
    assert backup_sha == orig_sha

    # Destination .fsz3d preserves exact PNGs + metadata.json and is directly consumed
    # by the production V3 reader using its canonical manifest contract.
    dest = faces / "alice.fsz3d"
    assert dest.exists()
    with zipfile.ZipFile(dest, "r") as zf:
        assert zf.testzip() is None
        assert zf.read("face0.png") == _FAKE_PNG_A
        assert zf.read("face1.png") == _FAKE_PNG_B
        assert json.loads(zf.read("metadata.json").decode("utf-8")) == metadata
        manifest_bytes = zf.read("manifest.json")
        manifest = json.loads(manifest_bytes.decode("utf-8"))

    assert manifest_bytes == faceset_v2._canonical_json(manifest)
    assert manifest["schema"] == "roop.fsz3d"
    assert manifest["version"] == 3
    assert manifest["geometry_tier"] == "none"
    assert manifest["geometry_qualified"] is False
    assert manifest["embedding_namespace"] == {"model_id": "default", "output_dim": 512}
    assert manifest["scope"] == "local-only"
    assert manifest["source"]["sha256"] == orig_sha
    assert manifest["source"]["legacy_format"] == "v2"
    assert manifest["provenance"]["backup_sha256"] == orig_sha
    assert manifest["idempotence_key"] == migrator.make_idempotence_key(orig_sha)
    assert set(manifest["integrity"]["members"]) == {"face0.png", "face1.png", "metadata.json"}
    for name, integrity in manifest["integrity"]["members"].items():
        with zipfile.ZipFile(dest, "r") as zf:
            payload = zf.read(name)
        assert integrity == {"size": len(payload), "sha256": migrator.sha256_bytes(payload)}
    loaded = faceset_v2.read_faceset_archive(str(dest))
    assert loaded == manifest
    assert faceset_v2.read_faceset_v3_archive(
        str(dest), expected_namespace={"model_id": "default", "output_dim": 512}
    ) == manifest
    # No fabricated 3D payload fields.
    for fake_key in ("mesh", "vertices", "faces", "uv_map", "landmarks_3d", "flame"):
        assert fake_key not in manifest

    # Atomic state journal recorded CONVERTED_2D.
    state = json.loads((faces / ".fsz3d_migration_state.json").read_text(encoding="utf-8"))
    entry = state["entries"]["alice.fsz"]
    assert entry["status"] == "CONVERTED_2D"
    assert entry["source_sha256"] == orig_sha
    assert entry["backup_sha256"] == orig_sha
    assert entry["idempotence_key"] == manifest["idempotence_key"]
    assert entry["transaction_id"] == manifest["provenance"]["transaction_id"]


def test_resume_skips_completed_without_duplicate_backup(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "bob.fsz", {"b.png": _FAKE_PNG_B})

    code1, rep1 = migrator.run_migration(str(faces), mode="apply")
    assert code1 == 0
    assert rep1["counts"]["converted_2d"] == 1
    dest = faces / "bob.fsz3d"
    dest_sha1, _ = migrator.sha256_file(dest)
    backups_before = sorted(p.name for p in (faces / "_backup_v2").glob("*.fsz"))
    assert len(backups_before) == 1

    code2, rep2 = migrator.run_migration(str(faces), mode="apply", resume=True)
    assert code2 == 0
    _assert_invariant(rep2)
    assert rep2["counts"]["skipped_resumed"] == 1
    assert rep2["counts"]["backed_up"] == 0
    assert rep2["counts"]["converted_2d"] == 0
    assert sorted(p.name for p in (faces / "_backup_v2").glob("*.fsz")) == backups_before
    dest_sha2, _ = migrator.sha256_file(dest)
    assert dest_sha2 == dest_sha1
    assert src.exists()

    state = json.loads((faces / ".fsz3d_migration_state.json").read_text(encoding="utf-8"))
    assert state["entries"]["bob.fsz"]["status"] == "CONVERTED_2D"


def test_resume_reuses_existing_verified_backup_after_interruption(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "carol.fsz", {"c.png": _FAKE_PNG_A})
    src_sha, src_size = migrator.sha256_file(src)
    key = migrator.make_idempotence_key(src_sha)

    backup_dir = faces / "_backup_v2"
    backup_dir.mkdir()
    backup_path = backup_dir / f"carol_{src_sha[:12]}_deadbeef.fsz"
    backup_path.write_bytes(src.read_bytes())

    state = {
        "schema_version": migrator.STATE_SCHEMA_VERSION,
        "root_realpath": str(faces.resolve()),
        "updated_at_utc": "2026-01-01T00:00:00+00:00",
        "entries": {
            "carol.fsz": {
                "transaction_id": "deadbeef" * 4,
                "idempotence_key": key,
                "status": "BACKED_UP",
                "reason": "backup_verified",
                "source_sha256": src_sha,
                "source_size_bytes": src_size,
                "backup_path": f"_backup_v2/{backup_path.name}",
                "backup_sha256": src_sha,
                "destination_path": "carol.fsz3d",
            }
        },
    }
    (faces / ".fsz3d_migration_state.json").write_text(json.dumps(state), encoding="utf-8")

    code, rep = migrator.run_migration(str(faces), mode="apply", resume=True)
    assert code == 0
    assert rep["counts"]["backed_up"] == 0
    assert rep["counts"]["converted_2d"] == 1
    assert len(list(backup_dir.glob("*.fsz"))) == 1
    assert (faces / "carol.fsz3d").exists()


def test_does_not_overwrite_different_existing_destination(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "dana.fsz", {"d.png": _FAKE_PNG_A})
    dest = faces / "dana.fsz3d"
    sentinel = b"EXISTING_DIFFERENT_FSZ3D_BYTES"
    dest.write_bytes(sentinel)

    code, rep = migrator.run_migration(str(faces), mode="apply")
    assert code == 1  # dana was not converted
    _assert_invariant(rep)
    assert rep["counts"]["skipped"] == 1
    assert rep["counts"]["converted_2d"] == 0
    assert dest.read_bytes() == sentinel
    assert src.exists()
    assert not (faces / "_backup_v2").exists()

    state = json.loads((faces / ".fsz3d_migration_state.json").read_text(encoding="utf-8"))
    assert state["entries"]["dana.fsz"]["status"] == "SKIPPED"
    assert state["entries"]["dana.fsz"]["reason"] == "destination_exists_conflict"


def test_verify_only_passes_then_catches_missing_and_tampered(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    _write_fsz(faces / "eve.fsz", {"e.png": _FAKE_PNG_A})

    # Missing output before apply -> exit code 1.
    code_pre, rep_pre = migrator.run_migration(str(faces), mode="verify-only")
    assert code_pre == 1
    assert rep_pre["counts"]["verified_failed"] == 1
    assert rep_pre["actions"][0]["reason"] == "missing_output"

    # Apply and verify-only -> exit code 0.
    code_apply, _ = migrator.run_migration(str(faces), mode="apply")
    assert code_apply == 0
    code_ok, rep_ok = migrator.run_migration(str(faces), mode="verify-only")
    assert code_ok == 0
    assert rep_ok["counts"]["verified_ok"] == 1
    assert rep_ok["denominators"]["verified_ok_of_checked"] == "1/1"

    # Tamper with geometry_tier claim -> verify-only fails closed.
    dest = faces / "eve.fsz3d"
    with zipfile.ZipFile(dest, "r") as zf:
        members = {n: zf.read(n) for n in zf.namelist()}
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    manifest["geometry_tier"] = "flame"
    members["manifest.json"] = faceset_v2._canonical_json(manifest)
    with zipfile.ZipFile(dest, "w") as zf:
        for n, data in members.items():
            zf.writestr(n, data)

    code_bad, rep_bad = migrator.run_migration(str(faces), mode="verify-only")
    assert code_bad == 1
    assert rep_bad["counts"]["verified_failed"] == 1
    assert rep_bad["actions"][0]["reason"] == "unexpected_geometry_claim"


def test_verify_only_checks_outputs_whose_originals_were_removed(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    for name in ("a", "b", "c", "d"):
        _write_fsz(faces / f"{name}.fsz", {"0.png": _FAKE_PNG_A + name.encode()})
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    for original in faces.glob("*.fsz"):
        original.unlink()

    code, report = migrator.run_migration(str(faces), mode="verify-only")
    assert code == 0
    assert report["denominators"]["verified_ok_of_checked"] == "4/4"

    (faces / "a.fsz3d").unlink()
    (faces / "b.fsz3d").write_bytes(b"damaged")
    next((faces / "_backup_v2").glob("c_*.fsz")).unlink()
    code, report = migrator.run_migration(str(faces), mode="verify-only")
    assert code == 1
    assert {a["relative_path"]: a["reason"] for a in report["actions"]} == {
        "a.fsz": "missing_output", "b.fsz": "invalid_fsz3d_zip",
        "c.fsz": "backup_missing", "d.fsz": "ok_source_removed"}

    (faces / migrator.STATE_FILE_NAME).unlink()
    code, report = migrator.run_migration(str(faces), mode="verify-only")
    assert code == 1
    assert {a["relative_path"]: a["reason"] for a in report["actions"]} == {
        "b.fsz3d": "invalid_fsz3d_zip", "c.fsz3d": "ok_no_journal_entry", "d.fsz3d": "ok_no_journal_entry"}


def test_inspector_rejects_ambiguous_paths_links_and_oversized_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()

    duplicate = faces / "duplicate.fsz"
    with zipfile.ZipFile(duplicate, "w") as zf:
        zf.writestr("A.png", _FAKE_PNG_A)
        zf.writestr("a.PNG", _FAKE_PNG_B)
    ok, reason, _ = migrator.inspect_legacy_fsz(duplicate)
    assert not ok and reason.startswith("duplicate_zip_member:")

    nested_conflict = faces / "nested_conflict.fsz"
    with zipfile.ZipFile(nested_conflict, "w") as zf:
        zf.writestr("face.png", _FAKE_PNG_A)
        zf.writestr("node", b"file")
        zf.writestr("node/child.png", _FAKE_PNG_B)
    ok, reason, _ = migrator.inspect_legacy_fsz(nested_conflict)
    assert not ok and reason.startswith("conflicting_zip_path:")

    linked = faces / "linked.fsz"
    with zipfile.ZipFile(linked, "w") as zf:
        zf.writestr("face.png", _FAKE_PNG_A)
        link = zipfile.ZipInfo("link.png")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link, b"outside-target")
    ok, reason, _ = migrator.inspect_legacy_fsz(linked)
    assert not ok and reason.startswith("unsafe_zip_member:")

    oversized = faces / "oversized.fsz"
    _write_fsz(oversized, {"face.png": b"x" * 65})
    monkeypatch.setattr(migrator, "MAX_MEMBER_BYTES", 64)
    ok, reason, _ = migrator.inspect_legacy_fsz(oversized)
    assert not ok and reason == "member_size_limit"


def test_atomic_publication_does_not_clobber_destination_created_in_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    _write_fsz(faces / "grace.fsz", {"g.png": _FAKE_PNG_A})
    dest = faces / "grace.fsz3d"
    sentinel = b"RACER_OWNED_DESTINATION"
    if os.name == "nt":
        real_publish = os.rename

        def _create_racer_destination_then_publish(source, target, *args, **kwargs):
            if not dest.exists():
                dest.write_bytes(sentinel)
            return real_publish(source, target, *args, **kwargs)

        monkeypatch.setattr(migrator.os, "rename", _create_racer_destination_then_publish)
    else:
        real_publish = os.link

        def _create_racer_destination_then_publish(source, target, *args, **kwargs):
            if not dest.exists():
                dest.write_bytes(sentinel)
            return real_publish(source, target, *args, **kwargs)

        monkeypatch.setattr(migrator.os, "link", _create_racer_destination_then_publish)
    code, report = migrator.run_migration(str(faces), mode="apply")
    assert code == 1
    assert report["counts"]["failed"] == 1
    assert report["counts"]["converted_2d"] == 0
    assert dest.read_bytes() == sentinel
    assert list(faces.glob(".tmp_fsz3d_*.part")) == []


def test_source_change_mid_migration_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "frank.fsz", {"f.png": _FAKE_PNG_A})
    orig_build = migrator._build_fsz3d_candidate

    def _tampering_build(*args, **kwargs):
        out = orig_build(*args, **kwargs)
        _write_fsz(src, {"f.png": _FAKE_PNG_B})
        return out

    monkeypatch.setattr(migrator, "_build_fsz3d_candidate", _tampering_build)
    code, rep = migrator.run_migration(str(faces), mode="apply")
    assert code == 1
    assert rep["counts"]["failed"] == 1
    assert rep["counts"]["converted_2d"] == 0
    assert not (faces / "frank.fsz3d").exists()
    assert list(faces.glob(".tmp_fsz3d_*")) == []

    state = json.loads((faces / ".fsz3d_migration_state.json").read_text(encoding="utf-8"))
    assert state["entries"]["frank.fsz"]["status"] == "FAILED"
    assert state["entries"]["frank.fsz"]["reason"] == "source_changed_during_migration"


def test_publish_then_crash_is_recovered_as_converted_not_skipped(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    _write_fsz(faces / "erin.fsz", {"e.png": _FAKE_PNG_A})
    code, _ = migrator.run_migration(str(faces), mode="apply")
    assert code == 0
    dest_bytes = (faces / "erin.fsz3d").read_bytes()

    # Simulate a crash after the atomic publish but before the CONVERTED_2D state save.
    state_path = faces / ".fsz3d_migration_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    entry = state["entries"]["erin.fsz"]
    entry["status"], entry["reason"] = "BACKED_UP", "backup_verified"
    for key in ("destination_sha256", "destination_size_bytes", "geometry_tier"):
        entry.pop(key, None)
    state_path.write_text(json.dumps(state), encoding="utf-8")

    code, rep = migrator.run_migration(str(faces), mode="apply", resume=True)
    assert code == 0
    _assert_invariant(rep)
    assert rep["counts"]["converted_2d"] == 1 and rep["counts"]["failed"] == 0
    assert (faces / "erin.fsz3d").read_bytes() == dest_bytes
    healed = json.loads(state_path.read_text(encoding="utf-8"))["entries"]["erin.fsz"]
    assert healed["status"] == "CONVERTED_2D" and healed["backup_path"]


def test_backup_write_error_leaves_no_partial_backup_and_no_publish(tmp_path: Path, monkeypatch) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "finn.fsz", {"f.png": _FAKE_PNG_A})
    before = src.read_bytes()

    def boom(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(migrator.shutil, "copyfileobj", boom)
    code, rep = migrator.run_migration(str(faces), mode="apply")
    assert code == 1 and rep["counts"]["failed"] == 1
    assert list((faces / "_backup_v2").glob("*")) == []
    assert not (faces / "finn.fsz3d").exists()
    assert src.read_bytes() == before


def test_apply_refuses_while_another_run_holds_the_lock_and_releases_it_after(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    src = _write_fsz(faces / "gwen.fsz", {"g.png": _FAKE_PNG_A})
    lock = faces / migrator.LOCK_FILE_NAME
    # Another process holds the lock, then is killed without releasing it.
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; from pathlib import Path; from update_lock import *\n"
         "lease = try_acquire_activity_lease(path=Path(sys.argv[1])); print('held', flush=True); time.sleep(60)",
         str(lock)], cwd=WORKTREE_ROOT / "app", stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert migrator.main(["--dir", str(faces), "--apply"]) == 2
        assert not (faces / "gwen.fsz3d").exists() and not (faces / "_backup_v2").exists()
    finally:
        holder.kill()
        holder.communicate()

    assert migrator.main(["--dir", str(faces), "--apply"]) == 0
    assert src.exists() and (faces / "gwen.fsz3d").exists()


def test_a_plain_second_apply_keeps_the_converted_journal_entry(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    _write_fsz(faces / "gina.fsz")
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    state_path = faces / ".fsz3d_migration_state.json"
    first = json.loads(state_path.read_text(encoding="utf-8"))["entries"]["gina.fsz"]
    assert first["status"] == "CONVERTED_2D"
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    assert json.loads(state_path.read_text(encoding="utf-8"))["entries"]["gina.fsz"] == first


def test_legacy_migration_refuses_to_overwrite_its_source(tmp_path: Path) -> None:
    source = _write_fsz(tmp_path / "old.fsz")
    before = source.read_bytes()
    for output in (None, str(source)):
        with pytest.raises(ValueError):
            faceset_v2.migrate_legacy_fsz(str(source), output)
    assert source.read_bytes() == before


def test_a_plain_apply_completes_the_entry_left_by_a_crash_and_keeps_its_backup(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    _write_fsz(faces / "hana.fsz")
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    state_path = faces / ".fsz3d_migration_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["entries"]["hana.fsz"]["status"] = "BACKED_UP"      # published, then died before saving state
    state_path.write_text(json.dumps(state), encoding="utf-8")
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    entry = json.loads(state_path.read_text(encoding="utf-8"))["entries"]["hana.fsz"]
    assert entry["status"] == "CONVERTED_2D"
    for key in ("transaction_id", "backup_path", "backup_sha256", "destination_sha256"):
        assert entry[key] == state["entries"]["hana.fsz"][key]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())


def test_report_lists_dropped_non_root_members_with_count(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    faces.mkdir()
    _write_fsz(
        faces / "hugo.fsz",
        {"h.png": _FAKE_PNG_A, "sub/extra.png": _FAKE_PNG_B},
        extra_members={"info.txt": b"note"},
    )
    code, report = migrator.run_migration(str(faces), mode="apply")
    assert code == 0
    _assert_invariant(report)
    row = next(a for a in report["actions"] if a["relative_path"] == "hugo.fsz")
    assert row["status"] == "CONVERTED_2D"
    assert row["dropped_members"] == ["info.txt", "sub/extra.png"]
    assert row["dropped_member_count"] == 2
    # The wrapper itself still holds only the root PNG and nothing else from the dropped set.
    with zipfile.ZipFile(faces / "hugo.fsz3d", "r") as zf:
        assert "sub/extra.png" not in zf.namelist() and "info.txt" not in zf.namelist()


def test_plain_rerun_reports_already_converted_not_conflict_skip(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    _write_fsz(faces / "ivy.fsz")
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    state_path = faces / ".fsz3d_migration_state.json"
    journal_before = state_path.read_text(encoding="utf-8")
    dest_before = (faces / "ivy.fsz3d").read_bytes()

    code, rep = migrator.run_migration(str(faces), mode="apply")
    assert code == 0
    row = next(a for a in rep["actions"] if a["relative_path"] == "ivy.fsz")
    assert row["status"] == "ALREADY_CONVERTED"
    assert row["reason"] == "journal_entry_converted_2d"
    assert "destination_exists_conflict" not in json.dumps(rep["actions"])
    assert state_path.read_text(encoding="utf-8") == journal_before
    assert (faces / "ivy.fsz3d").read_bytes() == dest_before


def test_an_archive_the_app_refuses_is_not_converted(tmp_path: Path) -> None:
    for metadata in ({}, _metadata("missing.png"), _metadata("face0.png", version=None)):
        ok, reason, _ = migrator.inspect_legacy_fsz(_write_fsz(tmp_path / "a.fsz", metadata=metadata))
        assert not ok and reason.startswith("app_cannot_load:")
    archive = _write_fsz(tmp_path / "b.fsz", extra_members={"com\u00b9.png": _FAKE_PNG_A})
    assert migrator.inspect_legacy_fsz(archive)[1].startswith("app_cannot_load:")


def test_retry_after_a_failed_publish_reuses_the_backup(tmp_path: Path, monkeypatch) -> None:
    faces = tmp_path / "faces"
    _write_fsz(faces / "jan.fsz")

    def boom(*_args):
        raise PermissionError("locked")

    with monkeypatch.context() as patched:
        patched.setattr(migrator, "_publish_no_replace", boom)
        assert migrator.run_migration(str(faces), mode="apply")[0] == 1
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    assert len(list((faces / "_backup_v2").iterdir())) == 1
    assert migrator.run_migration(str(faces), mode="verify-only")[0] == 0


def test_a_killed_run_is_finished_by_the_next_one(tmp_path: Path) -> None:
    """Kill a real process at each step; one more --apply must finish with one backup and a true journal."""
    kill_at = {"copy": "migrator.shutil.copyfileobj", "backed_up": "migrator._build_fsz3d_candidate",
               "built": "migrator._publish_no_replace", "published": "migrator.sha256_file"}
    for step, target in kill_at.items():
        faces = tmp_path / step
        _write_fsz(faces / "ned.fsz")
        condition = {"built": "str(a[1]).endswith('.fsz3d')", "published": "str(a[0]).endswith('.fsz3d')"}.get(step, "True")
        code = f"""
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("migrator", sys.argv[1]); migrator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migrator)
real = {target}
def die(*a, **k):
    if {condition}: os._exit(9)
    return real(*a, **k)
{target} = die
migrator.run_migration(sys.argv[2], mode="apply")
"""
        assert subprocess.run([sys.executable, "-c", code, str(SCRIPT_PATH), str(faces)]).returncode == 9, step
        if step == "published":
            (faces / migrator.STATE_FILE_NAME).unlink()
        code, rep = migrator.run_migration(str(faces), mode="apply")
        assert code == 0 and rep["actions"][0]["status"] == "CONVERTED_2D", step
        assert len(list((faces / "_backup_v2").iterdir())) == 1, step
        assert not list(faces.glob("*.part")), step
        (faces / "ned.fsz").unlink()
        code, rep = migrator.run_migration(str(faces), mode="verify-only")
        assert code == 0 and rep["actions"][0]["reason"] == "ok_source_removed", step


def test_an_unreadable_file_or_report_does_not_stop_the_rest(tmp_path: Path, monkeypatch) -> None:
    faces = tmp_path / "faces"
    for name in ("lou", "max"):
        _write_fsz(faces / f"{name}.fsz")
    real_sha = migrator.sha256_file

    def locked(path):
        if Path(path).name == "lou.fsz":
            raise PermissionError("in use")
        return real_sha(path)

    monkeypatch.setattr(migrator, "sha256_file", locked)
    code, rep = migrator.run_migration(str(faces), mode="apply", report_path=str(faces / "max.fsz" / "r.json"))
    assert code == 2 and rep["error"].startswith("report_not_written:")
    assert rep["invalid"] == [{"relative_path": "lou.fsz", "reason": "unreadable:PermissionError"}]
    assert rep["counts"]["converted_2d"] == 1 and (faces / "max.fsz3d").exists()


def test_a_journal_being_read_by_someone_else_is_still_updated(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    migrator.atomic_write_json(path, {"n": 1})
    reader = open(path, "rb")
    timer = threading.Timer(0.2, reader.close)
    timer.start()
    migrator.atomic_write_json(path, {"n": 2})
    timer.join()
    assert json.loads(path.read_text(encoding="utf-8")) == {"n": 2}


def test_a_journal_over_one_megabyte_still_loads(tmp_path: Path) -> None:
    state = migrator.load_state(tmp_path / "state.json", tmp_path)
    state["entries"] = {f"{i}.fsz": {"reason": "x" * 700} for i in range(2000)}
    migrator.save_state(tmp_path / "state.json", state)
    assert len(migrator.load_state(tmp_path / "state.json", tmp_path)["entries"]) == 2000


def test_reports_do_not_hide_problems(tmp_path: Path) -> None:
    faces = tmp_path / "faces"
    _write_fsz(faces / "kim.fsz")
    before = migrator.run_migration(str(faces))[1]["counts"]["discovered"]
    assert migrator.run_migration(str(faces), mode="apply")[0] == 0
    # The new .fsz3d and _backup_v2 are counted; the journal is not.
    assert migrator.run_migration(str(faces))[1]["counts"]["discovered"] == before + 2

    next((faces / "_backup_v2").iterdir()).write_bytes(b"damaged")
    code, rep = migrator.run_migration(str(faces), mode="verify-only")
    assert code == 1 and rep["actions"][0]["reason"] == "backup_sha256_mismatch"

    (faces / migrator.STATE_FILE_NAME).unlink()
    for mode in ("dry-run", "apply"):
        code, rep = migrator.run_migration(str(faces), mode=mode)
        assert code == 0 and rep["actions"][0]["status"] == "ALREADY_CONVERTED"

    (faces / "broken.fsz").write_bytes(b"not a zip")
    assert migrator.run_migration(str(faces), mode="apply")[0] == 1


def test_another_recognition_space_is_refused_not_relabelled(tmp_path: Path) -> None:
    from roop.recognition_registry import get_model_spec
    for name, expected in (("default", "ok"), ("adaface", "recognition_namespace_mismatch")):
        space = get_model_spec(name).embedding_space_id
        for metadata in (_metadata("face0.png", embedding_space_id=space),
                         _metadata(sources=[{"reference_member": "face0.png",
                                             "identity": {"embedding_space_id": space}}])):
            archive = _write_fsz(tmp_path / f"{name}.fsz", metadata=metadata)
            assert migrator.inspect_legacy_fsz(archive)[1] == expected
