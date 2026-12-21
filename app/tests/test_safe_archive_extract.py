"""Adversarial, synthetic-only coverage for the shared faceset ZIP extractor."""

import os
import stat
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from roop import utilities
from roop import safe_archive


def archive_at(path, members, *, compression=zipfile.ZIP_DEFLATED):
    """Write small test-only ZIPs; a member may be (name, bytes, unix_mode)."""
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        for item in members:
            name, data = item[:2]
            info = zipfile.ZipInfo(name)
            info.compress_type = compression
            if len(item) == 3:
                info.create_system = 3
                info.external_attr = item[2] << 16
            archive.writestr(info, data)
    return Path(path)


def assert_target_unchanged(target):
    assert {p.relative_to(target).as_posix() for p in target.rglob("*")} == {"keep.txt"}
    assert (target / "keep.txt").read_bytes() == b"keep"


def test_extracts_valid_nested_members_and_preserves_unrelated_target_files(tmp_path):
    source = archive_at(tmp_path / "nested.fsz", [
        ("views/", b""),
        ("views/front.png", b"front-image"),
        ("views/profile/rear.png", b"rear-image"),
    ])
    target = tmp_path / "out"
    target.mkdir()
    (target / "keep.txt").write_bytes(b"keep")

    utilities.unzip(str(source), str(target))

    assert (target / "views/front.png").read_bytes() == b"front-image"
    assert (target / "views/profile/rear.png").read_bytes() == b"rear-image"
    assert (target / "keep.txt").read_bytes() == b"keep"


@pytest.mark.parametrize("member", [
    "../escape.png", "/absolute.png", "C:/drive.png", "\\\\server\\share\\x.png",
    "a\\..\\escape.png", "a//b.png", "./dot.png", "a/../b.png", "name.", "name ",
])
def test_rejects_unsafe_or_ambiguous_member_names_before_publish(tmp_path, member):
    source = archive_at(tmp_path / "unsafe.fsz", [(member, b"synthetic")])
    target = tmp_path / "out"
    target.mkdir()
    (target / "keep.txt").write_bytes(b"keep")

    with pytest.raises(ValueError):
        utilities.unzip(str(source), str(target))

    assert_target_unchanged(target)
    assert not (tmp_path / "escape.png").exists()


@pytest.mark.parametrize("members", [
    [("A.png", b"first"), ("a.png", b"second")],
    [("a", b"file"), ("a/b.png", b"child")],
    [("a/b.png", b"child"), ("a", b"file")],
])
def test_rejects_duplicate_casefolded_names_and_file_directory_conflicts(tmp_path, members):
    source = archive_at(tmp_path / "ambiguous.fsz", members)
    target = tmp_path / "out"
    target.mkdir()
    (target / "keep.txt").write_bytes(b"keep")

    with pytest.raises(ValueError):
        utilities.unzip(str(source), str(target))

    assert_target_unchanged(target)


@pytest.mark.parametrize("unix_mode", [stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o600,
                                        stat.S_IFCHR | 0o600])
def test_rejects_symlinks_and_special_file_members(tmp_path, unix_mode):
    source = archive_at(tmp_path / "special.fsz", [("view.png", b"payload", unix_mode)])
    target = tmp_path / "out"
    target.mkdir()

    with pytest.raises(ValueError, match="symlink or special"):
        utilities.unzip(str(source), str(target))

    assert list(target.iterdir()) == []


@pytest.mark.parametrize("suffix", [".exe", ".py", ".pickle", ".dll"])
def test_rejects_executable_and_pickle_members(tmp_path, suffix):
    source = archive_at(tmp_path / "code.fsz", [("payload" + suffix, b"payload")])
    target = tmp_path / "out"
    target.mkdir()

    with pytest.raises(ValueError, match="executable or pickle"):
        utilities.unzip(str(source), str(target))

    assert list(target.iterdir()) == []


def test_enforces_member_count_before_zipfile_member_table_is_loaded(tmp_path):
    source = archive_at(tmp_path / "many.fsz", [(f"{i}.png", b"x") for i in range(3)])
    target = tmp_path / "out"
    target.mkdir()

    with mock.patch.object(safe_archive, "_ZIP_MAX_MEMBERS", 2):
        with pytest.raises(ValueError, match="too many members"):
            utilities.unzip(str(source), str(target))

    assert list(target.iterdir()) == []


def test_enforces_archive_member_aggregate_and_ratio_budgets(tmp_path):
    too_large_member = archive_at(tmp_path / "member.fsz", [("x.png", b"x" * 12)])
    with mock.patch.object(safe_archive, "_ZIP_MAX_MEMBER_BYTES", 10):
        with pytest.raises(ValueError, match="member exceeds"):
            utilities.unzip(str(too_large_member), str(tmp_path / "member-out"))

    aggregate = archive_at(tmp_path / "aggregate.fsz", [("a.png", b"123456"), ("b.png", b"abcdef")],
                           compression=zipfile.ZIP_STORED)
    with mock.patch.object(safe_archive, "_ZIP_MAX_MEMBER_BYTES", 10), \
            mock.patch.object(safe_archive, "_ZIP_MAX_EXPANDED_BYTES", 10):
        with pytest.raises(ValueError, match="total size limit"):
            utilities.unzip(str(aggregate), str(tmp_path / "aggregate-out"))

    ratio = archive_at(tmp_path / "ratio.fsz", [("x.png", b"a" * 4096)])
    with mock.patch.object(safe_archive, "_ZIP_MAX_RATIO", 2.0):
        with pytest.raises(ValueError, match="compression-ratio"):
            utilities.unzip(str(ratio), str(tmp_path / "ratio-out"))

    assert not (tmp_path / "member-out").exists()
    assert not (tmp_path / "aggregate-out").exists()
    assert not (tmp_path / "ratio-out").exists()


def test_enforces_compressed_archive_and_central_directory_limits(tmp_path):
    source = archive_at(tmp_path / "bounded.fsz", [("x.png", b"x")])
    with mock.patch.object(safe_archive, "_ZIP_MAX_ARCHIVE_BYTES", source.stat().st_size - 1):
        with pytest.raises(ValueError, match="archive exceeds"):
            utilities.unzip(str(source), str(tmp_path / "archive-out"))

    long_comment = zipfile.ZipInfo("x.png")
    long_comment.comment = b"c" * 256
    commented = tmp_path / "commented.fsz"
    with zipfile.ZipFile(commented, "w") as archive:
        archive.writestr(long_comment, b"x")
    with mock.patch.object(safe_archive, "_ZIP_MAX_CENTRAL_DIRECTORY_BYTES", 100):
        with pytest.raises(ValueError, match="central directory"):
            utilities.unzip(str(commented), str(tmp_path / "directory-out"))

    assert not (tmp_path / "archive-out").exists()
    assert not (tmp_path / "directory-out").exists()


def test_crc_failure_does_not_partially_replace_target(tmp_path):
    source = archive_at(tmp_path / "corrupt.fsz", [("replace.png", b"original")],
                        compression=zipfile.ZIP_STORED)
    blob = source.read_bytes()
    source.write_bytes(blob.replace(b"original", b"tampered", 1))
    target = tmp_path / "out"
    target.mkdir()
    (target / "replace.png").write_bytes(b"old-content")
    (target / "keep.txt").write_bytes(b"keep")

    with pytest.raises(zipfile.BadZipFile):
        utilities.unzip(str(source), str(target))

    assert (target / "replace.png").read_bytes() == b"old-content"
    assert (target / "keep.txt").read_bytes() == b"keep"
    assert sorted(p.name for p in target.iterdir()) == ["keep.txt", "replace.png"]


def test_publish_failure_restores_existing_target_files(tmp_path):
    source = archive_at(tmp_path / "publish.fsz", [("a.png", b"new-a"), ("b.png", b"new-b")])
    target = tmp_path / "out"
    target.mkdir()
    (target / "a.png").write_bytes(b"old-a")
    (target / "b.png").write_bytes(b"old-b")
    real_replace = os.replace
    failed_once = False

    def fail_second_publish(src, dst):
        nonlocal failed_once
        if Path(dst) == target / "b.png" and not failed_once:
            failed_once = True
            raise OSError("synthetic publish failure")
        return real_replace(src, dst)

    with mock.patch.object(safe_archive.os, "replace", side_effect=fail_second_publish):
        with pytest.raises(OSError, match="synthetic publish failure"):
            utilities.unzip(str(source), str(target))

    assert (target / "a.png").read_bytes() == b"old-a"
    assert (target / "b.png").read_bytes() == b"old-b"


def test_rejects_symlinked_source_and_target(tmp_path):
    source = archive_at(tmp_path / "valid.fsz", [("x.png", b"x")])
    source_link = tmp_path / "source-link.fsz"
    target = tmp_path / "out"
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        source_link.symlink_to(source)
        target.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    with pytest.raises(ValueError, match="symlink or junction"):
        utilities.unzip(str(source_link), str(tmp_path / "source-out"))
    with pytest.raises(ValueError, match="symlink or junction|link or file"):
        utilities.unzip(str(source), str(target))
    assert list(outside.iterdir()) == []


def test_reparse_point_attribute_is_recognized_without_windows_link_privileges():
    junction_stat = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x0400)
    assert safe_archive._zip_is_reparse(junction_stat)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_rejects_windows_junction_target(tmp_path):
    source = archive_at(tmp_path / "valid.fsz", [("x.png", b"x")])
    outside = tmp_path / "outside"
    junction = tmp_path / "out"
    outside.mkdir()
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip(f"junction creation unavailable: {result.stderr.strip()}")
    try:
        with pytest.raises(ValueError, match="symlink or junction|link or file"):
            utilities.unzip(str(source), str(junction))
        assert list(outside.iterdir()) == []
    finally:
        if os.path.lexists(junction):
            os.rmdir(junction)


@pytest.mark.parametrize("member", ["bad\x01.png", "bad\n.png", "bad\t.png", "bad\x1f.png", "bad\x7f.png"])
def test_rejects_ascii_control_chars_in_member_names(tmp_path, member):
    source = archive_at(tmp_path / "ctrl.fsz", [(member, b"payload")])
    with pytest.raises(ValueError, match="invalid or ambiguous name"):
        with safe_archive.open_validated_zip(str(source)):
            pass


def test_open_validated_zip_extension_allowlist_and_read_member_bounded(tmp_path):
    source = archive_at(tmp_path / "ext.fsz", [("0.png", b"png-bytes"), ("metadata.json", b"{}")])
    with safe_archive.open_validated_zip(str(source), allow_extensions={".png", ".json"}) as zf:
        assert safe_archive.read_member_bounded(zf, zf.getinfo("0.png"), max_bytes=32) == b"png-bytes"
        with pytest.raises(ValueError, match="exceeds"):
            safe_archive.read_member_bounded(zf, zf.getinfo("0.png"), max_bytes=4)
    with pytest.raises(ValueError, match="extension is not allowed"):
        with safe_archive.open_validated_zip(str(source), allow_extensions={".png"}):
            pass


def test_rejects_central_directory_overlapping_eocd_and_bad_zip64_offset(tmp_path):
    import io
    import struct

    source = archive_at(tmp_path / "cd.fsz", [("x.png", b"x")])
    raw = bytearray(source.read_bytes())
    eocd_pos = raw.rfind(b"PK\x05\x06")
    assert eocd_pos >= 0
    orig_cd_size = struct.unpack_from("<L", raw, eocd_pos + 12)[0]
    # Inflate declared CD size so directory_offset + directory_size > eocd_pos (<= file_size).
    struct.pack_into("<L", raw, eocd_pos + 12, orig_cd_size + 1)
    with pytest.raises(ValueError, match="central directory is outside"):
        safe_archive._zip_eocd_limits(io.BytesIO(raw), len(raw))

    # Build a synthetic tail with ZIP64 markers and an out-of-range zip64_offset.
    locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, 1024, 1)
    eocd = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    buf = locator + eocd
    with pytest.raises(ValueError, match="invalid ZIP64 end record"):
        safe_archive._zip_eocd_limits(io.BytesIO(buf), len(buf))


def test_publish_rejects_dangling_symlink_directory(tmp_path):
    stage = tmp_path / "stage"
    target = tmp_path / "target"
    (stage / "sub").mkdir(parents=True)
    (stage / "sub" / "a.png").write_bytes(b"ok")
    target.mkdir()
    dangling = target / "sub"
    try:
        dangling.symlink_to(tmp_path / "missing-dir", target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    entries = [(None, ("sub", "a.png"), False)]
    with pytest.raises(ValueError, match="unsafe"):
        safe_archive._zip_publish(str(stage), str(target), entries)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
