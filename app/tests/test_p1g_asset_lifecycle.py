"""P1G source lifecycle: revoke, rebake, relink, derived-cache removal and cancel.

Every action changes the gallery and the in-memory vector cache only. The archive on
disk is never deleted, and responses carry status, reason codes, indices and counts,
never a path or a vector.
"""

import json
import os
import sys
from types import SimpleNamespace

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)
os.environ.setdefault("ROOP_SKIP_STARTUP", "1")

import roop.globals as roop_globals  # noqa: E402
import ui.globals as ui_globals  # noqa: E402
import source_gallery as sg  # noqa: E402
from roop import faceset_manager  # noqa: E402
from roop.FaceSet import FaceSet  # noqa: E402
from roop.model_integrity import sha256_file  # noqa: E402


@pytest.fixture
def gallery(monkeypatch):
    faces, thumbs = [], []
    monkeypatch.setattr(roop_globals, "INPUT_FACESETS", faces)
    monkeypatch.setattr(ui_globals, "ui_input_thumbs", thumbs)
    return faces, thumbs


def _archive(tmp_path, name, body=b"fsz-a"):
    path = tmp_path / name
    path.write_bytes(body)
    return str(path)


def _entry(path, sha, identity=None):
    fs = FaceSet()
    fs._source_path = path
    fs._source_id = identity or path
    fs._source_sha256 = sha
    return fs


def _fake_ingest(monkeypatch, faces, thumbs, on_ingest=None, error=None):
    """Stands in for the archive reader: appends a fresh entry the way _ingest_faceset does."""
    def ingest(path):
        if on_ingest is not None:
            on_ingest()
        if error is not None:
            raise error
        fs = _entry(path, sha256_file(path))
        faces.append(fs)
        thumbs.append(None)
        return fs
    monkeypatch.setattr(sg, "_ingest_faceset", ingest)


def test_revoke_drops_the_entry_and_its_vectors_but_keeps_the_archive(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz")
    other = _archive(tmp_path, "b.fsz", b"b")
    sha = sha256_file(path)
    faces.extend([_entry(path, sha), _entry(other, "other")])
    thumbs.extend([None, None])
    monkeypatch.setitem(faceset_manager._cache, (sha, "m", "p"), object())
    monkeypatch.setitem(faceset_manager._cache, ("other", "m", "p"), object())

    assert sg.revoke_source(0) == {"status": "ok", "index": 0, "evicted": 1, "disk_cache_present": False}
    assert len(faces) == 1 and len(thumbs) == 1 and faces[0]._source_path == other
    assert (sha, "m", "p") not in faceset_manager._cache
    assert ("other", "m", "p") in faceset_manager._cache
    assert os.path.isfile(path)


@pytest.mark.parametrize("index", [5, -1, "0", None, False, True])
def test_revoke_refuses_an_unknown_index(gallery, index):
    faces, _ = gallery
    faces.append(_entry("x.fsz", "sha"))
    assert sg.revoke_source(index) == {"status": "refused", "reason": "no_such_source"}
    assert len(faces) == 1


def test_cache_removal_evicts_only_that_archive_and_touches_no_file(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz")
    sha = sha256_file(path)
    faces.append(_entry(path, sha))
    thumbs.append(None)
    monkeypatch.setitem(faceset_manager._cache, (sha, "m", "p"), object())
    monkeypatch.setitem(faceset_manager._cache, ("other", "m", "p"), object())

    assert sg.remove_source_cache(0) == {"status": "ok", "index": 0, "evicted": 1, "disk_cache_present": False}
    assert (sha, "m", "p") not in faceset_manager._cache
    assert ("other", "m", "p") in faceset_manager._cache
    assert len(faces) == 1 and os.path.isfile(path)


def test_cache_removal_refuses_an_entry_without_an_archive(gallery):
    faces, thumbs = gallery
    faces.append(FaceSet())
    thumbs.append(None)
    assert sg.remove_source_cache(0) == {"status": "refused", "reason": "no_archive_source"}


def test_rebake_replaces_the_entry_in_place_and_keeps_its_identity(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz")
    original = _entry(path, sha256_file(path), identity="identity-kept")
    faces.extend([original, _entry(_archive(tmp_path, "b.fsz", b"b"), "b")])
    thumbs.extend([None, None])
    _fake_ingest(monkeypatch, faces, thumbs)

    result = sg.rebake_source(0)

    assert result == {"status": "ok", "index": 0}
    assert len(faces) == 2 and len(thumbs) == 2
    assert faces[0] is not original
    assert faces[0]._source_id == "identity-kept"
    assert faces[1]._source_sha256 == "b"
    assert str(tmp_path) not in json.dumps(result)


def test_rebake_refuses_a_changed_archive_and_leaves_the_gallery_alone(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz", b"original bytes")
    faces.append(_entry(path, sha256_file(path)))
    thumbs.append(None)
    _fake_ingest(monkeypatch, faces, thumbs)
    before = list(faces)
    (tmp_path / "a.fsz").write_bytes(b"replaced bytes")

    assert sg.rebake_source(0) == {"status": "refused", "reason": "content_changed"}
    assert faces == before

    os.remove(path)
    assert sg.rebake_source(0) == {"status": "refused", "reason": "missing_file"}
    assert faces == before


def test_rebake_refuses_an_entry_that_is_not_an_archive(gallery):
    faces, thumbs = gallery
    faces.append(FaceSet())
    thumbs.append(None)
    assert sg.rebake_source(0) == {"status": "refused", "reason": "no_archive_source"}


def test_invalid_archive_keeps_the_old_entry(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz")
    original = _entry(path, sha256_file(path))
    faces.append(original)
    thumbs.append(None)
    _fake_ingest(monkeypatch, faces, thumbs, error=ValueError("no detectable faces"))

    assert sg.rebake_source(0) == {"status": "refused", "reason": "invalid_archive"}
    assert faces == [original] and thumbs == [None]


def test_relink_accepts_an_identical_copy_at_a_new_path(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    old = _archive(tmp_path, "old.fsz", b"same content")
    faces.append(_entry(old, sha256_file(old), identity="identity-kept"))
    thumbs.append(None)
    os.remove(old)
    moved = tmp_path / "moved"
    moved.mkdir()
    new = _archive(moved, "a.fsz", b"same content")
    _fake_ingest(monkeypatch, faces, thumbs)

    result = sg.relink_source(0, new)
    assert result == {"status": "ok", "index": 0}
    assert faces[0]._source_path == os.path.abspath(new)
    assert faces[0]._source_id == "identity-kept"
    assert str(tmp_path) not in json.dumps(result)


def test_relink_refuses_different_content_and_non_archives(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    old = _archive(tmp_path, "old.fsz", b"the person")
    faces.append(_entry(old, sha256_file(old)))
    thumbs.append(None)
    _fake_ingest(monkeypatch, faces, thumbs)
    other = _archive(tmp_path, "other.fsz", b"someone else")

    assert sg.relink_source(0, other) == {"status": "refused", "reason": "content_changed"}
    assert sg.relink_source(0, _archive(tmp_path, "clip.mp4", b"the person")) == {
        "status": "refused", "reason": "not_an_archive"}
    assert len(faces) == 1 and faces[0]._source_path == old


def test_cancel_during_ingest_rolls_back_to_the_old_entry(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz")
    original = _entry(path, sha256_file(path))
    faces.append(original)
    thumbs.append(None)
    results = []
    _fake_ingest(monkeypatch, faces, thumbs,
                 on_ingest=lambda: results.append(sg.cancel_source_job()))

    assert sg.rebake_source(0) == {"status": "cancelled", "index": 0}
    assert results == [{"status": "cancel_requested"}]
    assert faces == [original] and thumbs == [None]


def test_cancel_when_idle_reports_not_running(gallery):
    assert sg.cancel_source_job() == {"status": "not_running"}


def test_a_second_action_is_refused_while_one_is_running(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz")
    faces.append(_entry(path, sha256_file(path)))
    thumbs.append(None)
    nested = []
    _fake_ingest(monkeypatch, faces, thumbs,
                 on_ingest=lambda: nested.append(sg.revoke_source(0)))

    assert sg.rebake_source(0) == {"status": "ok", "index": 0}
    assert nested == [{"status": "refused", "reason": "busy"}]
    assert len(faces) == 1


def test_ingest_records_the_archive_hash_it_read(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    archive = _archive(tmp_path, "a.fsz", b"archive bytes")
    frame = SimpleNamespace(mask_offsets=None)
    monkeypatch.setattr(sg, "read_faceset_metadata", lambda path: None)
    monkeypatch.setattr(sg, "_mask_offsets_from_cfg", lambda: [0.0] * 10)
    monkeypatch.setattr(sg.util, "unzip",
                        lambda src, dst: open(os.path.join(dst, "ref.png"), "wb").close())
    monkeypatch.setattr(sg, "get_image_frame", lambda path: None)
    monkeypatch.setattr(sg, "extract_face_images", lambda path, opts: [(frame, None)])

    face_set = sg._ingest_faceset(archive)

    assert face_set._source_sha256 == sha256_file(archive)
    assert faces == [face_set]


def test_relink_refuses_unc_and_unconfined_paths(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    old = _archive(tmp_path, "old.fsz", b"same")
    faces.append(_entry(old, sha256_file(old)))
    thumbs.append(None)
    assert sg.relink_source(0, r"\\server\share\x.fsz") == {"status": "refused", "reason": "unsafe_path"}
    assert sg.relink_source(0, r"  \\server\share\x.fsz") == {"status": "refused", "reason": "unsafe_path"}
    assert sg.relink_source(0, "a\x00b.fsz") == {"status": "refused", "reason": "unsafe_path"}
    assert sg.relink_source(0, "") == {"status": "refused", "reason": "unsafe_path"}
    assert sg.relink_source(0, None) == {"status": "refused", "reason": "unsafe_path"}
    import safe_paths
    monkeypatch.setattr(safe_paths, "confine_file", lambda p: None)
    new = _archive(tmp_path, "new.fsz", b"same")
    assert sg.relink_source(0, new, share_mode=True) == {"status": "refused", "reason": "outside_allowed_roots"}


def test_cache_is_preserved_when_reingest_fails_or_cancels(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz", b"keep-cache")
    sha = sha256_file(path)
    original = _entry(path, sha)
    faces.append(original)
    thumbs.append(None)
    sentinel = object()
    monkeypatch.setitem(faceset_manager._cache, (sha, "m", "p"), sentinel)

    _fake_ingest(monkeypatch, faces, thumbs, error=ValueError("bad"))
    assert sg.rebake_source(0) == {"status": "refused", "reason": "invalid_archive"}
    assert faceset_manager._cache[(sha, "m", "p")] is sentinel

    _fake_ingest(monkeypatch, faces, thumbs, on_ingest=sg.cancel_source_job)
    assert sg.rebake_source(0) == {"status": "cancelled", "index": 0}
    assert faceset_manager._cache[(sha, "m", "p")] is sentinel


def test_reingest_rejects_hash_mismatch_after_ingest(tmp_path, gallery, monkeypatch):
    faces, thumbs = gallery
    path = _archive(tmp_path, "a.fsz", b"original")
    sha = sha256_file(path)
    original = _entry(path, sha)
    faces.append(original)
    thumbs.append(None)

    def tampered_ingest(p):
        fs = _entry(p, "0" * 64)
        faces.append(fs)
        thumbs.append(None)
        return fs

    monkeypatch.setattr(sg, "_ingest_faceset", tampered_ingest)
    assert sg.rebake_source(0) == {"status": "refused", "reason": "content_changed"}
    assert faces == [original] and thumbs == [None]


def test_faceset_v2_validate_metadata_rejects_unsafe_index_reference_members():
    from roop.faceset_v2 import FORMAT_NAME, FORMAT_VERSION, validate_metadata
    bad = {
        "schema": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "sources": [{"reference_member": "face_0.png", "geometry": {}}],
        "index": {"reference_members": ["../evil.png"]},
    }
    with pytest.raises(ValueError, match="reference member is unsafe"):
        validate_metadata(bad)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
