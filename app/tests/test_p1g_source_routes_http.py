"""P1G source lifecycle over HTTP: revoke, rebake, relink, cache/remove and cancel.

Drives the real FastAPI app through TestClient, with the gallery lists and the
archive reader stubbed so no model, GPU or real .fsz content is needed. Each
endpoint gets one happy path and one refusal. The gallery state is monkeypatched
per test, so nothing leaks into other tests.
"""

import os
import shutil
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)
os.environ.setdefault("ROOP_SKIP_STARTUP", "1")

import roop.globals as roop_globals  # noqa: E402
import ui.globals as ui_globals  # noqa: E402
import source_gallery as sg  # noqa: E402
from roop.FaceSet import FaceSet  # noqa: E402
from roop.model_integrity import sha256_file  # noqa: E402


@pytest.fixture
def client(monkeypatch, tmp_path):
    import api
    import api_access
    from fastapi.testclient import TestClient

    faces, thumbs = [], []
    monkeypatch.setattr(roop_globals, "INPUT_FACESETS", faces)
    monkeypatch.setattr(ui_globals, "ui_input_thumbs", thumbs)
    # No target media is active, so the selection save is a no-op on disk.
    monkeypatch.setattr(api.state, "active_target_media_id", None, raising=False)
    api_access.set_policy(api_access.AccessPolicy(share=False))
    try:
        yield TestClient(api.app), faces, thumbs
    finally:
        api_access.set_policy(None)
        with sg._job_lock:
            sg._job.update(running=False, cancel=False)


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


def _fake_ingest(monkeypatch, faces, thumbs):
    """Stands in for the archive reader: appends a fresh entry like _ingest_faceset does."""
    def ingest(path):
        fs = _entry(path, sha256_file(path))
        faces.append(fs)
        thumbs.append(None)
        return fs
    monkeypatch.setattr(sg, "_ingest_faceset", ingest)


def test_revoke_happy_path_drops_one_source(client, tmp_path):
    http, faces, thumbs = client
    a = _archive(tmp_path, "a.fsz")
    b = _archive(tmp_path, "b.fsz", b"b")
    faces.extend([_entry(a, "sa"), _entry(b, "sb")])
    thumbs.extend([None, None])
    res = http.post("/api/source/revoke", json={"index": 0})
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert len(faces) == 1 and faces[0]._source_path == b


def test_revoke_refuses_an_unknown_index(client, tmp_path):
    http, faces, thumbs = client
    faces.append(_entry(_archive(tmp_path, "a.fsz"), "sa"))
    thumbs.append(None)
    res = http.post("/api/source/revoke", json={"index": 9})
    assert res.json() == {"status": "refused", "reason": "no_such_source"}
    assert len(faces) == 1


def test_revoke_below_selection_keeps_the_same_source_selected(client, tmp_path):
    # Regression for P1G-NEW-1: revoking an index lower than the selection must
    # shift the selection down so it still names the same source.
    http, faces, thumbs = client
    paths = [_archive(tmp_path, f"{n}.fsz", n.encode()) for n in "abc"]
    faces.extend(_entry(p, sha256_file(p)) for p in paths)
    thumbs.extend([None, None, None])
    import api
    api.state.selected_input_face_index = 2
    res = http.post("/api/source/revoke", json={"index": 0})
    assert res.json()["status"] == "ok"
    assert api.state.selected_input_face_index == 1
    assert api.state.active_target_selected_source_id == os.path.abspath(paths[2])


def test_revoke_last_source_resets_selection_to_none_id(client, tmp_path):
    http, faces, thumbs = client
    faces.append(_entry(_archive(tmp_path, "a.fsz"), "sa"))
    thumbs.append(None)
    import api
    api.state.selected_input_face_index = 0
    res = http.post("/api/source/revoke", json={"index": 0})
    assert res.json()["status"] == "ok"
    assert api.state.selected_input_face_index == 0
    assert api.state.active_target_selected_source_id is None


def test_rebake_happy_path_replaces_the_entry(client, tmp_path, monkeypatch):
    http, faces, thumbs = client
    path = _archive(tmp_path, "a.fsz")
    faces.append(_entry(path, sha256_file(path)))
    thumbs.append(None)
    _fake_ingest(monkeypatch, faces, thumbs)
    res = http.post("/api/source/rebake", json={"index": 0})
    assert res.json() == {"status": "ok", "index": 0}
    assert len(faces) == 1


def test_rebake_refuses_an_unknown_index(client):
    http, faces, thumbs = client
    res = http.post("/api/source/rebake", json={"index": 3})
    assert res.json() == {"status": "refused", "reason": "no_such_source"}


def test_relink_happy_path_accepts_an_identical_copy(client, tmp_path, monkeypatch):
    http, faces, thumbs = client
    old = _archive(tmp_path, "old.fsz", b"same")
    faces.append(_entry(old, sha256_file(old)))
    thumbs.append(None)
    new = str(tmp_path / "moved.fsz")
    shutil.copyfile(old, new)
    _fake_ingest(monkeypatch, faces, thumbs)
    res = http.post("/api/source/relink", json={"index": 0, "path": new})
    assert res.json()["status"] == "ok"


@pytest.mark.parametrize("bad_path", ["a\x00b.fsz", "  \\\\server\\share\\x.fsz"])
def test_relink_refuses_nul_and_unc_paths_as_unsafe(client, tmp_path, bad_path):
    # Regression for P1G-NEW-2: NUL and whitespace-prefixed UNC paths get the
    # normal refusal shape, never an uncaught ValueError or missing_file.
    http, faces, thumbs = client
    old = _archive(tmp_path, "old.fsz", b"same")
    faces.append(_entry(old, sha256_file(old)))
    thumbs.append(None)
    res = http.post("/api/source/relink", json={"index": 0, "path": bad_path})
    assert res.status_code == 200
    assert res.json() == {"status": "refused", "reason": "unsafe_path"}


def test_cache_remove_happy_path_evicts_and_keeps_the_gallery(client, tmp_path, monkeypatch):
    from roop import faceset_manager
    http, faces, thumbs = client
    path = _archive(tmp_path, "a.fsz")
    sha = sha256_file(path)
    faces.append(_entry(path, sha))
    thumbs.append(None)
    monkeypatch.setitem(faceset_manager._cache, (sha, "m", "p"), object())
    res = http.post("/api/source/cache/remove", json={"index": 0})
    assert res.json() == {"status": "ok", "index": 0, "evicted": 1, "disk_cache_present": False}
    assert (sha, "m", "p") not in faceset_manager._cache
    assert len(faces) == 1 and os.path.isfile(path)


def test_cache_remove_refuses_an_entry_without_an_archive(client):
    http, faces, thumbs = client
    faces.append(_entry("", None))
    thumbs.append(None)
    res = http.post("/api/source/cache/remove", json={"index": 0})
    assert res.json() == {"status": "refused", "reason": "no_archive_source"}


def test_cancel_happy_path_requests_cancel_of_a_running_job(client):
    http, _, _ = client
    with sg._job_lock:
        sg._job.update(running=True, cancel=False)
    res = http.post("/api/source/cancel")
    assert res.json() == {"status": "cancel_requested"}
    assert sg._job["cancel"] is True


def test_cancel_refuses_when_nothing_is_running(client):
    http, _, _ = client
    res = http.post("/api/source/cancel")
    assert res.json() == {"status": "not_running"}


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
