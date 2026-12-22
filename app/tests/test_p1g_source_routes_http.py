"""P1G source lifecycle over HTTP: revoke, rebake, relink, cache/remove and cancel.

Drives the real FastAPI app through TestClient, with the gallery lists and the
archive reader stubbed so no model, GPU or real .fsz content is needed. Each
endpoint gets one happy path and one refusal. The gallery state is monkeypatched
per test, so nothing leaks into other tests.
"""

import base64
import os
import shutil
import sys

import cv2
import numpy as np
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


def test_inventory_reports_state_without_paths_or_vectors(client, tmp_path):
    http, faces, thumbs = client
    good = _entry(_archive(tmp_path, "good.fsz"), sha256_file(_archive(tmp_path, "good.fsz")))
    good.faces = [{"embedding": np.ones(512), "pose": [0.0, -30.0, 0.0]}]
    good.face_metadata = [{"quality": {"score": 0.8}}]
    changed = _entry(_archive(tmp_path, "changed.fsz"), "0" * 64)
    gone = _entry(str(tmp_path / "gone.fsz"), "0" * 64)
    faces.extend([good, changed, gone])
    thumbs.extend([None, None, None])

    res = http.get("/api/source/inventory")

    body = res.json()
    assert (body["contract"], body["version"]) == ("roop-source-inventory", 1)
    assert [s["missing_reason"] for s in body["sources"]] == [None, "content_changed", "missing_file"]
    first = body["sources"][0]
    assert first["poses"] == ["left"] and first["quality"] == [0.8]
    assert first["supported_engines"] == ["2d"] and body["sources"][2]["supported_engines"] == []
    assert first["authorization"] == {"scope": "project", "active_projects": 0}
    assert first["thumbnail"] is None
    assert body["geometry"]["tier"] == "none" and body["geometry"]["active"] is False
    assert tmp_path.name not in res.text and "embedding" not in res.text


def test_inventory_counts_only_live_project_authorizations(client, tmp_path, monkeypatch):
    import api
    http, faces, thumbs = client
    path = _archive(tmp_path, "a.fsz")
    faces.append(_entry(path, sha256_file(path)))
    thumbs.append(None)
    live = {"source_mapping": {"p": api._consent_source_key(path)}, "revoked_at": None,
            "granted_at": "2020-01-01T00:00:00+00:00", "expires_at": "2999-01-01T00:00:00+00:00"}
    monkeypatch.setattr(api._project_checkpoint, "list_projects", lambda: [
        {"consent_records": [live, live]},
        {"consent_records": [{**live, "revoked_at": "2020-01-02T00:00:00+00:00"}]}])
    source = http.get("/api/source/inventory").json()["sources"][0]
    assert source["authorization"]["active_projects"] == 1


def test_thumbnail_token_is_bounded_and_dies_with_its_source(client, tmp_path):
    http, faces, thumbs = client
    path = _archive(tmp_path, "a.fsz")
    faces.append(_entry(path, sha256_file(path)))
    thumbs.append(np.zeros((900, 600, 3), np.uint8))
    url = http.get("/api/source/inventory").json()["sources"][0]["thumbnail"]

    res = http.get(url)
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    assert cv2.imdecode(np.frombuffer(res.content, np.uint8), 1).shape == (256, 170, 3)
    assert http.get("/api/source/thumb/not-a-token").status_code == 404

    http.post("/api/source/revoke", json={"index": 0})
    assert http.get(url).status_code == 404


def test_gallery_thumbnails_are_bounded(client):
    http, faces, thumbs = client
    faces.append(_entry("", None))
    thumbs.append(np.zeros((900, 600, 3), np.uint8))
    data = http.get("/api/state").json()["source_faces"][0].split(",", 1)[1]
    assert cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), 1).shape[0] == 256
    assert thumbs[0].shape[0] == 900  # saving to the library still uses the full crop


def test_a_project_records_the_bytes_that_were_loaded_not_the_bytes_on_disk_now(client, tmp_path):
    import api
    http, faces, thumbs = client
    path = _archive(tmp_path, "a.fsz", b"loaded")
    loaded = sha256_file(path)
    faces.append(_entry(path, loaded))
    thumbs.append(None)
    _archive(tmp_path, "a.fsz", b"swapped-in-later")

    source = api._project_sources()[0]

    assert source["sha256"] == loaded and "sha256_pending" not in source
    reasons = []
    api._project_checkpoint._same_file({**source, "size": os.path.getsize(path)}, reasons, "source 1")
    assert reasons == ["source 1 changed (sha256 mismatch)"]


def test_preview_authorization_refuses_an_archive_changed_since_load(client, tmp_path, monkeypatch):
    import api
    http, faces, thumbs = client
    path = _archive(tmp_path, "a.fsz", b"loaded")
    faces.append(_entry(path, sha256_file(path)))
    thumbs.append(None)
    _archive(tmp_path, "a.fsz", b"swapped-in-later")
    monkeypatch.setattr(api, "_preview_request_binding",
                        lambda _request: ({"target_id": "t", "mapping": {"p": path}}, ""))
    granted, reason = api._create_preview_consent_session({}, _archive(tmp_path, "clip.mp4"))
    assert granted is None and "changed" in reason


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
