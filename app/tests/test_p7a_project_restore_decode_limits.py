"""Project restore rejects oversized media before decoding or dispatch."""
from __future__ import annotations

import os
import sys
import types
from unittest import mock

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)
os.environ.setdefault("ROOP_REACT_CLIENT", "1")

import api  # noqa: E402
import api_access  # noqa: E402
import routes_projects  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client():
    api_access.set_policy(api_access.AccessPolicy(share=False))
    try:
        yield TestClient(api.app)
    finally:
        api_access.set_policy(None)


def _oversized_png(path):
    from PIL import Image
    from roop import consent_record

    Image.new("RGB", (consent_record.DECODE_LIMITS["max_side"] + 1, 1)).save(path)
    return str(path)


def _record(tmp_path, *, sources=(), target=None):
    return {
        "id": "synthetic-restore-project",
        "state": "RECOVERABLE",
        "job_id": None,
        "inputs": {
            "sources": list(sources),
            "target": {"path": target, "target_media_id": "restore-target"},
            "target_context": {},
            "target_faces": [],
            "frame_start": 0,
            "frame_end": 0,
        },
        "checkpoint": {"segments": []},
        "output": {"directory": str(tmp_path)},
        "settings": {"payload": {}},
        "automation": {},
        "timeline": {},
    }


def _stub_project_read(monkeypatch, record):
    monkeypatch.setattr(routes_projects.checkpoints, "load", lambda _project_id: record)
    monkeypatch.setattr(routes_projects.checkpoints, "load_blockers", lambda _record: [])
    monkeypatch.setattr(routes_projects, "_validated", lambda _record: [])


def test_project_load_checks_source_before_face_extraction(client, monkeypatch, tmp_path):
    source_path = _oversized_png(tmp_path / "large-source.png")
    record = _record(tmp_path, sources=[{"path": source_path, "source_id": "source-1"}],
                     target=source_path)
    _stub_project_read(monkeypatch, record)
    monkeypatch.setattr(api, "_progress", {"processing": False})
    import source_gallery
    monkeypatch.setattr(source_gallery, "_sources_clear", lambda: None)
    import roop.face_util as face_util
    extract = mock.Mock()
    monkeypatch.setattr(face_util, "extract_face_images", extract)

    response = client.post(f"/api/projects/{record['id']}/load")

    assert response.status_code == 409
    assert "frame side exceeds limit" in response.json()["message"]
    extract.assert_not_called()
    assert os.path.isfile(source_path)  # Project restore never deletes user-owned input.


def test_project_load_checks_target_before_entry_or_frame_refresh(client, monkeypatch, tmp_path):
    target_path = _oversized_png(tmp_path / "large-target.png")
    record = _record(tmp_path, target=target_path)
    _stub_project_read(monkeypatch, record)
    monkeypatch.setattr(api, "_progress", {"processing": False})
    import source_gallery
    monkeypatch.setattr(source_gallery, "_sources_clear", lambda: None)
    refresh = mock.Mock()
    monkeypatch.setattr(api, "_refresh_target_frames", refresh)

    with mock.patch("roop.ProcessEntry.ProcessEntry") as entry_factory:
        response = client.post(f"/api/projects/{record['id']}/load")

    assert response.status_code == 409
    assert "frame side exceeds limit" in response.json()["message"]
    entry_factory.assert_not_called()
    refresh.assert_not_called()
    assert os.path.isfile(target_path)


def test_project_resume_checks_target_before_dispatch(client, monkeypatch, tmp_path):
    target_path = _oversized_png(tmp_path / "resume-target.png")
    record = _record(tmp_path, target=target_path)
    _stub_project_read(monkeypatch, record)
    monkeypatch.setattr(routes_projects.checkpoints, "finalize_inputs", lambda _id: [])
    monkeypatch.setattr(routes_projects.checkpoints, "update_state", lambda *_args: record)
    monkeypatch.setattr(routes_projects.checkpoints, "summarize", lambda _record, *_args: {"id": record["id"]})
    monkeypatch.setattr(routes_projects, "_api", lambda: api)
    monkeypatch.setattr(api, "_terms_refusal", lambda: None)
    monkeypatch.setattr(api, "_authorize_project_consent", lambda *_args: (True, "ok"))
    monkeypatch.setattr(api, "_progress", {"processing": False})
    import source_gallery
    monkeypatch.setattr(source_gallery, "_sources_clear", lambda: None)
    refresh = mock.Mock()
    monkeypatch.setattr(api, "_refresh_target_frames", refresh)
    start = mock.Mock()
    monkeypatch.setattr(api, "_start_existing_project", start)
    import routes_queue
    resume_queued = mock.Mock()
    monkeypatch.setattr(routes_queue, "resume_project_job", resume_queued)
    journal = types.ModuleType("roop.journal")
    journal.verify_and_recover_segments = mock.Mock(return_value=([], 0, []))
    monkeypatch.setitem(sys.modules, "roop.journal", journal)

    response = client.post(f"/api/projects/{record['id']}/resume", json={"consent_attested": True})

    assert response.status_code == 409
    assert "frame side exceeds limit" in response.json()["reasons"][0]
    refresh.assert_not_called()
    start.assert_not_called()
    resume_queued.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
