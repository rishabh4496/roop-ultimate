"""P7A follow-up: the access, consent and privacy gaps found on 2026-12-23."""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import api  # noqa: E402
import api_access  # noqa: E402
import routes_autotune  # noqa: E402
import routes_diagnostics  # noqa: E402
import routes_export  # noqa: E402
import routes_projects  # noqa: E402


# ── Host name: DNS rebinding ──────────────────────────────────────────────

async def _socket(websocket):
    await websocket.accept()
    await websocket.send_text("private")
    await websocket.close()


def _guarded(share=False):
    app = Starlette(routes=[Route("/api/settings", lambda request: PlainTextResponse("private")),
                            Route("/", lambda request: PlainTextResponse("ui")),
                            WebSocketRoute("/ws/frames", _socket)])
    policy = api_access.AccessPolicy(share)
    app.add_middleware(api_access.AccessControlMiddleware, policy_getter=lambda: policy)
    return TestClient(app), policy


@pytest.mark.parametrize("host", ["127.0.0.1:8001", "localhost:8001", "[::1]:8001", "42003.localhost", "roop.localhost:80"])
def test_local_host_names_are_served(host):
    client, _ = _guarded()
    assert client.get("/api/settings", headers={"host": host}).text == "private"


@pytest.mark.parametrize("path", ["/api/settings", "/"])
def test_a_rebound_host_name_is_refused(path):
    client, _ = _guarded()
    assert client.get(path, headers={"host": "rebound.attacker.example:8001"}).status_code == 403


def test_a_rebound_web_socket_is_refused():
    client, _ = _guarded()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/frames", headers={"host": "rebound.attacker.example:8001"}) as socket:
            socket.receive_text()


def test_a_host_with_a_user_part_is_refused():
    client, _ = _guarded()
    assert client.get("/api/settings", headers={"host": "attacker@localhost:8001"}).status_code == 403


def test_an_extra_host_name_can_be_allowed_explicitly(monkeypatch):
    monkeypatch.setenv("ROOP_ALLOWED_HOSTS", "studio.lan, other.lan")
    client, _ = _guarded()
    assert client.get("/api/settings", headers={"host": "studio.lan:8001"}).status_code == 200


def test_share_mode_checks_the_host_name_too():
    """It has no token, so a hostile site that re-points its own name here must be refused there as well."""
    policy = api_access.AccessPolicy(True)
    assert policy.host_allowed("192.168.1.20:8001") and not policy.host_allowed("studio.example")


# ── Internal fields must not come from a client ───────────────────────────

def test_a_browser_cannot_send_internal_render_fields():
    seen = {}
    with patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(api, "_configuration_ready", return_value=True), \
            patch.object(api, "_admit_swap", side_effect=lambda payload: seen.update(payload) or {"status": "no"}):
        api.trigger_swap({"consent_attested": True, "_autotune": True, "_consent_operation": "export",
                          "_project_id": "someone-elses", "keep": 1})
    assert seen.get("keep") == 1
    assert not [key for key in seen if key.startswith("_")]


# ── Auto-tune replays a render under that render's permission ─────────────

def _last_render(tmp_path):
    target = tmp_path / "target.mp4"
    target.write_bytes(b"target")
    face = tmp_path / "face.png"
    face.write_bytes(b"face")
    sha = api._project_checkpoint.file_sha256
    record = {"id": "p1", "inputs": {"target": {"sha256": sha(str(target))},
                                     "sources": [{"source_id": "s", "sha256": sha(str(face))}]}}
    return target, face, record


def _replay(target, face, record, authorized=(True, "ok")):
    with patch.object(api._project_checkpoint, "load", return_value=record), \
            patch.object(api, "list_files_process", [SimpleNamespace(filename=str(target))]), \
            patch.object(api, "_project_sources", return_value=[{"source_id": "s", "path": str(face)}]), \
            patch.object(api, "_authorize_project_consent", return_value=authorized):
        return api._replay_consent("p1", {"target_index": 0})


def test_an_unchanged_replay_is_allowed(tmp_path):
    assert _replay(*_last_render(tmp_path)) == (True, "ok")


@pytest.mark.parametrize("changed", ["target", "face"])
def test_a_replay_of_other_inputs_is_refused(tmp_path, changed):
    target, face, record = _last_render(tmp_path)
    {"target": target, "face": face}[changed].write_bytes(b"something else")
    allowed, reason = _replay(target, face, record)
    assert not allowed and "changed" in reason


def test_a_replay_of_a_revoked_render_is_refused(tmp_path):
    assert _replay(*_last_render(tmp_path), authorized=(False, "consent revoked")) == (False, "consent revoked")


def test_auto_tune_remembers_which_render_it_replays():
    routes_autotune.remember_payload({"_project_id": "p1", "target_index": 0})
    assert routes_autotune._last_project == "p1"
    assert "_project_id" not in routes_autotune._last_payload


def test_auto_tune_needs_the_terms():
    refusal = object()
    with patch.object(api, "_terms_refusal", return_value=refusal):
        assert routes_autotune.autotune_start() is refusal


# ── Withdrawing permission ────────────────────────────────────────────────

def _live_camera(monkeypatch):
    camera = SimpleNamespace(cam_active=True, stop_virtual_cam=MagicMock())
    monkeypatch.setitem(sys.modules, "roop.virtualcam", camera)
    import roop
    monkeypatch.setattr(roop, "virtualcam", camera, raising=False)
    return camera


def test_revoking_a_source_stops_the_live_camera(monkeypatch):
    camera = _live_camera(monkeypatch)
    with patch.object(api, "revoke_source", return_value={"status": "ok", "index": 0}):
        api.source_revoke({"index": 0})
    camera.stop_virtual_cam.assert_called_once_with()


def test_a_replay_is_refused_by_the_real_record_once_revoked(tmp_path):
    from roop import consent_record

    target, face, _ = _last_render(tmp_path)
    sha = api._project_checkpoint.file_sha256
    record = {"id": "p1", "inputs": {
        "target": {"target_media_id": "t", "sha256": sha(str(target))},
        "sources": [{"source_id": "s", "sha256": sha(str(face))}],
        "target_context": {"target_person_ids": ["person-1"], "target_person_source_mapping": {"person-1": "s"}}},
        "settings": {"payload": {}}}
    with patch.object(api._project_checkpoint, "load", side_effect=lambda _id: record), \
            patch.object(api._project_checkpoint, "save", side_effect=lambda value: record.update(value)), \
            patch.object(api, "list_files_process", [SimpleNamespace(filename=str(target))]), \
            patch.object(api, "_project_sources", return_value=[{"source_id": "s", "path": str(face)}]):
        assert api._authorize_project_consent("p1", {"consent_attested": True}, "render") == (True, "ok")
        assert api._replay_consent("p1", {"target_index": 0}) == (True, "ok")
        record["consent_records"] = [consent_record.revoke(item, "2026-12-23T00:00:00+00:00")
                                     for item in record["consent_records"]]
        allowed, reason = api._replay_consent("p1", {"target_index": 0})
    assert not allowed and "revoked" in reason


def test_withdrawing_a_project_stops_the_camera_and_its_auto_tune(monkeypatch):
    import routes_queue

    camera = _live_camera(monkeypatch)
    record = {"id": "p1", "consent_records": [{"record_id": "r1", "subject_id": "person-1"}]}
    cancelled = MagicMock()
    with patch.object(routes_projects.checkpoints, "load", return_value=record), \
            patch.object(routes_projects.checkpoints, "save"), \
            patch.object(routes_queue, "revoke_project_jobs", return_value=[]), \
            patch.object(routes_autotune, "replaying", side_effect=lambda pid: pid == "p1"), \
            patch.object(routes_autotune, "autotune_cancel", cancelled), \
            patch("roop.consent_record.revoke", side_effect=lambda item, at: dict(item, revoked_at=at)):
        answer = routes_projects.project_consent_revoke("p1", {})
    assert answer["revoked_record_ids"] == ["r1"]
    cancelled.assert_called_once_with()
    camera.stop_virtual_cam.assert_called_once_with()


def test_an_output_name_cannot_leave_the_output_folder(tmp_path, monkeypatch):
    """The name template is a setting, so anyone who can reach the app can change it."""
    import roop.globals as roop_globals
    from roop import utilities

    out = str(tmp_path / "output")
    monkeypatch.setattr(roop_globals, "output_path", out)
    for template in ("../../evil", "..\\..\\evil", str(tmp_path / "evil"), "D:evil"):
        monkeypatch.setattr(roop_globals, "CFG", SimpleNamespace(output_template=template))
        assert os.path.dirname(os.path.abspath(utilities.replace_template("clip.mp4"))) == out, template
    monkeypatch.setattr(roop_globals, "CFG", SimpleNamespace(output_template="takes/{file}"))
    assert os.path.abspath(utilities.replace_template("clip.mp4")) == os.path.join(out, "takes", "clip.mp4")


# ── Privacy and export ────────────────────────────────────────────────────

def test_offline_mode_does_not_ask_github_for_updates(monkeypatch):
    monkeypatch.setenv("ROOP_OFFLINE", "1")
    manager = MagicMock()
    with patch.dict(sys.modules, {"update_manager": manager}):
        report = routes_diagnostics.update_check(refresh=True)
    manager.check.assert_not_called()
    assert report["available"] is False and "offline" in " ".join(report["reasons"])


def test_re_exporting_needs_the_terms():
    refusal = object()
    with patch.object(api, "_terms_refusal", return_value=refusal):
        assert routes_export.apply_export({}) is refusal


def test_crash_dumps_carry_file_names_not_folders():
    from roop import crash_autopsy
    dirty = {"error_message": r"cannot open D:\Family Videos\Anna\clip.mp4",
             "last_50_logs": [r"reading C:/Users/someone/Pictures/face.png now", "frame 12 of 90",
                              r"share \\nas\private\take.mov"],
             "n": 3}
    clean = crash_autopsy.without_folders(dirty)
    text = str(clean)
    for folder in ("Family Videos", "Anna", "someone", "Pictures", "nas", "private"):
        assert folder not in text
    assert "clip.mp4" in text and "face.png" in text and "take.mov" in text
    assert clean["last_50_logs"][1] == "frame 12 of 90" and clean["n"] == 3
    for path in (r"C:\Users\Anna Smith", "C:/users/Anna Smith", "/home/anna", "file:///C:/Users/Anna/clip.mp4"):
        assert "anna" not in crash_autopsy.without_folders(path).lower(), path
    assert crash_autopsy.without_folders("see file:///C:/Users/Anna/clip.mp4") == "see file:///clip.mp4"


# ── Files that are loaded ─────────────────────────────────────────────────

def test_no_model_or_cache_file_can_run_code_when_loaded():
    """Every torch.load asks for weights only, and no numpy load accepts pickles (the flow-weights path is a setting)."""
    import re
    unsafe = []
    for path in (_ROOT / "app").rglob("*.py"):
        if {"tests", "env", "venv", ".venv", "site-packages", "KEEP", "OSDFace", "ComfyUI-SeedVR2_VideoUpscaler"} & set(path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        unsafe += [path.name + ": " + call for call in re.findall(r"torch\.load\((?:[^()]|\([^()]*\))*\)", text)
                   if "weights_only=True" not in call]
        unsafe += [path.name + ": allow_pickle=True"] * text.count("allow_pickle=True")
    assert not unsafe


# ── The separate face_engine server ───────────────────────────────────────

def _face_engine(tmp_path):
    pytest.importorskip("face_engine.server.api")
    from face_engine.server.api import create_app
    from face_engine.server.state import ServerSettings
    return TestClient(create_app(ServerSettings(workspace=tmp_path)), base_url="http://127.0.0.1:8765")


def test_face_engine_refuses_a_rebound_host_name(tmp_path):
    client = _face_engine(tmp_path)
    assert client.get("/api/outputs/none.mp4", headers={"host": "rebound.attacker.example:8765"}).status_code == 403


def test_face_engine_refuses_a_foreign_page_that_posts(tmp_path):
    client = _face_engine(tmp_path)
    assert client.post("/api/pipeline/start", json={}, headers={"origin": "https://attacker.example"}).status_code == 403
    assert client.post("/api/pipeline/start", json={}).status_code != 403


def test_a_project_says_whether_it_still_has_permission():
    record = {"id": "", "consent_records": [{"revoked_at": "2026-12-23T00:00:00+00:00"}]}
    assert api._project_checkpoint.summarize(record)["permission"] is False
    record["consent_records"].append({"revoked_at": None})
    assert api._project_checkpoint.summarize(record)["permission"] is True


def load_tests(loader, tests, pattern):
    """`unittest discover` would otherwise collect none of these (tests/unittest_shim.py)."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
