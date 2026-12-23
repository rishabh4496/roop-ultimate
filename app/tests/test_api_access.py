"""Network exposure of the backend: loopback by default, no token in any mode,
foreign Origins and host names refused.

Before api_access existed the API bound to 127.0.0.1 but answered ANY browser
page: CORS was `*` with credentials (Starlette echoes the caller's Origin),
and /ws/telemetry accepted every upgrade. A remote web page could therefore
POST to e.g. /api/target/add_path on a visitor's machine. `server_share` only
ever reached the frozen Gradio UI (a gradio.live tunnel); it never widened
the API bind, so enabling it did nothing visible and nothing safe.

These drive the real ASGI app through Starlette's TestClient with explicit
loopback and remote client addresses, so share-mode transport checks are
tested rather than inferred from headers alone.
"""

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

os.environ.setdefault('ROOP_REACT_CLIENT', '1')

import api  # noqa: E402
import api_access  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

PING = "/api/ui/status"          # cheap, side-effect free, exists in every build


def _yaml(text):
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


class LoopbackDefault(unittest.TestCase):
    """Nothing but an explicit request turns share mode on."""

    def tearDown(self):
        api_access.set_policy(None)

    def test_share_is_off_unless_asked_for(self):
        self.assertFalse(api_access.share_requested(_yaml("max_threads: 4\n"), argv=[]))
        self.assertFalse(api_access.share_requested(_yaml("server_share: false\n"), argv=[]))
        self.assertFalse(api_access.share_requested(_yaml("server_share: 'yes'\n"), argv=[]))
        self.assertFalse(api_access.share_requested("/nonexistent/config.yaml", argv=[]))
        self.assertFalse(api_access.share_requested(_yaml(": not yaml: [\n"), argv=[]))
        # env vars are not a way in
        with mock.patch.dict(os.environ, {"ROOP_SERVER_SHARE": "1"}):
            self.assertFalse(api_access.share_requested(_yaml("a: 1\n"), argv=[]))

    def test_share_turns_on_from_config_or_flag(self):
        self.assertTrue(api_access.share_requested(_yaml("server_share: true\n"), argv=[]))
        self.assertTrue(api_access.share_requested(_yaml("server_share: false\n"),
                                                   argv=["run.py", "--server_share"]))

    def test_policy_hosts(self):
        off = api_access.AccessPolicy(share=False)
        self.assertEqual(off.host, "127.0.0.1")
        on = api_access.AccessPolicy(share=True)
        self.assertEqual(on.host, "0.0.0.0")
        self.assertFalse(hasattr(on, "token"))

    def test_run_api_binds_loopback_by_default(self):
        api_access.set_policy(api_access.AccessPolicy(share=False))
        with mock.patch.object(api.uvicorn, "run") as run:
            api.run_api()
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(run.call_args.kwargs["forwarded_allow_ips"], "127.0.0.1,::1")

    def test_run_api_binds_all_interfaces_only_in_share_mode_and_says_so(self):
        api_access.set_policy(api_access.AccessPolicy(share=True))
        with mock.patch.object(api.uvicorn, "run") as run, \
                mock.patch("builtins.print") as printed:
            api.run_api()
        self.assertEqual(run.call_args.kwargs["host"], "0.0.0.0")
        self.assertEqual(run.call_args.kwargs["forwarded_allow_ips"], "127.0.0.1,::1")
        banner = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("SHARE MODE IS ON", banner)
        self.assertIn("no token and no password", banner)
        self.assertIn("HTTPS reverse proxy", banner)
        self.assertNotIn("http://<this-machine", banner)


class ShareModeHasNoToken(unittest.TestCase):
    """The owner's decision (2026-12-23): no token anywhere. What still guards share mode needs no password."""

    def setUp(self):
        api_access.set_policy(api_access.AccessPolicy(share=True))
        self.client = TestClient(api.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
        self.remote = TestClient(api.app, base_url="https://192.168.1.20", client=("198.51.100.9", 50102))

    def tearDown(self):
        api_access.set_policy(None)

    def test_this_pc_and_a_network_client_need_no_token(self):
        self.assertEqual(self.client.get(PING).status_code, 200)
        self.assertEqual(self.remote.get(PING, headers={"Origin": "https://192.168.1.20"}).status_code, 200)

    def test_web_sockets_and_outputs_need_no_token(self):
        import roop.globals as roop_globals

        with self.client.websocket_connect("/ws/telemetry", headers={"host": "127.0.0.1"}) as ws:
            self.assertEqual(ws.receive_json()["event"], "hello")
        with tempfile.TemporaryDirectory() as output_dir:
            with open(os.path.join(output_dir, "render.bin"), "wb") as fh:
                fh.write(b"rendered media")
            with open(os.path.join(output_dir, "render.bin.provenance.json"), "w", encoding="utf-8") as fh:
                fh.write('{"schema":"roop.provenance.v1"}')
            with mock.patch.object(roop_globals, "output_path", output_dir):
                self.assertEqual(self.client.get("/outputs/render.bin").content, b"rendered media")

    @unittest.skipUnless(api.ui_dist_ready(), "react-ui/dist not built")
    def test_the_page_opens_without_a_token_or_a_cookie(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("set-cookie", response.headers)

    def test_remote_plain_http_is_still_refused(self):
        remote = TestClient(api.app, client=("198.51.100.8", 50100))
        for path in (PING, "/", "/outputs/render.bin"):
            with self.subTest(path=path):
                response = remote.get(path, headers={"X-Forwarded-Proto": "https"})
                self.assertEqual(response.status_code, 403)
                self.assertIn("https", response.json()["detail"].lower())
        self.assertEqual(self.client.get(PING, headers={"X-Forwarded-Proto": "http"}).status_code, 403)

    def test_a_site_that_points_its_own_name_at_this_pc_is_refused(self):
        for host in ("attacker.example:8001", "attacker.example", "x@127.0.0.1"):
            with self.subTest(host=host):
                self.assertEqual(self.client.get(PING, headers={"Host": host}).status_code, 403)
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/telemetry", headers={"host": "attacker.example"}):
                pass

    def test_the_addresses_people_really_use_are_answered(self):
        import socket

        name = socket.gethostname()
        for host in ("192.168.1.20:8001", "[fe80::1]:8001", "localhost:8001", name, name + ".local"):
            with self.subTest(host=host):
                self.assertEqual(self.client.get(PING, headers={"Host": host}).status_code, 200)
        proxied = {"Host": "studio.example", "Origin": "https://studio.example", "X-Forwarded-Proto": "https"}
        with mock.patch.dict(os.environ, {"ROOP_ALLOWED_HOSTS": "studio.example"}):
            self.assertEqual(self.client.get(PING, headers=proxied).status_code, 200)

    def test_a_foreign_page_is_still_refused(self):
        headers = {"Origin": "https://evil.example"}
        self.assertEqual(self.client.get(PING, headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/api/stop", headers=headers).status_code, 403)

    def test_the_ready_line_is_the_plain_address(self):
        for share in (False, True):
            self.assertEqual(api_access.AccessPolicy(share=share).ready_url(8001), "http://127.0.0.1:8001")
        # execute_ui_ready is gated on earlier startup phases, so pin the source: ready_url() is its only URL.
        from roop import startup_state_machine as ssm
        self.assertIn("api_access.get_policy().ready_url(api_port)",
                      open(ssm.__file__, encoding="utf-8").read())

    def test_saving_server_share_is_announced_not_silent(self):
        # A stand-in CFG: the real one is not loaded in a test process, and
        # save_settings() persists to config.yaml, which a test must not touch.
        api_access.set_policy(api_access.AccessPolicy(share=False))
        import roop.globals as roop_globals
        saved = []
        stub = types.SimpleNamespace(server_share=False, save=lambda: saved.append(True))
        with mock.patch.object(roop_globals, "CFG", stub), mock.patch("builtins.print") as printed:
            api.save_settings({"server_share": True})
        self.assertTrue(stub.server_share)
        self.assertTrue(saved)
        said = " ".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("server_share ENABLED", said)
        self.assertIn("next launch", said)


class ForeignOriginRejected(unittest.TestCase):
    """Even on loopback: a browser page from another site gets 403, not CORS."""

    def setUp(self):
        api_access.set_policy(api_access.AccessPolicy(share=False))
        self.client = TestClient(api.app)

    def tearDown(self):
        api_access.set_policy(None)

    def test_foreign_origin_is_403_on_api_and_ws(self):
        for origin in ("https://evil.example", "http://192.168.1.99:8001", "null",
                       "http://localhost.evil.example", "https://evil.localhost",
                       "https://nested.8001.localhost"):
            with self.subTest(origin=origin):
                self.assertEqual(self.client.get(PING, headers={"Origin": origin}).status_code, 403)
                self.assertEqual(self.client.post("/api/source/clear", headers={"Origin": origin}).status_code, 403)
                with self.assertRaises(WebSocketDisconnect):
                    with self.client.websocket_connect("/ws/telemetry", headers={"Origin": origin}):
                        pass

    def test_foreign_origin_gets_no_cors_grant_on_preflight(self):
        r = self.client.options(PING, headers={"Origin": "https://evil.example",
                                               "Access-Control-Request-Method": "POST"})
        self.assertNotEqual(r.status_code, 200)
        self.assertIsNone(r.headers.get("access-control-allow-origin"))

    def test_served_and_local_origins_are_fine(self):
        for origin in ("http://localhost:5173",        # vite dev server
                       "http://127.0.0.1:8001",
                       "http://8001.localhost",         # Pinokio's numeric-port proxy
                       "https://8001.localhost"):
            with self.subTest(origin=origin):
                self.assertEqual(self.client.get(PING, headers={"Origin": origin}).status_code, 200)
        with self.client.websocket_connect("/ws/telemetry", headers={"Origin": "http://localhost:5173"}) as ws:
            self.assertEqual(ws.receive_json()["event"], "hello")

    def test_rendered_output_aliases_remain_available_without_share_mode(self):
        import roop.globals as roop_globals

        with tempfile.TemporaryDirectory() as output_dir:
            with open(os.path.join(output_dir, "render.bin"), "wb") as fh:
                fh.write(b"rendered media")
            with open(os.path.join(output_dir, "render.bin.provenance.json"), "w", encoding="utf-8") as fh:
                fh.write('{"schema":"roop.provenance.v1"}')
            with mock.patch.object(roop_globals, "output_path", output_dir):
                for path in ("/outputs/render.bin", "/static/outputs/render.bin"):
                    with self.subTest(path=path):
                        response = self.client.get(path)
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.content, b"rendered media")

    def test_arbitrary_matching_origin_and_host_are_rejected_by_default(self):
        headers = {"Origin": "https://attacker.example", "Host": "attacker.example"}
        self.assertEqual(self.client.get(PING, headers=headers).status_code, 403)
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/telemetry", headers=headers):
                pass

    def test_no_origin_is_fine(self):
        # curl, python requests, the launcher's stop.js -- no browser, no Origin
        self.assertEqual(self.client.get(PING).status_code, 200)

    def test_cors_grants_only_local_origins(self):
        ok = self.client.options(PING, headers={"Origin": "http://localhost:5173",
                                                "Access-Control-Request-Method": "GET"})
        self.assertEqual(ok.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_static_ui_is_not_gated_by_origin(self):
        # Only /api and /ws are guarded; a page load carries no Origin anyway.
        r = self.client.get("/", headers={"Origin": "https://evil.example"})
        self.assertIn(r.status_code, (200, 503))


class LauncherOpensPlainLinks(unittest.TestCase):
    """No launcher script carries a token. Read the real files so a drift fails here."""

    ROOT = os.path.dirname(APP)

    def _launcher(self, name):
        with open(os.path.join(self.ROOT, name), encoding="utf-8") as fh:
            return fh.read()

    def _event_regex(self):
        import re
        src = self._launcher("start_react.js")
        m = re.search(r'"event": "/(\(http:.*?)/",', src)
        self.assertIsNotNone(m, "start_react.js lost its URL capture")
        # the file holds a JS string literal, so `\\/` in the source is `\/`
        # in the regex the shell actually evaluates.
        return re.compile(m.group(1).replace("\\\\", "\\"))

    def test_capture_regex_reads_the_url(self):
        rx = self._event_regex()
        line = f"[Backend] listening on {api_access.AccessPolicy(share=True).ready_url(8001)}"
        self.assertEqual(rx.search(line).group(1), "http://127.0.0.1:8001")

    def test_no_script_carries_a_token(self):
        self.assertIn('url: "{{input.event[1]}}"', self._launcher("start_react.js"))
        for name in ("start_react.js", "pinokio.js", "stop.js", "pause.js", "resume.js"):
            source = self._launcher(name)
            with self.subTest(name=name):
                self.assertNotIn("share_token", source)
                self.assertNotIn("?token=", source)
                self.assertNotIn("Authorization", source)


def _write_test_file(path):
    """Create a disposable output; this route test does not exercise signing."""
    path.write_bytes(b"synthetic output bytes")


def test_provenance_verify_rejects_file_outside_configured_output(tmp_path, monkeypatch):
    import roop.globals as roop_globals
    import api

    output_root = tmp_path / "output"
    outside_root = tmp_path / "outside"
    output_root.mkdir()
    outside_root.mkdir()
    outside_file = outside_root / "outside.png"
    _write_test_file(outside_file)
    verify = mock.Mock(return_value={"status": "VERIFIED_TRUSTED_KEY_AND_CONTENT", "reason": "ok"})
    monkeypatch.setattr(api._routes_output, "verify_output_provenance", verify)

    monkeypatch.setattr(roop_globals, "output_path", str(output_root))
    monkeypatch.setattr(api_access, "_policy", api_access.AccessPolicy(share=False))
    response = TestClient(api.app).post(
        "/api/provenance/verify", json={"file_path": str(outside_file)},
    )

    assert response.status_code == 403
    assert response.json()["verified"] is False
    verify.assert_not_called()


def test_provenance_verify_accepts_file_inside_configured_output(tmp_path, monkeypatch):
    import roop.globals as roop_globals
    import api

    output_root = tmp_path / "output"
    output_root.mkdir()
    output_file = output_root / "inside.png"
    _write_test_file(output_file)
    verify = mock.Mock(return_value={
        "status": "VERIFIED_TRUSTED_KEY_AND_CONTENT", "manifest": {"sha256": "a" * 64}, "reason": "ok"})
    monkeypatch.setattr(api._routes_output, "verify_output_provenance", verify)

    monkeypatch.setattr(roop_globals, "output_path", str(output_root))
    monkeypatch.setattr(api_access, "_policy", api_access.AccessPolicy(share=False))
    response = TestClient(api.app).post(
        "/api/provenance/verify", json={"file_path": str(output_file)},
    )

    assert response.status_code == 200
    assert response.json()["verified"] is True
    assert response.json()["content_verified"] is True
    verify.assert_called_once()


def test_project_resume_refuses_terms_before_checkpoint_or_runtime_side_effects(monkeypatch):
    import routes_projects

    monkeypatch.setattr(api_access, "_policy", api_access.AccessPolicy(share=False))
    load = mock.Mock()
    recover_stale = mock.Mock()
    validate = mock.Mock()
    recover_runtime = mock.Mock()
    resume_worker = mock.Mock()
    monkeypatch.setattr(routes_projects.checkpoints, "load", load)
    monkeypatch.setattr(routes_projects, "_recover_stale", recover_stale)
    monkeypatch.setattr(routes_projects, "_validated", validate)
    monkeypatch.setattr(routes_projects, "_load_into_runtime", recover_runtime)
    monkeypatch.setattr(api, "resume_swap", resume_worker)

    with mock.patch.object(api._intended_use, "acknowledged", return_value=False) as acknowledged:
        response = TestClient(api.app).post("/api/projects/synthetic-project/resume")

    assert response.status_code == 403
    assert response.json()["terms_required"] is True
    acknowledged.assert_called_once_with(api.roop_globals.CFG)
    load.assert_not_called()
    recover_stale.assert_not_called()
    validate.assert_not_called()
    recover_runtime.assert_not_called()
    resume_worker.assert_not_called()


def test_project_resume_keeps_the_accepted_paused_worker_path(monkeypatch, tmp_path):
    import routes_projects
    from types import ModuleType

    project_id = "synthetic-project"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    record = {
        "id": project_id,
        "state": "PAUSED",
        "checkpoint": {"segments": []},
        "output": {"directory": str(output_dir)},
    }
    journal = ModuleType("roop.journal")
    journal.verify_and_recover_segments = mock.Mock(return_value=([], 0, []))
    monkeypatch.setitem(sys.modules, "roop.journal", journal)
    monkeypatch.setattr(api_access, "_policy", api_access.AccessPolicy(share=False))
    monkeypatch.setattr(api, "_active_project_id", project_id)
    monkeypatch.setitem(api._progress, "processing", True)
    monkeypatch.setattr(routes_projects.checkpoints, "load", mock.Mock(return_value=record))
    monkeypatch.setattr(routes_projects.checkpoints, "finalize_inputs", mock.Mock(return_value=[]))
    authorize = mock.Mock(return_value=(True, "ok"))
    monkeypatch.setattr(api, "_authorize_project_consent", authorize)
    monkeypatch.setattr(routes_projects, "_recover_stale", mock.Mock(return_value=record))
    monkeypatch.setattr(routes_projects, "_validated", mock.Mock(return_value=[]))
    monkeypatch.setattr(routes_projects, "_load_into_runtime", mock.Mock())
    resume_worker = mock.Mock(return_value={"status": "resumed"})
    monkeypatch.setattr(api, "resume_swap", resume_worker)

    with mock.patch.object(api._intended_use, "acknowledged", return_value=True) as acknowledged:
        response = TestClient(api.app).post(
            f"/api/projects/{project_id}/resume", json={"consent_attested": True})

    assert response.status_code == 200
    assert response.json()["status"] == "resumed"
    acknowledged.assert_called_once_with(api.roop_globals.CFG)
    journal.verify_and_recover_segments.assert_called_once_with(
        str(output_dir), [], discard_truncated_tail=True,
    )
    authorize.assert_called_once_with(project_id, {"consent_attested": True}, "resume")
    resume_worker.assert_called_once_with()
    routes_projects._load_into_runtime.assert_not_called()


def test_resume_swap_refuses_before_unpausing_or_mutating_progress(monkeypatch):
    monkeypatch.setattr(api_access, "_policy", api_access.AccessPolicy(share=False))
    monkeypatch.setattr(api.roop_globals, "pause", True, raising=False)
    monkeypatch.setitem(api._progress, "pause_requested", True)
    monkeypatch.setitem(api._progress, "paused", True)
    monkeypatch.setitem(api._progress, "desc", "Paused")
    progress_before = dict(api._progress)

    with mock.patch.object(api._intended_use, "acknowledged", return_value=False) as acknowledged:
        with mock.patch.object(api._procmgr_runtime.pause_controller, "resume") as resume:
            response = TestClient(api.app).post("/api/resume", json={})

    assert response.status_code == 403
    assert response.json()["terms_required"] is True
    acknowledged.assert_called_once_with(api.roop_globals.CFG)
    resume.assert_not_called()
    assert api.roop_globals.pause is True
    assert api._progress == progress_before


def test_resume_swap_still_resumes_when_current_terms_are_accepted(monkeypatch):
    monkeypatch.setattr(api_access, "_policy", api_access.AccessPolicy(share=False))
    monkeypatch.setattr(api, "_active_project_id", "synthetic-project")
    monkeypatch.setattr(api._project_checkpoint, "finalize_inputs", mock.Mock(return_value=[]))
    authorize = mock.Mock(return_value=(True, "ok"))
    monkeypatch.setattr(api, "_authorize_project_consent", authorize)
    for key in ("pause_requested", "paused", "desc"):
        monkeypatch.setitem(api._progress, key, api._progress.get(key))
    monkeypatch.setattr(api.roop_globals, "pause", getattr(api.roop_globals, "pause", False), raising=False)
    state = {"requested": False, "acknowledged": False}
    with mock.patch.object(api._intended_use, "acknowledged", return_value=True) as acknowledged:
        with mock.patch.object(api._procmgr_runtime.pause_controller, "resume", return_value=state) as resume:
                response = TestClient(api.app).post(
                    "/api/resume", json={"consent_attested": True})

    assert response.status_code == 200
    assert response.json()["status"] == "resumed"
    acknowledged.assert_called_once_with(api.roop_globals.CFG)
    authorize.assert_called_once_with(
        "synthetic-project", {"consent_attested": True}, "resume")
    resume.assert_called_once_with()


def test_start_existing_project_refuses_before_claiming_processing_or_starting_worker():
    before = dict(api._progress)
    with mock.patch.object(api._intended_use, "acknowledged", return_value=False) as acknowledged:
        with mock.patch("threading.Thread") as thread:
            response = api._start_existing_project("synthetic-project", {})

    assert response.status_code == 403
    assert response.body and b"terms_required" in response.body
    acknowledged.assert_called_once_with(api.roop_globals.CFG)
    thread.assert_not_called()
    assert api._progress == before


def test_run_swap_refuses_before_runtime_imports_or_processing_work(monkeypatch):
    from types import ModuleType

    fake_ui_main = ModuleType("ui.main")
    fake_ui_main.prepare_environment = mock.Mock()
    fake_roop_core = ModuleType("roop.core")
    fake_roop_core.batch_process_regular = mock.Mock()
    monkeypatch.setitem(sys.modules, "ui.main", fake_ui_main)
    monkeypatch.setitem(sys.modules, "roop.core", fake_roop_core)
    for key in ("processing", "progress", "error", "desc"):
        monkeypatch.setitem(api._progress, key, api._progress.get(key))
    monkeypatch.setitem(api._progress, "processing", True)
    monkeypatch.setattr(api.roop_globals, "processing",
                        getattr(api.roop_globals, "processing", False), raising=False)

    with mock.patch.object(api._intended_use, "acknowledged", return_value=False) as acknowledged:
        response = api._run_swap({})

    assert response.status_code == 403
    assert response.body and b"terms_required" in response.body
    acknowledged.assert_called_once_with(api.roop_globals.CFG)
    fake_ui_main.prepare_environment.assert_not_called()
    fake_roop_core.batch_process_regular.assert_not_called()
    assert api._progress["processing"] is False
    assert api._progress["progress"] == 0.0


if __name__ == "__main__":
    unittest.main()
