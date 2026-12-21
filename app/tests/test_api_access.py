"""Network exposure of the backend: loopback by default, token in share mode,
foreign Origins refused.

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

TOKEN = "test-launch-token-0123456789"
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
        self.assertIsNone(off.token)
        on = api_access.AccessPolicy(share=True)
        self.assertEqual(on.host, "0.0.0.0")
        self.assertGreaterEqual(len(on.token), 24)
        # a new launch, a new token
        self.assertNotEqual(on.token, api_access.AccessPolicy(share=True).token)

    def test_run_api_binds_loopback_by_default(self):
        api_access.set_policy(api_access.AccessPolicy(share=False))
        with mock.patch.object(api.uvicorn, "run") as run:
            api.run_api()
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(run.call_args.kwargs["forwarded_allow_ips"], "127.0.0.1,::1")

    def test_run_api_binds_all_interfaces_only_in_share_mode_and_says_so(self):
        api_access.set_policy(api_access.AccessPolicy(share=True, token=TOKEN))
        with mock.patch.object(api.uvicorn, "run") as run, \
                mock.patch("builtins.print") as printed:
            api.run_api()
        self.assertEqual(run.call_args.kwargs["host"], "0.0.0.0")
        self.assertEqual(run.call_args.kwargs["forwarded_allow_ips"], "127.0.0.1,::1")
        banner = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("SHARE MODE IS ON", banner)
        self.assertIn(TOKEN, banner)
        self.assertIn("HTTPS reverse proxy", banner)
        self.assertNotIn("http://<this-machine", banner)


class TokenRequiredInShareMode(unittest.TestCase):

    def setUp(self):
        api_access.set_policy(api_access.AccessPolicy(share=True, token=TOKEN))
        self.client = TestClient(api.app, client=("127.0.0.1", 50000))

    def tearDown(self):
        api_access.set_policy(None)

    def test_api_without_token_is_401(self):
        r = self.client.get(PING)
        self.assertEqual(r.status_code, 401)
        self.assertIn("token", r.json()["detail"].lower())

    def test_remote_plain_http_is_refused_even_with_token_and_forwarded_header(self):
        remote = TestClient(api.app, client=("198.51.100.8", 50100))
        for path in (PING, "/", "/outputs/render.bin"):
            with self.subTest(path=path):
                response = remote.get(path, headers={
                    "Authorization": f"Bearer {TOKEN}",
                    "X-Forwarded-Proto": "https",
                })
                self.assertEqual(response.status_code, 403)
                self.assertIn("https", response.json()["detail"].lower())
        self.assertEqual(remote.get("/", params={"token": TOKEN}).status_code, 403)
        with self.assertRaises(WebSocketDisconnect):
            with remote.websocket_connect(
                f"/ws/telemetry?token={TOKEN}", headers={"X-Forwarded-Proto": "https"},
            ):
                pass

    def test_loopback_plain_http_with_explicit_http_forwarded_scheme_is_refused(self):
        local = TestClient(api.app, client=("127.0.0.1", 50103))
        response = local.get(PING, headers={
            "Authorization": f"Bearer {TOKEN}",
            "X-Forwarded-Proto": "http",
        })
        self.assertEqual(response.status_code, 403)
        self.assertEqual(local.get(PING, headers={
            "Authorization": f"Bearer {TOKEN}",
        }).status_code, 200)

    def test_same_host_tls_proxy_can_forward_secure_share_request(self):
        proxy = TestClient(api.app, client=("127.0.0.1", 50101))
        response = proxy.get(PING, headers={
            "Authorization": f"Bearer {TOKEN}",
            "Host": "share.example",
            "Origin": "https://share.example",
            "X-Forwarded-Proto": "https",
        })
        self.assertEqual(response.status_code, 200)

    def test_direct_tls_share_request_is_allowed(self):
        remote_tls = TestClient(
            api.app, base_url="https://share.example", client=("198.51.100.9", 50102),
        )
        response = remote_tls.get(PING, headers={
            "Authorization": f"Bearer {TOKEN}",
            "Origin": "https://share.example",
        })
        self.assertEqual(response.status_code, 200)

    def test_rendered_output_aliases_require_token_in_share_mode(self):
        import roop.globals as roop_globals

        with tempfile.TemporaryDirectory() as output_dir:
            with open(os.path.join(output_dir, "render.bin"), "wb") as fh:
                fh.write(b"rendered media")
            with open(os.path.join(output_dir, "render.bin.provenance.json"), "w", encoding="utf-8") as fh:
                fh.write('{"schema":"roop.provenance.v1"}')
            with mock.patch.object(roop_globals, "output_path", output_dir):
                for path in ("/outputs/render.bin", "/static/outputs/render.bin"):
                    with self.subTest(path=path):
                        self.assertEqual(self.client.get(path).status_code, 401)
                        response = self.client.get(
                            path, headers={"Authorization": f"Bearer {TOKEN}"},
                        )
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.content, b"rendered media")
                for path in ("/outputs", "/static/outputs"):
                    with self.subTest(path=path):
                        self.assertEqual(self.client.get(path).status_code, 401)

    def test_wrong_token_is_401(self):
        self.assertEqual(self.client.get(PING, headers={"Authorization": "Bearer nope"}).status_code, 401)
        self.assertEqual(self.client.get(PING, params={"token": "nope"}).status_code, 401)
        self.assertEqual(self.client.get(PING, cookies={api_access.TOKEN_COOKIE: "nope"}).status_code, 401)

    def test_bearer_header_query_and_cookie_all_admit(self):
        self.assertEqual(self.client.get(PING, headers={"Authorization": f"Bearer {TOKEN}"}).status_code, 200)
        self.assertEqual(self.client.get(PING, params={"token": TOKEN}).status_code, 200)
        self.assertEqual(self.client.get(PING, cookies={api_access.TOKEN_COOKIE: TOKEN}).status_code, 200)

    def test_websocket_needs_the_token_too(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/telemetry"):
                pass
        with self.client.websocket_connect(f"/ws/telemetry?token={TOKEN}") as ws:
            self.assertEqual(ws.receive_json()["event"], "hello")

    def test_preflight_needs_no_token(self):
        # A CORS preflight cannot carry credentials; refusing it would break a
        # local dev page that is about to send the token on the real request.
        r = self.client.options(PING, headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "GET"})
        self.assertEqual(r.status_code, 200)

    def test_loopback_peer_needs_the_token_too(self):
        # No exemption for 127.0.0.1: the launcher's stop/pause/resume scripts
        # carry the token they captured from the ready line (see the launcher
        # tests below), and a local browser page is held to the Origin rule.
        local = TestClient(api.app, client=("127.0.0.1", 50000))
        self.assertEqual(local.get(PING).status_code, 401)
        self.assertEqual(local.get(PING, headers={"Authorization": f"Bearer {TOKEN}"}).status_code, 200)
        self.assertEqual(local.get(PING, headers={"Authorization": f"Bearer {TOKEN}",
                                                  "Origin": "https://evil.example"}).status_code, 403)
        if api.ui_dist_ready():
            self.assertEqual(local.get("/").status_code, 401)

    def test_shared_host_origin_still_requires_share_token(self):
        headers = {"Host": "shared.example", "Origin": "https://shared.example"}
        self.assertEqual(self.client.get(PING, headers=headers).status_code, 401)
        self.assertEqual(self.client.get(
            PING, headers={**headers, "Authorization": f"Bearer {TOKEN}"},
        ).status_code, 200)

    def test_ready_line_carries_the_token_only_in_share_mode(self):
        # What the launcher's regex captures: host:port, then in share mode
        # `/?token=<url-safe>` and nothing else.
        self.assertEqual(api_access.AccessPolicy(share=False).ready_url(8001), "http://127.0.0.1:8001")
        on = api_access.AccessPolicy(share=True, token=TOKEN)
        self.assertEqual(on.ready_url(8001), f"http://127.0.0.1:8001/?token={TOKEN}")
        import re
        self.assertRegex(on.token, r"^[A-Za-z0-9_-]+$")   # matches the launcher's group 2
        # execute_ui_ready is gated on earlier startup phases, so pin the
        # source: ready_url() must be its only URL source.
        from roop import startup_state_machine as ssm
        self.assertIn("api_access.get_policy().ready_url(api_port)",
                      open(ssm.__file__, encoding="utf-8").read())

    @unittest.skipUnless(api.ui_dist_ready(), "react-ui/dist not built")
    def test_index_hands_out_the_cookie_only_for_the_token(self):
        self.assertEqual(self.client.get("/").status_code, 401)
        self.assertIn("token required", self.client.get("/").text.lower())
        r = self.client.get("/", params={"token": TOKEN})
        self.assertEqual(r.status_code, 200)
        cookie = r.headers.get("set-cookie", "")
        self.assertIn(f"{api_access.TOKEN_COOKIE}={TOKEN}", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=strict", cookie)
        # and from then on the API works with no header at all
        self.assertEqual(self.client.get(PING).status_code, 200)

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


class LauncherCarriesTheToken(unittest.TestCase):
    """start_react.js captures the token from the ready line; pinokio.js shows
    it in the sidebar and passes it to stop/pause/resume, which send it as a
    bearer header. Read the real launcher files so a drift fails here."""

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

    def test_capture_regex_reads_url_and_optional_token(self):
        rx = self._event_regex()
        off = api_access.AccessPolicy(share=False)
        on = api_access.AccessPolicy(share=True, token=TOKEN)
        m = rx.search(f"[Backend] listening on {off.ready_url(8001)}")
        self.assertEqual((m.group(1), m.group(2)), ("http://127.0.0.1:8001", None))
        m = rx.search(f"[Backend] listening on {on.ready_url(8001)}")
        self.assertEqual((m.group(1), m.group(2)), ("http://127.0.0.1:8001", TOKEN))

    def test_local_set_and_scripts_thread_the_token(self):
        start = self._launcher("start_react.js")
        self.assertIn('url: "{{input.event[1]}}"', start)
        self.assertIn("share_token: \"{{input.event[2] || ''}}\"", start)
        menu = self._launcher("pinokio.js")
        self.assertIn("share_token: share_token", menu)
        # Since 2.0 (432ddbf) every UI link goes through open_ui(path), which appends the token, so
        # the 2.0 default and the 1.0 link both hand the browser its cookie.
        self.assertIn('?token=${share_token}', menu)
        self.assertIn('let open_ui = (path) => `${local.url}${path}${share_token ? `?token=${share_token}` : ""}`', menu)
        self.assertIn("href: open_ui(default_path)", menu)
        self.assertIn('href: open_ui("/v1/")', menu)
        for name in ("stop.js", "pause.js", "resume.js"):
            self.assertIn('headers: { Authorization: "Bearer {{args.share_token}}" }', self._launcher(name))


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
