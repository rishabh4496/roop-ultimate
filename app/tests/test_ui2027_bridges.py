"""Bridge, wire-format, desktop-security, and /v3/ serving tests for UI 2027 (React UI 3.0).

Covers docs/UI_2027_CONTRACTS.md:
  B. /ws/frames v1 20-byte little-endian header unchanged; codec option is strictly opt-in.
  C. GET /api/v2/engine3d/mesh-preview shape, index bounds, unit normals, determinism, honest mode.
  D. POST /api/v2/desktop/register-local-paths auth & path safety (loopback, HMAC token,
     UNC, traversal, wrong magic, unknown ext, directory, valid image without copy).
  E. /v3/ serving once wired in app/api.py (307 preserving query, 200 HTML with no-cache,
     404 JSON for missing asset, traversal blocked, /api/ui/status includes v3, ROOP_UI_DEFAULT=v3
     opt-in only when built).

Follows the repo's ROOP_TEST_LIGHT=1 convention: never imports numpy/cv2 at module level.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
if APP not in sys.path:
    sys.path.insert(0, APP)

os.environ.setdefault("ROOP_REACT_CLIENT", "1")

# Minimal valid 1x1 PNG (magic bytes + IHDR + IDAT + IEND).
PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00"
    b"\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _try_import(name: str):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _mount_router_or_api(module_name: str, api_mod=None):
    """Return a TestClient against api.app if the route is mounted, else a standalone FastAPI app."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    mod = _try_import(module_name)
    if mod is None or not hasattr(mod, "router"):
        pytest.fail(f"{module_name} with `router` is not implemented/merged yet")
    if api_mod is not None:
        return TestClient(api_mod.app), mod
    app = FastAPI()
    app.include_router(mod.router)
    return TestClient(app), mod


class FramesWireFormatV1Tests(unittest.TestCase):
    """Contract B: 20-byte little-endian header stays unchanged; codec is opt-in only."""

    def test_v1_header_is_20_bytes_little_endian(self):
        routes_frames = _try_import("routes_frames")
        if routes_frames is None:
            pytest.skip("routes_frames unavailable in this profile")
        self.assertEqual(routes_frames.HEADER.size, 20)
        self.assertEqual(routes_frames.HEADER.format, "<BBHIIII")
        raw = routes_frames.pack_header(routes_frames.KIND_PLAY, 42, 99, 1280, 720, flags=0)
        self.assertEqual(len(raw), 20)
        ver, kind, flags, stream, frame, width, height = struct.unpack("<BBHIIII", raw)
        self.assertEqual((ver, kind, flags, stream, frame, width, height), (1, 2, 0, 42, 99, 1280, 720))

    def test_play_without_codec_delivers_default_v1_bytes_and_codec_is_opt_in(self):
        routes_frames = _try_import("routes_frames")
        if routes_frames is None:
            pytest.skip("routes_frames unavailable in this profile")
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        orig = routes_frames.frame_source
        self.addCleanup(setattr, routes_frames, "frame_source", orig)

        def fake_source(index, frame, width, quality, *args, **kwargs):
            return (b"\xff\xd8JPEG_V1_BODY", 64, 36)

        routes_frames.frame_source = fake_source
        app = FastAPI()
        app.include_router(routes_frames.router)
        with TestClient(app) as client, client.websocket_connect("/ws/frames") as ws:
            ws.send_text(json.dumps({"op": "play", "stream": 7, "index": 0, "start": 1, "end": 1, "credit": 1}))
            msg = routes_frames.unpack_header(ws.receive_bytes())
            self.assertEqual(msg["version"], 1)
            self.assertEqual(msg["kind"], routes_frames.KIND_PLAY)
            self.assertEqual(msg["flags"], 0)
            self.assertEqual(msg["payload"], b"\xff\xd8JPEG_V1_BODY")


class MeshPreviewContractTests(unittest.TestCase):
    """Contract C: GET /api/v2/engine3d/mesh-preview."""

    def test_mesh_preview_shape_bounds_unit_normals_determinism_and_mode(self):
        client, _mod = _mount_router_or_api("routes_engine3d_preview")
        with client:
            r1 = client.get("/api/v2/engine3d/mesh-preview")
            r2 = client.get("/api/v2/engine3d/mesh-preview")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        d1, d2 = r1.json(), r2.json()
        self.assertEqual(d1, d2, "mesh-preview must be deterministic")

        for key in ("vertices", "faces", "normals", "poseEuler", "shCoeffs", "landmarks3d", "sourceHash", "mode"):
            self.assertIn(key, d1, f"missing field {key}")

        verts = d1["vertices"]
        faces = d1["faces"]
        norms = d1["normals"]
        self.assertGreater(len(verts), 0)
        self.assertGreater(len(faces), 0)
        self.assertEqual(len(verts), len(norms))

        # Index bounds check.
        n_verts = len(verts)
        for tri in faces:
            self.assertEqual(len(tri), 3)
            for idx in tri:
                self.assertIsInstance(idx, int)
                self.assertGreaterEqual(idx, 0)
                self.assertLess(idx, n_verts)

        # Unit normals check.
        for nx, ny, nz in norms:
            mag = math.sqrt(nx * nx + ny * ny + nz * nz)
            self.assertAlmostEqual(mag, 1.0, places=3)

        # Honest mode check: no live engine in unit tests, so must be fallback.
        self.assertIn(d1["mode"], ("live", "fallback"))
        self.assertEqual(d1["mode"], "fallback")
        self.assertIsInstance(d1["poseEuler"], dict)
        for axis in ("yaw", "pitch", "roll"):
            self.assertIn(axis, d1["poseEuler"])
        self.assertIsInstance(d1["shCoeffs"], list)
        self.assertIsInstance(d1["landmarks3d"], list)
        self.assertEqual(len(d1["landmarks3d"]), 68)
        self.assertIsInstance(d1["sourceHash"], str)


class DesktopBridgeContractTests(unittest.TestCase):
    """Contract D: POST /api/v2/desktop/register-local-paths security & safety."""

    ENDPOINT = "/api/v2/desktop/register-local-paths"
    TOKEN = "test-desktop-token-0123456789abcdef"

    def _make_client(self, client_addr=("127.0.0.1", 50000)):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        mod = _try_import("routes_desktop_bridge")
        if mod is None or not hasattr(mod, "router"):
            pytest.fail("routes_desktop_bridge with `router` is not implemented/merged yet")
        app = FastAPI()
        app.include_router(mod.router)
        return TestClient(app, client=client_addr), mod

    def test_auth_and_loopback_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = os.path.join(tmp, "ok.png")
            with open(img, "wb") as fh:
                fh.write(PNG_1X1)
            payload = {"paths": [img], "kind": "source"}

            # 1) Non-loopback client -> 403
            remote_client, _ = self._make_client(client_addr=("203.0.113.9", 51000))
            with patch.dict(os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}):
                r = remote_client.post(self.ENDPOINT, json=payload, headers={"X-Roop-Desktop-Token": self.TOKEN})
            self.assertEqual(r.status_code, 403)

            client, _ = self._make_client()

            # 2) Server without token -> 401/403
            env_no_token = {k: v for k, v in os.environ.items() if k != "ROOP_DESKTOP_TOKEN"}
            with patch.dict(os.environ, env_no_token, clear=True):
                r = client.post(self.ENDPOINT, json=payload, headers={"X-Roop-Desktop-Token": self.TOKEN})
            self.assertIn(r.status_code, (401, 403))

            # 3) Missing token -> 401/403
            with patch.dict(os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}):
                r = client.post(self.ENDPOINT, json=payload)
            self.assertIn(r.status_code, (401, 403))

            # 4) Wrong token -> 401/403
            with patch.dict(os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}):
                r = client.post(self.ENDPOINT, json=payload, headers={"X-Roop-Desktop-Token": "wrong-token"})
            self.assertIn(r.status_code, (401, 403))

    def test_refuses_unsafe_paths_and_accepts_valid_image_without_copy(self):
        client, _ = self._make_client()
        with tempfile.TemporaryDirectory() as tmp:
            good_png = os.path.join(tmp, "good.png")
            with open(good_png, "wb") as fh:
                fh.write(PNG_1X1)
            bad_magic = os.path.join(tmp, "fake.png")
            with open(bad_magic, "wb") as fh:
                fh.write(b"NOT_A_REAL_PNG_FILE")
            bad_ext = os.path.join(tmp, "notes.txt")
            with open(bad_ext, "wb") as fh:
                fh.write(b"hello")
            subdir = os.path.join(tmp, "folder")
            os.makedirs(subdir)
            traversal = os.path.join(tmp, "..", os.path.basename(tmp), "good.png")

            bad_inputs = [
                r"\\server\share\evil.png",
                "//server/share/evil.png",
                traversal,
                bad_magic,
                bad_ext,
                subdir,
            ]
            before_files = set(os.listdir(tmp))
            import routes_desktop_bridge as bridge
            import safe_paths
            taken = []
            source_add = lambda files: taken.extend((f.filename, f.file.read()) for f in files) or {}
            for kind in ("target", "source"):
                with self.subTest(kind=kind), patch.object(safe_paths, "_extra_roots", []), \
                        patch.object(bridge, "_source_add", source_add), \
                        patch.dict(os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}):
                    r = client.post(
                        self.ENDPOINT,
                        json={"paths": [good_png, *bad_inputs], "kind": kind},
                        headers={"X-Roop-Desktop-Token": self.TOKEN},
                    )
                    self.assertEqual(r.status_code, 200)
                    body = r.json()
                    self.assertEqual(len(body["accepted"]), 1, f"expected only good.png accepted, got: {body}")
                    self.assertEqual(len(body["rejected"]), len(bad_inputs), f"expected all unsafe paths refused, got: {body}")
                    # A target's folder becomes readable; a photo goes to the upload intake and opens no folder.
                    self.assertEqual(len(safe_paths._extra_roots), 1 if kind == "target" else 0)
            self.assertEqual(taken, [("good.png", PNG_1X1)])
            # Must not copy bytes into temp/sibling files.
            self.assertEqual(before_files, set(os.listdir(tmp)))

    def test_refuses_device_null_relative_reserved_and_handles_source_add_errors(self):
        client, bridge = self._make_client()
        with tempfile.TemporaryDirectory() as tmp:
            ok_png = os.path.join(tmp, "ok.png")
            fail_png = os.path.join(tmp, "fail.png")
            with open(ok_png, "wb") as fh:
                fh.write(PNG_1X1)
            full_png = os.path.join(tmp, "full.png")
            for path in (fail_png, full_png):
                with open(path, "wb") as fh:
                    fh.write(PNG_1X1)

            bad_inputs = [
                r"\\.\COM1",
                r"\\?\C:\Windows\win.ini",
                r"\\?\UNC\server\share\evil.png",
                "relative/path.png",
                f"{ok_png}\x00.txt",
                os.path.join(tmp, "CON.png"),
            ]

            # Unbound _source_add returns 503 cleanly instead of raising TypeError.
            with patch.object(bridge, "_source_add", None), patch.dict(
                os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}
            ):
                r503 = client.post(
                    self.ENDPOINT,
                    json={"paths": [ok_png], "kind": "source"},
                    headers={"X-Roop-Desktop-Token": self.TOKEN},
                )
            self.assertEqual(r503.status_code, 503)

            # A source rejected by _source_add moves from accepted to rejected (never in both).
            def partial_source_add(files):
                if files[0].filename == "full.png":
                    raise OSError(28, "No space left on device")
                return {"errors": [{"file": f.filename, "message": "invalid image"} for f in files if f.filename == "fail.png"]}

            with patch.object(bridge, "_source_add", partial_source_add), patch.dict(
                os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}
            ):
                r = client.post(
                    self.ENDPOINT,
                    json={"paths": [ok_png, full_png, fail_png, *bad_inputs], "kind": "source"},
                    headers={"X-Roop-Desktop-Token": self.TOKEN},
                )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(len(body["accepted"]), 1)
            self.assertTrue(body["accepted"][0].lower().endswith("ok.png"))
            self.assertEqual(len(body["rejected"]), len(bad_inputs) + 2)
            self.assertTrue(any(item["reason"] == "invalid image" for item in body["rejected"]))
            self.assertTrue(any(item["reason"] == "No space left on device" for item in body["rejected"]))
            self.assertFalse(any(p.lower().endswith("fail.png") for p in body["accepted"]))

            # Over MAX_PATHS_PER_REQUEST -> 400.
            with patch.dict(os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}):
                too_many = client.post(
                    self.ENDPOINT,
                    json={"paths": [ok_png] * (bridge.MAX_PATHS_PER_REQUEST + 1), "kind": "target"},
                    headers={"X-Roop-Desktop-Token": self.TOKEN},
                )
            self.assertEqual(too_many.status_code, 400)

    def test_windows_short_path_accepted_when_same_real_file(self):
        if os.name != "nt":
            self.skipTest("Windows-only 8.3 short-path check")
        import ctypes
        import safe_paths

        client, _ = self._make_client()
        with tempfile.TemporaryDirectory(prefix="roop_long_dir_name_") as tmp:
            img = os.path.join(tmp, "long_media_filename.png")
            with open(img, "wb") as fh:
                fh.write(PNG_1X1)
            buf = ctypes.create_unicode_buffer(1024)
            n = ctypes.windll.kernel32.GetShortPathNameW(img, buf, len(buf))
            if n == 0 or n >= len(buf) or "~" not in buf.value:
                self.skipTest("8.3 short names are disabled on this volume")
            short_img = buf.value
            with patch.object(safe_paths, "_extra_roots", []), patch.dict(
                os.environ, {"ROOP_DESKTOP_TOKEN": self.TOKEN}
            ):
                r = client.post(
                    self.ENDPOINT,
                    json={"paths": [short_img], "kind": "target"},
                    headers={"X-Roop-Desktop-Token": self.TOKEN},
                )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(len(body["accepted"]), 1, f"expected 8.3 short path accepted, got: {body}")
            self.assertEqual(body["rejected"], [])


class V3ServingTests(unittest.TestCase):
    """/v3/ serving once wired into app/api.py."""

    def setUp(self):
        self.api = _try_import("api")
        if self.api is None:
            pytest.skip("api unavailable in this profile (ROOP_TEST_LIGHT=1)")
        if not hasattr(self.api, "ui3_dist_ready"):
            pytest.fail("app/api.py does not yet expose ui3_dist_ready / /v3/ serving")

    def test_v3_redirect_html_nocache_404_traversal_and_status(self):
        from fastapi.testclient import TestClient

        dist3 = os.path.join(ROOT, "react-ui-v3", "dist")
        built3 = self.api.ui3_dist_ready()
        if os.environ.get("ROOP_REQUIRE_UI_BUILDS") == "1":
            self.assertTrue(built3, "react-ui-v3/dist must be built when ROOP_REQUIRE_UI_BUILDS=1")
        if not built3:
            pytest.skip("react-ui-v3/dist has not been built")

        with TestClient(self.api.app) as client:
            # /api/ui/status includes v3 while preserving v2 and default behavior.
            status = client.get("/api/ui/status").json()
            self.assertIn("v3", status)
            self.assertEqual(status["v3"]["path"], "/v3/")
            self.assertTrue(status["v3"]["built"])
            self.assertIn("v2", status)
            self.assertEqual(status["default"], "v2" if self.api.ui2_dist_ready() else "v1")

            # Bare /v3 redirects 307 preserving query string.
            redir = client.get("/v3?foo=1&bar=2", follow_redirects=False)
            self.assertEqual(redir.status_code, 307)
            self.assertEqual(redir.headers["location"], "/v3/?foo=1&bar=2")

            # /v3/ returns 200 HTML with Cache-Control: no-cache.
            idx = client.get("/v3/")
            self.assertEqual(idx.status_code, 200)
            self.assertIn("text/html", idx.headers["content-type"])
            self.assertEqual(idx.headers.get("cache-control"), "no-cache")

            # Missing asset -> 404 JSON, never HTML.
            miss = client.get("/v3/assets/definitely-missing-v3-xyz.js")
            self.assertEqual(miss.status_code, 404)
            self.assertIn("application/json", miss.headers.get("content-type", ""))

            # Traversal attempts cannot escape dist/.
            for probe in ("/v3/../app/api.py", "/v3/..%2f..%2fapp%2fapi.py", "/v3/assets/../../../app/api.py"):
                resp = client.get(probe)
                self.assertNotIn("def preview", resp.text, probe)

            # ROOP_UI_DEFAULT=v3 opt-in works only when built.
            if os.path.isdir(dist3):
                with patch.dict(os.environ, {"ROOP_UI_DEFAULT": "v3"}):
                    root_resp = client.get("/")
                    self.assertEqual(root_resp.status_code, 200)
                    self.assertIn("/v3/assets/", root_resp.text)
                with patch.object(self.api, "ui3_dist_ready", return_value=False), patch.dict(
                    os.environ, {"ROOP_UI_DEFAULT": "v3"}
                ):
                    fallback_resp = client.get("/")
                    self.assertEqual(fallback_resp.status_code, 200)
                    self.assertNotIn("/v3/assets/", fallback_resp.text)


if __name__ == "__main__":
    unittest.main()
