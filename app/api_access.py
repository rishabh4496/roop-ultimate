"""Network access policy for the backend: bind address, per-launch token, origins.

The backend is a local tool. By default it listens on loopback only, and even
there a browser page from another site must not be able to drive it: every
/api and /ws request carries the page's Origin, and a foreign one is refused
(403) -- the difference between "cannot read the response" (what CORS gives)
and "did not run", which matters for endpoints like /api/target/add_path that
read files off the disk.

`server_share` widens the bind to every interface. It is never applied
silently: it must be asked for (config.yaml or --server_share), it is announced
with a banner, and it comes with a random per-launch bearer token. Remote
requests must use HTTPS directly or reach this backend through a same-host
HTTPS reverse proxy connected over loopback; direct remote HTTP is refused.
Loopback HTTP remains available for the local Pinokio UI and scripts, which
carry the token captured from the ready line (`ready_url`).

Everything here is decided from config.yaml and argv, not from
roop.globals.CFG: the API thread starts before core.run() loads CFG.
"""
from __future__ import annotations

import ipaddress
import os
import re
import secrets
import sys
from http.cookies import CookieError, SimpleCookie
from typing import Optional
from urllib.parse import parse_qs, urlsplit
from starlette.formparsers import MultiPartException

LOOPBACK_HOST = "127.0.0.1"
SHARE_HOST = "0.0.0.0"
TOKEN_COOKIE = "roop_api_token"
TOKEN_QUERY = "token"
_LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}
MAX_MULTIPART_BODY_BYTES = 64 * 1024 ** 3
_MULTIPART_TOO_LARGE_BODY = b'{"detail":"multipart request exceeds configured size limit"}'


class _MultipartBodyTooLarge(MultiPartException):
    """Abort Starlette's parser while preserving its temporary-file cleanup."""


class UploadBodyLimitMiddleware:
    """Bound total multipart bytes before FastAPI's route handler is called."""

    def __init__(self, app, max_bytes: int = MAX_MULTIPART_BODY_BYTES) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        headers = scope.get("headers", [])
        raw_type = next((value for key, value in headers
                         if key.lower() == b"content-type"), b"")
        content_type = raw_type.split(b";", 1)[0].strip().lower()
        if content_type != b"multipart/form-data":
            return await self.app(scope, receive, send)

        raw_length = next((value for key, value in headers
                           if key.lower() == b"content-length"), None)
        if raw_length is not None:
            try:
                if int(raw_length) > self.max_bytes:
                    await self._reject(send)
                    return
            except ValueError:
                pass  # The streaming counter remains authoritative for malformed or absent lengths.

        received = 0
        exceeded = False
        response_started = False
        response_body_sent = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _MultipartBodyTooLarge("multipart request exceeds configured size limit")
            return message

        async def limited_send(message):
            nonlocal response_started, response_body_sent
            if not exceeded:
                return await send(message)
            if message.get("type") == "http.response.start":
                response_started = True
                response_headers = [
                    (key, value) for key, value in message.get("headers", [])
                    if key.lower() not in (b"content-type", b"content-length")
                ]
                response_headers.extend((
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_MULTIPART_TOO_LARGE_BODY)).encode("ascii")),
                ))
                return await send({**message, "status": 413, "headers": response_headers})
            if message.get("type") == "http.response.body":
                if not response_started:
                    await self._reject(send)
                    response_started = True
                    response_body_sent = True
                elif not response_body_sent:
                    await send({
                        "type": "http.response.body",
                        "body": _MULTIPART_TOO_LARGE_BODY,
                        "more_body": False,
                    })
                    response_body_sent = True
                return
            return await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except _MultipartBodyTooLarge:
            if not response_started:
                await self._reject(send)

    async def _reject(self, send):
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(_MULTIPART_TOO_LARGE_BODY)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": _MULTIPART_TOO_LARGE_BODY})


def share_requested(config_path: str = "config.yaml", argv: Optional[list] = None) -> bool:
    """Whether share mode was explicitly asked for.

    `--server_share` on the command line wins; otherwise `server_share: true`
    in config.yaml. Anything else -- a missing file, a parse error, an env
    var -- is NOT share mode. The default has to be loopback.
    """
    argv = sys.argv if argv is None else argv
    if "--server_share" in argv:
        return True
    try:
        import yaml
    except ImportError as exc:
        print(f"[api_access] PyYAML unavailable ({exc}); share mode stays OFF", flush=True)
        return False
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return False  # first launch: only default_config.yaml exists yet
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"[api_access] could not read {config_path} ({exc}); share mode stays OFF", flush=True)
        return False
    return bool(isinstance(data, dict) and data.get("server_share") is True)


class AccessPolicy:
    """The bind host, the token (share mode only) and the two checks."""

    def __init__(self, share: bool, token: Optional[str] = None) -> None:
        self.share = bool(share)
        self.token = (token or secrets.token_urlsafe(24)) if self.share else None

    @property
    def host(self) -> str:
        return SHARE_HOST if self.share else LOOPBACK_HOST

    # -- Origin -------------------------------------------------------------
    def host_allowed(self, host_header: Optional[str]) -> bool:
        """Loopback mode answers only to a loopback name.

        A page on a hostile name re-pointed at 127.0.0.1 (DNS rebinding) is same-origin to the browser, so it sends
        no Origin on a GET; its Host still names it. Share mode answers to any name and requires the token.
        ROOP_ALLOWED_HOSTS adds names for a deliberate proxy.
        """
        if self.share or not host_header:
            return True
        if "@" in host_header:
            return False
        name = (urlsplit("//" + host_header.strip()).hostname or "").lower()
        extra = os.environ.get("ROOP_ALLOWED_HOSTS", "").lower().split(",")
        return name in _LOCAL_HOSTNAMES or name.endswith(".localhost") or name in [e.strip() for e in extra if e.strip()]

    def origin_allowed(self, origin: Optional[str], host_header: Optional[str]) -> bool:
        """True when the request may come from a browser page we served.

        No Origin at all is a non-browser client or a same-origin navigation;
        both are fine. A browser Origin must be a local page (localhost,
        127.0.0.1, ::1, or a numeric-port Pinokio localhost proxy).
        In explicit share mode, the served hostname is allowed too; its bearer
        token is still required. The literal "null" origin and everything else
        is refused.
        """
        if not origin:
            return True
        parts = urlsplit(origin.strip())
        oh = (parts.hostname or "").lower()
        if not oh:
            return False
        if oh in _LOCAL_HOSTNAMES or re.fullmatch(r"[0-9]+\.localhost", oh):
            return True
        if self.share and host_header:
            hh = (urlsplit("//" + host_header.strip()).hostname or "").lower()
            if hh and oh == hh:
                return True
        return False

    # -- Token --------------------------------------------------------------
    def token_ok(self, authorization: Optional[str] = None, cookie_header: Optional[str] = None,
                 query_string: Optional[str] = None) -> bool:
        if not self.share:
            return True
        candidates = []
        if authorization and authorization.lower().startswith("bearer "):
            candidates.append(authorization[7:].strip())
        if cookie_header:
            jar = SimpleCookie()
            try:
                jar.load(cookie_header)
            except CookieError:
                jar = SimpleCookie()  # a malformed header simply carries no token
            if TOKEN_COOKIE in jar:
                candidates.append(jar[TOKEN_COOKIE].value)
        if query_string:
            candidates.extend(parse_qs(query_string).get(TOKEN_QUERY, []))
        return any(c and secrets.compare_digest(c, self.token) for c in candidates)

    # -- Announcements ------------------------------------------------------
    def ready_url(self, port: int) -> str:
        """The loopback URL the launcher captures from the ready line.

        In share mode it carries the token, so the Pinokio sidebar link opens
        a UI that works and start_react.js can capture the token for its
        Stop/Pause/Resume scripts. Regex-stable: host:port, then optionally
        `/?token=<url-safe token>`, nothing else on the line.
        """
        base = f"http://{LOOPBACK_HOST}:{port}"
        return f"{base}/?{TOKEN_QUERY}={self.token}" if self.share else base

    def banner(self, port: int) -> str:
        if not self.share:
            return ""
        return "\n".join([
            "",
            "=" * 72,
            "  SHARE MODE IS ON: the backend is listening on EVERY network interface.",
            "  Direct remote HTTP/WS requests are refused; remote access requires a",
            "  same-host HTTPS reverse proxy. Every guarded request needs this token:",
            "",
            f"      {self.token}",
            "",
            "  Pinokio opens the local loopback link with the token. Do not expose this",
            "  backend port directly; the HTTPS proxy must forward X-Forwarded-Proto: https.",
            "",
            "  Scripts: Authorization: Bearer <token>   or   ?token=<token>",
            "  To turn this off: Settings -> Server -> Public server (share), then restart.",
            "=" * 72,
            "",
        ])


_policy: Optional[AccessPolicy] = None


def get_policy() -> AccessPolicy:
    """The process-wide policy, decided once from config.yaml / argv."""
    global _policy
    if _policy is None:
        _policy = AccessPolicy(share_requested())
    return _policy


def set_policy(policy: Optional[AccessPolicy]) -> None:
    """Tests install a policy explicitly; None resets to lazy discovery."""
    global _policy
    _policy = policy


class AccessControlMiddleware:
    """Pure ASGI: check API, WebSocket and rendered-media access.

    Pure ASGI rather than BaseHTTPMiddleware so streamed video responses and
    the WebSocket upgrade pass through untouched. A refused WebSocket is
    closed before accept, which the client sees as HTTP 403.
    """

    GUARDED_PREFIXES = ("/api/", "/ws/", "/outputs/", "/static/outputs/")
    GUARDED_PATHS = ("/api", "/ws", "/outputs", "/static/outputs")

    def __init__(self, app, policy_getter=get_policy) -> None:
        self.app = app
        self._policy = policy_getter

    @staticmethod
    def _secure_share_transport(scope, headers):
        """Allow remote share traffic only through TLS or a local TLS terminator."""
        scheme = (scope.get("scheme") or "").lower()
        forwarded = headers.get("x-forwarded-proto")
        if forwarded is not None:
            forwarded = forwarded.split(",", 1)[0].strip().lower()
            if forwarded not in {"https", "wss"}:
                return False
        if scheme in {"https", "wss"}:
            return True
        client = scope.get("client") or ()
        try:
            loopback_peer = ipaddress.ip_address(client[0]).is_loopback
        except (IndexError, TypeError, ValueError):
            loopback_peer = False
        return loopback_peer and scheme in {"http", "ws"}

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        policy = self._policy()
        if policy.share and not self._secure_share_transport(scope, headers):
            return await self._refuse(scope, send, 403, "Share mode requires HTTPS")
        if not policy.host_allowed(headers.get("host")):
            return await self._refuse(scope, send, 403, "Host not allowed")
        path = scope.get("path", "") or ""
        if not (path.startswith(self.GUARDED_PREFIXES) or path in self.GUARDED_PATHS):
            return await self.app(scope, receive, send)

        if not policy.origin_allowed(headers.get("origin"), headers.get("host")):
            return await self._refuse(scope, send, 403, "Origin not allowed")
        # A CORS preflight carries no credentials by design; it changes nothing.
        if scope["type"] == "http" and scope.get("method") == "OPTIONS":
            return await self.app(scope, receive, send)
        if not policy.token_ok(headers.get("authorization"), headers.get("cookie"),
                               (scope.get("query_string") or b"").decode("latin-1")):
            return await self._refuse(scope, send, 401, "Bearer token required (share mode)")
        return await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(scope, send, status: int, detail: str):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": detail})
            return
        body = ('{"detail": "%s"}' % detail).encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body})


def token_from_request_query(query_string: str) -> Optional[str]:
    vals = parse_qs(query_string or "").get(TOKEN_QUERY, [])
    return vals[0] if vals else None


TOKEN_PAGE = """<!DOCTYPE html><html><head><title>Roop Ultimate - token required</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}
.card{background:#222;padding:32px;border-radius:12px;border:1px solid #333;max-width:520px;}
h1{color:#e94560;margin-top:0;}input{width:100%%;padding:8px;margin:12px 0;background:#111;color:#eee;border:1px solid #444;border-radius:6px;}
button{padding:8px 16px;background:#e94560;color:#fff;border:0;border-radius:6px;cursor:pointer;}code{color:#50a070;}</style></head>
<body><div class='card'><h1>Share mode: token required</h1>
<p>This backend is reachable from the network, so it asks for the token printed in the
launcher console at startup (a new one every launch). Remote use requires an HTTPS
reverse proxy; direct remote HTTP is refused.</p>
<form method='get' action='/'><input name='%s' placeholder='paste the token' autofocus>
<button type='submit'>Open the UI</button></form>
<p><small>Scripts: <code>Authorization: Bearer &lt;token&gt;</code> or <code>?%s=&lt;token&gt;</code>.</small></p>
</div></body></html>""" % (TOKEN_QUERY, TOKEN_QUERY)

