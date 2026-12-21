"""ASGI-level multipart request byte-limit regressions."""

import json
import unittest
from collections import deque
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(_ROOT / "app"))

from api_access import UploadBodyLimitMiddleware
from starlette.exceptions import HTTPException
from starlette.requests import Request


class UploadBodyLimitMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    def test_application_registers_upload_limit_inside_access_control(self):
        import api
        from api_access import AccessControlMiddleware

        middleware = [item.cls for item in api.app.user_middleware]
        self.assertLess(middleware.index(AccessControlMiddleware),
                        middleware.index(UploadBodyLimitMiddleware))

    async def _request(self, headers, messages, *, max_bytes=10):
        calls = []
        sent = []
        queue = deque(messages)

        async def app(scope, receive, send):
            calls.append(True)
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    break
                body.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            response_body = bytes(body)
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-length", str(len(response_body)).encode("ascii"))],
            })
            await send({"type": "http.response.body", "body": response_body})

        async def receive():
            if queue:
                return queue.popleft()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/upload",
            "headers": headers,
        }
        middleware = UploadBodyLimitMiddleware(app, max_bytes=max_bytes)
        await middleware(scope, receive, send)
        status = next(message["status"] for message in sent
                      if message["type"] == "http.response.start")
        response_body = b"".join(message.get("body", b"") for message in sent
                                  if message["type"] == "http.response.body")
        return calls, status, response_body

    async def test_declared_oversize_is_rejected_before_downstream(self):
        calls, status, body = await self._request([
            (b"content-type", b"multipart/form-data; boundary=test"),
            (b"content-length", b"11"),
        ], [], max_bytes=10)

        self.assertEqual(calls, [])
        self.assertEqual(status, 413)
        self.assertIn(b"configured size limit", body)

    async def test_chunked_body_over_limit_is_rejected(self):
        calls, status, body = await self._request([
            (b"content-type", b"multipart/form-data; boundary=test"),
        ], [
            {"type": "http.request", "body": b"123456", "more_body": True},
            {"type": "http.request", "body": b"78901", "more_body": False},
        ], max_bytes=10)

        self.assertEqual(calls, [True])
        self.assertEqual(status, 413)
        self.assertIn(b"configured size limit", body)

    async def test_lying_content_length_does_not_skip_streamed_limit(self):
        calls, status, body = await self._request([
            (b"content-type", b"multipart/form-data; boundary=test"),
            (b"content-length", b"1"),
        ], [
            {"type": "http.request", "body": b"123456", "more_body": True},
            {"type": "http.request", "body": b"78901", "more_body": False},
        ], max_bytes=10)

        self.assertEqual(calls, [True])
        self.assertEqual(status, 413)
        self.assertIn(b"configured size limit", body)

    async def test_exact_boundary_is_forwarded(self):
        calls, status, body = await self._request([
            (b"content-type", b"multipart/form-data; boundary=test"),
            (b"content-length", b"10"),
        ], [{"type": "http.request", "body": b"0123456789", "more_body": False}],
            max_bytes=10)

        self.assertEqual(calls, [True])
        self.assertEqual(status, 200)
        self.assertEqual(body, b"0123456789")

    async def test_starlette_form_parser_returns_413_before_handler(self):
        boundary = b"test"
        prefix = (b"--test\r\nContent-Disposition: form-data; name=\"file\"; "
                  b"filename=\"sample.bin\"\r\nContent-Type: application/octet-stream\r\n\r\n")
        body = prefix + b"sample-upload-bytes\r\n--test--\r\n"
        max_bytes = len(prefix) + 2
        queue = deque([
            {"type": "http.request", "body": prefix + b"a", "more_body": True},
            {"type": "http.request", "body": body[len(prefix) + 1:], "more_body": False},
        ])
        sent = []
        handler_called = []

        async def receive():
            return queue.popleft() if queue else {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        async def app(scope, receive, send):
            request = Request(scope, receive)
            try:
                await request.form()
            except HTTPException as exc:
                response_body = json.dumps({"detail": exc.detail}).encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": exc.status_code,
                    "headers": [(b"content-type", b"application/json")],
                })
                await send({"type": "http.response.body", "body": response_body})
                return
            handler_called.append(True)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"accepted"})

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/upload",
            "headers": [(b"content-type", b"multipart/form-data; boundary=" + boundary)],
            "app": object(),
        }
        await UploadBodyLimitMiddleware(app, max_bytes=max_bytes)(scope, receive, send)

        status = next(message["status"] for message in sent
                      if message["type"] == "http.response.start")
        self.assertEqual(status, 413)
        self.assertEqual(handler_called, [])

    async def test_non_multipart_request_is_unchanged(self):
        calls, status, body = await self._request([
            (b"content-type", b"application/json"),
            (b"content-length", b"100"),
        ], [{"type": "http.request", "body": b"json body", "more_body": False}],
            max_bytes=10)

        self.assertEqual(calls, [True])
        self.assertEqual(status, 200)
        self.assertEqual(body, b"json body")


if __name__ == "__main__":
    unittest.main()
