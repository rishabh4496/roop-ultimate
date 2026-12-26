"""model_integrity: resumable, SHA256-verified model downloads and the startup check."""

import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
import socket
import ssl
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
import threading
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request
from unittest import mock
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from roop import model_integrity as mi  # noqa: E402

PAYLOAD = bytes(range(256)) * 40          # 10240 bytes
SHA = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://model.test/m.onnx"
PUBLIC_DNS = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
               ("93.184.216.34", 443))]


class _Response(io.BytesIO):
    def __init__(self, body, status, headers, final_url=URL):
        super().__init__(body)
        self.status = status
        self.headers = headers
        self.final_url = final_url

    def geturl(self):
        return self.final_url


class FakeServer:
    """urlopen stand-in: honours Range, can drop a connection after N bytes."""

    def __init__(self, payload=PAYLOAD, honour_range=True, cut_after=None, status=None):
        self.payload = payload
        self.honour_range = honour_range
        self.cut_after = list(cut_after or [])
        self.status = status
        self.ranges = []

    def __call__(self, request, timeout=None, context=None):
        if self.status:
            raise urllib.error.HTTPError(request.full_url, self.status, "err", {}, None)
        header = request.headers.get("Range")
        self.ranges.append(header)
        start = int(header.split("=")[1].rstrip("-")) if header and self.honour_range else 0
        if start >= len(self.payload) and header:
            raise urllib.error.HTTPError(request.full_url, 416, "range", {}, None)
        body = self.payload[start:]
        headers = {"Content-Length": str(len(body))}
        if header and self.honour_range:
            headers["Content-Range"] = "bytes %d-%d/%d" % (
                start, len(self.payload) - 1, len(self.payload))
        if self.cut_after:
            body = body[:self.cut_after.pop(0)]
        return _Response(body, 206 if (header and self.honour_range) else 200, headers,
                          getattr(self, "final_url", request.full_url))


def _concurrent_download_worker(dest, active, peak, calls, counter_lock):
    class SlowServer:
        def __call__(self, request, timeout=None, context=None):
            with counter_lock:
                active.value += 1
                peak.value = max(peak.value, active.value)
                calls.value += 1
            time.sleep(0.15)
            with counter_lock:
                active.value -= 1
            return _Response(PAYLOAD, 200, {"Content-Length": str(len(PAYLOAD))})

    with mock.patch.object(mi.socket, "getaddrinfo", return_value=PUBLIC_DNS):
        mi.download_resumable(URL, dest, expected_size=len(PAYLOAD),
                              expected_sha256=SHA, opener=SlowServer())


def _entry(**kw):
    base = dict(file="m.onnx", sha256=SHA, size=len(PAYLOAD),
                urls=("https://model.test/m.onnx",))
    base.update(kw)
    return mi.ModelEntry(**base)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.dest = os.path.join(self.dir, "m.onnx")
        dns = mock.patch.object(mi.socket, "getaddrinfo", return_value=PUBLIC_DNS)
        dns.start()
        self.addCleanup(dns.stop)

    def test_resumes_with_range_after_a_dropped_connection(self):
        server = FakeServer(cut_after=[3000, 4000])
        mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                              expected_sha256=SHA, opener=server, sleep=lambda s: None)
        self.assertEqual(Path(self.dest).read_bytes(), PAYLOAD)
        self.assertEqual(server.ranges, [None, "bytes=3000-", "bytes=7000-"])
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_resumes_a_part_left_by_a_previous_process(self):
        Path(self.dest + ".part").write_bytes(PAYLOAD[:5000])
        server = FakeServer()
        mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                              expected_sha256=SHA, opener=server, sleep=lambda s: None)
        self.assertEqual(server.ranges, ["bytes=5000-"])
        self.assertEqual(Path(self.dest).read_bytes(), PAYLOAD)

    def test_server_ignoring_range_restarts_from_zero(self):
        Path(self.dest + ".part").write_bytes(b"x" * 5000)
        mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                              expected_sha256=SHA, opener=FakeServer(honour_range=False),
                              sleep=lambda s: None)
        self.assertEqual(Path(self.dest).read_bytes(), PAYLOAD)

    def test_complete_part_is_verified_without_refetching(self):
        Path(self.dest + ".part").write_bytes(PAYLOAD)
        server = FakeServer()
        mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                              expected_sha256=SHA, opener=server)
        self.assertEqual(server.ranges, [])
        self.assertTrue(os.path.exists(self.dest))

    def test_hash_mismatch_never_becomes_the_model(self):
        bad = FakeServer(payload=b"y" * len(PAYLOAD))
        with self.assertRaisesRegex(mi.DownloadError, "sha256"):
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA, opener=bad)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_certificate_failure_is_not_retried_insecurely(self):
        calls = []
        def fail(request, timeout=None, context=None):
            calls.append((request.full_url, context))
            raise urllib.error.URLError(ssl.SSLCertVerificationError("bad certificate"))
        with self.assertRaises(mi.DownloadError):
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA, opener=fail, sleep=lambda _: None)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0][1])

    def test_missing_size_or_hash_fails_before_network(self):
        def refuse(*args, **kwargs):
            raise AssertionError("network called without integrity metadata")
        for kwargs in ({"expected_sha256": SHA}, {"expected_size": len(PAYLOAD)}):
            with self.assertRaises(mi.DownloadError):
                mi.download_resumable(URL, self.dest, opener=refuse, **kwargs)

    def test_credentials_queries_and_private_ip_urls_fail_before_network(self):
        calls = []
        def refuse(*args, **kwargs):
            calls.append(args)
            raise AssertionError("unsafe URL reached transport")
        for url in ("https://user:secret@model.test/m.onnx",
                    "https://model.test/m.onnx?token=secret",
                    "https://localhost/m.onnx", "https://asset.localhost/m.onnx",
                    "https://127.0.0.1/m.onnx", "https://192.168.1.5/m.onnx"):
            with self.subTest(url=url), self.assertRaises(mi.DownloadError) as raised:
                mi.download_resumable(url, self.dest, expected_size=len(PAYLOAD),
                                      expected_sha256=SHA, opener=refuse)
            self.assertNotIn("secret", str(raised.exception).lower())
            self.assertNotIn("token", str(raised.exception).lower())
        self.assertEqual(calls, [])

    def test_http_error_does_not_echo_url_credentials_or_query(self):
        def fail(request, timeout=None):
            raise urllib.error.HTTPError(
                "https://user:secret@model.test/m.onnx?token=secret", 403,
                "Forbidden", {}, None)
        with self.assertRaises(mi.DownloadError) as raised:
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA, opener=fail, sleep=lambda _: None)
        self.assertNotIn("secret", str(raised.exception).lower())
        self.assertNotIn("token", str(raised.exception).lower())
        self.assertIn("403", str(raised.exception))

    def test_private_dns_answer_is_rejected_before_opener(self):
        calls = []
        with mock.patch.object(mi.socket, "getaddrinfo", return_value=[
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                 ("10.1.2.3", 443))]) as resolve:
            with self.assertRaisesRegex(mi.DownloadError, "non-public"):
                mi.download_resumable(
                    URL, self.dest, expected_size=len(PAYLOAD), expected_sha256=SHA,
                    opener=lambda *a, **k: calls.append(a))
        resolve.assert_called_once_with("model.test", 443, type=socket.SOCK_STREAM)
        self.assertEqual(calls, [])

    def test_pinned_https_connect_uses_checked_ip_and_keeps_hostname_verification(self):
        raw_socket = mock.Mock()
        tls_socket = object()
        context = ssl.create_default_context()
        with (mock.patch.object(mi.socket, "socket", return_value=raw_socket) as create_socket,
              mock.patch.object(mi.socket, "getaddrinfo", return_value=PUBLIC_DNS) as resolve,
              mock.patch.object(context, "wrap_socket", return_value=tls_socket) as wrap):
            pinned = mi._verify_public_resolution(mi.urlparse(URL))
            connection = mi._PinnedHTTPSConnection(
                "model.test", timeout=3.0, context=context,
                pinned_addresses=pinned, server_hostname="model.test")
            connection.connect()

        create_socket.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM,
                                              socket.IPPROTO_TCP)
        raw_socket.connect.assert_called_once_with(("93.184.216.34", 443))
        resolve.assert_called_once_with("model.test", 443, type=socket.SOCK_STREAM)
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        wrap.assert_called_once_with(raw_socket, server_hostname="model.test")
        self.assertIs(connection.sock, tls_socket)

    def test_pinned_opener_disables_proxies_and_redirect_handler(self):
        pinned = ((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP,
                   ("93.184.216.34", 443)),)
        opener = mi._verified_opener(pinned, "model.test")
        proxies = [handler for handler in opener.handlers
                   if isinstance(handler, urllib.request.ProxyHandler)]
        redirects = [handler for handler in opener.handlers
                     if isinstance(handler, mi._NoRedirect)]
        pinned_https = [handler for handler in opener.handlers
                        if isinstance(handler, mi._PinnedHTTPSHandler)]
        self.assertFalse(any(handler.proxies for handler in proxies))
        self.assertEqual(len(redirects), 1)
        self.assertEqual(len(pinned_https), 1)
        self.assertTrue(pinned_https[0]._context.check_hostname)
        self.assertEqual(pinned_https[0]._context.verify_mode, ssl.CERT_REQUIRED)

    def test_windows_reparse_attribute_is_rejected_without_os_symlink_privilege(self):
        reparse = SimpleNamespace(st_mode=stat.S_IFREG | 0o600,
                                  st_file_attributes=0x400)
        with mock.patch.object(mi.os, "lstat", return_value=reparse):
            self.assertTrue(mi._is_link_or_reparse("C:\\models\\m.onnx.part"))

    def test_reparse_part_is_rejected_before_opening_or_fetching(self):
        part = os.path.abspath(self.dest + ".part")
        predicate = mi._is_link_or_reparse
        with mock.patch.object(
                mi, "_is_link_or_reparse",
                side_effect=lambda path: os.path.normcase(os.path.abspath(path))
                == os.path.normcase(part) or predicate(path)):
            with self.assertRaisesRegex(mi.DownloadError, "symlink or reparse"):
                mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                      expected_sha256=SHA,
                                      opener=FakeServer())
        self.assertFalse(os.path.exists(part))
    def test_default_transport_refuses_redirects_before_following(self):
        handler = mi._NoRedirect()
        request = urllib.request.Request(URL)
        self.assertIsNone(handler.redirect_request(
            request, None, 302, "Found", {}, "https://attacker.test/model.onnx"))
        pinned = ((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP,
                   ("93.184.216.34", 443)),)
        opener = mi._verified_opener(pinned, "model.test")
        self.assertTrue(any(isinstance(item, mi._NoRedirect) for item in opener.handlers))
        https = next(item for item in opener.handlers if isinstance(item, urllib.request.HTTPSHandler))
        self.assertTrue(https._context.check_hostname)
        self.assertEqual(https._context.verify_mode, ssl.CERT_REQUIRED)


    def test_http_and_cross_host_redirect_are_rejected(self):
        with self.assertRaisesRegex(mi.DownloadError, "HTTPS"):
            mi.download_resumable("http://model.test/m.onnx", self.dest,
                                  expected_size=len(PAYLOAD), expected_sha256=SHA,
                                  opener=FakeServer())
        server = FakeServer()
        server.final_url = "https://attacker.test/m.onnx"
        with self.assertRaisesRegex(mi.DownloadError, "unsafe redirect"):
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA, opener=server, sleep=lambda _: None)
        self.assertFalse(os.path.exists(self.dest))

    def test_404_is_not_retried(self):
        server = FakeServer(status=404)
        slept = []
        with self.assertRaises(mi.DownloadError):
            mi.download_resumable(URL, self.dest, opener=server, sleep=slept.append)
        self.assertEqual(slept, [])

    def test_progress_reports_bytes_and_total(self):
        seen = []
        mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                              expected_sha256=SHA, opener=FakeServer(),
                              progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen[-1], (len(PAYLOAD), len(PAYLOAD)))

    def test_bad_content_range_never_promotes_partial_bytes(self):
        class BadRangeServer:
            def __call__(self, request, timeout=None, context=None):
                return _Response(PAYLOAD[100:], 206, {
                    "Content-Length": str(len(PAYLOAD) - 100),
                    "Content-Range": "bytes 99-%d/%d" % (len(PAYLOAD) - 1, len(PAYLOAD)),
                })

        with self.assertRaisesRegex(mi.DownloadError, "Content-Range"):
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA, opener=BadRangeServer(),
                                  sleep=lambda _: None)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_oversized_response_never_writes_past_pinned_size(self):
        with self.assertRaisesRegex(mi.DownloadError, "size"):
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA,
                                  opener=FakeServer(payload=PAYLOAD + b"extra"),
                                  sleep=lambda _: None)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_symlinked_part_is_not_followed(self):
        victim = os.path.join(self.dir, "outside.bin")
        Path(victim).write_bytes(b"do not modify")
        try:
            os.symlink(victim, self.dest + ".part")
        except (OSError, NotImplementedError) as exc:
            self.skipTest("symlink creation is unavailable: %s" % exc)
        with self.assertRaisesRegex(mi.DownloadError, "symlink|reparse"):
            mi.download_resumable(URL, self.dest, expected_size=len(PAYLOAD),
                                  expected_sha256=SHA, opener=FakeServer())
        self.assertEqual(Path(victim).read_bytes(), b"do not modify")

    def test_hardlinked_part_is_not_modified(self):
        victim = os.path.join(self.dir, "outside.bin")
        Path(victim).write_bytes(b"x" * 5000)
        try:
            os.link(victim, self.dest + ".part")
        except (OSError, NotImplementedError) as exc:
            self.skipTest("hardlink creation is unavailable: %s" % exc)
        with self.assertRaisesRegex(mi.DownloadError, "unsafe partial model file"):
            mi.download_resumable(
                URL, self.dest, expected_size=len(PAYLOAD), expected_sha256=SHA,
                opener=FakeServer(honour_range=False))
        self.assertEqual(Path(victim).read_bytes(), b"x" * 5000)
        self.assertFalse(os.path.exists(self.dest))

    def test_hardlinked_lock_is_not_modified_or_used_for_network(self):
        victim = os.path.join(self.dir, "outside.lock")
        Path(victim).write_bytes(b"")
        try:
            os.link(victim, self.dest + ".lock")
        except (OSError, NotImplementedError) as exc:
            self.skipTest("hardlink creation is unavailable: %s" % exc)
        server = FakeServer()
        with self.assertRaisesRegex(mi.DownloadError, "unsafe model lock file"):
            mi.download_resumable(
                URL, self.dest, expected_size=len(PAYLOAD), expected_sha256=SHA,
                opener=server)
        self.assertEqual(Path(victim).read_bytes(), b"")
        self.assertEqual(server.ranges, [])

    def test_two_processes_serialize_writes_for_one_model(self):
        context = multiprocessing.get_context("spawn")
        active = context.Value("i", 0)
        peak = context.Value("i", 0)
        calls = context.Value("i", 0)
        counter_lock = context.Lock()
        processes = [context.Process(
            target=_concurrent_download_worker,
            args=(self.dest, active, peak, calls, counter_lock)) for _ in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail("download process did not finish")
            self.assertEqual(process.exitcode, 0)
        self.assertEqual(peak.value, 1)
        self.assertEqual(calls.value, 1)
        self.assertEqual(Path(self.dest).read_bytes(), PAYLOAD)


class VerifyAndRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(dir=mi.APP_DIR, ignore_cleanup_errors=True)
        self.addCleanup(self.temp_dir.cleanup)
        self.dir = self.temp_dir.name
        self.path = os.path.join(self.dir, "m.onnx")
        self.status = mi.IntegrityStatus()
        self.logs = []
        dns = mock.patch.object(mi.socket, "getaddrinfo", return_value=PUBLIC_DNS)
        dns.start()
        self.addCleanup(dns.stop)

    def _registry_records(self, models_dir=None, entry=None):
        entry = entry or _entry()
        path = Path(models_dir or self.dir) / entry.file
        repository = Path(mi.APP_DIR).resolve().parent
        relative = path.resolve(strict=False).relative_to(repository).as_posix()
        return {"synthetic-test-model": {
            "path": relative,
            "expected_size_bytes": len(PAYLOAD),
            "sha256": SHA,
            "acquisition_urls": [URL],
        }}

    def _run(self, opener, download=True):
        from roop import artifact_registry
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records()),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True)):
            return mi.verify_and_repair(self.dir, [_entry()], download=download,
                                        status=self.status, log=self.logs.append,
                                        opener=opener, sleep=lambda s: None)

    def test_fetch_entry_refuses_unqualified_path_before_network(self):
        from roop import artifact_registry
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records()),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=False)):
            with mock.patch.object(
                    mi, "download_resumable",
                    side_effect=AssertionError("unqualified artifact attempted download")) as fetch:
                with self.assertRaises(mi.DownloadError):
                    mi.fetch_entry(_entry(), self.dir)
        fetch.assert_not_called()

    def test_fetch_entry_rejects_unapproved_url_size_or_hash_before_network(self):
        from roop import artifact_registry
        invalid_entries = (
            _entry(urls=("https://unapproved.test/m.onnx",)),
            _entry(size=len(PAYLOAD) + 1),
            _entry(sha256="0" * 64),
        )
        for entry in invalid_entries:
            with self.subTest(entry=entry):
                with (mock.patch.object(artifact_registry, "load_registry",
                                        return_value=self._registry_records(entry=entry)),
                      mock.patch.object(artifact_registry, "is_admitted_path", return_value=True),
                      mock.patch.object(mi, "download_resumable") as fetch,
                      mock.patch.object(mi.socket, "getaddrinfo") as resolve):
                    with self.assertRaises(mi.DownloadError):
                        mi.fetch_entry(entry, self.dir)
                fetch.assert_not_called()
                resolve.assert_not_called()

    def test_verify_and_repair_does_not_accept_mismatched_manifest_metadata(self):
        from roop import artifact_registry
        entry = _entry(size=len(PAYLOAD) + 1)
        Path(self.path).write_bytes(PAYLOAD)
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records(entry=_entry())),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True),
              mock.patch.object(mi, "download_resumable") as fetch):
            report = mi.verify_and_repair(
                self.dir, [entry], download=True, status=self.status,
                log=self.logs.append, opener=FakeServer())
        fetch.assert_not_called()
        self.assertEqual(report["results"], {"m.onnx": "blocked"})

    def test_missing_model_is_downloaded_and_status_is_ready(self):
        report = self._run(FakeServer())
        self.assertEqual(report["results"], {"m.onnx": "downloaded"})
        self.assertEqual(self.status.snapshot()["phase"], "ready")

    def test_good_model_is_rehashed_on_each_check(self):
        Path(self.path).write_bytes(PAYLOAD)
        self._run(FakeServer())
        calls = []
        original = mi.sha256_file
        mi.sha256_file = lambda *a, **k: calls.append(a) or original(*a, **k)
        try:
            self.assertEqual(self._run(FakeServer())["results"], {"m.onnx": "ok"})
        finally:
            mi.sha256_file = original
        self.assertEqual(len(calls), 1)

    def test_hash_verified_but_rights_blocked_model_is_not_ready_or_repaired(self):
        from roop import artifact_registry
        Path(self.path).write_bytes(PAYLOAD)
        with mock.patch.object(artifact_registry, "is_admitted_path", return_value=False):
            report = mi.verify_and_repair(
                self.dir, [_entry()], download=True, status=self.status,
                log=self.logs.append,
                opener=lambda *a, **k: self.fail("blocked artifact attempted network"))
        row = self.status.snapshot()["files"][0]
        self.assertEqual(report["results"], {"m.onnx": "blocked"})
        self.assertFalse(report["ok"])
        self.assertTrue(report["byte_integrity_ok"])
        self.assertFalse(report["ready"])
        self.assertEqual(row["integrity_status"], "verified")
        self.assertEqual(row["admission_status"], "blocked")
        self.assertFalse(row["usable"])
        self.assertEqual(row["status"], "missing")
        self.assertEqual(self.status.snapshot()["phase"], "degraded")
        self.assertFalse(self.status.snapshot()["strict_free_ready"])
        self.assertTrue(self.status.snapshot()["byte_integrity_ok"])
        self.assertEqual(Path(self.path).read_bytes(), PAYLOAD)
        self.assertIn("STRICT_FREE admission blocked", self.status.snapshot()["message"])

    def test_changed_bytes_with_preserved_metadata_are_detected(self):
        Path(self.path).write_bytes(PAYLOAD)
        self._run(FakeServer())
        original_stat = os.stat(self.path)
        Path(self.path).write_bytes(b"x" * len(PAYLOAD))
        os.utime(self.path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        report = self._run(FakeServer(), download=False)
        self.assertEqual(report["results"], {"m.onnx": "corrupt"})
        self.assertEqual(Path(self.path).read_bytes(), b"x" * len(PAYLOAD))

    def test_corrupt_model_is_replaced(self):
        Path(self.path).write_bytes(b"truncated")
        report = self._run(FakeServer())
        self.assertEqual(report["results"], {"m.onnx": "repaired"})
        self.assertEqual(Path(self.path).read_bytes(), PAYLOAD)
        self.assertFalse(os.path.exists(self.path + ".corrupt"))

    def test_corrupt_model_is_quarantined_when_replacement_fails(self):
        Path(self.path).write_bytes(b"suspect but loadable")
        report = self._run(FakeServer(status=503))
        self.assertEqual(report["results"], {"m.onnx": "corrupt"})
        self.assertFalse(Path(self.path).exists())
        quarantined = list(Path(self.dir).glob("m.onnx.corrupt.*"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_bytes(), b"suspect but loadable")
        self.assertEqual(self.status.snapshot()["phase"], "degraded")

    def test_quarantine_does_not_overwrite_an_existing_backup(self):
        Path(self.path + ".corrupt").write_bytes(b"previous backup")
        Path(self.path).write_bytes(b"current corrupt file")
        report = self._run(FakeServer(status=503))
        self.assertEqual(report["results"], {"m.onnx": "corrupt"})
        self.assertEqual(Path(self.path + ".corrupt").read_bytes(), b"previous backup")
        quarantined = list(Path(self.dir).glob("m.onnx.corrupt.*"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_bytes(), b"current corrupt file")

    def test_default_mode_never_downloads(self):
        from roop import artifact_registry
        calls = []

        def refuse(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("default mode attempted acquisition")

        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records()),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True)):
            with mock.patch.object(mi.socket, "getaddrinfo",
                                   side_effect=AssertionError("offline mode performed DNS")) as resolve:
                report = mi.verify_and_repair(
                    self.dir, [_entry()], opener=refuse, status=self.status, log=lambda _: None)
        resolve.assert_not_called()
        self.assertEqual(report["results"], {"m.onnx": "missing"})
        self.assertEqual(calls, [])

    def test_verify_only_mode_never_downloads(self):
        def refuse(*a, **k):
            raise AssertionError("health mode touched the network")
        self.assertEqual(self._run(refuse, download=False)["results"], {"m.onnx": "missing"})
        self.assertFalse(Path(self.dir, ".integrity.json").exists())

    def test_verify_only_does_not_create_models_directory(self):
        missing_dir = os.path.join(self.dir, "read-only")
        from roop import artifact_registry
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records(missing_dir)),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True)):
            report = mi.verify_and_repair(missing_dir, [_entry()], download=False,
                                          status=mi.IntegrityStatus(), log=lambda _: None)
        self.assertEqual(report["results"], {"m.onnx": "missing"})
        self.assertFalse(os.path.exists(missing_dir))

    def test_offline_missing_model_degrades_without_raising(self):
        report = self._run(FakeServer(status=404))
        self.assertFalse(report["ok"])
        self.assertIn("m.onnx", self.status.snapshot()["message"])


class RepairArtifactRaceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(dir=mi.APP_DIR, ignore_cleanup_errors=True)
        self.addCleanup(self.temp_dir.cleanup)
        self.dir = self.temp_dir.name
        self.dest = os.path.join(self.dir, "m.onnx")

    def test_good_bytes_published_after_the_unlocked_hash_survive_repair(self):
        Path(self.dest).write_bytes(b"corrupt")
        self.assertNotEqual(mi.sha256_file(self.dest), SHA)  # the caller's unlocked hash
        real_lock = mi._artifact_lock
        writers = []

        @contextmanager
        def lock_after_second_writer(path):
            if not writers:
                writers.append(path)
                with real_lock(path):  # writer two publishes good bytes before we lock
                    Path(path).write_bytes(PAYLOAD)
            with real_lock(path):
                yield

        with mock.patch.object(mi, "_artifact_lock", side_effect=lock_after_second_writer), \
                mock.patch.object(mi, "download_resumable",
                                  side_effect=AssertionError("network must not be used")):
            outcome = mi.repair_artifact(_entry(), self.dest, [URL], allow_network=False)
        self.assertEqual(outcome, "ok")
        self.assertEqual(Path(self.dest).read_bytes(), PAYLOAD)
        self.assertEqual([name for name in os.listdir(self.dir) if ".corrupt." in name], [])

        # Control: bytes that still fail under the lock are moved aside.
        Path(self.dest).write_bytes(b"corrupt")
        outcome = mi.repair_artifact(_entry(), self.dest, [URL], allow_network=False)
        self.assertEqual(outcome, "disabled")
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(len([name for name in os.listdir(self.dir) if ".corrupt." in name]), 1)

    def test_a_refused_repair_moves_nothing(self):
        entry = mi.ModelEntry(file="m.onnx", size=3, sha256="0" * 64, urls=["https://example.invalid/m.onnx"])
        Path(self.dest).write_bytes(b"bad")
        with mock.patch.object(mi, "require_admitted_entry", side_effect=mi.DownloadError("blocked")):
            with self.assertRaises(mi.DownloadError):
                mi.repair_artifact(entry, self.dest, entry.urls, allow_network=True)
        self.assertEqual(Path(self.dest).read_bytes(), b"bad")
        self.assertEqual(list(Path(self.dir).glob("*.corrupt.*")), [])

    def test_artifact_lock_nests_within_one_thread(self):
        nested = threading.Event()

        def nest():
            with mi._artifact_lock(self.dest):
                with mi._artifact_lock(self.dest):
                    nested.set()

        worker = threading.Thread(target=nest, daemon=True)
        worker.start()
        worker.join(10)
        self.assertTrue(nested.is_set(), "nested artifact lock deadlocked")


class ConditionalDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(dir=str(APP), ignore_cleanup_errors=True)
        self.addCleanup(self.temp_dir.cleanup)
        self.dir = self.temp_dir.name
        self.dest = os.path.join(self.dir, "m.onnx")

    def _registry_records(self):
        relative = Path(self.dest).resolve(strict=False).relative_to(APP.parent).as_posix()
        return {"synthetic-test-model": {
            "path": relative,
            "expected_size_bytes": len(PAYLOAD),
            "sha256": SHA,
            "acquisition_urls": [URL],
        }}

    def _utilities(self):
        required_modules = ("torch", "gradio", "cv2", "scipy", "numpy", "tqdm")
        if any(importlib.util.find_spec(name) is None for name in required_modules):
            self.skipTest("app runtime dependencies are not installed in this interpreter")
        from roop import utilities
        return utilities

    def test_existing_corrupt_file_is_reverified_and_repaired(self):
        utilities = self._utilities()
        from roop import artifact_registry
        Path(self.dest).write_bytes(b"corrupt")
        def repair(url, dest, **kwargs):
            self.assertEqual((url, kwargs["expected_size"], kwargs["expected_sha256"]),
                             (URL, len(PAYLOAD), SHA))
            Path(dest).write_bytes(PAYLOAD)
            return dest
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records()),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True) as admit):
            with mock.patch.object(utilities, "is_online", return_value=True):
                with mock.patch.object(mi, "lookup", return_value=_entry()):
                    with mock.patch.object(mi, "download_resumable", side_effect=repair) as fetch:
                        utilities.conditional_download(self.dir, [URL], allow_network=True)
        # Admitted before the fetch, and again by repair_artifact under the lock.
        self.assertTrue(admit.call_args_list)
        self.assertTrue(all(call.args[0] == self.dest for call in admit.call_args_list))
        fetch.assert_called_once()
        self.assertEqual(Path(self.dest).read_bytes(), PAYLOAD)

    def test_manifest_metadata_mismatch_is_rejected_before_network(self):
        utilities = self._utilities()
        from roop import artifact_registry
        entry = _entry(sha256="0" * 64)
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records()),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True),
              mock.patch.object(mi, "lookup", return_value=entry),
              mock.patch.object(mi, "download_resumable") as fetch,
              mock.patch.object(mi.socket, "getaddrinfo") as resolve):
            with self.assertRaisesRegex(RuntimeError, "manifest size or SHA256"):
                utilities.conditional_download(self.dir, [URL], allow_network=True)
        fetch.assert_not_called()
        resolve.assert_not_called()

    def test_existing_unpinned_file_does_not_bypass_registry(self):
        utilities = self._utilities()
        Path(self.dest).write_bytes(PAYLOAD)
        with mock.patch.object(
                utilities, "is_online",
                side_effect=AssertionError("unpinned model must not probe or download")):
            with mock.patch.object(mi, "lookup", return_value=None):
                with self.assertRaises(RuntimeError):
                    utilities.conditional_download(self.dir, [URL])

    def test_rights_blocked_path_fails_before_network(self):
        utilities = self._utilities()
        from roop import artifact_registry
        with (mock.patch.object(artifact_registry, "load_registry",
                                return_value=self._registry_records()),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=False) as admit):
            with mock.patch.object(
                    utilities, "is_online",
                    side_effect=AssertionError("blocked artifact must not probe or download")):
                with mock.patch.object(mi, "lookup", return_value=_entry()):
                    with self.assertRaisesRegex(RuntimeError, "not uniquely admitted for STRICT_FREE"):
                        utilities.conditional_download(self.dir, [URL])
        # Admitted before the fetch, and again by repair_artifact under the lock.
        self.assertTrue(admit.call_args_list)
        self.assertTrue(all(call.args[0] == self.dest for call in admit.call_args_list))


class ManifestTests(unittest.TestCase):
    def test_manifest_rejects_absolute_and_traversal_paths(self):
        for file in ("../outside.onnx", "C:/outside.onnx", "//server/share/model.onnx",
                     "folder/../../outside.onnx", "folder/model.onnx:stream"):
            with self.subTest(file=file), tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", encoding="utf-8", delete=False) as handle:
                handle.write('{"models":[{"file":%s,"sha256":"%s","size":1,"urls":[]}]}'
                             % (json.dumps(file), SHA))
                manifest_path = handle.name
            try:
                with self.assertRaisesRegex(ValueError, "unsafe|relative"):
                    mi.load_manifest(manifest_path)
            finally:
                os.unlink(manifest_path)

    def test_current_registry_does_not_admit_any_manifest_model_strict_free(self):
        from roop import artifact_registry
        paths = [APP / "models" / entry.file for entry in mi.load_manifest()]
        self.assertTrue(paths)
        self.assertFalse(any(artifact_registry.is_admitted_path(path) for path in paths))

    def test_entry_path_cannot_escape_models_root_before_admission(self):
        from roop import artifact_registry
        with mock.patch.object(artifact_registry, "is_admitted_path") as admit:
            with self.assertRaisesRegex(mi.DownloadError, "unsafe model-relative path"):
                mi.fetch_entry(_entry(file="../outside.onnx"), tempfile.gettempdir())
        admit.assert_not_called()

    def test_manifest_covers_the_requested_families_with_pinned_hashes(self):
        entries = mi.load_manifest()
        self.assertTrue({"inswapper", "retinaface", "gpen", "bisenet"}
                        <= {e.family for e in entries})
        for e in entries:
            self.assertRegex(e.sha256, r"^[0-9a-f]{64}$", e.file)
            self.assertGreater(e.size, 0)
            self.assertTrue(e.urls and all(u.startswith("https://") for u in e.urls))
            self.assertTrue(all(u.endswith("/" + os.path.basename(e.file)) for u in e.urls), e.file)

    def test_a_subfolder_entry_is_found_by_its_full_path(self):
        entries = mi.load_manifest()
        entry = mi.lookup("/x/models/CodeFormer/codeformer.fp16.onnx", entries)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.file, "CodeFormer/codeformer.fp16.onnx")
        self.assertEqual(mi.lookup("C:\\x\\models\\CodeFormer\\codeformer.fp16.onnx", entries), entry)
        self.assertIsNone(mi.lookup("/x/models/codeformer.fp16.onnx", entries))     # a different folder is a different file
        self.assertIsNone(mi.lookup("/x/not-models/inswapper_128.onnx", entries))
        self.assertEqual(mi.lookup("/x/models/xseg.onnx", entries).family, "xseg")

    def test_manifest_names_the_files_the_loaders_open(self):
        # A manifest entry whose name drifted from the loader's constant would
        # verify a file nothing reads while the real one goes unchecked.
        sources = "".join(p.read_text(encoding="utf-8") for p in [
            APP / "roop" / "processors" / "FaceSwapInsightFace.py",
            APP / "roop" / "retinaface.py",
            APP / "roop" / "processors" / "Mask_FaceParser.py",
            APP / "roop" / "processors" / "Enhance_GPEN.py",
            APP / "roop" / "processors" / "Enhance_CodeFormer.py",
            APP / "roop" / "processors" / "Enhance_VQFR.py",
            APP / "roop" / "processors" / "Mask_XSeg.py",
            APP / "roop" / "processors" / "Mask_SAM2.py",
            APP / "roop" / "tracking_models.py",
        ])
        for e in mi.load_manifest():
            self.assertIn(os.path.basename(e.file), sources)

    def test_startup_runs_the_integrity_check(self):
        source = (APP / "roop" / "core.py").read_text(encoding="utf-8")
        self.assertIn("model_integrity.verify_and_repair", source)


if __name__ == "__main__":
    unittest.main()
