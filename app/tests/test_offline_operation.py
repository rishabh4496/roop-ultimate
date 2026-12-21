"""Offline/connected behavior for network-backed optional resources."""

import contextlib
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import utilities  # noqa: E402


class OfflineOperationTests(unittest.TestCase):
    def setUp(self):
        utilities.reset_online_state()

    def tearDown(self):
        utilities.reset_online_state()

    @contextlib.contextmanager
    def admitted_model(self, url, expected_bytes):
        from roop import model_integrity

        entry = SimpleNamespace(
            size=len(expected_bytes),
            sha256=hashlib.sha256(expected_bytes).hexdigest(),
            urls=(url,),
        )
        with mock.patch.object(model_integrity, "lookup", return_value=entry), \
                mock.patch.object(model_integrity, "require_admitted_entry", return_value={}):
            yield entry

    def test_connected_probe_is_cached_briefly(self):
        socket = mock.patch("socket.create_connection")
        with socket as create_connection:
            create_connection.return_value.__enter__.return_value = object()
            self.assertTrue(utilities.is_online(timeout=0.01, hosts=("model.test",)))
            self.assertTrue(utilities.is_online(timeout=0.01, hosts=("model.test",)))
            create_connection.assert_called_once_with(("model.test", 443), timeout=0.01)

    def test_disconnected_probe_fails_closed(self):
        with mock.patch("socket.create_connection", side_effect=OSError("offline")):
            self.assertFalse(utilities.is_online(timeout=0.01, hosts=("model.test",)))

    def test_existing_model_does_not_probe_or_need_network(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "already-present.onnx"
            payload = b"local model"
            model.write_bytes(payload)
            url = "https://model.test/already-present.onnx"
            with self.admitted_model(url, payload), \
                    mock.patch.object(utilities, "is_online",
                                      side_effect=AssertionError("local model probed network")):
                utilities.conditional_download(directory, [url])

    def test_missing_admitted_model_is_skipped_without_runtime_network(self):
        url = "https://model.test/optional.onnx"
        expected_bytes = b"verified optional model"
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            with self.admitted_model(url, expected_bytes), \
                    mock.patch.object(utilities, "is_online",
                                      side_effect=AssertionError("normal runtime must not probe egress")), \
                    mock.patch("roop.model_integrity.download_resumable",
                               side_effect=AssertionError("normal runtime must not download")):
                utilities.conditional_download(directory, [url], required=False)
            self.assertIn("[OFFLINE]", output.getvalue())
            self.assertIn("automatic model acquisition is disabled", output.getvalue())
            self.assertFalse((Path(directory) / "optional.onnx").exists())

    def test_explicit_setup_calls_verified_downloader_without_preflight_probe(self):
        url = "https://user:secret@model.test/setup.onnx?token=private"
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.admitted_model(url, b"verified setup model"), \
                    mock.patch.object(utilities, "is_online",
                                      side_effect=AssertionError("no DNS/socket preflight")) as online, \
                    mock.patch("roop.model_integrity.download_resumable") as download, \
                    mock.patch.object(utilities, "tqdm") as progress:
                utilities.conditional_download(directory, [url], required=False,
                                               allow_network=True)
            online.assert_not_called()
            download.assert_called_once()
            self.assertEqual(progress.call_args.kwargs["desc"], "Downloading setup.onnx")
            self.assertNotIn("secret", progress.call_args.kwargs["desc"])
            self.assertNotIn("private", progress.call_args.kwargs["desc"])

    def test_missing_required_model_reports_recoverable_offline_error(self):
        url = "https://model.test/required.onnx"
        with tempfile.TemporaryDirectory() as directory, \
                self.admitted_model(url, b"verified required model"), \
                mock.patch.object(utilities, "is_online",
                                  side_effect=AssertionError("normal runtime must not probe egress")):
            with self.assertRaisesRegex(RuntimeError, "managed model-setup route is not wired yet"):
                utilities.conditional_download(directory, [url])

    def test_unlisted_model_fails_closed_before_network_probe(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(utilities, "is_online",
                                  side_effect=AssertionError("unlisted host probed")):
            with self.assertRaisesRegex(RuntimeError, "size and SHA256"):
                utilities.conditional_download(directory, [
                    "https://model.test/connected.onnx"
                ])
            self.assertFalse((Path(directory) / "connected.onnx").exists())


class OfflineUiContractTests(unittest.TestCase):
    def test_hud_does_not_claim_unmeasured_internet_or_runtime_values(self):
        source = (Path(__file__).resolve().parents[2] / "react-ui" / "src" / "App.jsx").read_text(
            encoding="utf-8")
        self.assertNotIn("Online (0.2 ms latency)", source)
        self.assertIn("Local engine connected", source)
        self.assertIn("Local engine unavailable", source)
        self.assertIn("hudValue", source)

    def test_startup_precheck_does_not_gate_local_models_on_global_internet(self):
        source = (Path(__file__).resolve().parents[1] / "roop" / "core.py").read_text(
            encoding="utf-8")
        self.assertNotIn("elif util.is_online()", source)
        self.assertIn("model_integrity.verify_and_repair(download=False)", source)
        self.assertNotIn("util.conditional_download(", source)


if __name__ == "__main__":
    unittest.main()
