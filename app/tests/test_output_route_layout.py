"""Keep API output routes behind one explicit router boundary."""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
API = APP / "api.py"
OUTPUT = APP / "routes_output.py"


def _paths(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if (isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and isinstance(decorator.func.value, ast.Name)
                    and decorator.func.value.id == "router"
                    and decorator.args
                    and isinstance(decorator.args[0], ast.Constant)):
                verb = decorator.func.attr.upper()
                if verb == "API_ROUTE":
                    # @router.api_route(path, methods=[...]) -- one entry per
                    # method, so a GET+HEAD media route reads as its verbs.
                    methods = []
                    for kw in decorator.keywords:
                        if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            methods = [m.value for m in kw.value.elts if isinstance(m, ast.Constant)]
                    for m in methods:
                        result.add((str(m).upper(), decorator.args[0].value))
                    continue
                result.add((verb, decorator.args[0].value))
    return result


class OutputRouteBoundaryTest(unittest.TestCase):
    def test_output_handlers_are_owned_by_the_output_router(self):
        paths = _paths(OUTPUT)
        media = {"/api/file", "/outputs/{filename:path}",
                 "/api/media/{filename:path}", "/static/outputs/{filename:path}",
                 # The original target of the latest output (compare view).
                 "/api/output/source"}
        expected = {
            ("GET", "/api/output"),
            ("POST", "/api/output/delete"),
            ("POST", "/api/reveal"),
        }
        # Every media path answers HEAD as well as GET (a <video> probes with
        # HEAD before it ranges the body).
        for path in media:
            expected.add(("GET", path))
            expected.add(("HEAD", path))
        self.assertEqual(expected, paths)

    def test_api_registers_one_router_and_keeps_import_compatibility_only(self):
        source = API.read_text(encoding="utf-8")
        self.assertIn("app.include_router(_routes_output.router)", source)
        self.assertIn("list_output = _routes_output.list_output", source)
        self.assertNotIn('@app.get("/api/output")', source)
        self.assertNotIn('@app.get("/api/file")', source)
        self.assertNotIn('@app.post("/api/output/delete")', source)
        self.assertNotIn('@app.post("/api/reveal")', source)

    def test_unverified_output_is_not_streamed_and_signed_status_is_visible(self):
        import roop.globals as roop_globals
        import routes_output

        class Request:
            method = "GET"
            headers = {}

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "render.png"
            media.write_bytes(b"output")
            with patch.object(roop_globals, "output_path", tmp), patch.object(
                    routes_output, "verify_output_provenance",
                    return_value={"status": "CONTENT_MISMATCH", "reason": "changed"}):
                rejected = routes_output.get_output_file("render.png", Request())
            self.assertEqual(rejected.status_code, 409)
            self.assertEqual(rejected.body and json.loads(rejected.body)["provenance_status"],
                             "CONTENT_MISMATCH")

            with patch.object(roop_globals, "output_path", tmp), patch.object(
                    routes_output, "verify_output_provenance",
                    return_value={"status": "VERIFIED_TRUSTED_KEY_AND_CONTENT", "reason": "ok"}):
                accepted = routes_output.get_output_file("render.png", Request())
            self.assertEqual(accepted.status_code, 200)
            self.assertEqual(accepted.headers["X-Roop-Provenance"], "VERIFIED_TRUSTED_KEY_AND_CONTENT")

    def test_absolute_api_file_path_inside_output_uses_provenance_gate(self):
        import roop.globals as roop_globals
        import routes_output

        class Request:
            method = "GET"
            headers = {}

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "render.png"
            media.write_bytes(b"output")
            with patch.object(roop_globals, "output_path", tmp), patch.object(
                    routes_output, "verify_output_provenance",
                    return_value={"status": "CONTENT_MISMATCH", "reason": "changed"}) as verify:
                response = routes_output.get_file(str(media), Request())
            self.assertEqual(response.status_code, 409)
            verify.assert_called_once_with(os.path.normcase(str(media)))

    def test_output_list_does_not_call_untrusted_self_signed_media_publishable(self):
        import roop.globals as roop_globals
        import routes_output

        with tempfile.TemporaryDirectory() as tmp:
            trusted = Path(tmp) / "trusted.png"
            untrusted = Path(tmp) / "untrusted.png"
            trusted.write_bytes(b"trusted")
            untrusted.write_bytes(b"untrusted")

            def verify(path):
                if Path(path).name == "trusted.png":
                    return {"status": "VERIFIED_TRUSTED_KEY_AND_CONTENT"}
                return {"status": "VERIFIED_UNTRUSTED_KEY_CONTENT"}

            with patch.object(roop_globals, "output_path", tmp), patch.object(
                    routes_output, "verify_output_provenance", side_effect=verify):
                rows = {row["name"]: row for row in routes_output.list_output()["files"]}
            self.assertTrue(rows["trusted.png"]["publishable"])
            self.assertTrue(rows["untrusted.png"]["content_verified"])
            self.assertFalse(rows["untrusted.png"]["publishable"])

    def test_provenance_is_rechecked_after_same_size_media_change(self):
        import roop.globals as roop_globals
        from roop import provenance_v2
        import routes_output

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "render.png"
            original = b"\x89PNG\r\n\x1a\nsigned"
            media.write_bytes(original)
            key_path = Path(tmp) / "private.key"
            private = provenance_v2.load_or_create_local_key(key_path)
            public = provenance_v2.public_key_bytes(private)
            key_id = provenance_v2.key_id_for_public_key(public)
            receipt = provenance_v2.build_receipt(str(media), key_id, private,
                                                  "test", "AI-generated")
            provenance_v2.write_receipt(receipt, str(media) + ".provenance.json")
            original_stat = media.stat()
            with patch.object(roop_globals, "output_path", tmp), patch.object(
                    provenance_v2, "local_signing_key_path", return_value=key_path):
                first = routes_output.verify_output_provenance(str(media))
                media.write_bytes(b"\x89PNG\r\n\x1a\nchange")
                os.utime(media, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
                second = routes_output.verify_output_provenance(str(media))
            self.assertEqual(first["status"], "VERIFIED_TRUSTED_KEY_AND_CONTENT")
            self.assertEqual(second["status"], "CONTENT_MISMATCH")

    def test_stale_receipt_recovers_only_from_verified_prepared_job_ledger(self):
        import roop.globals as roop_globals
        from roop import provenance_v2
        import routes_output

        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "one.png", Path(tmp) / "two.png"
            png = b"\x89PNG\r\n\x1a\nfinal"
            first.write_bytes(png + b"old")
            second.write_bytes(png + b"old2")
            key_path = Path(tmp) / "private.key"
            with patch.object(provenance_v2, "local_signing_key_path", return_value=key_path):
                provenance_v2.prepare_local_transaction(
                    [str(first), str(second)], disclosure="AI-generated", generator_version="interrupted-old")
                provenance_v2.publish_local_receipt(first, disclosure="AI-generated", generator_version="old")
                provenance_v2.publish_local_receipt(second, disclosure="AI-generated", generator_version="old")
                first.write_bytes(png)
                second.write_bytes(png + b"2")
                prepared = provenance_v2.prepare_local_transaction(
                    [str(first), str(second)], disclosure="AI-generated", generator_version="test")
                with patch.object(roop_globals, "output_path", tmp):
                    result = routes_output.verify_output_provenance(str(first))
                    with patch.object(routes_output.safe_paths, "confine", return_value=os.path.normcase(tmp)):
                        delete_ledger = routes_output.delete_output({"name": Path(prepared["ledger_path"]).name})
            self.assertEqual(result["status"], "VERIFIED_TRUSTED_KEY_AND_CONTENT")
            self.assertTrue(Path(str(first) + ".provenance.json").is_file())
            self.assertTrue(Path(str(second) + ".provenance.json").is_file())
            self.assertEqual(delete_ledger.status_code, 404)
            ledger = provenance_v2.verify_transaction_ledger(prepared["ledger_path"])
            self.assertEqual(ledger["record"]["state"], "COMMITTED")

    def test_an_old_v1_receipt_gives_way_to_the_signed_job_record_and_to_nothing_else(self):
        import roop.globals as roop_globals
        from roop import provenance_v2
        import routes_output

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "one.png"
            media.write_bytes(b"\x89PNG\r\n\x1a\nfinal")
            receipt = Path(str(media) + ".provenance.json")
            with patch.object(provenance_v2, "local_signing_key_path", return_value=Path(tmp) / "private.key"), \
                    patch.object(roop_globals, "output_path", tmp):
                receipt.write_text('{"schema":"roop.provenance.v1"}', encoding="utf-8")
                self.assertEqual(routes_output.verify_output_provenance(str(media))["status"], "LEGACY_METADATA_ONLY")
                provenance_v2.prepare_local_transaction([str(media)], disclosure="AI-generated", generator_version="t")
                receipt.write_text('{"schema":"roop.provenance.v1"}', encoding="utf-8")
                self.assertEqual(routes_output.verify_output_provenance(str(media))["status"],
                                 "VERIFIED_TRUSTED_KEY_AND_CONTENT")
                receipt.write_text('{"schema":"roop.provenance.v1"}', encoding="utf-8")
                media.write_bytes(media.read_bytes() + b"x")
                self.assertNotIn("VERIFIED", routes_output.verify_output_provenance(str(media))["status"])
            self.assertIn("provenance.v1", receipt.read_text(encoding="utf-8"), "a refused recovery replaces nothing")

    def test_legacy_receipt_is_explicit_and_sidecar_is_removed_with_output(self):
        import roop.globals as roop_globals
        import routes_output

        class Request:
            method = "HEAD"
            headers = {}

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "legacy.png"
            sidecar = Path(str(media) + ".provenance.json")
            media.write_bytes(b"legacy")
            sidecar.write_text('{"schema":"roop.provenance.v1"}', encoding="utf-8")
            with patch.object(roop_globals, "output_path", tmp), patch.object(
                    routes_output.safe_paths, "confine_file",
                    side_effect=lambda path, roots=None: os.path.normcase(path)), patch.object(
                    routes_output.safe_paths, "confine", return_value=os.path.normcase(tmp)), patch.object(
                    routes_output, "verify_output_provenance",
                    return_value={"status": "LEGACY_METADATA_ONLY", "reason": "v1"}):
                response = routes_output.get_output_file("legacy.png", Request())
                deleted = routes_output.delete_output({"name": media.name})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["X-Roop-Provenance"], "LEGACY_METADATA_ONLY")
            self.assertEqual(deleted["status"], "success")
            self.assertFalse(media.exists())
            self.assertFalse(sidecar.exists())

    def test_api_commits_receipts_after_postpasses_before_project_completion(self):
        api_tree = ast.parse(API.read_text(encoding="utf-8"))
        run_swap = next(node for node in api_tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_run_swap")
        calls = [node for node in ast.walk(run_swap) if isinstance(node, ast.Call)]
        batch = next(node for node in calls if isinstance(node.func, ast.Name)
                     and node.func.id == "batch_process_regular")
        defer = next((kw.value for kw in batch.keywords if kw.arg == "defer_provenance"), None)
        self.assertIsInstance(defer, ast.Constant)
        self.assertIs(defer.value, True)
        postpass_lines = [node.lineno for node in calls if isinstance(node.func, ast.Name)
                          and node.func.id in {"_run_post_swap_upscale", "_run_post_swap_interp"}]
        commit_line = next(node.lineno for node in calls if isinstance(node.func, ast.Name)
                           and node.func.id == "_commit_output_provenance")
        completion_line = next(node.lineno for node in calls if isinstance(node.func, ast.Attribute)
                               and node.func.attr == "update_checkpoint"
                               and any(kw.arg == "state" and isinstance(kw.value, ast.Constant)
                                       and kw.value.value == "COMPLETED" for kw in node.keywords))
        self.assertTrue(postpass_lines)
        self.assertLess(max(postpass_lines), commit_line)
        self.assertLess(commit_line, completion_line)

    def test_failed_receipt_verification_raises_before_job_can_return_success(self):
        import api
        from roop import provenance
        from roop import provenance_v2
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "render.png"
            Image.new("RGB", (4, 4)).save(media)
            with patch.object(provenance, "is_provenance_enabled", return_value=True), patch.object(
                    provenance, "get_provenance_disclosure", return_value="AI-generated"), patch.object(
                    provenance_v2, "publish_local_transaction",
                    return_value=[{"status": "CONTENT_MISMATCH"}]):
                with self.assertRaisesRegex(RuntimeError, "Final output provenance verification failed"):
                    api._commit_output_provenance([str(media)], {"swap_model": "test"})


if __name__ == "__main__":
    unittest.main()
