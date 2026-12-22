"""P5E: what can run is told before a render, for every model family, and only from what is on disk.

L0/L1 only: no model file, GPU or network."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import roop.globals as g                                          # noqa: E402
import routes_output                                              # noqa: E402
from roop import artifact_registry, engine_inventory as inv       # noqa: E402
from roop import model_integrity as mi                            # noqa: E402


class Families(unittest.TestCase):
    def test_every_model_the_ui_offers_has_an_entry(self):
        import api
        meta = api.get_meta()
        lists = {"selected_enhancer": "enhancers", "mask_engine": "mask_engines", "detector_engine": "detector_engines",
                 "recognizer": "recognizers", "lipsync_model": "lipsync_models", "sam2_model_size": "sam2_model_sizes"}
        families = inv.families()
        for setting, key in lists.items():
            self.assertEqual({e["name"] for e in families[setting]}, set(meta[key]), setting)
        self.assertEqual({e["name"] for e in inv.swap_engines()} & set(meta["swap_models"]),
                         {m for m in meta["swap_models"] if not m.startswith("dfm:")})

    def test_the_files_agree_with_the_ones_the_benchmark_opens(self):
        from roop import bench
        opened = []
        with mock.patch.object(bench, "_exists", side_effect=lambda rel: opened.append(rel.replace(os.sep, "/"))), \
                mock.patch.dict(os.environ, {"ROOP_GPENR_SIZE": "512"}):
            for name, files in inv.CHOICES["selected_enhancer"].items():
                opened.clear()
                bench._enhancer_model(name)
                if opened:
                    self.assertEqual(set(opened) - set(files), set(), name)

    def test_a_choice_that_cannot_work_is_not_ready(self):
        entry = {e["name"]: e for rows in inv.families().values() for e in rows}
        self.assertEqual(entry["Clip2Seg"]["state"], "unavailable")
        # Without the 106-point landmarks DMDNet returns every face unrestored.
        self.assertIn("buffalo_l/2d106det.onnx", inv.CHOICES["selected_enhancer"]["DMDNet"])

    def test_only_a_file_that_is_there_and_approved_is_ready(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(inv, "_MODELS_DIR", folder), \
                mock.patch.object(artifact_registry, "_owner_local_entries", return_value={}), \
                mock.patch.object(artifact_registry, "is_admitted_path", return_value=False):
            entry = lambda: next(e for e in inv.families()["mask_engine"] if e["name"] == "DFL XSeg")  # noqa: E731
            self.assertEqual((entry()["state"], entry()["reason"]), ("unavailable", "xseg.onnx: not installed"))
            with open(os.path.join(folder, "xseg.onnx"), "wb") as fh:
                fh.write(b"x")
            self.assertEqual((entry()["state"], entry()["reason"]), ("unavailable", "xseg.onnx: rights not approved"))
            self.assertEqual({e["state"] for e in inv.families()["lipsync_model"]}, {"unknown"})

    def test_blocked_choices_names_only_what_is_selected_and_cannot_run(self):
        rows = [{"name": "A", "state": "unavailable", "reason": "a.onnx: not installed", "files": []},
                {"name": "B", "state": "ready", "reason": "", "files": []},
                {"name": "C", "state": "unknown", "reason": "?", "files": []}]
        with mock.patch.object(inv, "swap_engines", return_value=rows), \
                mock.patch.object(inv, "families", return_value={"mask_engine": rows}):
            got = inv.blocked_choices({"swap_model": "B", "mask_engine": "C", "mask_engine_2": "A"})
            self.assertEqual(got, [{"setting": "mask_engine_2", "name": "A", "reason": "a.onnx: not installed"}])
            self.assertEqual(inv.blocked_choices({"swap_model": "dfm:mine"}), [])


class OwnerApprovedIntegrity(unittest.TestCase):
    def _check(self, sha):
        import hashlib
        data = b"weights"
        status = mi.IntegrityStatus()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.onnx")
            with open(path, "wb") as fh:
                fh.write(data)
            entry = mi.ModelEntry(file="m.onnx", family="f", required=True, size=len(data), urls=("https://example.invalid/m",),
                                  sha256=sha or hashlib.sha256(data).hexdigest())
            with mock.patch.object(mi, "_strict_free_admitted", return_value=True), \
                    mock.patch.object(artifact_registry, "is_admitted_path", return_value=False):
                report = mi.verify_and_repair(folder, [entry], download=True, status=status, log=lambda _: None,
                                              opener=lambda *a, **k: self.fail("an owner-approved file is never downloaded"))
        return report, status.snapshot()

    def test_usable_here_but_never_called_free(self):
        report, snap = self._check(None)
        self.assertEqual(report["results"], {"m.onnx": "ok"})
        row = snap["files"][0]
        self.assertEqual((row["status"], row["admission_status"], row["usable"]), ("ok", "owner_local", True))
        self.assertFalse(snap["strict_free_ready"])
        self.assertIn("approved by the owner for this PC only", snap["message"])

    def test_changed_bytes_are_corrupt_and_not_replaced(self):
        report, snap = self._check("0" * 64)
        self.assertEqual(report["results"], {"m.onnx": "corrupt"})
        self.assertFalse(snap["files"][0]["usable"])


class Signing(unittest.TestCase):
    def test_a_render_that_could_not_be_signed_is_refused_before_it_starts(self):
        import api
        with mock.patch.object(routes_output, "publication_blocker", return_value="the package is missing"), \
                mock.patch.dict(api._progress, {"processing": False}), \
                mock.patch.object(api, "_terms_refusal", return_value=None), \
                mock.patch("roop.core.batch_process_regular") as render:
            for refused in (api._admit_swap({}), api._run_swap({}), api._start_existing_project("p", {})):
                self.assertEqual(refused.status_code, 409)
                self.assertIn("the package is missing", json.loads(refused.body)["message"])
            render.assert_not_called()
            self.assertIn("the package is missing", api._progress["error"])
            self.assertEqual(api.provenance_receipt(), {"status": "unavailable", "reason": "the package is missing"})

    def test_the_reason_names_the_cause(self):
        with mock.patch("roop.provenance.is_provenance_enabled", return_value=False):
            self.assertIn("turned off", routes_output.publication_blocker())
        with mock.patch("roop.provenance.is_provenance_enabled", return_value=True), \
                mock.patch.dict(sys.modules, {"rfc8785": None}):
            sys.modules.pop("roop.provenance_v2", None)
            import roop
            roop.__dict__.pop("provenance_v2", None)
            self.assertIn("rfc8785", routes_output.publication_blocker())

    def test_the_pre_flight_says_both(self):
        import api
        blocked = [{"setting": "swap_model", "name": "realswap", "reason": "x.onnx: not installed"}]
        with mock.patch.object(routes_output, "publication_blocker", return_value="no signer"), \
                mock.patch.object(inv, "blocked_choices", return_value=blocked):
            body = api.render_preflight({})
        text = {w["check"]: w["message"] for w in body["warnings"]}
        self.assertIn("no signer", text["signing"])
        self.assertIn("realswap cannot run on this PC (x.onnx: not installed)", text["model"])
        self.assertFalse(body["checks"]["models"]["ok"])


if __name__ == "__main__":
    unittest.main()
