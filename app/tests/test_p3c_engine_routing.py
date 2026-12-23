"""P3C: a requested swap engine runs as itself or is refused, and a refusal costs the user nothing.

L0/L1 only: no model file, GPU or network. The networks are stand-ins.
"""
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import roop.globals as g                                          # noqa: E402
import roop.processors.FaceSwapInsightFace as swapper_module      # noqa: E402
from roop import artifact_registry, engine_inventory              # noqa: E402


class RefusedEngineKeepsResults(unittest.TestCase):
    """The real `_run_swap` and `batch_process_regular`, with "clear output folder" on (the default)."""

    def _render(self, load_error=None, stop=False):
        import api
        from roop import core
        from settings import Settings

        seen = {}
        request = {"swap_mode": "all", "source_index": 0, "source_index_mapping": [], "selection_state": {},
                   "processing_selection": {}}
        record = {"id": "p3c-test", "state": "PROCESSING", "inputs": {"frame_start": 0, "frame_end": 1},
                  "checkpoint": {"segments": []}}
        before, progress, stopped = dict(vars(g)), dict(api._progress), api._stop_requested["flag"]
        project = api._active_project_id

        def load_engines(*_args):
            if stop:
                api._stop_requested["flag"] = True
            if load_error:
                raise load_error

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            earlier = os.path.join(folder, "earlier_result.mp4")
            with open(earlier, "wb") as fh:
                fh.write(b"the user's last render")
            g.CFG = Settings(os.path.join(tempfile.gettempdir(), "p3c-no-such-config.yaml"))
            self.assertTrue(g.CFG.clear_output, "the default this test is about")

            def render(*_args, **_kwargs):
                seen["kept_at_render_start"] = os.path.exists(earlier)
                with open(os.path.join(folder, "new_result.mp4"), "wb") as fh:
                    fh.write(b"this render")

            for patcher in (
                mock.patch.object(api, "_terms_refusal", return_value=None),
                mock.patch.object(api, "_authorize_project_consent", return_value=(True, "ok")),
                mock.patch.object(api._project_checkpoint, "finalize_inputs", return_value=[]),
                mock.patch.object(api._project_checkpoint, "load", return_value=record),
                mock.patch.object(api._project_checkpoint, "update_state", return_value={}),
                mock.patch.object(api._project_checkpoint, "update_runtime", return_value=None),
                mock.patch.object(api._project_checkpoint, "bind_plan", return_value=("", [])),
                mock.patch.object(api, "_set_processing_project_state"),
                mock.patch.object(api, "_target_index_for_ref", return_value=(0, "m1")),
                mock.patch.object(api, "_activate_target_media"),
                mock.patch.object(api, "_update_mask_offsets_from_payload"),
                mock.patch.object(api._routes_identity, "apply_identity_blend_from_payload"),
                mock.patch.object(api, "_log_normalized_selection"),
                mock.patch.object(api, "_record_run_history"),
                mock.patch.object(api, "_record_last_output"),
                mock.patch.object(api, "_commit_output_provenance"),
                mock.patch("ui.main.prepare_environment"),
                mock.patch("roop.crash_autopsy.generate_crash_report"),       # would write to logs/
                mock.patch.object(core, "release_resources"),
                mock.patch.object(core, "limit_resources"),
                mock.patch.object(core, "check_render_gpu_headroom", return_value=None),
                mock.patch.object(core, "process_mgr", mock.Mock(initialize=mock.Mock(side_effect=load_engines))),
                mock.patch.object(core, "batch_process", side_effect=render),
            ):
                stack.enter_context(patcher)
            try:
                api._run_swap({"_project_id": "p3c-test", "consent_attested": True, "swap_model": "realswap",
                               "enhancer": "None", "upscale_after_swap": False, "interp_after_swap": "off",
                               "normalized_request": request}, output_directory=folder)
                seen["error"] = str(api._progress.get("error") or "")
                seen["kept"] = os.path.exists(earlier)
            finally:
                for name in [n for n in vars(g) if n not in before]:
                    delattr(g, name)
                for name, value in before.items():
                    setattr(g, name, value)
                api._progress.clear()
                api._progress.update(progress)
                api._stop_requested["flag"] = stopped
                api._active_project_id = project
        return seen

    def test_an_engine_that_cannot_load_leaves_earlier_results(self):
        seen = self._render(RuntimeError("Model 'hififace_unofficial_256.onnx' is not available locally"))
        self.assertIn("hififace_unofficial_256.onnx", seen["error"])
        self.assertNotIn("kept_at_render_start", seen, "nothing may render in its place")
        self.assertTrue(seen["kept"])

    def test_a_stop_while_engines_load_leaves_earlier_results(self):
        seen = self._render(stop=True)
        self.assertNotIn("kept_at_render_start", seen)
        self.assertTrue(seen["kept"])

    def test_a_render_that_starts_still_clears_the_folder_first(self):
        seen = self._render()
        self.assertEqual(seen["error"], "")
        self.assertIs(seen["kept_at_render_start"], False)


class RealSwapNeedsBothNetworks(unittest.TestCase):
    def test_a_retry_never_runs_on_the_first_network_alone(self):
        from roop import predictor, session_pool, strict_session

        class Session:
            def get_providers(self):
                return ["CPUExecutionProvider"]

            def get_inputs(self):
                return [types.SimpleNamespace(name="target", shape=[1, 3, 256, 256], type="tensor(float)"),
                        types.SimpleNamespace(name="source", shape=[1, 512], type="tensor(float)")]

            get_outputs = get_inputs

        def models(_folder, urls, **_kwargs):
            if any("hififace" in url for url in urls):
                raise RuntimeError("hififace is not available")

        swap = swapper_module.FaceSwapInsightFace
        with ExitStack() as stack:
            for patcher in (
                mock.patch.object(g, "execution_providers", ["CPUExecutionProvider"]),
                mock.patch.object(swapper_module, "conditional_download", models),
                mock.patch.object(swapper_module, "_freeze_convtranspose_reshape", return_value=False),
                mock.patch.object(swapper_module, "_BATCH_SWAP", False),
                mock.patch.object(swapper_module.baseline_probe, "log_session"),
                mock.patch.object(swap, "_parse_swap_model", return_value=(None, None)),
                mock.patch.object(swap, "_canary_gate"),
                mock.patch.object(swap, "_load_quantized"),
                mock.patch.object(swap, "_graph_emits_mask", return_value=False),
                mock.patch.object(strict_session, "create_strictly_accelerated_session", lambda *a, **k: Session()),
                mock.patch.object(predictor, "verify_and_warmup"),
                mock.patch.object(session_pool, "pooling_enabled", return_value=False),
            ):
                stack.enter_context(patcher)
            engine = swap()
            engine.Initialize({"devicename": "cpu", "swap_model": "hyperswap"})
            self.assertEqual(engine.loaded_model_key, "hyperswap")
            for _attempt in range(2):
                with self.assertRaisesRegex(RuntimeError, "hififace"):
                    engine.Initialize({"devicename": "cpu", "swap_model": "realswap"})
                self.assertIsNone(engine.loaded_model_key)
                self.assertIsNone(engine.model_swap_insightface)
                self.assertIsNone(engine.secondary)
            engine.Initialize({"devicename": "cpu", "swap_model": "hyperswap"})
            self.assertEqual(engine.loaded_model_key, "hyperswap")


class Inventory(unittest.TestCase):
    TABLE = {"one": {"file": "one.onnx"},
             "pair": {"file": "one.onnx", "secondary": "second"},
             "second": {"file": "second.onnx", "converter_file": "convert.onnx"}}

    def _engines(self, on_disk, approved, records=()):
        with tempfile.TemporaryDirectory() as folder:
            for name, data in on_disk.items():
                with open(os.path.join(folder, name), "wb") as fh:
                    fh.write(data)
            rights = os.path.join(folder, "rights.json")
            with open(rights, "w", encoding="utf-8") as fh:
                json.dump({"schema": "roop.owner_local_rights.v1", "approved_by": "owner",
                           "scope": "local_machine_only_not_for_release",
                           "artifacts": [{"path": f"app/models/{n}", "size": len(d),
                                          "sha256": hashlib.sha256(d).hexdigest()} for n, d in approved.items()]}, fh)
            logged = set(artifact_registry._owner_local_logged)
            with mock.patch.dict(os.environ, {artifact_registry.OWNER_LOCAL_ENV: rights}), \
                    mock.patch.object(engine_inventory, "_MODELS_DIR", folder):
                engines = {e["name"]: e for e in engine_inventory.swap_engines(self.TABLE)}
            self.assertEqual(artifact_registry._owner_local_logged, logged, "looking is not using")
        return engines

    def test_an_engine_is_ready_only_with_every_file_of_both_networks(self):
        every = {"one.onnx": b"1", "second.onnx": b"22", "convert.onnx": b"333"}
        self.assertEqual({e["state"] for e in self._engines(every, every).values()}, {"ready"})
        engines = self._engines({"one.onnx": b"1", "second.onnx": b"22"}, every)
        self.assertEqual([engines[n]["state"] for n in ("one", "pair", "second")],
                         ["ready", "unavailable", "unavailable"])
        self.assertEqual(engines["pair"]["reason"], "convert.onnx: not installed")

    def test_unapproved_or_wrong_sized_files_are_not_ready(self):
        self.assertEqual(self._engines({"one.onnx": b"1"}, {})["one"]["reason"], "one.onnx: rights not approved")
        self.assertEqual(self._engines({"one.onnx": b"12"}, {"one.onnx": b"1"})["one"]["reason"],
                         "one.onnx: wrong file size")

    def test_the_route_reports_every_offered_engine_and_no_active_optional_one(self):
        import api
        document = api.app.url_path_for("engine_inventory")
        self.assertEqual(document, "/api/models/engines")
        from routes_models import engine_inventory as route
        document = json.loads(json.dumps(route()))
        self.assertEqual([e["name"] for e in document["swap_engines"]], list(swapper_module.SWAP_MODELS))
        self.assertEqual({e["state"] for e in document["optional_engines"]}, {"unavailable"})
        self.assertIs(document["geometry_bridge"]["active"], False)

    def test_a_broken_rights_registry_approves_nothing(self):
        with mock.patch.object(artifact_registry, "load_registry",
                               side_effect=artifact_registry.RegistryError("corrupt")):
            self.assertEqual(self._engines({"one.onnx": b"1"}, {})["one"]["state"], "unavailable")


class BenchmarkNeverTimesAnotherEngine(unittest.TestCase):
    def test_an_unknown_engine_is_a_warning(self):
        from roop import bench
        with mock.patch.object(g, "CFG", types.SimpleNamespace(swap_model="no_such_engine"), create=True), \
                mock.patch.object(bench, "_exists", side_effect=lambda name: name):
            result = bench.build_catalogue()
        stages, warnings = result[0], result[1]
        self.assertFalse([s for s in stages if s.key == "swap"])
        self.assertIn("swap model missing: no_such_engine", warnings)


if __name__ == "__main__":
    unittest.main()
