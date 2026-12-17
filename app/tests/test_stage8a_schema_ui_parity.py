"""Stage 8A Fullstack Sync: 100% truth parity across config, schema, ProcessOptions, FastAPI,
checkpoints, telemetry, diagnostic overlays, and React default state / presets."""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import preview_diagnostics as pdiag  # noqa: E402
from roop import project_io, render_policy, stage_telemetry as st, terminal_dashboard as td  # noqa: E402
from roop.ProcessOptions import ProcessOptions  # noqa: E402
from settings import Settings  # noqa: E402


EXPECTED_DEFAULT_ON_MATRIX = {
    "use_3dmm_geometry": True,
    "auto_roll_recovery": "auto",
    "profile_silhouette_clamp": True,
    "occlusion_weighted_alignment": True,
    "pre_recognition_overlap_isolation": "auto",
    "pose_gated_far_eye_damping": True,
    "pose_gated_anatomical_restores": True,
    "temporal_trajectory_smooth": True,
    "temporal_flow_mask_lock": True,
    "temporal_hf_detail_carry": True,
    "hdr_cast_shadow_transfer": True,
    "skin_undertone_continuity": True,
    "corneal_catchlight_transfer": True,
    "inner_mouth_dental_preserve": True,
    "expression_micro_wrinkles": True,
    "camera_lens_grain_match": True,
    "hair_strand_matting": "auto",
    "eyeglass_preservation": "auto",
    "multiview_identity_blending": "auto",
}

EXPECTED_OPT_IN_OFF = {
    "ultra_diffusion_refiner": False,
    "debug_overlay_mode": "off",
}

DEAD_LEGACY_TOGGLES = (
    "use_frontalization",
    "frontalization_threshold",
    "use_source_bank",
    "use_3d_recon",
    "stabilize_face",
    "stabilize_method",
    "stabilize_min_cutoff",
    "stabilize_beta",
    "stabilize_enhancer",
    "stabilize_enhancer_strength",
    "stabilize_mask",
    "stabilize_mask_strength",
    "stabilize_landmarks",
    "stabilize_hf_texture",
    "stabilize_hf_texture_weight",
)


def _parse_js_object_primitives(path: Path, anchor: str) -> dict:
    src = path.read_text(encoding="utf-8")
    idx = src.index(anchor)
    start = src.index("{", idx)
    depth, end = 0, start
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    body = src[start + 1 : end]
    out = {}
    for k, v in re.findall(
        r"""([A-Za-z_][A-Za-z0-9_]*)\s*:\s*('[^']*'|"[^"]*"|true|false|-?\d+(?:\.\d+)?)""",
        body,
    ):
        v = v.strip()
        if v in ("true", "false"):
            out[k] = v == "true"
        elif v[0] in ("'", '"'):
            out[k] = v[1:-1]
        else:
            out[k] = float(v) if "." in v else int(v)
    return out


class Stage8ASchemaUiParityTests(unittest.TestCase):
    def test_exact_default_on_matrix_across_all_contracts(self):
        yaml_defaults = yaml.safe_load((Path(APP) / "default_config.yaml").read_text(encoding="utf-8"))
        schema = json.loads((Path(APP) / "settings.schema.json").read_text(encoding="utf-8"))["settings"]
        probe = Settings(os.path.join(APP, "__nonexistent_stage8a__.yaml"))
        opts = ProcessOptions({}, 0.75, 1.0, "all", 0, "", None, 1, 256, False, False)
        react_defaults = _parse_js_object_primitives(
            Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "defaults.js",
            "FACESWAP_DEFAULTS =",
        )
        recipe_store_src = (Path(ROOT) / "react-ui" / "src" / "store" / "recipeStore.ts").read_text(encoding="utf-8")

        expected_all = {
            "active_preset": "cinematic_video",
            **EXPECTED_DEFAULT_ON_MATRIX,
            **EXPECTED_OPT_IN_OFF,
        }
        for key, want in expected_all.items():
            with self.subTest(key=key):
                self.assertIn(key, yaml_defaults, f"{key} missing from default_config.yaml")
                self.assertIn(key, schema, f"{key} missing from settings.schema.json")
                self.assertIn(key, probe.__dict__, f"{key} missing from Settings.__dict__")
                self.assertTrue(hasattr(opts, key), f"{key} missing from ProcessOptions")
                self.assertIn(key, react_defaults, f"{key} missing from FACESWAP_DEFAULTS")
                self.assertIn(f"{key}:", recipe_store_src, f"{key} missing from recipeStore.ts toFlatSettings")

                self.assertEqual(yaml_defaults[key], want, f"default_config.yaml[{key}]")
                self.assertEqual(schema[key]["default"], want, f"settings.schema.json[{key}]")
                self.assertEqual(getattr(probe, key), want, f"Settings.{key}")
                self.assertEqual(getattr(opts, key), want, f"ProcessOptions.{key}")
                self.assertEqual(react_defaults[key], want, f"FACESWAP_DEFAULTS.{key}")

    def test_zero_dead_legacy_toggles_in_active_schemas_or_ui(self):
        yaml_defaults = yaml.safe_load((Path(APP) / "default_config.yaml").read_text(encoding="utf-8"))
        schema = json.loads((Path(APP) / "settings.schema.json").read_text(encoding="utf-8"))["settings"]
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.yaml")
            probe = Settings(cfg_path)
            probe.save()
            saved_keys = set((yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {}).keys())
        opts = ProcessOptions({}, 0.75, 1.0, "all", 0, "", None, 1, 256, False, False)
        react_defaults = _parse_js_object_primitives(
            Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "defaults.js",
            "FACESWAP_DEFAULTS =",
        )
        for key in react_defaults:
            self.assertIn(key, schema, f"FACESWAP_DEFAULTS key '{key}' missing from settings.schema.json")
            self.assertIn(key, probe.__dict__, f"FACESWAP_DEFAULTS key '{key}' missing from Settings")
        ui_files = [
            Path(ROOT) / "react-ui" / "src" / "components" / "FaceSwap.jsx",
            Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "recipes.js",
            Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "temporalModes.js",
            Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "trackerConfig.js",
            Path(ROOT) / "react-ui" / "src" / "store" / "recipeStore.ts",
        ]
        ui_blob = "\n".join(p.read_text(encoding="utf-8") for p in ui_files)

        for dead in DEAD_LEGACY_TOGGLES:
            with self.subTest(dead=dead):
                self.assertNotIn(dead, yaml_defaults, f"dead toggle {dead} in default_config.yaml")
                self.assertNotIn(dead, schema, f"dead toggle {dead} in settings.schema.json")
                self.assertNotIn(dead, probe.__dict__, f"dead toggle {dead} in Settings.__dict__")
                if saved_keys:
                    self.assertNotIn(dead, saved_keys, f"dead toggle {dead} saved by Settings.save()")
                self.assertNotIn(dead, opts.__dict__, f"dead toggle {dead} on ProcessOptions")
                self.assertNotIn(dead, react_defaults, f"dead toggle {dead} in FACESWAP_DEFAULTS")
                self.assertIsNone(re.search(rf"\b{re.escape(dead)}\b", ui_blob), f"dead toggle {dead} in active UI")

        # Broken identity-algebra dials stay quarantined from React UI
        blender_src = (Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "IdentityBlender.jsx").read_text(
            encoding="utf-8"
        )
        self.assertIsNone(re.search(r"key:\s*'(?:age|gender|expression)'", blender_src))

    def test_three_top_level_presets_match_backend_and_frontend(self):
        self.assertEqual(
            list(render_policy.TOP_LEVEL_PRESETS.keys()),
            ["realtime_trt", "cinematic_video", "ultra_photoreal"],
        )
        recipes_src = (Path(ROOT) / "react-ui" / "src" / "components" / "faceswap" / "recipes.js").read_text(
            encoding="utf-8"
        )
        for pid, pdata in render_policy.TOP_LEVEL_PRESETS.items():
            self.assertIn(f"id: '{pid}'", recipes_src)
            self.assertIn(pdata["label"], recipes_src)
            self.assertEqual(pdata["patch"]["active_preset"], pid)

        self.assertFalse(render_policy.TOP_LEVEL_PRESETS["realtime_trt"]["patch"]["ultra_diffusion_refiner"])
        self.assertFalse(render_policy.TOP_LEVEL_PRESETS["cinematic_video"]["patch"]["ultra_diffusion_refiner"])
        self.assertTrue(render_policy.TOP_LEVEL_PRESETS["ultra_photoreal"]["patch"]["ultra_diffusion_refiner"])

    def test_fresh_install_uses_the_cinematic_patch(self):
        yaml_defaults = Path(APP) / "default_config.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / yaml_defaults.name).write_bytes(yaml_defaults.read_bytes())
            fresh = Settings(str(Path(tmp) / "config.yaml"))
        patch = render_policy.TOP_LEVEL_PRESETS["cinematic_video"]["patch"]
        self.assertEqual({key: getattr(fresh, key) for key in patch}, patch)

    def test_project_io_migrates_legacy_project_json_cleanly(self):
        legacy_doc = {
            "format": project_io.PROJECT_FORMAT,
            "project_version": project_io.PROJECT_VERSION,
            "id": "legacy-8a",
            "name": "Legacy Project",
            "settings": {
                "use_frontalization": True,
                "frontalization_threshold": 20,
                "use_source_bank": True,
                "use_3d_recon": True,
                "stabilize_face": True,
                "stabilize_method": "one_euro",
                "stabilize_enhancer_strength": 0.6,
                "blend_ratio": 0.9,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy.roop")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(legacy_doc, fh)
            loaded = project_io.load_project(path)
        migrated = loaded["settings"]
        for dead in DEAD_LEGACY_TOGGLES:
            self.assertNotIn(dead, migrated)
        for key, want in EXPECTED_DEFAULT_ON_MATRIX.items():
            self.assertEqual(migrated[key], want, key)
        self.assertEqual(migrated["ultra_diffusion_refiner"], False)
        self.assertEqual(migrated["debug_overlay_mode"], "off")
        self.assertEqual(migrated["blend_ratio"], 0.9)

    def test_preview_diagnostics_supports_all_five_overlay_modes(self):
        class _Bundle:
            boundary = np.ones((256, 256), np.float32)
            xseg = np.full((256, 256), 0.7, np.float32)
            semantic = np.full((256, 256), 0.8, np.float32)
            final_alpha = np.ones((256, 256), np.float32)

        class _Geo:
            silhouette_mask = np.pad(np.ones((40, 40), np.uint8), 28)
            self_occlusion_mask = np.full((96, 96), 0.6, np.float32)

        class _Face(dict):
            bbox = [20.0, 20.0, 140.0, 140.0]
            kps = [[50.0, 60.0], [110.0, 60.0], [80.0, 90.0], [60.0, 115.0], [100.0, 115.0]]
            embedding = np.ones(4, np.float32)

        sink = pdiag.DiagnosticSink(mode="silhouette")
        sink.record(
            source_index=0,
            target_face=_Face(),
            source_embedding=np.ones(4, np.float32),
            matrix=np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64),
            bundle=_Bundle(),
            geometry=_Geo(),
            hair_alpha=(np.full((64, 64), 0.4, np.float32), (10, 10, 120, 80)),
            crop_shape=(256, 256),
            flow_disocclusion=np.full((256, 256), 0.5, np.float32),
            overlap_mask=np.ones((256, 256), np.float32),
        )
        self.assertIsNone(pdiag.overlay_rgba(sink, (128, 128), mode="off"))
        for mode in (
            "silhouette",
            "self_occlusion",
            "hair_matte",
            "flow_disocclusion",
            "overlap_ownership",
        ):
            rgba = pdiag.overlay_rgba(sink, (128, 128), mode=mode)
            self.assertIsNotNone(rgba, f"overlay_rgba returned None for mode={mode}")
            self.assertEqual(rgba.shape, (128, 128, 4))
            self.assertTrue(np.any(rgba[..., 3] > 0), f"empty alpha channel for mode={mode}")

    def test_stage_telemetry_and_dashboard_report_stage1_to_3_flow(self):
        st.reset()
        td.reset()
        self.addCleanup(st.reset)
        self.addCleanup(td.reset)
        with mock.patch.object(st._vram, "_probe", lambda: (7.5, 8.2, 12.0)), \
             mock.patch.object(st._vram, "start", lambda: None), \
             mock.patch.dict(os.environ, {"ROOP_DASHBOARD": "log"}):
            mgr = td.TerminalProgressManager()
            mgr.TICK_S = 3600.0
            with mock.patch("builtins.print"):
                mgr.begin_job({"job_id": "s8a", "mode": "video"}, None)
                st.begin_run(100)
                st.enter(st.STAGE_3_MAIN_SWAP, 100)
                st.record_op("swap", 0.02)
                st.retire(2)
                mgr._tick()
                snap = mgr.snapshot()
                st_snap = st.snapshot()
                rendered = "\n".join(td.render_telemetry_lines(snap, color=False))
                mgr.end_job(ok=True)
        self.assertIn("3DMM + Zero-Phase Prepass", st_snap["pipeline_flow"])
        self.assertIn("TRT Render + Matting + HDR", st_snap["pipeline_flow"])
        self.assertIn("vram", st_snap)
        self.assertIn("3DMM + Zero-Phase Prepass", rendered)
        self.assertIn("TRT Render + Matting + HDR", rendered)
        self.assertIn("VRAM", rendered)


if __name__ == "__main__":
    unittest.main()
