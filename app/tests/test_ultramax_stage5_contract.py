"""Stage 5 config, API, checkpoint, chunk payload, and env-override contract tests."""
from __future__ import annotations

from fractions import Fraction
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from roop import distributed_render, project_io, project_render, render_policy
import project_checkpoint
import roop.globals as roop_globals
from roop.api import enhancer_routes
import settings as settings_mod


EXPECTED_DEFAULTS = {
    "ultramax_texture_detail": 0.42,
    "ultramax_grain_match": 0.30,
    "ultramax_local_color": True,
    "ultramax_eye_protect": 0.65,
}


class TestUltraMaxStage5Contract(unittest.TestCase):
    def test_default_config_yaml_and_settings_backward_compatibility(self):
        cfg_data = yaml.safe_load((APP_DIR / "default_config.yaml").read_text(encoding="utf-8"))
        for key, val in EXPECTED_DEFAULTS.items():
            self.assertEqual(cfg_data[key], val)

        with tempfile.TemporaryDirectory() as tmp:
            old_cfg_path = Path(tmp) / "old_config.yaml"
            old_cfg_path.write_text("swap_model: realswap\nselected_enhancer: UltraMax\n", encoding="utf-8")
            loaded = settings_mod.Settings(str(old_cfg_path))
            for key, val in EXPECTED_DEFAULTS.items():
                self.assertEqual(getattr(loaded, key), val)

            loaded.ultramax_texture_detail = 0.77
            loaded.ultramax_local_color = False
            loaded.save()
            saved = yaml.safe_load(old_cfg_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved["ultramax_texture_detail"], 0.77)
            self.assertAlmostEqual(saved["ultramax_grain_match"], 0.30)
            self.assertIs(saved["ultramax_local_color"], False)
            self.assertAlmostEqual(saved["ultramax_eye_protect"], 0.65)

    def test_globals_honor_env_overrides(self):
        overrides = {
            "ROOP_ULTRAMAX_TEXTURE_DETAIL": "0.88",
            "ROOP_ULTRAMAX_GRAIN_MATCH": "0.12",
            "ROOP_ULTRAMAX_LOCAL_COLOR": "false",
            "ROOP_ULTRAMAX_EYE_PROTECT": "0.91",
        }
        with mock.patch.dict(os.environ, overrides, clear=False):
            reloaded = importlib.reload(roop_globals)
            self.assertAlmostEqual(reloaded.ultramax_texture_detail, 0.88)
            self.assertAlmostEqual(reloaded.ultramax_grain_match, 0.12)
            self.assertIs(reloaded.ultramax_local_color, False)
            self.assertAlmostEqual(reloaded.ultramax_eye_protect, 0.91)
        importlib.reload(roop_globals)

    def test_processor_reads_env_and_runtime_globals(self):
        pytest.importorskip("cv2")
        from roop.processors.Enhance_UltraMax import Enhance_UltraMax

        mgr = Enhance_UltraMax()
        overrides = {
            "ROOP_ULTRAMAX_TEXTURE_DETAIL": "0.88",
            "ROOP_ULTRAMAX_GRAIN_MATCH": "0.12",
            "ROOP_ULTRAMAX_LOCAL_COLOR": "false",
            "ROOP_ULTRAMAX_EYE_PROTECT": "0.91",
        }
        with mock.patch.dict(os.environ, overrides, clear=False):
            ctx_env = mgr._realism_context(target_face=None, input_size=512)
            self.assertIsNotNone(ctx_env)
            self.assertAlmostEqual(ctx_env["texture_detail"], 0.88)
            self.assertAlmostEqual(ctx_env["grain_match"], 0.12)
            self.assertIs(ctx_env["local_color"], False)
            self.assertAlmostEqual(ctx_env["eye_protect"], 0.91)

        clean_env = {k: v for k, v in os.environ.items() if k not in overrides}
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(roop_globals, "ultramax_texture_detail", 0.15),
            mock.patch.object(roop_globals, "ultramax_grain_match", 0.55),
            mock.patch.object(roop_globals, "ultramax_local_color", False),
            mock.patch.object(roop_globals, "ultramax_eye_protect", 0.80),
        ):
            ctx = mgr._realism_context(target_face=None, input_size=512)
            self.assertIsNotNone(ctx)
            self.assertAlmostEqual(ctx["texture_detail"], 0.15)
            self.assertAlmostEqual(ctx["grain_match"], 0.55)
            self.assertIs(ctx["local_color"], False)
            self.assertAlmostEqual(ctx["eye_protect"], 0.80)

    def test_render_policy_and_distributed_chunk_backward_compat(self):
        legacy = {"swap_model": "realswap", "selected_enhancer": "UltraMax"}
        norm = render_policy.ultramax_realism_settings(legacy)
        self.assertEqual(norm, EXPECTED_DEFAULTS)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.png"
            tgt = tmp_path / "tgt.mp4"
            src.write_bytes(b"src")
            tgt.write_bytes(b"tgt")
            project_path = tmp_path / "session.roop"
            doc = {
                "format": project_io.PROJECT_FORMAT,
                "project_version": project_io.PROJECT_VERSION,
                "id": "legacy-doc",
                "name": "legacy-doc",
                "media": {
                    "sources": [{"absolute_path": str(src), "relative_path": src.name}],
                    "target": {"absolute_path": str(tgt), "relative_path": tgt.name},
                },
                "timeline": {"frame_start": 0, "frame_end": 120},
                "settings": dict(legacy),
                "render": {"directory": str(tmp_path), "output_path": str(tmp_path / "out.mp4")},
            }
            chunk = distributed_render.Chunk(
                index=0,
                start_frame=0,
                end_frame=60,
                start_time=Fraction(0),
                end_time=Fraction(2),
            )
            chunk_path = tmp_path / "chunk_0.roop"
            distributed_render._project_for_chunk(
                doc,
                str(project_path),
                str(tgt),
                chunk,
                str(tmp_path / "chunk_0.mp4"),
                str(chunk_path),
            )
            loaded_chunk = project_io.load_project(str(chunk_path))
            for k, v in EXPECTED_DEFAULTS.items():
                self.assertEqual(loaded_chunk["settings"][k], v)

    def test_old_checkpoints_load_with_exact_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(project_checkpoint, "PROJECTS_DIR", str(tmp_path / "projects")):
                old_id = "oldproj01"
                proj_file = Path(project_checkpoint.project_path(old_id))
                proj_file.parent.mkdir(parents=True, exist_ok=True)
                proj_file.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "id": old_id,
                            "name": "Legacy",
                            "state": "PAUSED",
                            "inputs": {"sources": [], "target": {}, "frame_start": 0, "frame_end": 50},
                            "settings": {"payload": {"swap_model": "realswap"}, "fingerprint": "legacy"},
                        }
                    ),
                    encoding="utf-8",
                )

                loaded = project_checkpoint.load(old_id)
                for k, v in EXPECTED_DEFAULTS.items():
                    self.assertEqual(loaded["settings"]["payload"][k], v)

            src = tmp_path / "s.png"
            tgt = tmp_path / "t.mp4"
            src.write_bytes(b"a")
            tgt.write_bytes(b"b")
            roop_file = tmp_path / "legacy.roop"
            roop_file.write_text(
                json.dumps(
                    {
                        "format": project_io.PROJECT_FORMAT,
                        "project_version": project_io.PROJECT_VERSION,
                        "id": "r1",
                        "name": "r1",
                        "media": {
                            "sources": [{"absolute_path": str(src), "relative_path": src.name}],
                            "target": {"absolute_path": str(tgt), "relative_path": tgt.name},
                        },
                        "timeline": {"frame_start": 0, "frame_end": 10},
                        "settings": {"selected_enhancer": "UltraMax"},
                    }
                ),
                encoding="utf-8",
            )
            loaded_roop = project_io.load_project(str(roop_file))
            for k, v in EXPECTED_DEFAULTS.items():
                self.assertEqual(loaded_roop["settings"][k], v)

            ckpt = project_render._checkpoint_from_project(loaded_roop, str(roop_file), cfg=SimpleNamespace())
            for k, v in EXPECTED_DEFAULTS.items():
                self.assertEqual(ckpt["settings"]["payload"][k], v)

    def test_pre_stage5_checkpoint_still_validates(self):
        """A checkpoint fingerprinted before Stage 5 had no ultramax_* keys; load() adds
        them, which must not turn every old checkpoint into 'settings differ'."""
        old_payload = {"swap_model": "realswap", "selected_enhancer": "UltraMax"}
        record = {"settings": {"payload": dict(old_payload),
                               "fingerprint": project_checkpoint.fingerprint(old_payload)}}
        diff = "processing settings differ from the checkpoint"
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(project_checkpoint, "PROJECTS_DIR", tmp):
                Path(project_checkpoint.project_path("old5")).write_text(json.dumps(record), encoding="utf-8")
                loaded = project_checkpoint.load("old5")
        self.assertIn("ultramax_texture_detail", loaded["settings"]["payload"])
        self.assertNotIn(diff, project_checkpoint.validate(loaded, SimpleNamespace(), check_partial=False))
        # The live payload of a Stage 5 client carries the keys at their defaults: same render.
        live = dict(old_payload, **EXPECTED_DEFAULTS)
        self.assertNotIn(diff, project_checkpoint.validate(loaded, SimpleNamespace(), current_payload=live,
                                                           check_partial=False))
        # A realism key moved off its default is a different render and must still be refused.
        moved = dict(live, ultramax_grain_match=0.9)
        self.assertIn(diff, project_checkpoint.validate(loaded, SimpleNamespace(), current_payload=moved,
                                                        check_partial=False))

    def test_enhancer_routes_schema_and_sync(self):
        with (
            mock.patch.object(roop_globals, "ultramax_texture_detail", 0.42),
            mock.patch.object(roop_globals, "ultramax_grain_match", 0.30),
            mock.patch.object(roop_globals, "ultramax_local_color", True),
            mock.patch.object(roop_globals, "ultramax_eye_protect", 0.65),
        ):
            params = enhancer_routes.UltraMaxParameters()
            self.assertAlmostEqual(params.ultramax_texture_detail, 0.42)
            self.assertAlmostEqual(params.ultramax_grain_match, 0.30)
            self.assertIs(params.ultramax_local_color, True)
            self.assertAlmostEqual(params.ultramax_eye_protect, 0.65)

            state = enhancer_routes.UltraMaxRuntimeState()
            updated = state.update_settings(
                enhancer_routes.UltraMaxUpdateParameters(
                    ultramax_texture_detail=0.61,
                    ultramax_local_color=False,
                )
            )
            self.assertAlmostEqual(updated.ultramax_texture_detail, 0.61)
            self.assertIs(updated.ultramax_local_color, False)
            self.assertAlmostEqual(roop_globals.ultramax_texture_detail, 0.61)
            self.assertIs(roop_globals.ultramax_local_color, False)

    def test_api_validation_checkpoint_and_apply_settings(self):
        pytest.importorskip("cv2")
        import api as api_mod

        with (
            mock.patch.object(roop_globals, "ultramax_texture_detail", 0.42),
            mock.patch.object(roop_globals, "ultramax_grain_match", 0.30),
            mock.patch.object(roop_globals, "ultramax_local_color", True),
            mock.patch.object(roop_globals, "ultramax_eye_protect", 0.65),
        ):
            self.assertIsNotNone(api_mod._validate_settings_payload({"ultramax_texture_detail": 1.5}))
            self.assertIsNotNone(api_mod._validate_settings_payload({"ultramax_local_color": "not-bool"}))
            self.assertIsNone(
                api_mod._validate_settings_payload({"ultramax_eye_protect": 0.65, "ultramax_local_color": False})
            )

            with mock.patch.object(roop_globals, "CFG", SimpleNamespace()):
                cp = api_mod._checkpoint_payload({"swap_model": "realswap", "_project_id": "x"})
            for k, v in EXPECTED_DEFAULTS.items():
                self.assertEqual(cp[k], v)
            # A payload without the keys renders at config.yaml's values (_apply_enhancer_settings
            # reads CFG), so the checkpoint must record those, or a resume renders a different look.
            cfg = SimpleNamespace(ultramax_texture_detail=0.1, ultramax_grain_match=0.9,
                                  ultramax_local_color=False, ultramax_eye_protect=0.2)
            with mock.patch.object(roop_globals, "CFG", cfg):
                cp = api_mod._checkpoint_payload({"swap_model": "realswap"})
                api_mod._apply_enhancer_settings({"swap_model": "realswap"})
            for k in EXPECTED_DEFAULTS:
                self.assertEqual(cp[k], getattr(cfg, k))
                self.assertEqual(getattr(roop_globals, k), cp[k])

            api_mod._apply_enhancer_settings(
                {
                    "ultramax_texture_detail": 0.25,
                    "ultramax_grain_match": 0.50,
                    "ultramax_local_color": False,
                    "ultramax_eye_protect": 0.85,
                }
            )
            self.assertAlmostEqual(roop_globals.ultramax_texture_detail, 0.25)
            self.assertAlmostEqual(roop_globals.ultramax_grain_match, 0.50)
            self.assertIs(roop_globals.ultramax_local_color, False)
            self.assertAlmostEqual(roop_globals.ultramax_eye_protect, 0.85)
