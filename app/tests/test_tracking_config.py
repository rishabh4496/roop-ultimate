"""The tracking settings (stage 5): defaults, what the render reads, and the switches between them."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import settings  # noqa: E402
from roop import hard_spans, tracking_config as tc, track_lock  # noqa: E402

CLEAN = {k: v for k, v in os.environ.items() if k not in tc.ENV.values()}
ON = tc.Tracking(True, "adaptive_fast", True, True, True, "tiny", True, True, True, True, 6.0)


class TrackingSettings(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, CLEAN, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_a_config_without_them_turns_everything_on(self):
        fresh = settings.Settings(str(APP / "no_such_config.yaml"))
        self.assertEqual({k: getattr(fresh, k) for k in tc.DEFAULTS}, tc.DEFAULTS)
        self.assertEqual(tc.current(), ON)
        settings.apply_env(vars(fresh), os.environ)
        self.assertEqual(tc.current(), ON)
        self.assertEqual(os.environ["ROOP_FLOW_BACKEND"], "neuflow_v2")

    def test_the_shipped_config_says_the_same(self):
        import yaml
        shipped = yaml.safe_load((APP / "default_config.yaml").read_text(encoding="utf-8"))
        self.assertEqual({k: shipped.get(k) for k in tc.DEFAULTS}, tc.DEFAULTS)

    def test_the_classic_engine_turns_every_part_off(self):
        os.environ[tc.ENV["tracking_engine"]] = "classic"
        self.assertEqual(tc.current(), tc.Tracking(False, "off", False, False, False, None, False, False, False, False, 0.0))
        now = tc.current()
        self.assertEqual((now.zorder, now.color_lock, now.motion_blur, now.enhancer_fade, now.source_hold),
                         (False, False, False, False, 0.0))
        self.assertEqual(hard_spans.mode(), "off")
        self.assertFalse(track_lock.enabled())

    def test_each_part_has_its_own_switch(self):
        for key, value, field, want in (("tracking_speed_mode", "full_shot", "speed", "full_shot"),
                                        ("tracking_speed_mode", "nonsense", "speed", "off"),
                                        ("temporal_smoother_mode", "causal", "two_way", False),
                                        ("occlusion_gated_identity", "0", "gated", False),
                                        ("bystander_foreground_cutout", "0", "cutout", False),
                                        ("sam2_tracker_model", "sam2.1_hiera_small", "sam2", "small"),
                                        ("sam2_tracker_model", "nonsense", "sam2", "tiny"),
                                        ("sam2_tracker_model", "off", "sam2", None),
                                        ("contact_zorder_solver", "0", "zorder", False),
                                        ("occlusion_safe_color_lock", "0", "color_lock", False),
                                        ("velocity_matched_motion_blur", "0", "motion_blur", False),
                                        ("continuous_enhancer_attenuation", "0", "enhancer_fade", False),
                                        ("source_angle_hysteresis_deg", "4.5", "source_hold", 4.5),
                                        ("source_angle_hysteresis_deg", "-3", "source_hold", 0.0),
                                        ("source_angle_hysteresis_deg", "99", "source_hold", 20.0),
                                        ("source_angle_hysteresis_deg", "nonsense", "source_hold", 6.0)):
            with self.subTest(key=key, value=value), mock.patch.dict(os.environ, {tc.ENV[key]: value}):
                self.assertEqual(getattr(tc.current(), field), want)

    def test_a_save_reaches_the_next_render(self):
        for key in tc.DEFAULTS:
            self.assertIn(key, settings.LIVE_ENV_SETTINGS)

    def test_the_profiles_carry_them_and_ultra_asks_for_the_larger_model(self):
        from roop.advanced_settings_manager import PRESET_CONFIGS, PresetMode
        from roop.quality_profiles import ALL_PROFILES
        want = {**{n: tc.DEFAULTS for n in ("FAST", "BALANCED", "QUALITY")},
                "ULTRA": {**tc.DEFAULTS, "sam2_tracker_model": "sam2.1_hiera_small"}}
        for name, values in want.items():
            patch, preset = ALL_PROFILES[name].to_settings_patch(), PRESET_CONFIGS[PresetMode[name]]
            self.assertEqual({k: patch.get(k) for k in tc.DEFAULTS}, values, name)
            self.assertEqual({k: preset.get(k) for k in tc.DEFAULTS}, values, name)

    def test_the_settings_load_from_the_repository_root(self):
        code = ("from app.settings import load_settings; s = load_settings(); "
                "assert s.tracking_engine == 'samurai_sentry_tapnext' and s.flow_backend == 'neuflow_v2' "
                "and s.temporal_smoother_mode == 'bidirectional_rts'")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run([sys.executable, "-c", code], cwd=APP.parent, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
