import os
import unittest
from unittest.mock import patch

from roop import core, model_integrity


class StartupOfflineTests(unittest.TestCase):
    def _assert_read_only_precheck(self, health):
        with patch.dict(os.environ):
            if health:
                os.environ["ROOP_UPDATE_HEALTH"] = "1"
            else:
                os.environ.pop("ROOP_UPDATE_HEALTH", None)
            with patch.object(model_integrity, "verify_and_repair") as verify, patch.object(
                core.util, "conditional_download"
            ) as download, patch.object(core, "print_cuda_info"), patch(
                "roop.ffmpeg_path.ffmpeg_binary", return_value="ffmpeg.exe"
            ):
                self.assertTrue(core.pre_check())
            verify.assert_called_once_with(download=False)
            download.assert_not_called()

    def test_normal_startup_only_verifies_models(self):
        self._assert_read_only_precheck(health=False)

    def test_health_startup_only_verifies_models(self):
        self._assert_read_only_precheck(health=True)
