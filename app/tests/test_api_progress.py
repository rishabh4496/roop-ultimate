"""Progress reporting must not reclaim GPU memory during a render."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api  # noqa: E402


class ApiProgressTest(unittest.TestCase):
    def test_render_progress_does_not_collect_or_flush_gpu_memory(self):
        import torch

        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "mem_get_info",
                           return_value=(int(0.4 * 1024 ** 3), int(12 * 1024 ** 3))),
              patch.object(torch.cuda, "empty_cache") as empty_cache,
              patch("gc.collect") as collect):
            api.ApiProgress()(0.5, desc="Processing")

        empty_cache.assert_not_called()
        collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
