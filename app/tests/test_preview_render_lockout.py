"""A swap preview must not run beside an active render.

`/api/preview` sets the process-global `roop_globals.is_preview` (which narrows
`session_pool.pool_size()` to 1 for EVERY thread, the render's workers
included), runs `core.live_swap` on the shared GPU, and ends in
`torch.cuda.empty_cache()`. The React panel defers its own previews while a job
is processing, but the comparison-grid loader, a second tab and a direct API
client do not, so the guard has to live in the backend.

These assert admission, not pixels: whether `live_swap` and the global writes
happen at all. The cheap, cache-only endpoints (the live JPEG, the progress poll,
target stills) must keep answering while a render runs.
"""
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
import roop.globals as roop_globals  # noqa: E402


class PreviewRenderLockoutTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self._terms_patch = mock.patch.object(api._intended_use, "acknowledged", return_value=True)
        self._terms_patch.start()
        self.addCleanup(self._terms_patch.stop)
        self._processing = api._progress.get("processing")
        self._is_preview = roop_globals.is_preview
        self._cfg = getattr(roop_globals, "CFG", None)
        if self._cfg is None:
            roop_globals.CFG = mock.MagicMock()
        roop_globals.is_preview = False

        def restore():
            api._progress["processing"] = self._processing
            roop_globals.is_preview = self._is_preview
            roop_globals.CFG = self._cfg
        self.addCleanup(restore)

    def test_preview_is_refused_with_409_while_a_render_runs(self):
        from types import ModuleType

        api._progress["processing"] = True
        fake_core = ModuleType("roop.core")
        fake_core.live_swap = mock.Mock(side_effect=AssertionError("inference ran"))
        fake_core.get_processing_plugins = mock.Mock()
        with mock.patch.dict(sys.modules, {"roop.core": fake_core}), \
                mock.patch.object(api, "_activate_target_from_payload",
                                  side_effect=AssertionError("target context touched")):
            r = self.client.post("/api/preview", json={"frame": 1, "fake_preview": True})
        self.assertEqual(r.status_code, 409)
        body = r.json()
        self.assertTrue(body["render_active"])
        self.assertIn("render is in progress", body["message"])
        fake_core.live_swap.assert_not_called()

    def test_refusal_leaves_the_process_globals_alone(self):
        api._progress["processing"] = True
        roop_globals.is_preview = False
        with mock.patch("torch.cuda.empty_cache") as empty:
            self.client.post("/api/preview", json={"frame": 1})
        self.assertFalse(roop_globals.is_preview)       # was set True, then False, mid-render
        empty.assert_not_called()                        # a render's cached blocks stay put

    def test_preview_reaches_the_target_context_when_idle(self):
        api._progress["processing"] = False
        with mock.patch.object(api, "_activate_target_from_payload",
                               side_effect=RuntimeError("reached")):
            with self.assertRaises(RuntimeError):
                self.client.post("/api/preview", json={"frame": 1})

    def test_stale_terms_refuse_preview_and_sweep_before_runtime_state_changes(self):
        api._progress["processing"] = False
        roop_globals.is_preview = False
        with mock.patch.object(api._intended_use, "acknowledged", return_value=False) as acknowledged:
            with mock.patch.object(api, "_activate_target_from_payload") as activate, \
                    mock.patch.object(api, "_update_mask_offsets_from_payload") as offsets:
                preview = self.client.post("/api/preview", json={"frame": 1})
                sweep = self.client.post("/api/preview/sweep", json={"frame": 1})

        self.assertEqual(preview.status_code, 403)
        self.assertEqual(sweep.status_code, 403)
        self.assertTrue(preview.json()["terms_required"])
        self.assertTrue(sweep.json()["terms_required"])
        self.assertEqual(acknowledged.call_count, 2)
        activate.assert_not_called()
        offsets.assert_not_called()
        self.assertFalse(roop_globals.is_preview)

    def test_stale_terms_refuse_preview_upscale_before_decoding(self):
        with mock.patch.object(api._intended_use, "acknowledged", return_value=False) as acknowledged:
            with mock.patch.object(api, "_dataurl_to_bgr") as decode:
                response = self.client.post("/api/preview_upscale", json={"image": ""})

        self.assertEqual(response.status_code, 403)
        self.assertTrue(response.json()["terms_required"])
        acknowledged.assert_called_once_with(roop_globals.CFG)
        decode.assert_not_called()

    def test_cache_only_endpoints_keep_answering_during_a_render(self):
        api._progress["processing"] = True
        self.assertEqual(self.client.get("/api/progress").status_code, 200)
        # 204 (nothing published yet) or 200 (a frame) - never refused.
        self.assertIn(self.client.get("/api/live_frame").status_code, (200, 204))


if __name__ == "__main__":
    unittest.main()
