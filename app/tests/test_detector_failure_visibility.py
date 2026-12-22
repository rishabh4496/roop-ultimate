"""A swallowed detector exception must not be silent.

`face_util.get_all_faces` catches every exception and returns `[]`. That
return value is correct and must not change -- callers all over the pipeline
treat "no faces in this frame" as an ordinary outcome. What was wrong is that
the failure was INVISIBLE, and it has cost this project two separate
investigations:

* `yoloface_8n.onnx` is a fixed `[1,3,640,640]` export, so every other
  `det_size` raised `InvalidArgument` on every frame. The run produced a video
  with no swaps, returned 0, and reported nothing. The only tell was that it
  was *fast* -- 329 fps, because it was doing nothing.
* A bench that called this helper without initialising roop graded 0 of 600
  frames on valid footage and reported `insufficient_detections` -- blaming the
  footage for a detector that had never been started.

These contracts pin both halves: the empty-list contract, and the visibility.
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
for _p in (APP, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import roop.face_util as fu


class _Capture:
    def __enter__(self):
        self._old = sys.stdout
        self.buf = io.StringIO()
        sys.stdout = self.buf
        return self

    def __exit__(self, *a):
        sys.stdout = self._old

    @property
    def text(self):
        return self.buf.getvalue()


class DetectorFailureVisibilityTest(unittest.TestCase):

    def setUp(self):
        self._real = fu._detect_faces
        fu.reset_detector_failures()

    def tearDown(self):
        fu._detect_faces = self._real
        fu.reset_detector_failures()

    def _raise(self, exc):
        def boom(_frame):
            raise exc
        fu._detect_faces = boom

    def test_return_contract_is_unchanged(self):
        """Still an empty list. Callers depend on this; do not "improve" it."""
        self._raise(ValueError("boom"))
        with _Capture():
            self.assertEqual(fu.get_all_faces(None), [])

    def test_failure_is_announced(self):
        self._raise(ValueError("input must be [1,3,640,640]"))
        with _Capture() as cap:
            fu.get_all_faces(None)
        self.assertIn("DETECTOR FAILED", cap.text)
        self.assertIn("640", cap.text)

    def test_warning_is_bounded_to_one_line_per_signature(self):
        """A per-frame warning on a 60k-frame render is its own outage."""
        self._raise(ValueError("same every time"))
        with _Capture() as cap:
            for _ in range(500):
                fu.get_all_faces(None)
        self.assertEqual(cap.text.count("DETECTOR FAILED"), 1)

    def test_a_different_failure_is_still_reported(self):
        """Bounding must not hide a second, different fault."""
        self._raise(ValueError("first"))
        with _Capture() as cap1:
            fu.get_all_faces(None)
        self._raise(RuntimeError("second, different"))
        with _Capture() as cap2:
            fu.get_all_faces(None)
        self.assertIn("DETECTOR FAILED", cap1.text)
        self.assertIn("DETECTOR FAILED", cap2.text)
        self.assertEqual(len(fu.detector_failure_signatures()), 2)

    def test_success_path_is_untouched(self):
        class _F:
            def __init__(self, x):
                self.bbox = [x, 0, x + 10, 10]
        fu._detect_faces = lambda _f: [_F(30), _F(10), _F(20)]
        with _Capture() as cap:
            faces = fu.get_all_faces(None)
        self.assertEqual([f.bbox[0] for f in faces], [10, 20, 30])
        self.assertNotIn("DETECTOR FAILED", cap.text)
        self.assertEqual(fu.detector_failure_signatures(), [])

    def test_empty_detection_is_not_reported_as_a_failure(self):
        """No faces in frame is normal; only an EXCEPTION is a failure."""
        fu._detect_faces = lambda _f: []
        with _Capture() as cap:
            self.assertEqual(fu.get_all_faces(None), [])
        self.assertNotIn("DETECTOR FAILED", cap.text)
        self.assertEqual(fu.detector_failure_signatures(), [])

    def test_api_does_not_report_done_when_detector_admission_failure_is_swallowed(self):
        """A detector denial must reach the job API, not end as an ordinary Done run."""
        import api
        import roop.globals as g
        from roop.model_integrity import DownloadError
        from settings import Settings

        request = {
            "swap_mode": "all",
            "source_index": 0,
            "source_index_mapping": [],
            "selection_state": {},
            "processing_selection": {},
        }
        globals_before = dict(vars(g))
        progress_before = dict(api._progress)
        logs_before = list(api._log_lines)
        log_state_before = dict(api._log_state)
        stats_before = dict(api._run_stats)
        active_project_before = api._active_project_id
        stop_before = api._stop_requested["flag"]
        render_entered = False

        def failed_render(*_args, **_kwargs):
            nonlocal render_entered
            render_entered = True
            self._raise(DownloadError("synthetic detector admission denial"))
            self.assertEqual(fu.get_all_faces(None), [])

        from contextlib import ExitStack
        try:
            with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                g.CFG = Settings(os.path.join(directory, "config.yaml"))
                for patcher in (
                    mock.patch.object(api, "_terms_refusal", return_value=None),
                    mock.patch.object(api, "_authorize_project_consent", return_value=(True, "ok")),
                    mock.patch.object(api._project_checkpoint, "finalize_inputs", return_value=[]),
                    mock.patch.object(api._project_checkpoint, "load", return_value={
                        "id": "det-vis-test", "state": "PROCESSING",
                        "inputs": {"frame_start": 0, "frame_end": 1},
                        "checkpoint": {"segments": []},
                    }),
                    mock.patch.object(api._project_checkpoint, "update_state", return_value={}),
                    mock.patch.object(api._project_checkpoint, "update_runtime", return_value=None),
                    mock.patch.object(api._project_checkpoint, "bind_plan", return_value=("", [])),
                    mock.patch.object(api, "_set_processing_project_state"),
                    mock.patch.object(api, "_target_index_for_ref", return_value=(0, "test-media")),
                    mock.patch.object(api, "_activate_target_media"),
                    mock.patch.object(api, "_update_mask_offsets_from_payload"),
                    mock.patch.object(api._routes_identity, "apply_identity_blend_from_payload"),
                    mock.patch.object(api, "_log_normalized_selection"),
                    mock.patch.object(api, "_clear_output_folder"),
                    mock.patch.object(api, "_snapshot_output_mtimes", return_value={}),
                    mock.patch.object(api, "_outputs_since", return_value=[]),
                    mock.patch.object(api, "_record_run_history"),
                    mock.patch.object(api, "_record_last_output"),
                    mock.patch("ui.main.prepare_environment"),
                    mock.patch("roop.core.batch_process_regular", side_effect=failed_render),
                    mock.patch("roop.core.release_resources"),
                ):
                    stack.enter_context(patcher)
                with redirect_stdout(io.StringIO()):
                    api._run_swap(dict(
                        _project_id="det-vis-test",
                        consent_attested=True,
                        upscale_after_swap=False,
                        interp_after_swap="off",
                        normalized_request=request,
                    ), output_directory=directory)

                progress = api.get_progress()
                api_log = "\n".join(line.get("msg", "") for line in progress.get("log", []))
                error_text = str(progress.get("error") or "").lower()
                surfaced = any(marker in error_text for marker in ("detector", "analyzer admission")) or any(
                    marker in api_log for marker in ("DETECTOR FAILED", "Zero-swap detected")
                )
                self.assertTrue(render_entered, "the stubbed render did not reach the detector failure")
                self.assertTrue(
                    surfaced,
                    "the detector failure was swallowed before the API log/error; "
                    f"progress={progress!r}",
                )
                self.assertNotEqual(
                    progress.get("desc"), "Done",
                    "a job whose analyzer admission failed must not be reported as Done",
                )
        finally:
            for name in list(vars(g)):
                if name not in globals_before:
                    delattr(g, name)
            for name, value in globals_before.items():
                setattr(g, name, value)
            api._progress.clear()
            api._progress.update(progress_before)
            api._log_lines.clear()
            api._log_lines.extend(logs_before)
            api._log_state.clear()
            api._log_state.update(log_state_before)
            api._run_stats.clear()
            api._run_stats.update(stats_before)
            api._active_project_id = active_project_before
            api._stop_requested["flag"] = stop_before
            fu._detect_faces = self._real
            fu.reset_detector_failures()


if __name__ == "__main__":
    unittest.main()
