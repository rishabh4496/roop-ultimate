"""Regression tests for GPU stream synchronization and fail-fast handling of fatal CUDA faults."""

from __future__ import annotations

import os
import sys
import threading
import time
import types
import unittest
from queue import Queue
from unittest.mock import patch

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import roop.globals  # noqa: E402
from roop import crash_autopsy, gpu_recovery  # noqa: E402
from roop.predictor import ProviderAssertionError  # noqa: E402


class TestFatalCudaClassifier(unittest.TestCase):
    def test_fatal_markers_and_cause_chains(self):
        fatal_cases = [
            RuntimeError("CUDA failure 700: an illegal memory access was encountered"),
            RuntimeError("cudaErrorIllegalAddress"),
            RuntimeError("unspecified launch failure (cudaErrorLaunchFailure)"),
            RuntimeError("CUDNN_STATUS_INTERNAL_ERROR while running op"),
            RuntimeError("CUDA error: device-side assert triggered"),
            ProviderAssertionError("swapper:hyperswap:no-trt: active CPUExecutionProvider"),
        ]
        for exc in fatal_cases:
            with self.subTest(exc=str(exc)):
                self.assertTrue(gpu_recovery.is_fatal_cuda_error(exc))
                # Poisoned CUDA errors must never be retried as OOM by RecoveryGate.
                self.assertIsNone(gpu_recovery.classify(exc))

        inner = RuntimeError("CUDA failure 700: an illegal memory access was encountered")
        wrapped = RuntimeError("stabilization worker failed")
        wrapped.__cause__ = inner
        self.assertTrue(gpu_recovery.is_fatal_cuda_error(wrapped))

    def test_non_fatal_errors_stay_false(self):
        non_fatal = [
            None,
            ValueError("bad shape"),
            RuntimeError("trt broken"),
            RuntimeError("CUDA failure 2: out of memory"),
        ]
        for exc in non_fatal:
            with self.subTest(exc=exc):
                self.assertFalse(gpu_recovery.is_fatal_cuda_error(exc))
        self.assertEqual(
            gpu_recovery.classify(RuntimeError("CUDA failure 2: out of memory")),
            "oom",
        )


class TestFaceParserDeviceLabelsSync(unittest.TestCase):
    def setUp(self):
        from roop.processors import Mask_FaceParser as mfp

        self.mfp = mfp
        mfp._device_labels_off.clear()
        self._tls_patch = patch.object(mfp, "_device_labels_tls", threading.local())
        self._tls_patch.start()
        self.addCleanup(self._tls_patch.stop)
        self.addCleanup(mfp._device_labels_off.clear)

    def test_synchronize_outputs_runs_before_torch_reads_buffer(self):
        events = []

        class _FakeOrtVal:
            def data_ptr(self):
                return 0x1000

            def shape(self):
                return (1, 2, 4, 4)

            def data_type(self):
                return "tensor(float)"

        class _FakeIO:
            def bind_cpu_input(self, name, arr):
                events.append("bind_cpu_input")

            def bind_output(self, name, dev, dev_id):
                events.append("bind_output")

            def synchronize_outputs(self):
                events.append("synchronize_outputs")

            def get_outputs(self):
                events.append("get_outputs")
                return [_FakeOrtVal()]

        class _FakeSess:
            def get_providers(self):
                return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

            def get_provider_options(self):
                return {"TensorrtExecutionProvider": {"device_id": 0}}

            def io_binding(self):
                return _FakeIO()

            def run_with_iobinding(self, io):
                events.append("run_with_iobinding")

        class _FakeTensor:
            def argmax(self, dim):
                events.append(("argmax", dim))
                return self

            def cpu(self):
                events.append("cpu")
                return self

            def numpy(self):
                events.append("numpy")
                return np.zeros((4, 4), dtype=np.int64)

        class _NoopCtx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeStream:
            device = types.SimpleNamespace(index=0)

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            Stream=lambda device=0: _FakeStream(),
            device=lambda device=0: _NoopCtx(),
            stream=lambda stream: _NoopCtx(),
        )
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            as_tensor=lambda view, device=None: (events.append("as_tensor"), _FakeTensor())[1],
        )

        blob = np.zeros((1, 3, 4, 4), dtype=np.float32)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            labels = self.mfp._device_labels(_FakeSess(), "input", "output", blob)

        self.assertIsNotNone(labels)
        self.assertIn("synchronize_outputs", events)
        self.assertLess(events.index("run_with_iobinding"), events.index("synchronize_outputs"))
        self.assertLess(events.index("synchronize_outputs"), events.index("get_outputs"))
        self.assertLess(events.index("synchronize_outputs"), events.index("as_tensor"))

    def test_fatal_cuda_error_propagates_without_disabling_device_path(self):
        class _FakeIO:
            def bind_cpu_input(self, name, arr):
                pass

            def bind_output(self, name, dev, dev_id):
                pass

        class _FakeSess:
            def get_providers(self):
                return ["CUDAExecutionProvider"]

            def get_provider_options(self):
                return {"CUDAExecutionProvider": {"device_id": 0}}

            def io_binding(self):
                return _FakeIO()

            def run_with_iobinding(self, io):
                raise RuntimeError("CUDA failure 700: an illegal memory access was encountered")

        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
        blob = np.zeros((1, 3, 4, 4), dtype=np.float32)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(RuntimeError):
                self.mfp._device_labels(_FakeSess(), "input", "output", blob)
        self.assertFalse(self.mfp._device_labels_off.is_set())

    def test_non_fatal_error_still_falls_back_to_host(self):
        class _FakeSess:
            def get_providers(self):
                return ["CUDAExecutionProvider"]

            def io_binding(self):
                raise RuntimeError("unsupported dlpack")

        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
        blob = np.zeros((1, 3, 4, 4), dtype=np.float32)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            out = self.mfp._device_labels(_FakeSess(), "input", "output", blob)
        self.assertIsNone(out)
        self.assertTrue(self.mfp._device_labels_off.is_set())


class TestXSegSessionLock(unittest.TestCase):
    def test_unpooled_run_serializes_with_session_lock(self):
        from roop.processors.Mask_XSeg import Mask_XSeg

        xseg = Mask_XSeg()
        self.assertIsNotNone(getattr(xseg, "_session_lock", None))
        xseg.pool = None
        xseg.model_xseg = object()

        state_lock = threading.Lock()
        active = [0]
        max_active = [0]
        entered = threading.Event()
        release = threading.Event()

        def _fake_run_session(sess, frame):
            with state_lock:
                active[0] += 1
                max_active[0] = max(max_active[0], active[0])
                entered.set()
            release.wait(timeout=1.0)
            with state_lock:
                active[0] -= 1
            return [np.zeros((1, 256, 256), dtype=np.float32)]

        xseg._run_session = _fake_run_session
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        results = []

        t1 = threading.Thread(target=lambda: results.append(xseg.Run(img, "")))
        t2 = threading.Thread(target=lambda: results.append(xseg.Run(img, "")))
        t1.start()
        self.assertTrue(entered.wait(timeout=1.0))
        t2.start()
        time.sleep(0.05)
        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        self.assertEqual(max_active[0], 1)
        self.assertEqual(len(results), 2)


class TestSwapperFatalAndRebuildLatch(unittest.TestCase):
    def _make_swapper(self, sess):
        from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace

        sw = FaceSwapInsightFace.__new__(FaceSwapInsightFace)
        sw.pool = None
        sw.image_input_name = "target"
        sw.embed_input_name = "source"
        sw.loaded_model_key = "hyperswap"
        sw._swap_providers = [("TensorrtExecutionProvider", {}), ("CUDAExecutionProvider", {})]
        sw._model_arg = "fake.onnx"
        sw._trt_disabled = False
        sw._rebuild_failed = False
        sw._rebuild_lock = threading.Lock()
        sw._batch_unsupported = False
        sw._io_bindings = {}
        sw._graph_slots = {}
        sw.model_swap_insightface = sess
        sw.secondary = None
        return sw

    def test_fatal_cuda_error_never_calls_rebuild(self):
        class _FatalSess:
            def run(self, _out, feed):
                raise RuntimeError("CUDA failure 700: an illegal memory access was encountered")

        sw = self._make_swapper(_FatalSess())
        rebuild_calls = [0]
        sw._rebuild_without_trt = lambda: rebuild_calls.__setitem__(0, rebuild_calls[0] + 1) or True
        feed = {
            "target": np.zeros((1, 3, 8, 8), np.float32),
            "source": np.zeros((1, 512), np.float32),
        }
        with self.assertRaises(RuntimeError):
            sw._infer(feed)
        self.assertEqual(rebuild_calls[0], 0)

    def test_failed_rebuild_latches_once_and_never_loops(self):
        class _BrokenTrtSess:
            def run(self, _out, feed):
                raise RuntimeError("OrtValue shape verification failed")

        sw = self._make_swapper(_BrokenTrtSess())
        build_calls = [0]

        def _failing_strict_session(*args, **kwargs):
            build_calls[0] += 1
            raise ProviderAssertionError("swapper:hyperswap:no-trt: active CPUExecutionProvider")

        feed = {
            "target": np.zeros((1, 3, 8, 8), np.float32),
            "source": np.zeros((1, 512), np.float32),
        }
        with patch(
            "roop.strict_session.create_strictly_accelerated_session",
            side_effect=_failing_strict_session,
        ):
            with self.assertRaises(ProviderAssertionError):
                sw._infer(feed)
            for _ in range(4):
                with self.assertRaises(RuntimeError):
                    sw._infer(feed)

        self.assertEqual(build_calls[0], 1)
        self.assertTrue(sw._trt_disabled)
        self.assertTrue(sw._rebuild_failed)

    def test_concurrent_rebuild_builds_only_once(self):
        class _GoodCudaSess:
            def get_providers(self):
                return ["CUDAExecutionProvider"]

            def run(self, _out, feed):
                return [np.zeros((1, 3, 8, 8), np.float32)]

        class _TrtOnceBrokenSess:
            def get_providers(self):
                return ["TensorrtExecutionProvider"]

            def run(self, _out, feed):
                raise RuntimeError("OrtValue shape verification failed")

        sw = self._make_swapper(_TrtOnceBrokenSess())
        build_calls = [0]

        def _good_cuda_session(*args, **kwargs):
            build_calls[0] += 1
            time.sleep(0.03)
            return _GoodCudaSess()

        feed = {
            "target": np.zeros((1, 3, 8, 8), np.float32),
            "source": np.zeros((1, 512), np.float32),
        }
        outs = []
        errs = []

        def _worker():
            try:
                outs.append(sw._infer(feed))
            except Exception as e:
                errs.append(e)

        with patch(
            "roop.strict_session.create_strictly_accelerated_session",
            side_effect=_good_cuda_session,
        ), patch("roop.baseline_probe.log_session"):
            threads = [threading.Thread(target=_worker) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=2.0)

        self.assertEqual(errs, [])
        self.assertEqual(len(outs), 3)
        self.assertEqual(build_calls[0], 1)

    def test_run_batch_multi_reraises_fatal_error(self):
        class _FatalSess:
            def run(self, _out, feed):
                raise ProviderAssertionError("CUDA context poisoned -> CPUExecutionProvider")

        sw = self._make_swapper(_FatalSess())
        sw.Run = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not fall back"))
        sw._compute_source_input = lambda src: np.zeros((1, 512), np.float32)
        req = (object(), None, np.zeros((1, 3, 8, 8), np.float32))
        with self.assertRaises(ProviderAssertionError):
            sw.RunBatchMulti([req, req])


class TestStage1And2FatalAbort(unittest.TestCase):
    def setUp(self):
        from roop import face_util

        self.face_util = face_util
        face_util.reset_detector_failures()
        self.addCleanup(face_util.reset_detector_failures)

    def test_get_all_faces_propagates_fatal_cuda_without_rescues(self):
        rescue_called = [False]

        def _boom(*args, **kwargs):
            raise RuntimeError("CUDA failure 700: an illegal memory access was encountered")

        def _no_rescue(*args, **kwargs):
            rescue_called[0] = True
            return None

        img = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch.object(self.face_util, "_detect_faces_raw", side_effect=_boom), patch.object(
            self.face_util, "_rescue_upscaled", side_effect=_no_rescue
        ):
            with self.assertRaises(RuntimeError):
                self.face_util.get_all_faces(img)
        self.assertFalse(rescue_called[0])
        self.assertEqual(len(self.face_util.detector_failure_signatures()), 1)

    def test_get_all_faces_preserves_empty_list_for_non_fatal(self):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch.object(self.face_util, "_detect_faces_raw", side_effect=ValueError("bad input")):
            self.assertEqual(self.face_util.get_all_faces(img), [])

    def test_sparse_range_scan_propagates_fatal_worker_error(self):
        import tempfile
        import cv2
        from roop import sparse_range_scan

        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_path = tmp.name
        tmp.close()
        self.addCleanup(lambda: os.path.exists(tmp_path) and os.unlink(tmp_path))

        writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
        try:
            for _ in range(12):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
        finally:
            writer.release()

        class _WarmupFatalProbe:
            def prepare(self):
                return 1

            def positive(self, frame):
                raise ProviderAssertionError("retinaface: active CPUExecutionProvider")

        class _WorkerFatalProbe:
            def __init__(self):
                self.calls = 0

            def prepare(self):
                return 1

            def positive(self, frame):
                self.calls += 1
                if self.calls == 1:
                    return False  # warmup passes
                raise RuntimeError("CUDA failure 700: an illegal memory access was encountered")

        with patch("roop.video_io_hw.hw_io_wanted", return_value=False):
            with self.assertRaises(ProviderAssertionError):
                sparse_range_scan.scan_active_ranges(
                    tmp_path,
                    stride=2,
                    detector=_WarmupFatalProbe(),
                )
            with self.assertRaises(RuntimeError) as ctx:
                sparse_range_scan.scan_active_ranges(
                    tmp_path,
                    stride=2,
                    detector=_WorkerFatalProbe(),
                )
        self.assertIn("CUDA failure 700", str(ctx.exception))


class TestStage3ProcessMgrFatalAbort(unittest.TestCase):
    def setUp(self):
        self._prev_processing = roop.globals.processing
        roop.globals.processing = True
        self.addCleanup(lambda: setattr(roop.globals, "processing", self._prev_processing))

    def test_process_videoframes_reraises_fatal_error_and_stops(self):
        from roop.ProcessMgr import ProcessMgr

        mgr = ProcessMgr(None)
        mgr.frames_queue = [Queue()]
        mgr.processed_queue = [Queue()]
        mgr.processing_threads = 1
        mgr.options = types.SimpleNamespace(frame_processing=False)

        frame0 = np.zeros((16, 16, 3), dtype=np.uint8)
        frame1 = np.ones((16, 16, 3), dtype=np.uint8)
        mgr.frames_queue[0].put((0, frame0))
        mgr.frames_queue[0].put((1, frame1))

        def _fatal_frame(*args, **kwargs):
            raise ProviderAssertionError("swapper:hyperswap:no-trt: active CPUExecutionProvider")

        mgr.process_frame = _fatal_frame
        with self.assertRaises(ProviderAssertionError):
            mgr.process_videoframes(0, lambda: None)

        self.assertFalse(roop.globals.processing)
        self.assertEqual(mgr.processed_queue[0].get_nowait(), (False, None))

    def _picture_job(self, process_frame):
        """Two pictures on disk, a manager whose `process_frame` is the given stub, and a runner for the image route."""
        import tempfile
        import cv2
        from roop.ProcessMgr import ProcessMgr

        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        sources, targets = [], []
        for k in range(2):
            sources.append(os.path.join(folder.name, f"in{k}.png"))
            targets.append(os.path.join(folder.name, f"out{k}.png"))
            cv2.imwrite(sources[k], np.full((16, 16, 3), 40 + k, dtype=np.uint8))
        mgr = ProcessMgr(None)
        mgr.options = types.SimpleNamespace(frame_processing=False)
        mgr.process_frame = process_frame
        return targets, lambda: mgr.process_frames(sources, targets, sources, None), cv2

    def test_a_fatal_error_stops_the_picture_route_and_writes_nothing(self):
        def _fatal(*_a, **_k):
            raise RuntimeError("CUDA failure 700: an illegal memory access was encountered")

        targets, run, _ = self._picture_job(_fatal)
        with self.assertRaises(RuntimeError):
            run()
        self.assertFalse(roop.globals.processing)
        self.assertEqual([os.path.exists(t) for t in targets], [False, False])

    def test_a_picture_that_ran_out_of_memory_is_retried_once_on_untouched_pixels(self):
        seen = []

        def _once(frame, **_k):
            seen.append(int(frame[0, 0, 0]))
            frame[:] = 0                         # a failed attempt may leave the array half painted
            if len(seen) == 1:
                raise RuntimeError("CUDA failure 2: out of memory")
            return np.full_like(frame, 200)

        targets, run, cv2 = self._picture_job(_once)
        run()
        self.assertEqual(seen, [40, 40, 41])
        self.assertEqual([int(cv2.imread(t)[0, 0, 0]) for t in targets], [200, 200])

    def test_a_picture_that_cannot_be_swapped_keeps_its_own_pixels_and_is_counted(self):
        from roop import procmgr_runtime as rt

        def _always(frame, **_k):
            frame[:] = 0
            raise RuntimeError("CUDA failure 2: out of memory")

        targets, run, cv2 = self._picture_job(_always)
        before = rt._audit[rt.AUDIT_FRAME_FAILED]
        run()
        self.assertEqual([int(cv2.imread(t)[0, 0, 0]) for t in targets], [40, 41])
        self.assertEqual(rt._audit[rt.AUDIT_FRAME_FAILED] - before, 2)

    def test_unified_scheduler_reraises_fatal_error(self):
        from roop.ProcessMgr import ProcessMgr
        from roop.runtime_scheduler import HardwareProfile, RuntimeTuning, UnifiedRuntimeScheduler, WorkloadProfile

        mgr = ProcessMgr(None)
        mgr.options = types.SimpleNamespace(frame_processing=False)
        mgr.output_to_file = False
        mgr.output_to_cam = False
        mgr._temporal_faces = None
        mgr._track_assignments = None
        mgr._precomputed_kps = None
        mgr._runtime_scheduler = UnifiedRuntimeScheduler(
            HardwareProfile(ram_available_gb=8.0),
            WorkloadProfile(input_width=16, input_height=16),
            RuntimeTuning(),
        )
        mgr.process_frame = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("CUDA failure 700: an illegal memory access was encountered")
        )
        frames = [np.zeros((16, 16, 3), dtype=np.uint8), np.ones((16, 16, 3), dtype=np.uint8)]
        with self.assertRaises(RuntimeError) as ctx:
            mgr._run_unified_scheduler(None, frames, 0, 2, 2, lambda: None, 1)
        self.assertIn("CUDA failure 700", str(ctx.exception))

    def test_run_stab_parallel_reraises_fatal_worker_error(self):
        from roop.ProcessMgr import ProcessMgr

        mgr = ProcessMgr(None)
        mgr._stab_warmup = 0
        mgr._stab_chunk_queue_capacity = 1
        mgr._runtime_stab_small = False
        mgr._stab_frame_bytes = 16 * 16 * 3
        mgr._kps_stab_factory = None
        mgr._enh_stab_factory = None
        mgr._mask_stab_factory = None
        mgr.output_to_file = False
        mgr.output_to_cam = False
        mgr.videowriter = None
        mgr.streamwriter = None

        def _fatal_frame(frame, frame_idx=None, output_pending=False):
            raise ProviderAssertionError("swapper:hyperswap:no-trt: active CPUExecutionProvider")

        mgr.process_frame = _fatal_frame
        frames = [np.zeros((16, 16, 3), dtype=np.uint8), np.ones((16, 16, 3), dtype=np.uint8)]
        with patch.object(ProcessMgr, "_stab_parallel_geometry", return_value=(0, 1, 1, 1)):
            with self.assertRaises(RuntimeError) as ctx:
                mgr._run_stab_parallel("unused", frames, 0, 2, 2, 1, lambda: None)

        # The coordinator's finally re-raises the first worker error as-is (not wrapped), so the
        # fatal type survives for is_fatal_cuda_error; the wrapper path is settle-only.
        self.assertIsInstance(ctx.exception, ProviderAssertionError)
        self.assertIn("no-trt", str(ctx.exception))
        self.assertFalse(roop.globals.processing)


class TestCrashAutopsyDiagnosis(unittest.TestCase):
    def test_diagnoses_provider_assertion_and_cuda_700(self):
        for exc in (
            ProviderAssertionError("swapper:hyperswap:no-trt: active CPUExecutionProvider"),
            RuntimeError("CUDA failure 700: an illegal memory access was encountered"),
        ):
            with self.subTest(exc=type(exc).__name__):
                root, hint = crash_autopsy.diagnose_root_cause(exc)
                self.assertIn("ONNX Runtime Execution Provider", root)
                self.assertIn("CUDAExecutionProvider", hint)


if __name__ == "__main__":
    unittest.main()
