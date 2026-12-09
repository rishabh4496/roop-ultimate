"""Regression tests for the safe NVDEC/host-frame boundary.

The application intentionally hands ordinary mutable BGR NumPy arrays to its
existing consumers. These tests make the bounded prefetch reader prove that it
keeps frame order and does not reuse a live array underneath a later frame.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.nvdec_reader import (  # noqa: E402
    FFmpegVideoReader,
    _auto_pix_fmt,
    _auto_prefetch_depth,
    _probe,
    _retire_process,
)


def _ensure_ffmpeg_on_path():
    """Resolve ffmpeg the way the application does, not by hoping it is on PATH.

    These two tests spawn a real ffmpeg through `FFmpegVideoReader`. Pinokio
    ships ffmpeg under `PINOKIO_HOME/bin`, NOT on the interactive PATH, so a
    bare `python -m unittest` run raised `FileNotFoundError [WinError 2]` from
    `subprocess` and both tests errored on every machine -- long enough that the
    failures were being carried in the session logs as "pre-existing
    environment errors". They are not environmental: the app finds ffmpeg
    perfectly well at runtime (every render in this repo encodes with
    hevc_nvenc). The tests simply skipped the resolution step the app performs.
    """
    import shutil as _sh
    if _sh.which("ffmpeg"):
        return True
    try:
        from roop.runtime_optimizer import HardwareProfiler
        found = HardwareProfiler._resolve_ffmpeg()
    except Exception:
        found = None
    if not found:
        return False
    os.environ["PATH"] = (os.path.dirname(found) + os.pathsep
                          + os.environ.get("PATH", ""))
    return True


class NvdecReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _ensure_ffmpeg_on_path():
            raise unittest.SkipTest(
                "ffmpeg could not be resolved from PATH or PINOKIO_HOME/bin")
        cls.tmp = tempfile.mkdtemp(prefix="roop_nvdec_reader_")
        cls.video = os.path.join(cls.tmp, "labelled.mp4")
        writer = cv2.VideoWriter(cls.video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 25, (64, 48))
        if not writer.isOpened():
            shutil.rmtree(cls.tmp, ignore_errors=True)
            raise unittest.SkipTest("OpenCV mp4v writer unavailable")
        for i in range(6):
            writer.write(np.full((48, 64, 3), 20 + i * 20, dtype=np.uint8))
        writer.release()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_auto_nv12_is_limited_to_safe_source_formats(self):
        with mock.patch.dict(os.environ, {"ROOP_NVDEC_NV12": "1"}), \
                mock.patch("roop.nvdec_reader._source_pix_fmt", return_value="yuv420p"):
            self.assertEqual(_auto_pix_fmt(self.video, 64, 48), "nv12")
        with mock.patch("roop.nvdec_reader._source_pix_fmt", return_value="yuv420p10le"):
            self.assertEqual(_auto_pix_fmt(self.video, 64, 48), "bgr24")
        with mock.patch("roop.nvdec_reader._source_pix_fmt", return_value="yuv422p"):
            self.assertEqual(_auto_pix_fmt(self.video, 64, 48), "bgr24")
        self.assertEqual(_auto_pix_fmt(self.video, 64, 48), "bgr24")

    def test_prefetch_depth_is_explicitly_bounded(self):
        old = os.environ.get("ROOP_NVDEC_PREFETCH")
        try:
            os.environ["ROOP_NVDEC_PREFETCH"] = "99"
            self.assertEqual(_auto_prefetch_depth(), 4)
            os.environ["ROOP_NVDEC_PREFETCH"] = "-1"
            self.assertEqual(_auto_prefetch_depth(), 0)
        finally:
            if old is None:
                os.environ.pop("ROOP_NVDEC_PREFETCH", None)
            else:
                os.environ["ROOP_NVDEC_PREFETCH"] = old

    def test_prefetched_bgr_frames_keep_order_and_ownership(self):
        reader = FFmpegVideoReader(self.video, 64, 48, 25, hwaccel=None,
                                   pix_fmt="bgr24", prefetch_depth=2)
        frames = []
        try:
            for _ in range(6):
                ok, frame = reader.read()
                self.assertTrue(ok)
                frames.append(frame)
            ok, frame = reader.read()
            self.assertFalse(ok)
            self.assertIsNone(frame)
            ok, frame = reader.read()
            self.assertFalse(ok)
            self.assertIsNone(frame)
        finally:
            reader.release()
        self.assertEqual(reader.buffer_count, 2)
        for actual, expected in zip((int(np.median(f)) for f in frames),
                                    [20, 40, 60, 80, 100, 120]):
            self.assertAlmostEqual(actual, expected, delta=6)
        self.assertEqual(len({id(f) for f in frames}), len(frames))
        self.assertTrue(all(f.flags.writeable for f in frames))

    def test_nv12_boundary_returns_mutable_bgr(self):
        reader = FFmpegVideoReader(self.video, 64, 48, 25, hwaccel=None,
                                   pix_fmt="nv12", prefetch_depth=1)
        try:
            ok, frame = reader.read()
        finally:
            reader.release()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (48, 64, 3))
        self.assertTrue(frame.flags.writeable)


class RetireProcessTest(unittest.TestCase):
    """release() must end ffmpeg by closing its pipe, never by TerminateProcess.

    2026-12-09: a `-hwaccel cuda` ffmpeg killed mid-decode (every timeline seek and every
    auto-angles sample releases one) took the app's own CUDA context down with it: CUDA 700
    in the next TensorRT run, after which every detection failed until a restart.
    """

    @classmethod
    def setUpClass(cls):
        if not _ensure_ffmpeg_on_path():
            raise unittest.SkipTest(
                "ffmpeg could not be resolved from PATH or PINOKIO_HOME/bin")
        cls.tmp = tempfile.mkdtemp(prefix="roop_nvdec_retire_")
        # Long enough that ffmpeg is still producing (blocked on a full pipe) when the
        # reader is released after one frame: the state a seek finds it in.
        cls.video = os.path.join(cls.tmp, "long.mp4")
        writer = cv2.VideoWriter(cls.video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 25, (64, 48))
        if not writer.isOpened():
            shutil.rmtree(cls.tmp, ignore_errors=True)
            raise unittest.SkipTest("OpenCV mp4v writer unavailable")
        for i in range(400):
            writer.write(np.full((48, 64, 3), i % 256, dtype=np.uint8))
        writer.release()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _release_mid_stream(self, hwaccel):
        reader = FFmpegVideoReader(self.video, 64, 48, 25, hwaccel=hwaccel,
                                   pix_fmt="bgr24", prefetch_depth=0)
        ok, _ = reader.read()
        self.assertTrue(ok)
        proc = reader.proc
        self.assertIsNone(proc.poll(), "ffmpeg must still be running for this test to mean anything")
        with mock.patch.object(subprocess.Popen, "terminate") as terminate, \
                mock.patch.object(subprocess.Popen, "kill") as kill:
            t0 = time.monotonic()
            reader.release()
            released_in = time.monotonic() - t0
            proc.wait(timeout=15)
        self.assertIsNone(reader.proc)
        terminate.assert_not_called()
        kill.assert_not_called()
        # The caller no longer waits for the old ffmpeg to die (it used to block up to 3 s).
        self.assertLess(released_in, 1.0)

    def test_release_mid_stream_lets_ffmpeg_exit_by_itself(self):
        self._release_mid_stream(hwaccel=None)

    def test_release_mid_stream_lets_a_cuda_ffmpeg_exit_by_itself(self):
        if not _probe(self.video, "cuda"):
            self.skipTest("ffmpeg -hwaccel cuda cannot decode here")
        self._release_mid_stream(hwaccel="cuda")

    def test_a_process_that_ignores_the_closed_pipe_is_killed_after_the_grace(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                stdout=subprocess.PIPE)
        try:
            t0 = time.monotonic()
            reaper = _retire_process(proc, grace_s=0.5)
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertIsNotNone(reaper)
            reaper.join(timeout=15)
            self.assertFalse(reaper.is_alive())
            self.assertIsNotNone(proc.poll())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_an_exited_process_needs_no_reaper(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"], stdout=subprocess.PIPE)
        proc.wait(timeout=15)
        self.assertIsNone(_retire_process(proc))


if __name__ == "__main__":
    unittest.main()
