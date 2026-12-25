"""The render and its helper caches must not dump frames to disk.

Three places used to: the scrub-preview fallback (one JPEG per probed frame in a
temp folder), the SAM2 pre-pass (every frame of the clip as a JPEG, decoded
again by SAM2), and nothing bounded the per-thread frame queues by frame count.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from roop.procmgr_batch import frame_capped_queue_depth  # noqa: E402


class FrameCapTest(unittest.TestCase):

    def test_live_frames_never_exceed_the_cap_when_it_is_reachable(self):
        for threads in (1, 2, 4, 8, 12, 16, 20):
            for depth in (1, 2, 3, 4):
                with self.subTest(threads=threads, depth=depth):
                    got = frame_capped_queue_depth(depth, threads, 64)
                    self.assertLessEqual(got, depth)
                    self.assertGreaterEqual(got, 1)
                    self.assertLessEqual(threads * (2 * got + 1), 64)

    def test_desktop_default_is_one_deep_at_twenty_threads(self):
        # 20 threads x (2*1 + 1) = 60 live frames; depth 3 would have been 140.
        self.assertEqual(frame_capped_queue_depth(3, 20, 64), 1)

    def test_a_shallow_pool_keeps_its_configured_depth(self):
        self.assertEqual(frame_capped_queue_depth(3, 4, 64), 3)
        self.assertEqual(frame_capped_queue_depth(1, 1, 64), 1)

    def test_depth_floors_at_one_when_the_cap_is_unreachable(self):
        self.assertEqual(frame_capped_queue_depth(4, 40, 64), 1)

    def test_zero_disables_the_cap(self):
        self.assertEqual(frame_capped_queue_depth(4, 20, 0), 4)

    def test_environment_override(self):
        with mock.patch.dict(os.environ, {"ROOP_MAX_FRAMES_IN_FLIGHT": "0"}):
            self.assertEqual(frame_capped_queue_depth(4, 20), 4)
        with mock.patch.dict(os.environ, {"ROOP_MAX_FRAMES_IN_FLIGHT": "junk"}):
            self.assertEqual(frame_capped_queue_depth(3, 20), 1)


class SAM2PrepassTest(unittest.TestCase):

    def test_sam2_prepass_writes_no_files_and_never_loads_a_clip_into_sam2(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for name in ("procmgr_tracking.py", "samurai_sentry.py", "shot_feed.py", "processors/Mask_SAM2.py"):
            with open(os.path.join(here, "roop", name), encoding="utf-8") as fh:
                src = fh.read()
            for call in ("imwrite(", "mkdtemp(", "init_state("):
                self.assertNotIn(call, src, name)


class ScrubFallbackTest(unittest.TestCase):

    def setUp(self):
        try:
            from roop.ffmpeg_path import ffmpeg_binary
            self.ffmpeg = ffmpeg_binary()
            probe = subprocess.run([self.ffmpeg, "-version"], capture_output=True)
            if probe.returncode != 0:
                raise RuntimeError("ffmpeg -version failed")
        except Exception as exc:
            self.skipTest("ffmpeg unavailable: %s" % exc)
        from roop import capturer
        self.capturer = capturer
        capturer._fallback_cache.clear()
        self.tmp = tempfile.mkdtemp(prefix="scrub_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.video = os.path.join(self.tmp, "clip.mp4")
        subprocess.run(
            [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
             "-i", "testsrc=size=160x96:rate=10:duration=3", "-pix_fmt", "yuv420p",
             self.video], check=True)

    def test_returns_a_frame_and_writes_no_scrub_files(self):
        scrub_dir = os.path.join(tempfile.gettempdir(), "roop_scrub_cache")
        before = set(os.listdir(scrub_dir)) if os.path.isdir(scrub_dir) else set()
        frame = self.capturer._extract_fallback_frame(self.video, 12)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (96, 160, 3))
        self.assertEqual(frame.dtype, np.uint8)
        after = set(os.listdir(scrub_dir)) if os.path.isdir(scrub_dir) else set()
        self.assertEqual(after, before, "the fallback must not write a frame cache")

    def test_repeat_probe_is_served_from_memory(self):
        first = self.capturer._extract_fallback_frame(self.video, 5)
        with mock.patch.object(self.capturer.subprocess, "run",
                               side_effect=AssertionError("ffmpeg re-run")):
            again = self.capturer._extract_fallback_frame(self.video, 5)
        self.assertTrue(np.array_equal(first, again))

    def test_cached_frame_is_a_copy(self):
        first = self.capturer._extract_fallback_frame(self.video, 5)
        first[:] = 0
        again = self.capturer._extract_fallback_frame(self.video, 5)
        self.assertGreater(int(again.sum()), 0)

    def test_cache_is_bounded(self):
        for target in range(self.capturer._FALLBACK_CACHE_MAX + 4):
            self.capturer._extract_fallback_frame(self.video, target)
        self.assertLessEqual(len(self.capturer._fallback_cache),
                             self.capturer._FALLBACK_CACHE_MAX)

    def test_missing_file_is_none_not_an_exception(self):
        self.assertIsNone(
            self.capturer._extract_fallback_frame(os.path.join(self.tmp, "nope.mp4"), 0))


if __name__ == "__main__":
    unittest.main()
