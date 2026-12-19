"""The segment join's duration expectation on a variable-frame-rate source.

What must hold:
  * probe_fps reports the clip's AVERAGE frame rate. On a phone-style VFR clip
    r_frame_rate is the nominal 30 while the frames average about 29.5, so the
    nominal rate underestimates a range by about 2%;
  * expected_join_duration for a partial range therefore agrees with the source's
    own timestamps (within a tenth of a second), and the nominal rate does not.

Live note: segment_output's join check is not wired into the production join path
(the resume writer re-stamps timing by frame index at finalisation), so this guards
the helper for any caller that uses it.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from roop import segment_output as so          # noqa: E402
from roop import vfr_timing                    # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary     # noqa: E402

# The sign-off suite's phone-like jitter: 20 ms steps every 37 frames and a 13 ms wobble.
VFR_PTS = "setpts='(N/30+0.02*floor(N/37)+0.013*sin(N/9))/TB'"
RANGE = (200, 900)                             # inclusive, 1-based frames


def _make_clip(directory: str) -> str:
    clip = os.path.join(directory, "vfr40.mp4")
    subprocess.run([ffmpeg_binary(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=30",
                    "-t", "40", "-vf", VFR_PTS, "-fps_mode", "vfr", "-c:v", "libx264", "-crf", "28",
                    "-pix_fmt", "yuv420p", "-preset", "veryfast", clip],
                   check=True, capture_output=True, timeout=300)
    return clip


@unittest.skipUnless(shutil.which("ffmpeg") or os.path.exists(ffmpeg_binary()), "ffmpeg is not available")
class TestVfrJoinExpectation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="vfr_join_")
        cls.addClassCleanup(directory.cleanup)
        cls.clip = _make_clip(directory.name)
        cls.timing = vfr_timing.probe_source_timing(cls.clip)
        s, e = RANGE
        pts = cls.timing.pts
        cls.true_span = float(pts[e - 1] - pts[s - 1] + (pts[e] - pts[e - 1]))

    def test_the_clip_is_variable_frame_rate(self):
        self.assertTrue(self.timing.is_vfr)

    def test_probe_fps_is_the_average_rate_not_the_nominal_one(self):
        fps = so.probe_fps(self.clip)
        self.assertAlmostEqual(fps, float(self.timing.avg_frame_rate), places=3)
        self.assertGreater(abs(fps - 30.0), 0.3)

    def test_partial_range_expectation_matches_the_source_timestamps(self):
        expected = so.expected_join_duration([RANGE], so.probe_fps(self.clip))
        self.assertAlmostEqual(expected, self.true_span, delta=0.1)

    def test_the_nominal_rate_would_fail_the_join_tolerance(self):
        # Documents the bug this guards against: frames / 30 misses the source by more than the join's tolerance.
        nominal = so.expected_join_duration([RANGE], 30.0)
        self.assertGreater(abs(nominal - self.true_span), 0.1)


if __name__ == '__main__':
    unittest.main()
