"""SegmentedVideoWriter forwards lut_path/lut_bake to whichever writer it opens; the NVENC one must accept them."""
import inspect
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from roop.video_stream import NVHardwareVideoWriter  # noqa: E402


def _cmd(lut_path, lut_bake):
    w = NVHardwareVideoWriter.__new__(NVHardwareVideoWriter)
    w.output_path, w.width, w.height, w.fps = os.path.join(HERE, "x.mp4"), 640, 360, 24.0
    w.audio_source, w.preset, w.bitrate, w.cq, w.threads = None, "p4", None, 19, None
    w.ffmpeg_params, w.colorspace, w.sar, w.dar = [], None, None, None
    w.lut_path, w.lut_bake = lut_path, lut_bake
    return w._command("hevc_nvenc")


class NvencWriterLutKwargs(unittest.TestCase):
    # A TestCase rather than bare pytest functions: the lut-filter check is
    # parametrized, which the unittest shim cannot run (it would skip it), and
    # test_phase_harness_contracts requires every module to be collectable by
    # `unittest discover`.
    def test_nvenc_writer_accepts_every_segment_writer_option(self):
        # The exact keys SegmentedVideoWriter._writer_options splats into the constructor.
        options = ("preset", "bitrate", "threads", "ffmpeg_params", "colorspace", "sar", "dar", "color",
                   "lut_path", "lut_bake")
        params = inspect.signature(NVHardwareVideoWriter.__init__).parameters
        self.assertEqual([o for o in options if o not in params], [])

    def test_lut_filter_only_when_baking(self):
        for bake, expect in ((True, True), (False, False)):
            with self.subTest(bake=bake), tempfile.TemporaryDirectory() as tmp:
                cube = os.path.join(tmp, "grade.cube")
                with open(cube, "w") as fh:
                    fh.write("LUT_3D_SIZE 2\n")
                joined = " ".join(_cmd(cube, bake))
                self.assertIs("lut3d=" in joined, expect)
                if expect:
                    self.assertIn("interp=tetrahedral", joined)


if __name__ == "__main__":
    unittest.main()
