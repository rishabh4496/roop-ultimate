"""The output writer must convert AND tag its colour space on every path.

The defect these cover: the scale-for-odd-dimensions branch and the colour
conversion were an if/elif, so an odd-sized render skipped the conversion
entirely and shipped a file whose color_space / color_primaries /
color_transfer / color_range were all `unknown` -- leaving the matrix to the
player's guess.  Measured through real encode/decode
(tests/measure_color_roundtrip.py, 1280x720 chart):

    ODD, scale only     mean|d| 1.139  max 5  all tags unknown   <- shipped
    ODD, scale+convert  mean|d| 1.028  max 4  bt709 on all four

These are argv tests rather than render tests because the argv is where the
defect lived: both arms produced a perfectly valid video file.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import roop.globals  # noqa: E402
from roop.ffmpeg_writer import FFMPEG_VideoWriter  # noqa: E402


def build(size, colorspace=None, env=None):
    """The argv the writer would spawn, without spawning it."""
    writer = FFMPEG_VideoWriter.__new__(FFMPEG_VideoWriter)
    writer.filename = "out.mp4"
    writer.codec = "libx264"
    writer.ext = "mp4"
    writer._size = size
    writer._fps = 25
    writer._crf = 20
    writer._audiofile = None
    writer._preset = "faster"
    writer._bitrate = None
    writer._logfile = None
    writer._threads = None
    writer._ffmpeg_params = None
    writer._colorspace = colorspace
    with mock.patch.dict(os.environ, env or {}, clear=False):
        return writer._build_cmd("libx264")


def vf_of(cmd):
    return cmd[cmd.index("-vf") + 1] if "-vf" in cmd else None


TAGS = ("-colorspace", "-color_primaries", "-color_trc", "-color_range")


class ColourFilterTest(unittest.TestCase):

    def test_even_dimensions_convert(self):
        vf = vf_of(build((640, 480)))
        self.assertEqual(vf, "colorspace=bt709:iall=bt601-6-625:fast=1")

    def test_odd_dimensions_scale_AND_convert(self):
        """The regression. Before the fix this was `scale=...` alone."""
        vf = vf_of(build((641, 481)))
        self.assertEqual(vf, "scale=640:480,colorspace=bt709:iall=bt601-6-625:fast=1")

    def test_scale_runs_before_the_conversion(self):
        vf = vf_of(build((641, 481)))
        self.assertLess(vf.index("scale="), vf.index("colorspace="),
                        "converting before resizing would convert pixels the "
                        "resampler then re-mixes across the matrix boundary")

    def test_every_converting_path_is_tagged(self):
        """A converted file with no tags leaves the matrix to the player's guess."""
        for size in ((640, 480), (641, 481), (640, 481), (641, 480)):
            cmd = build(size)
            for tag in TAGS:
                self.assertIn(tag, cmd, "%r lost %s" % (size, tag))
            self.assertEqual(cmd[cmd.index("-colorspace") + 1], "bt709")
            self.assertEqual(cmd[cmd.index("-color_range") + 1], "tv")

    def test_tags_name_the_same_matrix_the_filter_produces(self):
        cmd = build((640, 480))
        self.assertIn("colorspace=bt709", vf_of(cmd))
        for tag in ("-colorspace", "-color_primaries", "-color_trc"):
            self.assertEqual(cmd[cmd.index(tag) + 1], "bt709")

    def test_colorspace_off_disables_both_the_filter_and_the_tags(self):
        """`off` means the caller already owns the display-space conversion.

        Tagging bt709 while applying no conversion would be a worse lie than
        leaving the file untagged.
        """
        for value in ("off", "none", "passthrough", "0", "false"):
            cmd = build((640, 480), colorspace=value)
            self.assertIsNone(vf_of(cmd), value)
            for tag in TAGS:
                self.assertNotIn(tag, cmd, "%s still tagged %s" % (value, tag))

    def test_colorspace_off_still_scales_odd_dimensions(self):
        """yuv420p needs even dimensions; that is geometry, not colour."""
        cmd = build((641, 481), colorspace="off")
        self.assertEqual(vf_of(cmd), "scale=640:480")
        for tag in TAGS:
            self.assertNotIn(tag, cmd)

    def test_environment_override_is_honoured(self):
        cmd = build((640, 480), env={"ROOP_FFMPEG_COLORSPACE": "off"})
        self.assertIsNone(vf_of(cmd))
        cmd = build((640, 480), env={"ROOP_FFMPEG_COLORSPACE": "bt709"})
        self.assertIn("colorspace=bt709", vf_of(cmd))

    def test_explicit_constructor_argument_beats_the_environment(self):
        cmd = build((640, 480), colorspace="bt709",
                    env={"ROOP_FFMPEG_COLORSPACE": "off"})
        self.assertIn("colorspace=bt709", vf_of(cmd))

    def test_pix_fmt_stays_yuv420p(self):
        # Two -pix_fmt args: bgr24 describes the rawvideo INPUT, yuv420p the
        # encoded output. The output one is the last.
        cmd = build((640, 480))
        indices = [i for i, a in enumerate(cmd) if a == "-pix_fmt"]
        self.assertEqual(cmd[indices[0] + 1], "bgr24")
        self.assertEqual(cmd[indices[-1] + 1], "yuv420p")


class LosslessTripTest(unittest.TestCase):
    """What nobody touched must come out as it went in. The fast conversion of ffmpeg cuts decimals off on the way in and
    on the way out: the whole picture came out 1.7 levels darker (Y), swapped or not."""

    def test_a_picture_survives_reading_and_writing(self):
        import subprocess
        import tempfile

        import numpy as np
        from roop.ffmpeg_writer import FFMPEG_BINARY
        from roop.nvdec_reader import FFmpegVideoReader
        w, h = 320, 240
        y, x = np.mgrid[:h, :w]
        luma = (100 + 40 * x / w + 20 * y / h).astype(np.uint8)
        stripes = 15 * (x // 4 % 2)                                       # hard colour edges: smoothed on reading, they blur
        yuv = np.concatenate([p.ravel() for p in (luma, (100 + 50 * x / w - stripes).astype(np.uint8)[::2, ::2],
                                                  (150 - 40 * y / h + stripes).astype(np.uint8)[::2, ::2])])

        def planes(raw):
            return np.split(np.frombuffer(raw, np.uint8)[:yuv.size].astype(float), [w * h, w * h * 5 // 4])
        with tempfile.TemporaryDirectory() as tmp:
            clip = os.path.join(tmp, "in.mkv")
            subprocess.run([FFMPEG_BINARY, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                            "-i", "-", "-vf", "setparams=colorspace=smpte170m:range=tv", "-c:v", "ffv1", clip],
                           input=yuv.tobytes(), check=True)
            reader = FFmpegVideoReader(clip, w, h, 25, hwaccel=None, pix_fmt="bgr24", prefetch_depth=0)
            try:
                ok, picture = reader.read()
            finally:
                reader.release()
            self.assertTrue(ok)
            cmd = build((w, h))
            head, at = cmd[:cmd.index("-i") + 2], cmd.index("-sws_flags")
            tail = ["-vf", "scale=out_color_matrix=smpte170m:out_range=tv", *cmd[at:at + 2]]     # back into its own matrix
            got = subprocess.run([*head, *tail, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], input=picture.tobytes(),
                                 stdout=subprocess.PIPE, check=True).stdout
        for name, a, b in zip("YUV", planes(got), planes(yuv.tobytes())):
            self.assertLess(np.abs(a - b).mean(), 0.3, name)

    def test_a_full_range_video_keeps_its_colours(self):
        """Straight to 8 bits ffmpeg cut their decimals off: up to 0.85 levels in every frame of a full-range (phone) video."""
        import subprocess

        import numpy as np
        from roop.ffmpeg_path import EXACT_COLOURS
        from roop.ffmpeg_writer import FFMPEG_BINARY
        from roop.source_color import ColorPlan
        w, h = 256, 128
        rng = np.random.default_rng(0)
        blocks = np.clip(rng.integers(40, 200, (h // 2, w // 2, 1)) + rng.integers(-15, 16, (h // 2, w // 2, 3)), 0, 255)
        picture = blocks.astype(np.uint8).repeat(2, 0).repeat(2, 1)                  # one colour per 2x2 pixels, like the video
        for name, matrix, kr, kb in (("bt709", "bt709", .2126, .0722), ("smpte170m", "bt601", .299, .114)):
            b, g, r = blocks[..., 0], blocks[..., 1], blocks[..., 2]
            luma = kr * r + kb * b + (1 - kr - kb) * g
            want = (luma, (b - luma) / (2 - 2 * kb) + 128, (r - luma) / (2 - 2 * kr) + 128)
            raw = subprocess.run([FFMPEG_BINARY, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-i", "-",
                                  "-vf", ColorPlan(name, matrix, "pc", name, name).video_filter(), *EXACT_COLOURS, "-pix_fmt", "yuv420p",
                                  "-color_range", "pc", "-f", "rawvideo", "-"], input=picture.tobytes(), stdout=subprocess.PIPE, check=True).stdout
            for plane, got, exact in zip("YUV", np.split(np.frombuffer(raw, np.uint8).astype(float), [w * h, w * h * 5 // 4]), want):
                self.assertLess(abs(got.mean() - exact.mean()), 0.1, f"{name} {plane}")

    def test_both_hardware_paths_convert_exactly_too(self):
        from roop.ffmpeg_path import EXACT_COLOURS, EXACT_COLOURS_IN
        from roop.video_stream import NVHardwareVideoReader, NVHardwareVideoWriter
        reader, writer = (c.__new__(c) for c in (NVHardwareVideoReader, NVHardwareVideoWriter))
        vars(reader).update(video_path="a.mp4", start_frame=0, fps=25.0, hwaccel=None, frame_size=1)
        vars(writer).update(width=64, height=64, fps=25.0, audio_source=None, cq=14, bitrate=None, threads=None,
                            ffmpeg_params=[], output_path="b.mp4", preset="p5", color_plan=None)
        for cmd, flags in ((reader._command(), EXACT_COLOURS_IN), (writer._command("hevc_nvenc"), EXACT_COLOURS)):
            at = cmd.index("-sws_flags")
            self.assertEqual(tuple(cmd[at:at + 2]), flags)
            self.assertGreater(at, cmd.index("-i"))                      # an option of the output, not of the input


if __name__ == "__main__":
    unittest.main()
