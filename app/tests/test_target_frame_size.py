"""The target list carries the media's own width and height.

/api/target/preview may answer with a picture reduced to 1280 px, while masks and protection zones are read in
the frame's own pixels. Without the real size a zone drawn on a 4K clip was saved at a third of its position.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import api  # noqa: E402


class _Entry:
    def __init__(self, filename):
        self.filename = filename
        self.media_id = "m-size"
        self.startframe = 0
        self.endframe = 1
        self.fps = 0


class TargetFrameSize(unittest.TestCase):
    def setUp(self):
        self.old = list(api.list_files_process)
        self.old_fps = api.state.current_video_fps
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        api.list_files_process[:] = self.old
        api.state.current_video_fps = self.old_fps
        self.tmp.cleanup()

    def _entry(self, name):
        entry = _Entry(os.path.join(self.tmp.name, name))
        api.list_files_process[:] = [entry]
        api._refresh_target_frames(0)
        return api._target_entry_dict(entry)

    def test_image_wider_than_the_preview(self):
        cv2.imwrite(os.path.join(self.tmp.name, "wide.png"), np.zeros((1080, 1920, 3), np.uint8))
        d = self._entry("wide.png")
        self.assertEqual((d["width"], d["height"]), (1920, 1080))

    def test_video_size_comes_from_the_probe(self):
        path = os.path.join(self.tmp.name, "clip.mp4")
        open(path, "wb").close()
        with mock.patch("roop.capturer._probe_video", return_value={"w": 3840, "h": 2160}), \
                mock.patch.object(api, "get_video_frame_total", return_value=10), \
                mock.patch.object(api.util, "detect_fps", return_value=30):
            d = self._entry("clip.mp4")
        self.assertEqual((d["width"], d["height"]), (3840, 2160))

    def test_unknown_size_is_zero_not_a_guess(self):
        with open(os.path.join(self.tmp.name, "broken.png"), "wb") as f:
            f.write(b"not a picture")
        d = self._entry("broken.png")
        self.assertEqual((d["width"], d["height"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
