"""SeedVR2 after the swap: size, Stop, rotation, sound and failure, with a stand-in for the model."""
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import psutil
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import post_swap  # noqa: E402
import roop.globals as G  # noqa: E402
from roop.ffmpeg_writer import FFMPEG_BINARY  # noqa: E402
from roop.finalize_output import color_tags, probe_container  # noqa: E402
from roop.util_ffmpeg import display_rotation  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(post_swap, "_progress", {})
    monkeypatch.setattr(G, "processing", False)


def _clip(path, *extra):
    subprocess.run([FFMPEG_BINARY, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=160x96:r=10:d=1", "-f", "lavfi",
                    "-i", "sine=d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", *extra, "-c:a", "aac", str(path)], check=True)
    return str(path)


def _enlarge(seen):
    def run(src, dst, short, keep_going):
        seen.append((src, short))
        # noautorotate is NOT passed: like SeedVR2's own reader, a rotation tag would turn the picture
        subprocess.run([FFMPEG_BINARY, "-v", "error", "-y", "-i", src, "-an", "-vf", "scale=iw*2:ih*2", "-colorspace",
                        "unknown", "-color_primaries", "unknown", "-color_trc", "unknown", dst], check=True)
        return True
    return run


@pytest.mark.parametrize("w,h,short", [(640, 360, 720), (1280, 720, 1080), (1920, 1080, 1080), (1080, 1920, 1080),
                                       (3840, 2160, 2160), (201, 101, 202)])
def test_short_side(w, h, short):
    assert post_swap._seedvr2_short_side(w, h) == short


def test_video_keeps_sound_frames_and_rotation(monkeypatch, tmp_path):
    plain = _clip(tmp_path / "plain.mp4", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709")
    path = str(tmp_path / "phone.mp4")
    subprocess.run([FFMPEG_BINARY, "-v", "error", "-y", "-display_rotation:v:0", "90", "-i", plain, "-c", "copy", path], check=True)
    turned = display_rotation(path)
    assert turned
    seen = []
    monkeypatch.setattr(post_swap, "seedvr2_run", _enlarge(seen))
    post_swap._run_post_swap_upscale([path], "seedvr2")
    after = probe_container(path)
    assert "error" not in post_swap._progress and seen[0][1] == 192
    assert (after["video"]["width"], after["video"]["height"], after["video"]["frames"]) == (320, 192, 10)
    assert color_tags(after)["color_space"] == "bt709"
    assert after["audio"] and display_rotation(path) == turned
    assert sorted(os.listdir(tmp_path)) == ["phone.mp4", "plain.mp4"] and G.processing is False


def test_picture_is_replaced(monkeypatch, tmp_path):
    path = str(tmp_path / "a.jpg")
    cv2.imwrite(path, np.full((40, 60, 3), 90, np.uint8))
    monkeypatch.setattr(post_swap, "seedvr2_run",
                        lambda s, d, short, k: cv2.imwrite(d, cv2.resize(cv2.imread(s), (120, 80))))
    post_swap._run_post_swap_upscale([path], "seedvr2")
    assert cv2.imread(path).shape == (80, 120, 3) and os.listdir(tmp_path) == ["a.jpg"]


def test_failure_keeps_the_swap_and_says_so(monkeypatch, tmp_path):
    path = _clip(tmp_path / "a.mp4")
    before = open(path, "rb").read()

    def broken(*_):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(post_swap, "seedvr2_run", broken)
    post_swap._run_post_swap_upscale([path], "seedvr2")
    assert open(path, "rb").read() == before and "out of memory" in post_swap._progress["error"]
    assert os.listdir(tmp_path) == ["a.mp4"]


def test_not_installed(monkeypatch, tmp_path):
    monkeypatch.setattr(post_swap, "__file__", str(tmp_path / "post_swap.py"))
    with pytest.raises(RuntimeError, match="setup_sidecar"):
        post_swap.seedvr2_run("a", "b", 720)


def test_stop_ends_the_runner_and_its_child(monkeypatch, tmp_path):
    (tmp_path / "sidecar_seedvr2" / ".venv").mkdir(parents=True)
    pid = tmp_path / "pid"
    (tmp_path / "sidecar_seedvr2" / "run_seedvr2.py").write_text(
        "import subprocess,sys\n"
        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
        f"open({str(pid)!r},'w').write(str(p.pid))\np.wait()\n")
    monkeypatch.setattr(post_swap, "__file__", str(tmp_path / "post_swap.py"))
    end = time.time() + 20
    assert post_swap.seedvr2_run("a", "b", 720, lambda: time.time() < end and not (pid.exists() and pid.read_text())) is False
    assert not psutil.pid_exists(int(pid.read_text()))


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
