"""shot_feed: SAM 2 windows built in memory.

Windowing (spans, overlap, size), ArrayFeed values and the sharpness score, and VideoFeed against the render
pipeline's own capture: frame numbers, a trim that starts after frame 0, B-frames, two overlapping windows, an
earlier window read after a later one, variable frame rate, a short stream, and no file written. The clips are
ffmpeg-generated in a temporary folder. Each frame's brightness steps with its number, so an off-by-one shows.
"""
import gc
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import shot_feed as sf  # noqa: E402
from roop import vfr_timing  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary  # noqa: E402

CUDA = torch.cuda.is_available()
FRAMES = 120
_LEVELS = "geq=lum='16+5*mod(N\\,40)':cb=128:cr=128"


def _clip(path, frames=FRAMES, vf="", extra=("-bf", "2", "-g", "30")):
    chain = _LEVELS + (f",{vf}" if vf else "")
    subprocess.run([ffmpeg_binary(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=black:s=320x240:r=25:d={frames / 25}", "-vf", chain,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", *extra, str(path)], check=True)
    return str(path)


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("shot_feed_clips")
    return {
        "cfr": _clip(d / "cfr.mp4"),
        "short": _clip(d / "short.mp4", frames=50),
        "vfr": _clip(d / "vfr.mp4", vf="select=not(eq(mod(n\\,3)\\,1))", extra=("-fps_mode", "passthrough",
                                                                             "-bf", "2", "-g", "30")),
    }


def _cv2_frames(path, first, count):
    """Ground truth: the frames read straight through cv2, the way the SAM 2 pass has always read them."""
    cap = cv2.VideoCapture(path)
    out = []
    for i in range(first + count):
        ok, frame = cap.read()
        if not ok:
            break
        if i >= first:
            out.append(frame)
    cap.release()
    return out


def _reference(frames, size, **kw):
    return sf.ArrayFeed(frames, size=size, device="cpu", **kw)


def test_windows_cover_overlap_and_fit():
    for size, overlap in [(450, 15), (40, 15), (31, 15), (100, 1), (7, 3)]:
        for first in (0, 7):
            for n in list(range(1, 3 * size + 2)) + [10 * size + 3]:
                last = first + n - 1
                spans = sf.windows(first, last, size, overlap)
                assert spans[0][0] == first and spans[-1][1] == last
                for a, b in spans:
                    assert 1 <= b - a + 1 <= size
                for (a1, b1), (a2, b2) in zip(spans, spans[1:]):
                    assert a1 < a2 and b1 < b2
                    assert b1 - a2 + 1 == overlap          # neighbours share exactly `overlap` frames
                if len(spans) > 1:
                    assert spans[-1][1] - spans[-2][1] >= overlap + 1   # the last window is not all overlap


def test_windows_rejects_bad_input():
    with pytest.raises(ValueError):
        sf.windows(0, 100, size=30, overlap=15)
    with pytest.raises(ValueError):
        sf.windows(5, 4)


def test_array_feed_values_gray_and_times():
    frames = [np.full((40, 60, 3), (10 * i, 20, 200), np.uint8) for i in range(5)]    # BGR: B=10i, G=20, R=200
    w = _reference(frames, 32).read(1, 3)
    assert w.first == 1 and w.images.shape == (3, 3, 32, 32) and w.images.dtype == torch.uint8
    for k in range(3):
        expected = torch.tensor([200, 20, 10 * (k + 1)], dtype=torch.uint8).view(3, 1, 1)
        assert torch.equal(w.images[k], expected.expand(3, 32, 32))
    g = w.gray(2)
    rgb = [200, 20, 20]
    assert g.dtype == np.uint8 and g.shape == (32, 32) and g.flags["C_CONTIGUOUS"]
    assert int(g[0, 0]) == round(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
    np.testing.assert_allclose(w.times, (1 + np.arange(3)) / 30.0)
    assert w.sharp.shape == (3, sf.GRID, sf.GRID) and w.sharp.dtype == np.float32


def test_sharp_picture_scores_above_blurred_copy():
    rng = np.random.default_rng(3)
    sharp = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (9, 9), 3)
    w = _reference([sharp, blurred], 256).read(0, 1)
    assert w.sharp[0].mean() > w.sharp[1].mean() * 3


def test_short_array_returns_fewer_frames():
    frames = [np.zeros((8, 8, 3), np.uint8) for _ in range(10)]
    feed = _reference(frames, 16)
    assert len(feed.read(5, 20).images) == 5
    empty = feed.read(12, 14)
    assert len(empty.images) == 0 and empty.sharp.shape == (0, sf.GRID, sf.GRID) and empty.times.shape == (0,)


def test_video_frames_match_capture_with_trim_and_b_frames(clips):
    feed = sf.VideoFeed(clips["cfr"], frame_start=10, frame_count=60, size=64, device="cpu")
    w = feed.read(0, 19)
    ref = _reference(_cv2_frames(clips["cfr"], 10, 20), 64).read(0, 19)
    assert feed.shape == (240, 320)
    assert torch.equal(w.images, ref.images)
    np.testing.assert_allclose(w.sharp, ref.sharp, rtol=1e-5)
    np.testing.assert_allclose(w.times, (10 + np.arange(20)) / 25.0)
    feed.close()


def test_overlapping_windows_decode_each_frame_once(clips, monkeypatch):
    taken = []
    original = sf._CaptureDecoder.take

    def counting_take(self, k):
        out = original(self, k)
        taken.append(len(out))
        return out

    monkeypatch.setattr(sf._CaptureDecoder, "take", counting_take)
    ref = _reference(_cv2_frames(clips["cfr"], 10, 60), 48)
    feed = sf.VideoFeed(clips["cfr"], frame_start=10, frame_count=60, size=48, device="cpu")
    spans = sf.windows(0, 59, size=40, overlap=15)
    assert len(spans) == 2
    for a, b in spans:
        w = feed.read(a, b)
        assert torch.equal(w.images, ref.read(a, b).images)
    assert sum(taken) == 60                    # the 15 overlap frames came from the previous window's tail
    feed.close()


def test_earlier_window_read_after_later_one_is_exact(clips):
    ref = _reference(_cv2_frames(clips["cfr"], 10, 60), 48)
    feed = sf.VideoFeed(clips["cfr"], frame_start=10, frame_count=60, size=48, device="cpu")
    late = feed.read(25, 59)
    early = feed.read(0, 39)
    assert torch.equal(late.images, ref.read(25, 59).images)
    assert torch.equal(early.images, ref.read(0, 39).images)
    feed.close()


def test_variable_frame_rate_clip_gives_true_times(clips):
    path = clips["vfr"]
    timing = vfr_timing.probe_source_timing(path)
    assert timing is not None and timing.is_vfr
    feed = sf.VideoFeed(path, size=32, device="cpu")
    w = feed.read(0, 9)
    np.testing.assert_allclose(w.times, [float(p) for p in timing.pts[:10]])
    ref = _reference(_cv2_frames(path, 0, 10), 32).read(0, 9)
    assert torch.equal(w.images, ref.images)
    feed.close()


def test_short_stream_and_keep_going(clips):
    feed = sf.VideoFeed(clips["short"], size=32, device="cpu")
    assert len(feed.read(40, 99).images) == 10
    assert len(feed.read(60, 70).images) == 0
    feed.close()
    ticks = {"n": 0}

    def stop_after_two_chunks():
        ticks["n"] += 1
        return ticks["n"] <= 2

    stopped = sf.VideoFeed(clips["cfr"], size=32, device="cpu", keep_going=stop_after_two_chunks)
    assert len(stopped.read(0, 39).images) == 2 * sf.CHUNK
    stopped.close()


def test_rotated_clip_gives_raw_frames_as_capture_does(clips, tmp_path):
    rotated = tmp_path / "rot.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-y", "-display_rotation:v:0", "90", "-i", clips["cfr"],
                    "-c", "copy", str(rotated)], check=True)
    frame = _cv2_frames(str(rotated), 0, 1)[0]
    feed = sf.VideoFeed(str(rotated), size=32, device="cpu")
    assert feed.shape == frame.shape[:2]
    feed.close()


def test_no_file_is_written(clips, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    def listing():
        return sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    before = listing()
    feed = sf.VideoFeed(clips["cfr"], size=32, device="cpu")
    for a, b in sf.windows(0, FRAMES - 1, size=50, overlap=15):
        feed.read(a, b)
    feed.close()
    assert listing() == before


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.gpu
def test_gpu_memory_is_flat_over_many_windows():
    rng = np.random.default_rng(5)
    frames = rng.integers(0, 256, (1200, 96, 96, 3), dtype=np.uint8)
    feed = sf.ArrayFeed(frames, size=128, device="cuda")
    seen = []
    for a, b in sf.windows(0, 1199, 150, 15):
        w = feed.read(a, b)
        del w
        gc.collect()
        seen.append(torch.cuda.memory_allocated())
    assert len(set(seen[2:])) == 1


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
@pytest.mark.gpu
def test_video_on_gpu_matches_cpu_within_rounding(clips):
    cpu = sf.VideoFeed(clips["cfr"], size=64, device="cpu").read(0, 9).images
    gpu = sf.VideoFeed(clips["cfr"], size=64, device="cuda").read(0, 9).images
    assert gpu.is_cuda
    assert int((gpu.cpu().int() - cpu.int()).abs().max()) <= 1


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
