"""Stage 4 mux fast path (2026-12-08): the video is never re-encoded, the audio is copied when the container can carry
it, and the file Stage 4 verifies is the file the user receives.

Real ffmpeg, real files, decode-level checks:
  * "no re-encode" = the delivered video's packets hash identically to the intermediate's (`-f hash` over `-c copy`);
  * "zero drift" = the delivered audio, decoded, cross-correlates against the source audio at the trim point with
    0 samples of offset at the HEAD and at the TAIL of the file (`benchmarks/tools/av_drift.py`; seeded noise, so one
    alignment is unambiguous).

Defects pinned here, each failing before the change:
  * an untrimmed render of an AVI source: the input `-ss 0` made FFmpeg answer "could not seek to position 0.000"
    and start the audio 1.3 s late; Stage 4 rejected the render;
  * a source whose audio codec the MP4 muxer refuses (WMV's wmav2): the copy failed and so did the render;
  * the synthetic-media label was a second remux AFTER verification that dropped the audio's end edit (5-21 ms of
    overrun on a trimmed render) - now written by the mux itself;
  * an AAC override track was always re-encoded (a generation of loss): now stream-copied, still sample-exact.
"""
import os
import subprocess
import sys
from unittest import mock

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(os.path.dirname(APP), "benchmarks", "tools")
for _p in (APP, TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import finalize_output as fo  # noqa: E402
from roop import util_ffmpeg  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary, ffprobe_binary  # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


FPS = 30
META = {"comment": "stage4 test label", "synthetic_media": "true"}


@pytest.fixture(scope="module")
def av_drift():
    if not ffmpeg_binary() or not ffprobe_binary():
        pytest.skip("ffmpeg/ffprobe not available")
    os.environ.setdefault("FFMPEG", ffmpeg_binary())
    os.environ.setdefault("FFPROBE", ffprobe_binary())
    import av_drift as mod
    mod.FFMPEG, mod.FFPROBE = ffmpeg_binary(), ffprobe_binary()
    return mod


def _ff(*args):
    subprocess.run([ffmpeg_binary(), "-hide_banner", "-y", "-v", "error", *args], check=True)


def _source(path, vcodec, acodec, rate=44100, seconds=10):
    _ff("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={FPS}:duration={seconds}", "-f", "lavfi", "-i",
        f"anoisesrc=color=pink:seed=7:sample_rate={rate}:duration={seconds}", *vcodec, "-g", str(FPS),
        "-pix_fmt", "yuv420p", *acodec, "-shortest", str(path))
    return str(path)


def _intermediate(path, frames):
    _ff("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={FPS}", "-frames:v", str(frames), "-c:v", "libx264",
        "-bf", "2", "-pix_fmt", "yuv420p", str(path))
    return str(path)


def _video_hash(path):
    return subprocess.run([ffmpeg_binary(), "-v", "error", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "hash",
                           "-hash", "sha256", "-"], capture_output=True, text=True, check=True).stdout.strip()


def _probe(path):
    import json
    out = subprocess.run([ffprobe_binary(), "-v", "error", "-show_entries",
                          "format_tags:stream=codec_type,codec_name", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    codecs = {s["codec_type"]: s["codec_name"] for s in data.get("streams", [])}
    return codecs, (data.get("format", {}).get("tags") or {})


def _finalize(tmp_path, src, trim, audio=None, metadata=META):
    start, end = trim
    frames = (end - start) if start is not None else 300
    inter = _intermediate(tmp_path / "inter.mp4", frames)
    before = _video_hash(inter)
    dest = str(tmp_path / "final.mp4")
    res = fo.finalize_render(inter, dest, audio_source=audio or src, video_source=src, trim_start=start,
                             trim_end=end, expected_frames=frames, metadata=metadata)
    return res, dest, before


def _assert_exact(av_drift, dest, audio, start_s):
    d = av_drift.measure(dest, audio, start_s, 3.0)
    assert d["head"]["score"] > 0.99 and d["tail"]["score"] > 0.99, d
    assert d["head"]["drift_samples"] == 0, d
    assert abs(d["tail"]["drift_samples"]) <= 1, d       # 1 sample = 0.021 ms, resampler rounding at the tail


@pytest.mark.parametrize("trim", [(None, None), (0, 300)])
def test_untrimmed_avi_source_keeps_its_audio_in_sync(tmp_path, av_drift, trim):
    src = _source(tmp_path / "src.avi", ["-c:v", "libx264"], ["-c:a", "libmp3lame"])
    res, dest, before = _finalize(tmp_path, src, trim)
    assert res["ok"], res["problems"]
    assert _video_hash(dest) == before, "the video was re-encoded"
    _assert_exact(av_drift, dest, src, 0.0)


def test_no_seek_option_reaches_ffmpeg_for_an_untrimmed_render():
    seen = []
    with mock.patch.object(util_ffmpeg, "run_ffmpeg", lambda a: seen.append(a) or True), \
         mock.patch.object(util_ffmpeg, "_stream_duration", lambda _p, _s: 4.0), \
         mock.patch.object(util_ffmpeg.util, "detect_fps", lambda _p: 30.0), \
         mock.patch.object(util_ffmpeg.util, "constant_frame_rate", lambda f: f), \
         mock.patch.object(util_ffmpeg.util, "audio_sample_rate", lambda _p: 48000):
        for start in (None, 0):
            assert util_ffmpeg.restore_audio("inter.mp4", "orig.avi", start, 120, "final.mp4")
    assert len(seen) == 2
    for cmd in seen:
        assert "-ss" not in cmd
        assert "-vsync" not in cmd                       # deprecated duplicate of -fps_mode
        assert cmd[cmd.index("-c:v") + 1] == "copy" and cmd[cmd.index("-c:a") + 1] == "copy"
        assert cmd[cmd.index("-movflags") + 1] == "+faststart"


@pytest.mark.parametrize("trim", [(31, 271), (149, 300)])
def test_audio_the_mp4_cannot_carry_is_encoded_not_a_failed_render(tmp_path, av_drift, trim):
    src = _source(tmp_path / "src.wmv", ["-c:v", "wmv2"], ["-c:a", "wmav2"])
    res, dest, before = _finalize(tmp_path, src, trim)
    assert res["ok"], res["problems"]
    assert _video_hash(dest) == before, "the video was re-encoded"
    assert _probe(dest)[0] == {"video": "h264", "audio": "aac"}
    from roop import vfr_timing     # WMV: the picture starts a few hundredths after the sound, so frame k is not at k / FPS
    d = av_drift.measure(dest, src, float(vfr_timing.probe_source_timing(src).pts[trim[0]]), 3.0)
    assert abs(d["head"]["drift_ms"]) < 1.0 and abs(d["tail"]["drift_ms"]) < 1.0, d   # AAC re-encode: sub-ms


@pytest.mark.parametrize("trim", [(None, None), (31, 271), (149, 300)])
def test_the_label_is_written_by_the_mux_and_the_verified_file_is_exact(tmp_path, av_drift, trim):
    src = _source(tmp_path / "src.mp4", ["-c:v", "libx264"], ["-c:a", "aac", "-b:a", "160k"])
    res, dest, before = _finalize(tmp_path, src, trim)
    assert res["ok"] and res["labelled"], res["problems"]
    codecs, tags = _probe(dest)
    assert codecs == {"video": "h264", "audio": "aac"}
    assert tags.get("synthetic_media") == "true" and tags.get("comment") == META["comment"]
    assert _video_hash(dest) == before, "the video was re-encoded"
    # The old post-verification label remux left the trimmed audio 5-21 ms past the video; the mux leaves it exact.
    assert abs(res["verify"]["audio_overrun_ms"]) < 1.0, res["verify"]
    _assert_exact(av_drift, dest, src, (trim[0] or 0) / FPS)


def test_without_metadata_nothing_is_labelled(tmp_path):
    src = _source(tmp_path / "src.mp4", ["-c:v", "libx264"], ["-c:a", "aac"], seconds=4)
    inter = _intermediate(tmp_path / "inter.mp4", 120)
    dest = str(tmp_path / "final.mp4")
    res = fo.finalize_render(inter, dest, audio_source=src, video_source=src, trim_start=None, trim_end=None,
                             expected_frames=120)
    assert res["ok"] and not res["labelled"]
    assert "synthetic_media" not in _probe(dest)[1]


@pytest.mark.parametrize("trim", [(None, None), (31, 271), (149, 300)])
def test_an_aac_override_track_is_stream_copied_and_sample_exact(tmp_path, av_drift, trim):
    target = _source(tmp_path / "target.mp4", ["-c:v", "libx264"], ["-c:a", "aac"])
    dub = str(tmp_path / "dub.m4a")
    _ff("-f", "lavfi", "-i", "anoisesrc=color=brown:seed=11:sample_rate=48000:duration=12", "-c:a", "aac",
        "-b:a", "160k", dub)
    with mock.patch.object(util_ffmpeg, "mux_with_audio_track",
                           side_effect=AssertionError("an AAC dub must not be re-encoded")):
        res, dest, before = _finalize(tmp_path, target, trim, audio=dub)
    assert res["ok"], res["problems"]
    assert _video_hash(dest) == before
    _assert_exact(av_drift, dest, dub, (trim[0] or 0) / FPS)


def test_a_wav_override_is_still_delivered_as_aac(tmp_path, av_drift):
    target = _source(tmp_path / "target.mp4", ["-c:v", "libx264"], ["-c:a", "aac"])
    dub = str(tmp_path / "dub.wav")
    _ff("-f", "lavfi", "-i", "anoisesrc=color=brown:seed=11:sample_rate=48000:duration=12", "-c:a", "pcm_s16le", dub)
    res, dest, before = _finalize(tmp_path, target, (31, 271), audio=dub)
    assert res["ok"], res["problems"]
    assert _probe(dest)[0]["audio"] == "aac", "PCM in an MP4 (`ipcm`) does not play in a browser"
    assert _video_hash(dest) == before


def test_core_labels_through_the_mux_and_only_falls_back_when_it_did_not():
    """The caller wiring: core passes the label tags to Stage 4 and skips the second remux when Stage 4 wrote them."""
    src = open(os.path.join(APP, "roop", "core.py"), encoding="utf-8").read()
    assert "metadata=_synth.metadata_tags() if _synth.label_enabled() else None" in src
    assert "synthetic_label.label_enabled() and not (_fin or {}).get('labelled')" in src
