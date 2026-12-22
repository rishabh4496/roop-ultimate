"""P6D: the finished file has every frame at its own time, the sound where the source has it, and a signed account of both."""
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP not in sys.path:
    sys.path.insert(0, APP)

import post_swap  # noqa: E402
import roop.globals  # noqa: E402
from roop import capturer, finalize_output as fo, provenance_v2, vfr_timing  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary, ffprobe_binary  # noqa: E402

FPS = 30


def ff(*args):
    subprocess.run([ffmpeg_binary(), "-y", "-v", "error", *map(str, args)], check=True)


def pattern(path, frames, *options):
    ff("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={FPS}", "-frames:v", frames, "-c:v", "libx264", "-pix_fmt", "yuv420p",
       *options, path)
    return str(path)


def shown(path):
    """When a player shows each frame, independently of the code under test."""
    out = subprocess.run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return sorted(float(line.split(",")[0]) for line in out.split() if "D" not in line.split(",")[1])


def off(path, source, step=1):
    """The furthest any frame is from its place in the source, both counted from the first frame (an MKV cannot start
    before 0, so its picture and sound start together a little later)."""
    a, b = shown(path)[::step], shown(source)
    return max(abs((x - a[0]) - (y - b[0])) for x, y in zip(a, b, strict=True))


def first(path, stream, chain, key, level):
    """Time of the first moment `key` is above `level`."""
    kind = "a" if stream.startswith("0:a") else "v"
    out = subprocess.run([ffmpeg_binary(), "-v", "error", "-copyts", "-i", str(path), "-map", stream, f"-{kind}f",
                          f"{chain},{'a' if kind == 'a' else ''}metadata=print:key={key}:file=-", *(
                              [] if kind == "a" else ["-fps_mode", "passthrough"]), "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stdout
    at = None
    for line in out.splitlines():
        if "pts_time:" in line:
            at = float(line.split("pts_time:")[1])
        elif key in line and "-inf" not in line and float(line.split("=")[1]) > level:
            return at
    raise AssertionError(f"nothing above {level} in {path}")


def click_after_flash(path):
    flash = first(path, "0:v:0", "signalstats", "lavfi.signalstats.YAVG", 150)
    click = first(path, "0:a:0", "aresample=48000,asetnsamples=48,astats=metadata=1:reset=1",
                  "lavfi.astats.Overall.Peak_level", -12)
    return (click - flash) * 1000


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    """A flash on frame 60 with a click at the same moment, and a clip with uneven frames."""
    folder = tmp_path_factory.mktemp("media")
    ff("-f", "lavfi", "-i", f"color=black:s=160x120:r={FPS}:d=5,drawbox=c=white:t=fill:enable='eq(n,60)'", "-c:v", "libx264",
       "-bf", "2", "-pix_fmt", "yuv420p", folder / "flash.mp4")
    ff("-f", "lavfi", "-i", "aevalsrc='if(between(t,2,2.01),0.9*sin(2*PI*2000*t),0)':s=48000:d=5", "-c:a", "aac", "-b:a", "192k",
       folder / "click.m4a")
    ff("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={FPS}", "-f", "lavfi", "-t", "3", "-i", "sine=frequency=440", "-vf",
       "settb=1/90000,setpts='N*3000+900*mod(N,3)'", "-frames:v", "90", "-fps_mode", "passthrough", "-enc_time_base:v", "1/90000",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", folder / "uneven.mp4")
    return folder


def render(tmp_path, source, frames, *, trim=None, ext=".mp4", **options):
    """What finalization makes of an encoder file that holds `frames` frames of the source at an even rate."""
    temp, out = tmp_path / f"r__temp{ext}", tmp_path / f"r{ext}"
    lo = trim[0] if trim else 0
    ff("-i", source, "-map", "0:v:0", "-vf", f"select='between(n,{lo},{lo + frames - 1})',setpts=N/{FPS}/TB", "-r", FPS,
       "-frames:v", frames, "-c:v", "libx264", "-pix_fmt", "yuv420p", temp)
    result = fo.finalize_render(str(temp), str(out), audio_source=str(source), video_source=str(source), trim_start=lo,
                                trim_end=lo + frames, expected_frames=frames, **options)
    return result, out


# -- frames

def test_a_clip_cut_without_reencoding_counts_only_the_frames_a_player_shows(tmp_path):
    whole = pattern(tmp_path / "whole.mp4", 120, "-g", "60", "-bf", "2")
    cut = tmp_path / "cut.mp4"
    ff("-ss", "1.05", "-i", whole, "-c", "copy", cut)
    count = fo.verify_full_decode(str(cut))["frames"]
    assert fo.probe_container(str(cut))["video"]["frames"] > count, "the cut hides no frame, so it proves nothing"
    assert capturer.get_video_frame_total(str(cut)) == count
    assert vfr_timing.probe_source_timing(str(cut)).frames == count


@pytest.mark.parametrize("ext", [".mp4", ".mkv"])
def test_uneven_frames_keep_their_times_in_every_container(tmp_path, media, ext):
    result, out = render(tmp_path, media / "uneven.mp4", 90, ext=ext)
    assert result["ok"], result["problems"]
    assert result["vfr"]["retimed"]
    assert off(out, media / "uneven.mp4") <= 0.001


def test_a_missing_frame_is_found_in_a_container_that_states_no_count(tmp_path):
    source = pattern(tmp_path / "s.mp4", 40)
    temp = pattern(tmp_path / "m__temp.mkv", 39)
    result = fo.finalize_render(temp, str(tmp_path / "m.mkv"), audio_source=None, video_source=source, trim_start=0, trim_end=40,
                                expected_frames=40)
    assert not result["ok"] and any("39" in p and "40" in p for p in result["problems"])


def test_the_decode_counts_what_comes_out_and_refuses_a_cut_off_file(tmp_path, media):
    times = []
    whole = fo.verify_full_decode(str(media / "uneven.mp4"), times)
    assert whole["ok"] and whole["frames"] == 90 == len(times) and whole["audio_rate"] == 44100
    assert abs(whole["audio_samples"] / 44100 - 3) < 0.05
    assert str(media) not in whole["command"]
    source = pattern(tmp_path / "a.mkv", 90)
    broken = tmp_path / "b.mkv"
    broken.write_bytes(Path(source).read_bytes()[:-20000])
    result = fo.verify_full_decode(str(broken))
    assert not result["ok"] or result["frames"] < 90


def test_times_that_repeat_or_stray_from_the_source_are_faults():
    even = [Fraction(k, 30) for k in range(5)]
    late = even[:2] + [even[2] + Fraction(1, 100)] + even[3:]
    assert fo.check_times(even, even, True)["problems"] == []
    assert fo.check_times(late, even, True)["problems"]
    assert fo.check_times(late, even, False) == {"against": "source", "max_error_ms": 10.0, "problems": []}
    assert fo.check_times([even[0], even[0]], None, False)["problems"]


# -- sound

@pytest.mark.parametrize("trim", [None, (31, 91)], ids=["whole", "trimmed"])
@pytest.mark.parametrize("ext", [".mp4", ".ts"])
@pytest.mark.parametrize("picture_late, sound_late", [(0.1, 0), (0, 0.2)], ids=["picture late", "sound late"])
def test_sound_and_picture_stay_as_far_apart_as_in_the_source(tmp_path, media, picture_late, sound_late, ext, trim):
    source = tmp_path / f"source{ext}"
    ff("-itsoffset", picture_late, "-i", media / "flash.mp4", "-itsoffset", sound_late, "-i", media / "click.m4a", "-map", "0:v",
       "-map", "1:a", "-c", "copy", source)
    result, out = render(tmp_path, source, trim[1] - trim[0] if trim else 150, trim=trim)
    assert result["ok"], result["problems"]
    assert abs(click_after_flash(out) - click_after_flash(source)) < 3


@pytest.mark.parametrize("ext", [".mp4", ".mkv"])
def test_a_range_that_starts_before_the_sound_keeps_the_silence(tmp_path, ext):
    """The sound starts at 2.0 s, the range at 1.0 s; flash and click are both at 2.5 s."""
    source = tmp_path / "late.mp4"
    ff("-f", "lavfi", "-i", f"color=black:s=160x120:r={FPS}:d=5,drawbox=c=white:t=fill:enable='eq(n,75)'", "-itsoffset", "2", "-f",
       "lavfi", "-i", "aevalsrc='if(between(t,0.5,0.51),0.9*sin(2*PI*2000*t),0)':s=48000:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "192k", source)
    result, out = render(tmp_path, source, 90, trim=(30, 120), ext=ext)
    assert result["ok"], result["problems"]
    assert abs(click_after_flash(out) - click_after_flash(source)) < 25        # an AAC packet is 21 ms


@pytest.mark.parametrize("delay, trim", [(0, (90, 150)), (3, (0, 60))], ids=["after the sound", "before the sound"])
def test_a_range_without_sound_is_finished_without_sound_and_says_so(tmp_path, delay, trim):
    source = tmp_path / "part.mp4"
    ff("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={FPS}:duration=5", "-itsoffset", delay, "-f", "lavfi", "-t", "2", "-i", "sine",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", source)
    result, out = render(tmp_path, source, 60, trim=trim)
    assert result["ok"], result["problems"]
    assert fo.probe_container(str(out))["audio"] is None and any("no sound in this range" in n for n in result["notes"])


@pytest.mark.parametrize("slip", [0, 100, -100])
@pytest.mark.parametrize("codec", ["aac", "wmav2"])
@pytest.mark.parametrize("picture_late, sound_late", [(0.1, 0), (0, 0.2)], ids=["picture late", "sound late"])
def test_an_audio_shift_or_a_new_encode_works_with_a_late_start(tmp_path, media, picture_late, sound_late, codec, slip):
    source = tmp_path / "source.mkv"
    ff("-i", media / "click.m4a", "-c:a", codec, "-b:a", "192k", tmp_path / "a.mka")
    ff("-itsoffset", picture_late, "-i", media / "flash.mp4", "-itsoffset", sound_late, "-i", tmp_path / "a.mka", "-map", "0:v",
       "-map", "1:a", "-c", "copy", source)
    result, out = render(tmp_path, source, 150, audio_offset_ms=slip)
    assert result["ok"], result["problems"]
    assert abs(click_after_flash(out) - click_after_flash(source) - slip) < 3


def test_a_container_without_frame_times_is_left_as_it_is(tmp_path, media):
    silent = pattern(tmp_path / "silent.avi", 90)
    before = Path(silent).read_bytes()
    report = vfr_timing.retime_intermediate(silent, str(media / "uneven.mp4"), None, 90)
    assert not report["retimed"] and "cannot carry" in report["reason"] and Path(silent).read_bytes() == before


def test_sound_that_stops_early_is_not_published(tmp_path, media):
    def short(temp, source, start, end, destination):
        ff("-i", temp, "-t", "1.5", "-i", source, "-map", "0:v", "-map", "1:a", "-c", "copy", destination)
        return True
    result, out = render(tmp_path, media / "uneven.mp4", 90, mux=short)
    assert not result["ok"] and any("sound are missing" in p for p in result["problems"])


# -- what is written into the file

def test_the_place_of_filming_is_left_out_and_the_rest_stays(tmp_path):
    source = tmp_path / "phone.mov"
    plain = pattern(tmp_path / "plain.mp4", 30)
    ff("-i", plain, "-f", "lavfi", "-t", "1", "-i", "sine", "-c:v", "copy", "-c:a", "aac", "-movflags", "+use_metadata_tags",
       "-metadata", "com.apple.quicktime.location.ISO6709=+10.0000+020.0000/", "-metadata", "location=+10.0000+020.0000/",
       "-metadata", "title=My clip", source)
    result, out = render(tmp_path, source, 30, metadata={"synthetic_media": "true"})
    assert result["ok"], result["problems"]
    tags = subprocess.run([ffprobe_binary(), "-v", "error", "-show_entries", "format_tags", str(out)], capture_output=True,
                          text=True, check=True).stdout
    assert "My clip" in tags and "synthetic_media" in tags
    assert "+10.0000" not in tags and b"+10.0000+020.0000" not in out.read_bytes()


def test_only_the_first_audio_track_is_kept_and_the_render_says_so(tmp_path):
    source = tmp_path / "two.mp4"
    ff("-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={FPS}:duration=1", "-f", "lavfi", "-t", "1", "-i", "sine", "-f", "lavfi", "-t",
       "1", "-i", "sine=frequency=880", "-map", "0", "-map", "1", "-map", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", source)
    result, out = render(tmp_path, source, 30)
    assert result["ok"] and any("2 audio tracks" in note for note in result["notes"])
    assert fo.export_receipt(str(out))["audio_tracks"] == {"kept": 1, "source": 2}


# -- the receipt

def test_the_receipt_states_what_was_decoded_and_is_signed_with_the_file(tmp_path, media, monkeypatch):
    monkeypatch.setattr(provenance_v2, "local_signing_key_path", lambda: tmp_path / "keys" / "provenance.key")
    result, out = render(tmp_path, media / "uneven.mp4", 90)
    assert result["ok"], result["problems"]
    receipt = fo.export_receipt(str(out))
    assert (receipt["frames"], receipt["width"], receipt["height"], receipt["rotation"]) == (90, 160, 120, 0)
    assert receipt["timing"] == {"against": "source", "max_error_ms": 0.0}
    signed = provenance_v2.publish_local_receipt(str(out), disclosure="AI", generator_version="t", settings={"export": receipt})
    assert signed["status"] == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    manifest = json.loads(Path(f"{out}.provenance.json").read_text(encoding="utf-8"))["manifest"]
    assert manifest["settings"]["export"] == receipt and manifest["sha256"] == receipt["output_sha256"]


def test_a_file_that_changed_after_its_check_is_not_signed(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance_v2, "local_signing_key_path", lambda: tmp_path / "keys" / "provenance.key")
    video = pattern(tmp_path / "v.mp4", 30)
    receipt = fo.export_receipt(video)
    pattern(video, 31)
    with pytest.raises(ValueError, match="changed between"):
        provenance_v2.publish_local_transaction([video], disclosure="AI", generator_version="t", exports={"v.mp4": receipt})


@pytest.mark.parametrize("name", ["still.png", "still.jpg", "still.webp"])
def test_a_cut_off_picture_gets_no_receipt(tmp_path, name):
    import numpy as np
    from PIL import Image
    path = tmp_path / name
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (200, 200, 3), np.uint8)).save(path)
    assert fo.export_receipt(str(path))["frames"] == 1
    path.write_bytes(path.read_bytes()[:-15000])
    with pytest.raises(ValueError, match="not a whole"):
        fo.export_receipt(str(path))


# -- passes that run on the finished video

@pytest.fixture
def finished(tmp_path, media, monkeypatch):
    monkeypatch.setattr(roop.globals, "processing", True)
    monkeypatch.setattr(roop.globals, "video_quality", 20)
    monkeypatch.setitem(post_swap._progress, "error", None)
    result, out = render(tmp_path, media / "uneven.mp4", 90)
    assert result["ok"], result["problems"]
    return str(out)


def test_an_upscale_keeps_every_frame_at_its_time(finished, media, monkeypatch):
    monkeypatch.setattr(post_swap, "_select_upscale_encoder", lambda *size: "libx264")
    post_swap._classical_video_inplace(finished, "lanczos", 2)
    assert not post_swap._progress["error"]
    assert fo.probe_container(finished)["video"]["width"] == 320
    assert off(finished, media / "uneven.mp4") <= 0.001


@pytest.mark.parametrize("steps, frames", [(1, 90), (2, 179)])
def test_new_pictures_take_over_the_times_and_the_sound(finished, media, tmp_path, steps, frames):
    silent = pattern(tmp_path / "silent.mp4", frames)
    post_swap._combine(silent, finished, str(tmp_path / "final.mp4"), frames, steps)
    assert not post_swap._progress["error"]
    assert off(finished, media / "uneven.mp4", steps) <= 0.001
    assert fo.probe_container(finished)["audio"] is not None


def test_a_pass_that_loses_frames_or_the_sound_leaves_the_finished_video_alone(finished, tmp_path):
    before = Path(finished).read_bytes()
    post_swap._combine(pattern(tmp_path / "short.mp4", 70), finished, str(tmp_path / "f1.mp4"), 70)
    assert Path(finished).read_bytes() == before and post_swap._progress["error"]
    post_swap._progress["error"] = None
    assert not post_swap._replace_checked(pattern(tmp_path / "mute.mp4", 90), finished, 90)
    assert Path(finished).read_bytes() == before and "kept" in post_swap._progress["error"]
    assert not list(tmp_path.glob("f1*")) and not (tmp_path / "mute.mp4").exists()


def test_an_hdr_video_is_not_turned_into_an_ordinary_one(tmp_path, monkeypatch):
    monkeypatch.setitem(post_swap._progress, "error", None)
    tags = "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
    hdr = tmp_path / "hdr.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30", "-frames:v", "5", "-c:v", "libx265", "-x265-params", "log-level=error",
       "-pix_fmt", "yuv420p10le", "-vf", tags, hdr)
    assert post_swap._refuse_hdr(str(hdr)) and "HDR" in post_swap._progress["error"]
    assert not post_swap._refuse_hdr(pattern(tmp_path / "sdr.mp4", 5))


# -- reference numbers (playbook M08, M09), written out here and not taken from the code

def test_limited_range_codes_decode_to_the_reference_colours(tmp_path):
    """Black, white, a neutral ramp and a saturated colour, through the FFmpeg build the app uses."""
    import numpy as np
    codes = [(16, 128, 128), (235, 128, 128), (126, 128, 128), (81, 128, 128), (63, 102, 240)]
    raw = b"".join(bytes([y]) * 256 + bytes([u]) * 256 + bytes([v]) * 256 for y, u, v in codes)
    out = subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", "16x16", "-i", "-", "-vf",
                          "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int", "-pix_fmt",
                          "rgb24", "-f", "rawvideo", "-"], input=raw, capture_output=True, check=True).stdout
    got = np.frombuffer(out, np.uint8).reshape(len(codes), -1, 3)[:, 0].astype(int)
    kr, kb = 0.2126, 0.0722
    for (y, u, v), rgb in zip(codes, got):
        luma, cb, cr = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
        red, blue = luma + 2 * (1 - kr) * cr, luma + 2 * (1 - kb) * cb
        green = (luma - kr * red - kb * blue) / (1 - kr - kb)
        wanted = [round(255 * min(1, max(0, c))) for c in (red, green, blue)]
        assert max(abs(a - b) for a, b in zip(rgb, wanted)) <= 1, (y, u, v)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
