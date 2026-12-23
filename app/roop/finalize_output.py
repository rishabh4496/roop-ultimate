"""Stage 4 of a render: finalize the output file, verify it, and only then delete what produced it.

WHY. Until this module the end of a render was

    ffmpeg.restore_audio(temp, source, start, end, destination)       # return value ignored
    if os.path.isfile(destination): _remove_file_retry(temp)           # "exists" is the whole check

so a mux that died half way left a PARTIAL destination, `isfile` was true, the only complete copy of the
render (the temp video) was deleted, and the job was still marked COMPLETED. `os.path.isfile` is the same
class of instrument as the swap audit that counts intent: it reports a file, not a playable render.

WHAT THIS DOES, in order (`finalize_render`):

  1. probe the intermediate video (the REFERENCE: frame count, duration, colour tags),
  2. mux the source audio onto it with `util_ffmpeg.restore_audio` (an exact, audio-only cut for a trimmed
     render, a stream copy for both streams) or, for a silent render, move it into place,
  3. probe the DESTINATION once (ffprobe header read) and verify it against the reference:
       - the file exists, is non-empty and has a video stream with a non-zero duration,
       - its frame count equals the reference's (a mux must not drop frames) and, when the caller knows it,
         the frame count the trim implies,
       - the colour tags (matrix / primaries / transfer / range, bt709 or bt2020) are the reference's,
       - when the source had audio: audio is present, starts within one frame of the video and does not run
         past it by more than a frame (lip-sync cannot drift by a frame),
  4. decode every video frame and the audio, and hold what came out against what was meant: the number of frames, each
     frame's time against the source's, and the length of the sound. Any decoder error fails finalization even if the
     container header looked valid,
  5. ONLY IF every check passed: delete the intermediate and the helper files of this job.
     If any failed: keep the intermediate, remove the partial destination, say why.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional

STAGE_4_FINALIZE = "STAGE_4_FINALIZE"

# ffprobe prints these for an untagged stream; they are "no information", not a colour space.
_UNSET = {"", "unknown", "unspecified", "reserved", "n/a", "na", "none"}
_COLOR_KEYS = ("color_space", "color_primaries", "color_transfer", "color_range")
TIME_TOLERANCE_S = Fraction(2, 1000)    # MKV and WebM store whole milliseconds
AUDIO_SLACK_S = 0.1                     # a stream-copied track ends on a packet, and its header length is rounded


def _probe_binary() -> str:
    from roop.ffmpeg_path import ffprobe_binary
    return ffprobe_binary() or "ffprobe"


def _fraction(text: Any) -> Optional[float]:
    try:
        num, _, den = str(text).partition("/")
        value = float(num) / float(den or 1)
        return value if value > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _float(value: Any) -> Optional[float]:
    try:
        out = float(value)
        return out if out == out else None
    except (TypeError, ValueError):
        return None


def probe_container(path: str, timeout: float = 20.0) -> Optional[Dict[str, Any]]:
    """One ffprobe header read (no decode, no packet count). None when the file cannot be probed.

    The result is the raw ffprobe JSON reduced to what verification reads:
    ``{"size", "format_duration", "video": {...}|None, "audio": {...}|None}``."""
    cmd = [_probe_binary(), "-v", "error", "-of", "json",
           "-show_entries",
           "format=duration,size,start_time:stream=index,codec_type,codec_name,duration,nb_frames,avg_frame_rate,"
           "r_frame_rate,start_time,width,height,sample_aspect_ratio," + ",".join(_COLOR_KEYS)
           + ":stream_side_data=side_data_type,rotation:stream_tags=rotate,DURATION"]
    cmd.append(path)
    kwargs: Dict[str, Any] = {"capture_output": True, "text": True, "timeout": timeout, "check": False}
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000          # CREATE_NO_WINDOW (see util_ffmpeg.run_ffmpeg)
    try:
        proc = subprocess.run(cmd, **kwargs)
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = data.get("format") or {}

    def _reduce(s: Optional[dict]) -> Optional[dict]:
        if s is None:
            return None
        out = {"codec": s.get("codec_name"), "duration_s": _float(s.get("duration")),
               "start_s": _float(s.get("start_time")),
               "fps": _fraction(s.get("avg_frame_rate")) or _fraction(s.get("r_frame_rate")),
               "width": s.get("width"), "height": s.get("height")}
        if s.get("codec_type") == "video":
            from roop.pts_rescale import display_metadata
            out["rotation"], out["sample_aspect_ratio"], out["display_problems"] = display_metadata(s)
        nb = str(s.get("nb_frames") or "")
        out["frames"] = int(nb) if nb.isdigit() else None       # absent for mkv/webm: not a zero
        for key in _COLOR_KEYS:
            tag = str(s.get(key) or "").strip().lower()
            out[key] = None if tag in _UNSET else tag
        return out

    reduced_audio = _reduce(audio)
    if reduced_audio is not None and reduced_audio["duration_s"] is None:       # MKV and WebM keep it in a tag
        try:
            h, m, s = (audio.get("tags") or {})["DURATION"].split(":")
            end = int(h) * 3600 + int(m) * 60 + float(s)            # where the track ends, not how long it is
            reduced_audio["duration_s"] = end - (reduced_audio["start_s"] or 0.0)
        except (KeyError, ValueError):
            pass
    if reduced_audio is not None and path.lower().endswith((".mp4", ".mov", ".m4v")):
        # ffprobe's audio duration is the MEDIA length: it ignores an edit list that skips the head of the audio (the
        # exact trim cut, util_ffmpeg._skip_audio_head) or ends it with the video. What a player presents is the edits.
        try:
            from roop import mp4_timing
            span = mp4_timing.edit_span(path, b"soun")
            if span is not None:
                reduced_audio["start_s"], reduced_audio["duration_s"] = span
        except Exception as exc:
            from roop.degrade import swallowed as _swallowed
            _swallowed("roop/finalize_output.py:edit_span", exc, "audio duration stays ffprobe's media length")
    return {"size": _float(fmt.get("size")), "format_duration": _float(fmt.get("duration")),
            "start_s": _float(fmt.get("start_time")) or 0.0,
            "audio_tracks": sum(s.get("codec_type") == "audio" for s in streams),
            "video": _reduce(video), "audio": reduced_audio}


def _frames_of(video: Dict[str, Any]) -> Optional[int]:
    """The header's frame count, else the duration at the stream's own rate (rounded)."""
    if video.get("frames") is not None:
        return int(video["frames"])
    d, fps = video.get("duration_s"), video.get("fps")
    return int(round(d * fps)) if d and fps else None


def _count_packets(path: str) -> Optional[int]:
    """Video packets in the file, by reading it through without decoding."""
    try:
        out = subprocess.run([_probe_binary(), "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True, text=True,
                             creationflags=0x08000000 if os.name == "nt" else 0, check=True).stdout
        return int(out.strip().strip(",")) or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def color_tags(probe: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    video = (probe or {}).get("video") or {}
    return {k: video.get(k) for k in _COLOR_KEYS}


def verify_output(path: str, reference: Optional[Dict[str, Any]] = None,
                  expected_frames: Optional[int] = None, expect_audio: bool = False,
                  probe: Optional[Dict[str, Any]] = None, audio_offset_s: float = 0.0) -> Dict[str, Any]:
    """Check `path` with one header probe. `ok` is False when any hard problem is listed.

    `audio_offset_s`: how long after the picture the sound starts in the source (0 when they start together).

    `reference` is the probe of the intermediate video the file was made from; passing it adds the checks
    that a mux must not change anything about the video (frame count, colour tags)."""
    problems: List[str] = []
    out: Dict[str, Any] = {"ok": False, "problems": problems, "probe_ms": None}
    if not os.path.isfile(path):
        problems.append("output file does not exist")
        return out
    size = os.path.getsize(path)
    if size <= 0:
        problems.append("output file is empty")
        return out
    t0 = time.perf_counter()
    probe = probe if probe is not None else probe_container(path)
    out["probe_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    if probe is None:
        problems.append("ffprobe cannot read the output container")
        return out
    video, audio = probe.get("video"), probe.get("audio")
    if video is None:
        problems.append("output has no video stream")
        return out
    duration = video.get("duration_s") or probe.get("format_duration")
    frames = _frames_of(video)
    fps = video.get("fps")
    out.update(bytes=int(size), video_codec=video.get("codec"), width=video.get("width"),
               height=video.get("height"), fps=round(fps, 4) if fps else None,
               video_duration_s=round(duration, 4) if duration else None, frames=frames,
               frames_source="header" if video.get("frames") is not None else "duration",
               audio_present=audio is not None, color=color_tags(probe))
    out.update(rotation=video.get("rotation"), sample_aspect_ratio=video.get("sample_aspect_ratio"))
    problems += [f"display metadata: {p}" for p in video.get("display_problems") or []]
    if not duration or duration <= 0:
        problems.append("video stream duration is zero")
    if frames is not None and frames <= 0:
        problems.append("video stream has no frames")
    # A header count is exact; a duration-derived one is good to a frame of rounding.
    slack = 0 if video.get("frames") is not None else 1
    if expected_frames is not None and frames is not None and abs(frames - expected_frames) > slack:
        problems.append(f"frame count {frames} != the {expected_frames} the trim implies")
    if reference is not None:
        ref_video = reference.get("video") or {}
        ref_frames = _frames_of(ref_video) if ref_video else None
        if ref_frames is not None and frames is not None and abs(frames - ref_frames) > slack:
            problems.append(f"the mux changed the frame count: {ref_frames} -> {frames}")
        ref_tags, tags = color_tags(reference), color_tags(probe)
        # An MP4 has no way to write "limited" beyond leaving "full" out, so a missing range tag means limited.
        changed = {k: (ref_tags[k], tags[k]) for k in _COLOR_KEYS
                   if ref_tags[k] != tags[k] and not (k == "color_range" and {ref_tags[k], tags[k]} == {"tv", None})}
        out["color_preserved"] = not changed
        # "Preserved" is vacuous when the intermediate carried no tags at all (None == None); say so.
        out["color_tagged"] = any(ref_tags.values())
        if changed:
            problems.append("colour tags changed by the mux: "
                            + ", ".join(f"{k} {a}->{b}" for k, (a, b) in changed.items()))
    if expect_audio:
        if audio is None:
            problems.append("the source has audio but the output has none")
        elif fps and duration:
            frame_s = 1.0 / fps
            a_start, v_start = audio.get("start_s") or 0.0, video.get("start_s") or 0.0
            offset = a_start - v_start
            a_end = (audio.get("duration_s") or 0.0) + a_start
            overrun = a_end - ((duration or 0.0) + v_start)
            out["audio_start_offset_ms"] = round(offset * 1000.0, 2)
            out["audio_overrun_ms"] = round(overrun * 1000.0, 2)
            if abs(offset - audio_offset_s) > frame_s:
                problems.append(f"audio starts {offset * 1000:.1f} ms from the video, {audio_offset_s * 1000:.1f} ms in the "
                                "source (> 1 frame apart)")
            if overrun > frame_s:
                problems.append(f"audio runs {overrun * 1000:.1f} ms past the video (> 1 frame)")
    out["ok"] = not problems
    return out


def verify_full_decode(path: str, times: Optional[List[Fraction]] = None) -> Dict[str, Any]:
    """Decode the complete video and optional audio streams without writing another media file.

    ffprobe validates the container header but does not read every encoded packet. ``-xerror`` makes
    FFmpeg fail on decode errors; mapping the intended video and every optional audio stream ensures the
    check consumes the media that finalization promises to deliver. No fixed timeout is used because this
    check must cover long exports to completion.

    ``framecrc`` prints one line per decoded frame and audio packet, so the same pass counts them: `frames`,
    `audio_samples` (of the first track) and, appended to `times` when given, each frame's presentation time.
    ``wrapped_avframe`` hands the frames over without copying their pixels.
    """
    from roop.ffmpeg_path import ffmpeg_binary

    t0 = time.perf_counter()
    options = ["-hide_banner", "-nostdin", "-v", "error", "-xerror", "-copyts", "-noautorotate", "-i"]
    checks = ["-map", "0:v:0", "-map", "0:a?", "-c:v", "wrapped_avframe", "-fps_mode", "passthrough",
              "-enc_time_base:v", "-1", "-c:a", "pcm_s16le", "-f", "framecrc", "-"]
    cmd = [ffmpeg_binary(), *options, path, *checks]
    kwargs: Dict[str, Any] = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW
    frames, samples, units = 0, 0, {}
    try:
        with tempfile.TemporaryFile() as errors:        # not a pipe: nobody reads it while stdout is being read
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True, **kwargs) as proc:
                for line in proc.stdout:
                    if line.startswith("#tb "):
                        index, _, unit = line[4:].partition(":")
                        units[int(index)] = Fraction(unit.strip())
                    elif line[:1].isdigit():
                        index, _, pts, length, _ = line.split(",", 4)
                        if index == "0":
                            frames += 1
                            if times is not None:
                                times.append(int(pts) * units[0])
                        elif index == "1":
                            samples += int(length)
            errors.seek(0)
            stderr = errors.read().decode("utf-8", "replace")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return {"ok": False, "skipped": False, "elapsed_s": round(time.perf_counter() - t0, 3),
                "problem": f"FFmpeg full decode could not run: {exc}"}

    elapsed = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        detail = stderr.strip()
        if len(detail) > 1600:
            detail = "..." + detail[-1600:]
        problem = f"FFmpeg full decode failed (exit code {proc.returncode})"
        if detail:
            problem += f": {detail}"
        return {"ok": False, "skipped": False, "elapsed_s": elapsed, "problem": problem}
    if not frames:
        return {"ok": False, "skipped": False, "elapsed_s": elapsed, "problem": "FFmpeg decoded no video frame"}
    return {"ok": True, "skipped": False, "elapsed_s": elapsed, "problem": None, "frames": frames,
            "timebase": str(units[0].numerator) + "/" + str(units[0].denominator),
            "audio_samples": samples if 1 in units else None,
            "audio_rate": units[1].denominator if 1 in units else None,
            "command": " ".join(["ffmpeg", *options, os.path.basename(path), *checks])}


def check_times(times: List[Fraction], wanted: Optional[List[Fraction]], stamped: bool) -> Dict[str, Any]:
    """Hold the delivered frames' times against the source's (`wanted`) or, without those, against an even grid.

    Counted from the first frame; how far the sound is from it is `verify_output`'s check.
    `stamped`: the render says it put every frame at its source time, so being off is a fault. Otherwise the worst
    distance is only reported: the render says itself that this file keeps an even frame rate."""
    problems: List[str] = []
    if any(b <= a for a, b in zip(times, times[1:])):
        problems.append("two frames share one time, or a frame's time runs backwards")
    even = [times[0] + (times[-1] - times[0]) * k / max(1, len(times) - 1) for k in range(len(times))]
    use_source = wanted is not None and len(wanted) == len(times)
    against = wanted if use_source else even
    worst = max(abs((a - times[0]) - (b - against[0])) for a, b in zip(times, against))
    if stamped and (not use_source or worst > TIME_TOLERANCE_S):
        problems.append(f"a frame is {float(worst) * 1000:.1f} ms from its time in the source" if use_source
                        else f"{len(times)} frames cannot be matched to the source's times")
    return {"against": "source" if use_source else "even frame rate",
            "max_error_ms": round(float(worst) * 1000.0, 3), "problems": problems}


_finished: Dict[str, Dict[str, Any]] = {}       # what finalize_render measured, until the file is signed


def _stamp(path: str):
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


def export_receipt(path: str) -> Dict[str, Any]:
    """What the finished file holds, from decoding all of it: the part of the signed receipt that describes the media.

    Raises ValueError when the file cannot be decoded or described, so it cannot be published. A video that is still
    byte for byte what `finalize_render` checked is not decoded again; one that was upscaled or relabelled since is."""
    from roop.pts_rescale import RECEIPT_SCHEMA_VERSION, validate_export_receipt
    from roop.provenance_v2 import file_sha256
    name = os.path.basename(path)
    known = _finished.pop(os.path.abspath(path), {})
    receipt: Dict[str, Any] = {"schema_version": RECEIPT_SCHEMA_VERSION, "output_sha256": file_sha256(path)}
    if path.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")):
        from PIL import Image, ImageSequence
        try:
            with Image.open(path) as image:
                size, frames = image.size, sum(1 for frame in ImageSequence.Iterator(image) if frame.load())
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"{name} is not a whole, readable image") from exc
        return {**receipt, "kind": "image", "width": size[0], "height": size[1], "frames": frames}
    probe = probe_container(path)
    if probe is None or probe.get("video") is None:
        raise ValueError(f"{name} has no readable video")
    video = probe["video"]
    decode, timing = known.get("decode"), known.get("timing")
    if known.get("stamp") != _stamp(path):
        times: List[Fraction] = []
        decode = verify_full_decode(path, times)
        if not decode["ok"]:
            raise ValueError(f"{name}: {decode['problem']}")
        timing = check_times(times, None, False)
        if timing.pop("problems"):
            raise ValueError(f"{name}: two frames share one time")
    colour = color_tags(probe)
    receipt.update(
        kind="video", codec=video.get("codec"), width=video.get("width"), height=video.get("height"),
        frames=decode["frames"], timebase=decode["timebase"], timing=timing,
        audio_samples=decode["audio_samples"], audio_rate=decode["audio_rate"],
        audio_tracks={"kept": probe.get("audio_tracks"), "source": known.get("audio_tracks_source")},
        rotation=video.get("rotation"), sample_aspect_ratio=video.get("sample_aspect_ratio"),
        color={key: colour["color_" + tag] for key, tag in
               (("matrix", "space"), ("primaries", "primaries"), ("transfer", "transfer"), ("range", "range"))},
        notes=known.get("notes") or [], checked_with=decode["command"])
    problems = validate_export_receipt(receipt)
    if problems:
        raise ValueError(f"{name}: " + "; ".join(problems))
    return receipt


def _source_times(video_source: Optional[str], trim_start: Optional[int], frames: int) -> Optional[List[Fraction]]:
    from roop import vfr_timing
    timing = vfr_timing.probe_source_timing(video_source) if video_source else None
    return vfr_timing.source_times(timing, trim_start, frames) if timing is not None else None


def _first_frame_s(video_source: Optional[str], trim_start: Optional[int]) -> float:
    """When the render's first frame is shown in the source, seconds from the start of the file."""
    from roop import vfr_timing
    timing = vfr_timing.probe_source_timing(video_source) if video_source else None
    lo = int(trim_start or 0)
    return float(timing.pts[lo]) if timing is not None and 0 <= lo < timing.frames else 0.0


def _remove(path: str, attempts: int = 5, delay: float = 0.3) -> bool:
    for i in range(attempts):
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            if i < attempts - 1:
                time.sleep(delay)
        except OSError:
            break
    return not os.path.exists(path)


def _helper_files(temp_video: str, destination: str) -> List[str]:
    """Scratch files a finished render of this job must not leave behind (never the segment parts: the
    segment writer owns those and keeps them on purpose after a Stop)."""
    stem = os.path.splitext(destination)[0]
    return [stem + ".__audio_cut.mka", temp_video + ".resume.json.tmp"]


def find_orphans(temp_video: str, destination: str) -> List[str]:
    """Files of THIS job still on disk after a completed render: the intermediate, the audio-cut scratch,
    the segment parts (`.<temp>.seg####`) and their resume manifest."""
    found = [p for p in _helper_files(temp_video, destination) if os.path.exists(p)]
    if os.path.exists(temp_video) and os.path.abspath(temp_video) != os.path.abspath(destination):
        found.append(temp_video)
    folder = os.path.dirname(temp_video) or "."
    base = os.path.basename(temp_video)
    found += glob.glob(os.path.join(glob.escape(folder), f".{glob.escape(base)}.seg*"))
    manifest = temp_video + ".resume.json"
    if os.path.exists(manifest):
        found.append(manifest)
    return sorted(set(found))


def refused(temp_video: str, destination: str, reason: str) -> Dict[str, Any]:
    """The result of a render that must not be published. Its video is kept to look at, and is taken off the list of
    finished parts so that a resume renders it instead of publishing it."""
    from roop.segment_writer import forget_merged
    forget_merged(temp_video)
    return {"stage": STAGE_4_FINALIZE, "ok": False, "output": destination, "problems": [reason], "orphans": [],
            "notes": [], "kept_intermediate": temp_video if os.path.exists(temp_video) else None}


def finalize_render(temp_video: str, destination: str, *,
                    audio_source: Optional[str], trim_start: Optional[int], trim_end: Optional[int],
                    expected_frames: Optional[int] = None, skip_audio: bool = False,
                    stopped: bool = False, video_source: Optional[str] = None,
                    audio_offset_ms: float = 0.0,
                    metadata: Optional[Dict[str, str]] = None,
                    mux: Optional[Callable[..., bool]] = None,
                    source_has_audio: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    """Mux (or move), verify, then delete. Returns the JSON-safe result described in the module docstring.

    `mux` and `source_has_audio` are injectable so a test can fail the mux on demand; production passes
    neither. `stopped` marks a partial render: its frame count is not compared to the trim (only to the
    intermediate it was made from) and segment parts are expected to remain for a resume.

    `metadata`: global tags (the synthetic-media label) written BY the mux, so the file this stage verifies is the
    file the user receives; `result["labelled"]` says whether they were. A silent render is moved, not muxed, and
    reports False: the caller labels it afterwards (a video-only remux, no audio timing to disturb)."""
    t_all = time.perf_counter()
    result: Dict[str, Any] = {
        "stage": STAGE_4_FINALIZE, "ok": False, "output": destination,
        "expected_frames": None if stopped else expected_frames, "stopped": bool(stopped),
        "problems": [], "orphans": [], "temp_deleted": False, "wall_s": None, "mux_s": None,
        "labelled": False,
    }
    if mux is None:
        from roop import util_ffmpeg
        mux = util_ffmpeg.restore_audio
    reference = probe_container(temp_video)
    if reference is None or reference.get("video") is None:
        result["problems"].append("the intermediate video cannot be probed; it is kept")
        result["wall_s"] = round(time.perf_counter() - t_all, 3)
        return result
    ref_video = reference["video"]
    if ref_video.get("frames") is None:         # MKV and WebM headers carry no count
        ref_video["frames"] = _count_packets(temp_video)
    result["reference_frames"] = _frames_of(ref_video)

    if not stopped and expected_frames is not None:
        ref_frames = result.get("reference_frames")
        if ref_frames is not None and ref_frames != expected_frames:
            result["problems"].append(f"frame count {ref_frames} != the {expected_frames} the trim implies")
            result["wall_s"] = round(time.perf_counter() - t_all, 3)
            result["kept_intermediate"] = temp_video if os.path.exists(temp_video) else None
            return result

    # A rotated source (a phone clip): the frames were processed as stored, so the output needs the same tag. Before
    # the VFR re-stamp and the mux, which both work on this file.
    if (video_source or audio_source):
        from roop import util_ffmpeg
        if not util_ffmpeg.carry_display_rotation(temp_video, video_source or audio_source):
            result["problems"].append("could not copy the source's rotation; the output would play sideways")

    # A variable-frame-rate source: re-stamp the intermediate's samples at the source's own timestamps BEFORE the mux,
    # so the muxed file keeps every frame where the camera put it (the mux copies packets and their timestamps).
    vsrc = video_source or audio_source
    if vsrc and result.get("reference_frames"):
        from roop import vfr_timing
        result["vfr"] = vfr_timing.retime_intermediate(temp_video, vsrc, trim_start, int(result["reference_frames"]))

    expect_audio = False
    audio_offset_s, audio_end_s = 0.0, None
    if not skip_audio and audio_source:
        if source_has_audio is None:
            from roop import utilities as _util
            source_has_audio = lambda p: _util.audio_sample_rate(p) is not None     # noqa: E731
        try:
            expect_audio = bool(source_has_audio(audio_source))
        except Exception as exc:
            from roop.degrade import swallowed as _swallowed
            _swallowed("roop/finalize_output.py:source_has_audio", exc,
                       "the source's audio could not be probed; audio presence is not verified")
            expect_audio = False
    silent_range = False
    if expect_audio:
        own = not video_source or audio_source == video_source
        src_audio = probe_container(audio_source) or {}
        result["source_audio_tracks"] = src_audio.get("audio_tracks")
        track = src_audio.get("audio") or {}
        starts = (track.get("start_s") or 0.0) - src_audio.get("start_s", 0.0) if own else 0.0
        first = _first_frame_s(vsrc, trim_start)
        if track.get("duration_s") and result["reference_frames"] and ref_video.get("fps"):
            begins = starts - first + float(audio_offset_ms or 0.0) / 1000.0
            length = result["reference_frames"] / ref_video["fps"]
            # Less than an audio packet or two in the picture's time: there is nothing to put into the file.
            silent_range = min(begins + track["duration_s"], length) - max(begins, 0.0) < 0.05 < length
        if not abs(float(audio_offset_ms or 0.0)) > 1e-9:
            # A trimmed render cuts the sound at its first frame; an untrimmed one keeps both starts.
            audio_offset_s = max(0.0, starts - first) if trim_start else starts - first
            if own and track.get("duration_s"):
                audio_end_s = starts + track["duration_s"] - first

    if silent_range:
        expect_audio, skip_audio = False, True
    result["expect_audio"] = expect_audio
    t_mux = time.perf_counter()
    mux_ok = True
    try:
        if skip_audio or not audio_source:
            shutil.move(temp_video, destination)
            moved = True
        else:
            moved = False
            extra = {"metadata": metadata} if metadata else {}
            # Stage 17: an override track (audio_source is not the video) or a slip needs the trim taken from the VIDEO's
            # timing, not from the audio file's; the historical call is unchanged when neither applies.
            if (video_source and audio_source != video_source) or abs(float(audio_offset_ms or 0.0)) > 1e-9:
                mux_ok = bool(mux(temp_video, audio_source, trim_start, trim_end, destination,
                                  timing_source=video_source or audio_source, audio_offset_ms=audio_offset_ms,
                                  **extra))
            else:
                mux_ok = bool(mux(temp_video, audio_source, trim_start, trim_end, destination, **extra))
            result["labelled"] = bool(mux_ok and metadata)
    except OSError as exc:
        mux_ok = False
        result["problems"].append(f"could not write the output: {exc}")
        moved = not os.path.exists(temp_video)
    result["mux_s"] = round(time.perf_counter() - t_mux, 3)
    if not mux_ok:
        result["problems"].append("the audio mux failed")

    finished = probe_container(destination) if expect_audio and os.path.isfile(destination) else None
    if finished and not trim_start and (abs(float(audio_offset_ms or 0.0)) > 1e-9 or
                                        (finished.get("audio") or {}).get("codec") != track.get("codec")):
        audio_offset_s = -first         # encoded again: the sound track runs from the file's start, silence included
    check = verify_output(destination, reference=reference, probe=finished,
                          expected_frames=None if stopped else expected_frames,
                          expect_audio=expect_audio, audio_offset_s=audio_offset_s)
    result["verify"] = {k: v for k, v in check.items() if k not in ("ok", "problems")}
    result["problems"] += check["problems"]
    if mux_ok and check["ok"]:
        times: List[Fraction] = []
        decode = verify_full_decode(destination, times)
        if decode["ok"]:
            problems = []
            for wanted, what in ((None if stopped else expected_frames, "the trim implies"),
                                 (ref_video.get("frames"), "the encoder wrote")):
                if wanted is not None and decode["frames"] != wanted:
                    problems.append(f"{decode['frames']} frames can be decoded, not the {wanted} {what}")
            retimed = bool((result.get("vfr") or {}).get("retimed"))
            result["verify"]["timing"] = timing = check_times(
                times, _source_times(vsrc, trim_start, len(times)), retimed)
            problems += timing.pop("problems")
            if expect_audio and not decode["audio_samples"]:
                problems.append("the sound cannot be decoded")
            elif expect_audio and audio_end_s is not None:
                picture_s = float(times[-1] - times[0]) + 1.0 / (check.get("fps") or 25.0)
                sound_s = check.get("audio_start_offset_ms", 0.0) / 1000.0 + decode["audio_samples"] / decode["audio_rate"]
                missing = min(audio_end_s, picture_s) - sound_s
                if missing > AUDIO_SLACK_S:
                    problems.append(f"the last {missing * 1000:.0f} ms of the source's sound are missing")
            if problems:
                decode.update(ok=False, problem="; ".join(problems))
    else:
        decode = {"ok": False, "skipped": True, "elapsed_s": 0.0,
                  "problem": "FFmpeg full decode skipped because an earlier finalization check failed"}
    result["verify"]["full_decode"] = decode
    if not decode["ok"] and mux_ok and check["ok"]:
        result["problems"].append(decode["problem"] or "FFmpeg full decode failed")
    result["ok"] = bool(mux_ok and check["ok"] and decode["ok"])
    result["notes"] = notes = []
    vfr = result.get("vfr") or {}
    if vfr.get("vfr") and not vfr.get("retimed"):
        notes.append(f"the source's frames are unevenly spaced and this file's are not ({vfr.get('reason')})")
    if silent_range:
        notes.append("the source has no sound in this range, so the file has none")
    if any("rotation" in p for p in result["problems"]):
        notes.append("the source's rotation could not be copied, so the picture may play sideways")
    if expect_audio and (result.get("source_audio_tracks") or 0) > 1:
        notes.append(f"only the first of the source's {result['source_audio_tracks']} audio tracks is in the output")

    if result["ok"]:
        _finished[os.path.abspath(destination)] = {
            "stamp": _stamp(destination), "decode": decode, "timing": result["verify"]["timing"], "notes": notes,
            "audio_tracks_source": result.get("source_audio_tracks")}
        result["temp_deleted"] = True if moved else _remove(temp_video)
        from roop.segment_writer import forget_merged
        forget_merged(temp_video)
        for path in _helper_files(temp_video, destination):
            _remove(path)
        if not stopped:
            result["orphans"] = find_orphans(temp_video, destination)
    else:
        # The intermediate is the only complete copy: keep it. Remove the partial/rejected destination so
        # the output folder does not hold a file that looks like a result. (Not after a MOVE: then the
        # destination IS the only copy and is left for the user to inspect.)
        if not moved and os.path.exists(destination):
            _remove(destination)
        for path in _helper_files(temp_video, destination):
            _remove(path)
        result["kept_intermediate"] = temp_video if os.path.exists(temp_video) else None
    result["wall_s"] = round(time.perf_counter() - t_all, 3)
    return result
