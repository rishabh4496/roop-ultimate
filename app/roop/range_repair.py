"""Put a re-rendered range back into a finished video without touching the rest of it.

The finished file is cut at its own keyframes and copied, never encoded again. The result is published only when every
frame outside the range decodes to exactly what it was, every frame inside is the new one, and times and sound are the old ones.
Frames here are 0-based positions in the finished file, ranges half-open.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import tempfile

from roop import mp4_timing, segment_output
from roop.ffmpeg_path import ffmpeg_binary, ffprobe_binary
from roop.one_euro import _MAX_WARMUP

MARGIN = _MAX_WARMUP        # frames rendered around the range and thrown away: the longest warm-up any smoother is allowed
CONTAINERS = (".mp4", ".mov", ".m4v")
SAME = ("codec_name", "profile", "width", "height", "pix_fmt", "color_range", "color_space", "color_transfer", "color_primaries")


class RepairError(RuntimeError):
    """The range cannot be put back; the message says why. The finished file is untouched."""


def _run(command, timeout=3600):
    done = segment_output._run(command, timeout=timeout)
    if done.returncode:
        raise RepairError(((done.stderr or "").strip().splitlines() or [f"ffmpeg ended with code {done.returncode}"])[-1])
    return done.stdout


def stream_of(path):
    streams = json.loads(_run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                               "stream=" + ",".join(SAME), "-of", "json", path])).get("streams")
    if not streams:
        raise RepairError(f"{os.path.basename(path)} has no video")
    return streams[0]


def keyframes(path):
    """(frame count, positions a copy may start at), both in display order."""
    rows = [line.split(",") for line in _run([
        ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags", "-of", "csv=p=0",
        path]).splitlines() if line.strip()]
    try:
        order = sorted(range(len(rows)), key=lambda i: int(rows[i][0]))
    except ValueError:
        raise RepairError(f"{os.path.basename(path)} has frames without a time") from None
    # A keyframe that is shown after a frame stored behind it cannot start a copy: the frame would lose its reference.
    return len(rows), [shown for shown, stored in enumerate(order) if "K" in rows[stored][1] and shown == stored]


def plan(count, keys, first, last):
    """What to replace and what to render for the frames `first`..`last` (inclusive) of a file of `count` frames."""
    if not 0 <= first <= last < count:
        raise RepairError("the range is outside the finished video")
    if not keys or keys[0] != 0:
        raise RepairError("the finished video does not start with a keyframe")
    owned = (max(k for k in keys if k <= first), min((k for k in keys if k > last), default=count))
    return {"owned": owned, "render": (max(0, owned[0] - MARGIN), min(count, owned[1] + MARGIN))}


def _frame_hashes(path):
    text = _run([ffmpeg_binary(), "-v", "error", "-noautorotate", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                 "-f", "framehash", "-hash", "md5", "-"])
    return [line.rsplit(",", 1)[1].strip() for line in text.splitlines() if line and not line.startswith("#")]


def _audio_hash(path):
    text = _run([ffmpeg_binary(), "-v", "error", "-i", path, "-map", "0:a?", "-c", "copy", "-f", "streamhash", "-hash", "md5", "-"]) \
        if segment_output.probe_audio_codec(path) else ""
    return sorted(line.rsplit("=", 1)[1] for line in text.splitlines() if "=" in line)


def _cut(path, folder, name, at):
    """Copy the video of `path` into pieces that begin at the positions `at` (each a keyframe)."""
    at = [k for k in at if k > 0]
    pattern = os.path.join(folder, name + "%d.mp4")
    split = ["-f", "segment", "-segment_frames", ",".join(map(str, at)), "-reset_timestamps", "1", pattern] if at else [pattern % 0]
    _run([ffmpeg_binary(), "-v", "error", "-i", path, "-map", "0:v:0", "-c", "copy", *split])
    return [os.path.join(folder, f"{name}{i}.mp4") for i in range(len(at) + 1)]


def splice(finished, repaired, output, owned, skip):
    """Write `output`: `finished` with its frames `owned` taken from `repaired`, whose first `skip` frames are warm-up."""
    lo, hi = owned
    if os.path.splitext(finished)[1].lower() not in CONTAINERS:
        raise RepairError("only mp4 and mov files can be repaired")
    old, new = stream_of(finished), stream_of(repaired)
    other = [key for key in SAME if old.get(key) != new.get(key)]
    if other:
        raise RepairError("the range was encoded differently from the finished video ("
                          + ", ".join(f"{key}: {old.get(key)} / {new.get(key)}" for key in other) + ")")
    count, keys = keyframes(finished)
    size, new_keys = keyframes(repaired)
    end = skip + hi - lo
    if not (0 <= lo < hi <= count and lo in keys and (hi == count or hi in keys)):
        raise RepairError("the finished video has no keyframe where the range begins or ends")
    if not (end <= size and skip in new_keys and (end == size or end in new_keys)):
        raise RepairError("the new range has no keyframe where it begins or ends")
    folder = tempfile.mkdtemp(prefix=".repair-", dir=os.path.dirname(os.path.abspath(output)))
    try:
        kept = _cut(finished, folder, "old", [lo, *([hi] if hi < count else [])])
        fresh = _cut(repaired, folder, "new", [skip, *([end] if end < size else [])])
        pieces = [*kept[:1 if lo else 0], fresh[1 if skip else 0], *(kept[-1:] if hi < count else [])]
        listing = segment_output.write_concat_manifest(pieces, os.path.join(folder, "list.txt"))
        silent = os.path.join(folder, "video.mp4")
        _run([ffmpeg_binary(), "-v", "error", "-f", "concat", "-safe", "0", "-i", listing, "-map", "0:v:0", "-c", "copy", silent])
        times = mp4_timing.presentation_seconds(finished)
        if mp4_timing.presentation_seconds(silent) != times:
            stamped = os.path.join(folder, "timed.mp4")
            mp4_timing.retime(silent, stamped, times)
            silent = stamped
        from roop import util_ffmpeg
        if not util_ffmpeg.carry_display_rotation(silent, finished):
            raise RepairError("the rotation of the finished video could not be copied")
        whole = os.path.join(folder, "whole.mp4")
        _run([ffmpeg_binary(), "-v", "error", "-i", silent, "-i", finished, "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1",
              "-c", "copy", "-movflags", "+faststart+use_metadata_tags", whole])
        _check(finished, repaired, whole, owned, skip, times)
        os.replace(whole, output)
    except (OSError, ValueError, mp4_timing.Mp4Error) as exc:
        raise RepairError(str(exc)) from exc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return output


def _check(finished, repaired, whole, owned, skip, times):
    lo, hi = owned
    with ThreadPoolExecutor(3) as pool:
        old, new, got = pool.map(_frame_hashes, (finished, repaired, whole))
    if got != old[:lo] + new[skip:skip + hi - lo] + old[hi:]:
        raise RepairError("a frame outside the range would have changed, so nothing was written")
    have = mp4_timing.presentation_seconds(whole)
    if len(have) != len(times) or max(abs(float(a - b)) for a, b in zip(have, times)) > 0.001:
        raise RepairError("the frame times would have changed, so nothing was written")
    if _audio_hash(whole) != _audio_hash(finished):
        raise RepairError("the sound would have changed, so nothing was written")
    if _audio_hash(finished):
        before, after = (mp4_timing.edit_span(path) for path in (finished, whole))
        if before and after and max(abs(float(a) - float(b)) for a, b in zip(before, after)) > 0.03:
            raise RepairError("the sound would have moved, so nothing was written")


def original_range(source, finished, offset, owned, wanted, output, fps, codec, quality, keep_going):
    """Encode the frames `owned` of `finished` as a render writes them, with the untouched frames of `source` for those in `wanted`.

    Frame n of `finished` is frame `offset` + n of `source`. The others only fill up to the keyframes, so they are encoded a
    second time. Returns False when `keep_going(share done)` says to stop.
    """
    from roop.capturer import get_video_frame
    from roop.segment_writer import SegmentedVideoWriter, forget_merged
    lo, hi = owned
    stream = stream_of(finished)
    size = stream["width"], stream["height"]
    os.makedirs(os.path.dirname(output), exist_ok=True)
    writer = SegmentedVideoWriter(output, size, fps, codec=codec, crf=quality, source_video=source, frame_start=offset + lo,
                                  frame_end=offset + hi, signature=f"original:{finished}:{lo}:{hi}:{wanted}")
    try:
        for index in range(lo + writer.resume_frames, hi):
            if not keep_going((index - lo) / (hi - lo)):
                writer.abort()
                return False
            inside = wanted[0] <= index < wanted[1]
            frame = get_video_frame(source, offset + index + 1) if inside else get_video_frame(finished, index + 1)
            if frame is None or (frame.shape[1], frame.shape[0]) != size:
                raise RepairError(f"frame {offset + index + 1} could not be read at the size of the finished video")
            writer.write_frame(frame)
        writer.close()
    except BaseException:
        writer.abort()
        raise
    forget_merged(output)
    return True
