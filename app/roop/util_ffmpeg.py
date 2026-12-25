from roop.degrade import swallowed as _swallowed

import contextlib
import json
import os
import re
import subprocess
import roop.globals
import roop.utilities as util
from roop.ffmpeg_path import (EXACT_COLOURS, NVENC_PRESET_DEFAULT, NVENC_PRESETS,
                              ffmpeg_binary, frame_rate_arg)
from roop.env import env_bool, env_str

from typing import Any, Dict, List

def run_ffmpeg(args: List[str]) -> bool:
    commands = [ffmpeg_binary(), '-hide_banner', '-hwaccel', 'auto', '-y', '-loglevel', roop.globals.log_level]
    commands.extend(args)
    print("Running ffmpeg")
    try:
        kwargs: dict = {
            'stdout': subprocess.PIPE,
            'stderr': subprocess.STDOUT,
        }
        # CREATE_NO_WINDOW prevents the asyncio ProactorEventLoop on Windows from
        # raising ConnectionResetError (WinError 10054) when the subprocess pipe closes.
        if os.name == 'nt':
            kwargs['creationflags'] = 0x08000000
        result = subprocess.run(commands, **kwargs)
        if result.returncode != 0:
            print("Running ffmpeg failed! Commandline:")
            print(" ".join(commands))
            if result.stdout:
                print("FFmpeg output:")
                print(result.stdout.decode(errors='replace'))
            return False
        return True
    except Exception as e:
        print("Running ffmpeg failed! Commandline:")
        print(" ".join(commands))
        print(f"Error: {e}")
    return False



# Highest quality value each encoder family accepts. x264/x265 and NVENC's -cq
# top out at 51; the VP9/AV1 family goes to 63. The settings slider used to offer
# 0-100 with nothing clamping it.
#
# Measured, because the encoders do NOT agree on what happens past the limit:
#   libx264   -crf 80 -> exits 0, output byte-identical to -crf 51 (clamps itself)
#   libx265   -crf 80 -> FAILS, no output          <- the default encoder
#   h264_nvenc/hevc_nvenc -cq 80 -> FAILS, no output
# So on the default (libx265) and on both GPU encoders an out-of-range slider
# value killed the render outright; on libx264 it silently did nothing. Clamping
# makes all of them behave like libx264.
_QUALITY_MAX = 51
_QUALITY_MAX_WIDE = 63
_WIDE_RANGE_CODECS = ('libvpx', 'vp9', 'aom', 'av1', 'svtav1')




# finalize_web_video's GPU encode: the NVENC ASIC does the H.264 pass, so the
# host CPU threads stay free for the render. Constant-quality VBR (-b:v 0 lifts
# the bitrate cap so -cq alone decides) at p6 + "-tune hq". Fixed here rather
# than read from ROOP_NVENC_PRESET: this is a one-shot web-compliance remux of
# an already-rendered clip, not the frame loop the preset env was tuned for.
_FINALIZE_NVENC_PRESET = 'p6'
_FINALIZE_NVENC_CQ = 19


def _finalize_web_video_cmd(raw_video_path: str, dest: str, audio_source, codec: str,
                            quality: int, fps_arg=None, video_s=None) -> List[str]:
    """The ffmpeg command line finalize_web_video runs for *codec*.

    *audio_source* is None for a muted result. *fps_arg* (an exact rational, see
    ``frame_rate_arg``) is stamped with ``-r`` so a fractional rate such as
    24000/1001 is not re-approximated; None leaves the input rate alone.
    *video_s* (the video's own duration) bounds the output instead of
    ``-shortest``, as ``restore_audio`` does: AAC ends a packet before its
    video, and ``-shortest`` is what dropped that render's last frame there.
    None (duration unknown) keeps ``-shortest``.
    """
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-y', '-loglevel', 'error',
        '-i', raw_video_path,
    ]
    if audio_source:
        cmd.extend([
            '-i', audio_source,
            '-map', '0:v:0',
            '-map', '1:a:0?',
            '-c:a', 'aac',
            '-b:a', '192k',
            *(['-t', format(video_s, '.6f')] if video_s else ['-shortest']),
        ])
    else:
        cmd.extend([
            '-map', '0:v:0',
            '-an',
        ])
    cmd.extend(['-c:v', codec])
    if codec == 'h264_nvenc':
        cmd.extend(['-preset', _FINALIZE_NVENC_PRESET, '-tune', 'hq',
                    '-rc', 'vbr', '-cq', str(clamp_quality(codec, quality)), '-b:v', '0'])
    else:
        cmd.extend(_rate_control(codec, quality))
    if fps_arg:
        cmd.extend(['-r', str(fps_arg)])
    cmd.extend([
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        dest,
    ])
    return cmd


def finalize_web_video(raw_video_path: str, final_video_path: str, audio_source: str = None, crf: int = 18, delete_raw: bool = False) -> bool:
    """Post-process or re-encode video into a browser-compliant web-compatible MP4.

    Explicitly includes:
      - -c:v h264_nvenc (-preset p6 -tune hq -rc vbr -cq 19 -b:v 0), falling back to
        -c:v libx264 (-crf *crf*) when NVENC cannot encode this clip or this host.
        ``ROOP_FINALIZE_NVENC=0`` skips NVENC.
      - -pix_fmt yuv420p, pad=ceil(iw/2)*2:ceil(ih/2)*2 for odd dimensions
      - -movflags +faststart
      - -c:a aac -b:a 192k (or cleanly stripped with -an if muted / no audio)
    """
    temp_dest = (final_video_path + ".web.tmp.mp4") if os.path.abspath(raw_video_path) == os.path.abspath(final_video_path) else final_video_path
    has_audio = False
    if audio_source and os.path.isfile(audio_source):
        has_audio = bool(util.audio_sample_rate(audio_source))

    fps_arg = None
    try:
        fps_arg = frame_rate_arg(util.constant_frame_rate(util.detect_fps(raw_video_path)))
    except Exception as _degrade_error:
        _swallowed("util_ffmpeg.py:finalize_web_video", _degrade_error, "input rate kept")

    kwargs = {
        'stdout': subprocess.PIPE,
        'stderr': subprocess.PIPE,
    }
    if os.name == 'nt':
        kwargs['creationflags'] = 0x08000000

    audio = audio_source if has_audio else None
    video_s = _stream_duration(raw_video_path, 'v:0') if has_audio else None
    quality = crf if crf is not None else 18
    attempts = []
    if env_bool('ROOP_FINALIZE_NVENC', True):
        attempts.append(('h264_nvenc', _FINALIZE_NVENC_CQ, fps_arg))
    # The software rung is the command this function always ran (no -r), so a
    # host without NVENC behaves exactly as before.
    attempts.append(('libx264', quality, None))

    res = None
    cmd = []
    for index, (codec, q, rate) in enumerate(attempts):
        cmd = _finalize_web_video_cmd(raw_video_path, temp_dest, audio, codec, q, rate, video_s)
        res = subprocess.run(cmd, **kwargs)
        if res.returncode == 0:
            break
        if index + 1 < len(attempts):
            err = (res.stderr or b"").decode("utf-8", "replace").strip().splitlines()
            print(f"[FFmpeg] finalize_web_video: {codec} failed (exit {res.returncode}: "
                  f"{err[-1] if err else 'no output'}); retrying with {attempts[index + 1][0]}", flush=True)
            if os.path.isfile(temp_dest) and temp_dest != final_video_path:
                with contextlib.suppress(OSError):
                    os.remove(temp_dest)
    if res.returncode != 0:
        err = (res.stderr or b"").decode("utf-8", "replace").strip()
        print(f"[FFmpeg Error] finalize_web_video failed (exit {res.returncode}):\nCommand: {' '.join(cmd)}\n{err}", flush=True)
        if os.path.isfile(temp_dest) and temp_dest != final_video_path:
            try:
                os.remove(temp_dest)
            except OSError:
                pass
        return False
    if res.returncode == 0 and os.path.isfile(temp_dest):
        if temp_dest != final_video_path:
            os.replace(temp_dest, final_video_path)
        if delete_raw and raw_video_path != final_video_path and os.path.isfile(raw_video_path):
            try:
                os.remove(raw_video_path)
            except OSError:
                pass
        return True
    if os.path.isfile(temp_dest) and temp_dest != final_video_path:
        try:
            os.remove(temp_dest)
        except OSError:
            pass
    return False


def quality_max(codec: str) -> int:
    """Largest quality value *codec* accepts (0 = best quality for all of them)."""
    c = (codec or '').lower()
    return _QUALITY_MAX_WIDE if any(k in c for k in _WIDE_RANGE_CODECS) else _QUALITY_MAX


def clamp_quality(codec: str, quality) -> int:
    """Coerce *quality* into the range *codec* actually accepts."""
    try:
        q = int(round(float(quality)))
    except (TypeError, ValueError):
        q = 14
    return max(0, min(q, quality_max(codec)))


def _rate_control(codec: str, quality) -> List[str]:
    """Return the encoder rate-control args for *codec* at *quality*.

    libx264/libx265 (and most CPU encoders) use -crf; NVENC has no -crf and uses
    -cq under VBR with p1..p7 presets instead. Keeping this in one place means
    every re-encode path supports h264_nvenc/hevc_nvenc (GPU encode) correctly.
    """
    q = clamp_quality(codec, quality)
    if codec in ('h264_nvenc', 'hevc_nvenc'):
        preset = env_str('ROOP_NVENC_PRESET', NVENC_PRESET_DEFAULT)
        if preset not in NVENC_PRESETS:
            preset = NVENC_PRESET_DEFAULT
        return ['-rc', 'vbr', '-cq', str(q), '-preset', preset, '-tune', 'hq']
    from roop import qsv_encode
    if qsv_encode.is_qsv(codec):
        return qsv_encode.rate_control_args(codec, quality)
    return ['-crf', str(q)]


def cut_video(original_video: str, cut_video: str, start_frame: int, end_frame: int, reencode: bool):
    fps = util.detect_fps(original_video)
    start_time = start_frame / fps
    num_frames = end_frame - start_frame

    if reencode:
        run_ffmpeg([
            '-ss', format(start_time, ".2f"),
            '-i', original_video,
            '-map', '0:v:0',
            '-map', '0:a?',
            '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
            '-c:v', 'libx264',
            *_rate_control('libx264', roop.globals.video_quality),
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            '-c:a', 'aac', '-b:a', '192k',
            '-frames:v', str(num_frames),
            cut_video
        ])
    else:
        cmd = [
            '-ss', format(start_time, ".2f"),
            '-i', original_video,
            '-map', '0:v:0',
            '-map', '0:a?',
            '-frames:v', str(num_frames),
            '-c:v', 'copy',
            '-c:a', 'copy',
        ]
        if cut_video.lower().endswith(('.mp4', '.mov', '.m4v')):
            cmd.extend(['-movflags', '+faststart'])
        cmd.append(cut_video)
        run_ffmpeg(cmd)

def join_videos(videos: List[str], dest_filename: str, simple: bool):
    if simple:
        txtfilename = util.resolve_relative_path('../temp')
        txtfilename = os.path.join(txtfilename, 'joinvids.txt')
        with open(txtfilename, "w", encoding="utf-8") as f:
            for v in videos:
                 v = v.replace('\\', '/')
                 f.write(f"file {v}\n")
        commands = ['-f', 'concat', '-safe', '0', '-i', f'{txtfilename}', '-vcodec', 'copy', f'{dest_filename}']
        run_ffmpeg(commands)

    else:
        inputs = []
        filter = ''
        for i,v in enumerate(videos):
            inputs.append('-i')
            inputs.append(v)
            filter += f'[{i}:v:0][{i}:a:0]'
        run_ffmpeg([" ".join(inputs), '-filter_complex', f'"{filter}concat=n={len(videos)}:v=1:a=1[outv][outa]"', '-map', '"[outv]"', '-map', '"[outa]"', dest_filename])    

        #     filter += f'[{i}:v:0][{i}:a:0]'
        # run_ffmpeg([" ".join(inputs), '-filter_complex', f'"{filter}concat=n={len(videos)}:v=1:a=1[outv][outa]"', '-map', '"[outv]"', '-map', '"[outa]"', dest_filename])    



def _extract_frames_from_animated_webp(target_path: str, trim_frame_start, trim_frame_end, temp_directory_path: str) -> bool:
    """Extract frames from animated WebP using PIL/Pillow.

    FFmpeg's native webp_pipe demuxer skips ANIM/ANMF chunks and cannot decode
    animated WebP files, producing zero frames.  Pillow handles them correctly.
    Frames are written as the configured output_image_format (typically png).
    """
    import numpy as np
    import cv2
    from PIL import Image

    try:
        with Image.open(target_path) as img:
            n_frames = getattr(img, 'n_frames', 1)
            start = int(trim_frame_start) if trim_frame_start is not None else 0
            end   = int(trim_frame_end)   if trim_frame_end   is not None else n_frames
            end   = min(end, n_frames)

            frame_num = 1
            for i in range(start, end):
                img.seek(i)
                frame_rgb = np.array(img.convert('RGB'))
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                out_path = os.path.join(
                    temp_directory_path,
                    f'{frame_num:06d}.{roop.globals.CFG.output_image_format}',
                )
                cv2.imwrite(out_path, frame_bgr)
                frame_num += 1

        extracted = frame_num - 1
        print(f'Extracted {extracted} frames from animated WebP via PIL')
        return extracted > 0
    except Exception as e:
        print(f'PIL animated WebP frame extraction failed: {e}')
        return False


def display_rotation(path: str) -> int:
    """The first video stream's display-matrix rotation in degrees (ffmpeg's counter-clockwise convention), 0 if none."""
    import json
    from roop.ffmpeg_path import ffprobe_binary
    try:
        out = subprocess.run([ffprobe_binary() or 'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                              '-show_entries', 'stream_side_data=rotation', '-of', 'json', path],
                             capture_output=True, timeout=30, creationflags=0x08000000 if os.name == 'nt' else 0).stdout
        stream = (json.loads(out.decode('utf-8', 'replace') or '{}').get('streams') or [{}])[0]
        for data in stream.get('side_data_list') or []:
            if 'rotation' in data:
                return int(float(data['rotation'])) % 360
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _swallowed("roop/util_ffmpeg.py:display_rotation", exc, "the source is treated as unrotated")
    return 0


def carry_display_rotation(video: str, source: str) -> bool:
    """Give `video` the display rotation of `source`. A stream copy, so no pixel changes.

    Every decode here runs without auto-rotation, so a phone clip is swapped and encoded as STORED (usually on its
    side). The source only looks upright because of its rotation tag; an output without the same tag plays sideways
    (found 2026-12-15). Call it on the silent encode, before the audio mux, which copies the tag with the stream."""
    angle = display_rotation(source)
    if not angle or display_rotation(video) == angle:
        return True
    stem, ext = os.path.splitext(video)
    tmp = f"{stem}.rotating{ext}"
    args = ['-display_rotation:v:0', str(angle), '-i', video, '-map', '0', '-c', 'copy', '-map_metadata', '0']
    if ext.lower() in ('.mp4', '.mov', '.m4v'):
        args += ['-movflags', '+faststart']
    if run_ffmpeg(args + [tmp]) and os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, video)
        return True
    with contextlib.suppress(OSError):
        os.remove(tmp)
    return False


def extract_frames(target_path : str, trim_frame_start, trim_frame_end, fps : float) -> bool:
    util.create_temp(target_path)
    temp_directory_path = util.get_temp_directory_path(target_path)

    # FFmpeg's native webp_pipe demuxer cannot decode animated WebP (ANIM/ANMF chunks).
    # Detect animated webp and fall back to PIL-based extraction.
    if target_path.lower().endswith('.webp') and util.is_animated_webp(target_path):
        return _extract_frames_from_animated_webp(target_path, trim_frame_start, trim_frame_end, temp_directory_path)

    fps = util.constant_frame_rate(fps)
    # As stored, like every other decode path: the rotation tag is put on the finished file instead.
    commands = ['-noautorotate', '-i', target_path, '-q:v', '1', '-pix_fmt', 'rgb24', ]
    if trim_frame_start is not None and trim_frame_end is not None:
        commands.extend([ '-vf', 'trim=start_frame=' + str(trim_frame_start) + ':end_frame=' + str(trim_frame_end) + ',' + util.cfr_video_filter(fps) ])
    else:
        commands.extend(['-vf', util.cfr_video_filter(fps)])
    # A numbered image sequence has no reliable input timestamps. Force CFR
    # here, rather than passing through VFR PTS and losing/duplicating frames.
    commands.extend(['-vsync', 'cfr', '-fps_mode', 'cfr',
                     os.path.join(temp_directory_path, '%06d.' + roop.globals.CFG.output_image_format)])
    return run_ffmpeg(commands)


def create_video(target_path: str, dest_filename: str, fps: float = 24.0, temp_directory_path: str = None) -> None:
    if temp_directory_path is None:
        temp_directory_path = util.get_temp_directory_path(target_path)

    # Fractional FPS extraction: pass exact fractional r_frame_rate directly into -framerate
    framerate_str = str(fps)
    try:
        if target_path and os.path.isfile(target_path):
            fractional = util.detect_fps_fractional(target_path)
            if fractional:
                framerate_str = fractional
    except Exception:
        pass

    fps_num = util.constant_frame_rate(fps)
    vf = util.cfr_video_filter(fps_num) + ',scale=trunc(iw/2)*2:trunc(ih/2)*2,pad=ceil(iw/2)*2:ceil(ih/2)*2,colorspace=bt709:iall=bt601-6-625:fast=1'
    run_ffmpeg([
        '-framerate', framerate_str,
        '-i', os.path.join(temp_directory_path, f'%06d.{roop.globals.CFG.output_image_format}'),
        '-c:v', 'libx264',
        *_rate_control('libx264', roop.globals.video_quality),
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-vf', vf,
        '-r', framerate_str,
        '-vsync', 'cfr',
        '-fps_mode', 'cfr',
        '-an',
        '-y', dest_filename
    ])
    return dest_filename


def create_gif_from_video(video_path: str, gif_path: str, target_fps: float = None):
    """Convert a video file to an optimised animated GIF.

    target_fps — if provided, use this frame rate instead of detecting it from
    the file.  Pass the known fps when converting from an intermediate temp MP4
    so we don't lose the original source timing through a second detect_fps call.
    """
    fps = target_fps if target_fps is not None else util.detect_fps(video_path)
    width, height = util.detect_dimensions(video_path)

    # Keep the larger dimension at its original size; auto-scale the other.
    if width >= height:
        scale = f'{width}:-1'
    else:
        scale = f'-1:{height}'

    run_ffmpeg(['-i', video_path, '-vf', f'fps={fps},scale={scale}:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse', '-loop', '0', gif_path])


def apply_media_transforms_gif(input_path: str, output_path: str,
                                vf_filters: list, target_fps=None) -> bool:
    """Re-encode an animated GIF with correct palette generation.

    FFmpeg's default GIF encoder uses a poor global palette that introduces
    colour artifacts on grayscale content.  This function uses the two-pass
    palettegen+paletteuse pipeline so the output palette is optimised for the
    actual frame content — exactly the same approach used by create_gif_from_video.

    vf_filters  - list of video filters to apply BEFORE palette generation
                  (e.g. crop, scale, transpose).  May be empty.
    target_fps  - if not None, a fps= filter is prepended so the frame-rate
                  of the output GIF matches the requested value.
    """
    all_filters = list(vf_filters)
    if target_fps is not None:
        all_filters.insert(0, f'fps={target_fps}')

    if all_filters:
        user_chain = ','.join(all_filters) + ','
    else:
        user_chain = ''

    # Two-pass palette approach in a single ffmpeg invocation using filtergraph.
    # The filter chain is: [user filters] → split → palettegen / paletteuse
    vf = f'{user_chain}split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse'
    return run_ffmpeg(['-i', input_path, '-vf', vf, '-loop', '0', output_path])



def create_video_from_gif(gif_path: str, output_path):
    fps = util.detect_fps(gif_path)
    vf = f"scale=trunc(iw/2)*2:trunc(ih/2)*2,pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p,fps={fps}"
    run_ffmpeg([
        '-i', gif_path,
        '-vf', vf,
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-an',
        '-shortest',
        output_path
    ])



def resize_video(input_path: str, output_path: str, width: int, height: int) -> bool:
    w = width + (width % 2)
    h = height + (height % 2)
    scale_filter = (
        f'scale={w}:{h}:force_original_aspect_ratio=decrease,'
        f'pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,pad=ceil(iw/2)*2:ceil(ih/2)*2'
    )
    return run_ffmpeg([
        '-i', input_path,
        '-map', '0:v:0',
        '-map', '0:a?',
        '-vf', scale_filter,
        '-c:v', 'libx264',
        *_rate_control('libx264', roop.globals.video_quality),
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-c:a', 'aac', '-b:a', '192k',
        output_path
    ])


def rotate_media(input_path: str, output_path: str, transform: str) -> bool:
    transform_map = {
        "90° Clockwise":        "transpose=1",
        "90° Counter-clockwise": "transpose=2",
        "180°":                  "transpose=1,transpose=1",
        "Flip Horizontal":       "hflip",
        "Flip Vertical":         "vflip",
    }
    vf = transform_map.get(transform, "transpose=1")
    has_audio = bool(util.audio_sample_rate(input_path))
    audio_flags = ['-c:a', 'aac', '-b:a', '192k'] if has_audio else ['-an']
    return run_ffmpeg([
        '-i', input_path,
        '-map', '0:v:0',
        '-map', '0:a?',
        '-vf', f"{vf},pad=ceil(iw/2)*2:ceil(ih/2)*2",
        '-c:v', 'libx264',
        *_rate_control('libx264', roop.globals.video_quality),
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-c:a', 'aac', '-b:a', '192k',
        output_path
    ])


def change_fps(input_path: str, output_path: str, fps: float) -> bool:
    has_audio = bool(util.audio_sample_rate(input_path))
    audio_flags = ['-c:a', 'aac', '-b:a', '192k'] if has_audio else ['-an']
    return run_ffmpeg([
        '-i', input_path,
        '-map', '0:v:0',
        '-map', '0:a?',
        '-vf', f'fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-c:v', 'libx264',
        *_rate_control('libx264', roop.globals.video_quality),
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-c:a', 'aac', '-b:a', '192k',
        output_path
    ])


def crop_media(input_path: str, output_path: str,
               left_pct: float, right_pct: float,
               top_pct: float,  bottom_pct: float) -> bool:
    l, r, t, b = left_pct / 100, right_pct / 100, top_pct / 100, bottom_pct / 100
    crop_filter = (
        f"crop=in_w*(1-{l:.4f}-{r:.4f}):in_h*(1-{t:.4f}-{b:.4f})"
        f":in_w*{l:.4f}:in_h*{t:.4f}"
    )
    has_audio = bool(util.audio_sample_rate(input_path))
    audio_flags = ['-c:a', 'aac', '-b:a', '192k'] if has_audio else ['-an']
    return run_ffmpeg([
        '-i', input_path,
        '-map', '0:v:0',
        '-map', '0:a?',
        '-vf', f"{crop_filter},pad=ceil(iw/2)*2:ceil(ih/2)*2",
        '-c:v', 'libx264',
        *_rate_control('libx264', roop.globals.video_quality),
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-c:a', 'aac', '-b:a', '192k',
        output_path
    ])


def apply_media_transforms(input_path: str, output_path: str,
                           vf_filters: list, is_video: bool) -> bool:
    """Apply a list of -vf filters in a single ffmpeg pass."""
    if not vf_filters:
        return False
    quality = roop.globals.video_quality   if roop.globals.video_quality is not None else 14
    all_filters = list(vf_filters) + (['pad=ceil(iw/2)*2:ceil(ih/2)*2'] if is_video else [])
    vf = ','.join(all_filters)
    args = ['-i', input_path, '-vf', vf]
    if is_video:
        args += [
            '-map', '0:v:0',
            '-map', '0:a?',
            '-c:v', 'libx264',
            *_rate_control('libx264', quality),
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            '-c:a', 'aac', '-b:a', '192k'
        ]
    args.append(output_path)
    return run_ffmpeg(args)


def extract_audio_wav(input_path: str, output_wav_path: str, sample_rate: int = 16000) -> bool:
    """Mono PCM WAV at *sample_rate* Hz — the driving audio for lip-sync's
    feature-extraction pass. 16kHz is Whisper's native input rate.

    The only audio-decode entry point in this codebase: every other audio
    operation here is a stream-copy mux (restore_audio), never a real decode.
    Staying ffmpeg-subprocess-based keeps that the same for extraction too,
    rather than adding a librosa/soundfile dependency for one caller.
    """
    return run_ffmpeg(['-i', input_path, '-vn', '-ac', '1', '-ar', str(sample_rate),
                       '-f', 'wav', output_wav_path])


def crop_to_fill(source_w: int, source_h: int,
                 target_ratio_w: float, target_ratio_h: float) -> tuple:
    """Centered crop percentages (left, right, top, bottom) that bring
    source_w x source_h to the target_ratio_w:target_ratio_h aspect ratio,
    trimming whichever axis is oversized relative to that ratio — the
    "crop-to-fill" behaviour social platforms use, as opposed to letterboxing.
    All-zero when the source already matches the ratio, or on degenerate input.
    """
    if source_w <= 0 or source_h <= 0 or target_ratio_w <= 0 or target_ratio_h <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    source_ar = source_w / source_h
    target_ar = target_ratio_w / target_ratio_h
    if source_ar > target_ar:
        # Wider than the target ratio: trim width, keep full height.
        keep_w = source_h * target_ar
        trim_pct = max(0.0, (source_w - keep_w) / source_w * 100.0) / 2
        return (trim_pct, trim_pct, 0.0, 0.0)
    if source_ar < target_ar:
        # Taller than the target ratio: trim height, keep full width.
        keep_h = source_w / target_ar
        trim_pct = max(0.0, (source_h - keep_h) / source_h * 100.0) / 2
        return (0.0, 0.0, trim_pct, trim_pct)
    return (0.0, 0.0, 0.0, 0.0)


def export_preset(input_path: str, output_path: str,
                  target_w: int, target_h: int) -> bool:
    """Crop *input_path* to fill the target_w:target_h aspect ratio (centered,
    no letterboxing), scale to that exact resolution, and re-encode in one
    ffmpeg pass using the app's own encoder/quality settings."""
    from roop.capturer import probe_media_dimensions
    dims = probe_media_dimensions(input_path)
    if not dims:
        return False
    source_w, source_h = dims
    l, r, t, b = crop_to_fill(source_w, source_h, target_w, target_h)
    l, r, t, b = l / 100, r / 100, t / 100, b / 100
    filters = [
        f"crop=in_w*(1-{l:.4f}-{r:.4f}):in_h*(1-{t:.4f}-{b:.4f}):in_w*{l:.4f}:in_h*{t:.4f}",
        f"scale={target_w}:{target_h}",
    ]
    return apply_media_transforms(input_path, output_path, filters, is_video=True)


def apply_media_transforms_webp(input_path: str, output_path: str,
                                vf_filters: list, fps: float) -> bool:
    """Process animated webp: decode frames via PIL, pipe through ffmpeg with vf filters.

    FFmpeg cannot reliably decode animated webp files with malformed Exif headers.
    This function bypasses that by loading frames with Pillow and feeding raw BGR
    video into ffmpeg via stdin, applying any vf filters in a single pass.
    Output is always an mp4 (caller must ensure output_path has .mp4 extension).
    """
    import subprocess
    import numpy as np
    import cv2
    from PIL import Image

    try:
        frames = []
        width = height = 0
        with Image.open(input_path) as img:
            width, height = img.width, img.height
            for i in range(getattr(img, 'n_frames', 1)):
                img.seek(i)
                frame_bgr = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)
                frames.append(frame_bgr)
    except Exception as e:
        print(f"apply_media_transforms_webp: failed to load frames: {e}")
        return False

    if not frames or width == 0 or height == 0:
        print("apply_media_transforms_webp: no frames or zero dimensions")
        return False

    # video_encoder/quality may be None if faceswap tab hasn't run yet — use safe defaults
    codec   = roop.globals.video_encoder   or 'libx264'
    quality = roop.globals.video_quality   if roop.globals.video_quality is not None else 14

    # yuv420p requires even dimensions — round odd width/height down before encoding.
    even_scale = 'scale=trunc(iw/2)*2:trunc(ih/2)*2'
    user_vf = ','.join(vf_filters)
    vf = f'{user_vf},{even_scale}' if user_vf else even_scale
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-hwaccel', 'auto', '-y',
        '-loglevel', roop.globals.log_level,
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}',
        '-pix_fmt', 'bgr24',
        '-r', str(fps),
        '-an', '-i', '-',
        '-vf', vf,
        '-c:v', 'libx264',
        *_rate_control('libx264', quality),
        *EXACT_COLOURS, '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        output_path,
    ]
    print(f"apply_media_transforms_webp: piping {len(frames)} frames @ {fps} fps")
    print(' '.join(cmd))

    # Concatenate all raw frame bytes up front so we can pass them via
    # communicate(input=...).  communicate() uses internal threads to write
    # stdin and drain stderr simultaneously, preventing the deadlock that occurs
    # when -loglevel debug fills the stderr pipe while we're still writing stdin.
    raw_data = b''.join(f.tobytes() for f in frames)

    try:
        popen_params = {
            'stdin':  subprocess.PIPE,
            'stdout': subprocess.DEVNULL,   # we don't read stdout
            'stderr': subprocess.PIPE,
        }
        if os.name == 'nt':
            popen_params['creationflags'] = 0x08000000  # CREATE_NO_WINDOW
        proc = subprocess.Popen(cmd, **popen_params)
        _, stderr = proc.communicate(input=raw_data)
        if proc.returncode != 0:
            print(f"apply_media_transforms_webp ffmpeg error:\n{stderr.decode(errors='replace')}")
        return proc.returncode == 0
    except Exception as e:
        print(f"apply_media_transforms_webp: subprocess failed: {e}")
        return False


def create_video_from_frames_dir(frames_dir: str, output_path: str, fps: float,
                                  image_format: str = 'png') -> bool:
    """Re-assemble a video from a directory of sequentially named frame images.

    Frames must follow the %06d.<image_format> naming convention that
    extract_frames() produces (e.g. 000001.png, 000002.png …).
    """
    quality = roop.globals.video_quality   if roop.globals.video_quality is not None else 14
    # scale=trunc(iw/2)*2:trunc(ih/2)*2 rounds odd dimensions down to even, required by yuv420p.
    fps = util.constant_frame_rate(fps)
    vf = util.cfr_video_filter(fps) + ',scale=trunc(iw/2)*2:trunc(ih/2)*2,pad=ceil(iw/2)*2:ceil(ih/2)*2,colorspace=bt709:iall=bt601-6-625:fast=1'
    return run_ffmpeg([
        '-framerate', str(fps),
        '-i',    os.path.join(frames_dir, f'%06d.{image_format}'),
        '-c:v',  'libx264',
    ] + _rate_control('libx264', quality) + [
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-vf',   vf,
        '-r', str(fps), '-vsync', 'cfr', '-fps_mode', 'cfr',
        '-an',
        '-y',    output_path,
    ])


def create_gif_from_frames_dir(frames_dir: str, output_path: str, fps: float,
                                width: int, height: int,
                                image_format: str = 'png') -> bool:
    """Re-assemble an animated GIF from a directory of sequentially named frame images.

    Uses the two-pass palettegen+paletteuse pipeline for accurate colour reproduction.
    Frames must follow the %06d.<image_format> naming convention.
    """
    if width and height:
        scale = f'{width}:-1' if width >= height else f'-1:{height}'
    else:
        scale = 'iw:ih'   # no-op scale if dimensions are unknown
    vf = (
        f'scale={scale}:flags=lanczos,'
        f'split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse'
    )
    return run_ffmpeg([
        '-r',   str(fps),
        '-i',   os.path.join(frames_dir, f'%06d.{image_format}'),
        '-vf',  vf,
        '-loop', '0',
        output_path,
    ])


def _stream_duration(path: str, selector: str):
    """Seconds of one stream (ffprobe `-select_streams selector`), or None."""
    exe = ffmpeg_binary()
    probe = 'ffprobe'
    if exe:
        cand = os.path.join(os.path.dirname(exe), 'ffprobe' + ('.exe' if os.name == 'nt' else ''))
        if os.path.isfile(cand):
            probe = cand
    try:
        out = subprocess.run([probe, '-v', 'error', '-select_streams', selector,
                              '-show_entries', 'stream=duration', '-of', 'default=nw=1:nk=1', path],
                             capture_output=True, text=True, timeout=15, check=False).stdout
        value = float((out or '').strip().splitlines()[0])
        return value if value > 0 else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _late_start(video: str) -> float:
    """Seconds before the first frame of a re-timed intermediate (the picture starts after the sound), else 0.

    ffmpeg moves an input that starts late to 0; the mux has to ask for the gap again with ``-itsoffset``."""
    if not video.lower().endswith(('.mp4', '.mov', '.m4v')):
        from roop.finalize_output import probe_container
        return max(0.0, ((probe_container(video) or {}).get('video') or {}).get('start_s') or 0.0)
    from roop import mp4_timing
    try:
        return max(0.0, (mp4_timing.edit_span(video, b'vide') or (0.0, 0.0))[0])
    except (OSError, ValueError) as exc:
        _swallowed('roop/util_ffmpeg.py:late_start', exc, 'the picture starts with the sound')
        return 0.0


def _metadata_args(metadata, final_video: str) -> List[str]:
    """Output options for global tags written BY the mux, plus +faststart for an MP4/MOV.

    The synthetic-media label (``synthetic_label.metadata_tags``) used to be added by a second stream-copy remux AFTER
    Stage 4 had verified the file: that remux rewrote the whole file once more and dropped the audio track's END edit,
    so a trimmed render that left the mux sample-exact (-0.02 ms) came out with its audio 5-21 ms past the last frame
    (measured 2026-12-08, `benchmarks/04_final_benchmark_report.md`). Written here, the tag is in the file Stage 4
    verifies. `+use_metadata_tags` is what the label remux used, so the custom key survives the MP4 muxer."""
    args: List[str] = []
    for key, value in (metadata or {}).items():
        args += ['-metadata', f'{key}={value}']
    if final_video.lower().endswith(('.mp4', '.mov', '.m4v')):
        args += ['-movflags', '+faststart+use_metadata_tags' if any((metadata or {}).values()) else '+faststart']
    return args


def _without_location(source: str) -> Dict[str, str]:
    """The source's tags that say WHERE it was filmed, each with an empty value: ffmpeg then leaves them out.

    A render carries the source's title, date and camera on. Its place would publish someone's home with the video."""
    from roop.ffmpeg_path import ffprobe_binary
    try:
        out = subprocess.run([ffprobe_binary(), '-v', 'error', '-show_entries', 'format_tags', '-of', 'json', source],
                             capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=20).stdout
        tags = (json.loads(out or '{}').get('format') or {}).get('tags') or {}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _swallowed('roop/util_ffmpeg.py:location', exc, 'the usual location tags are removed by name')
        tags = {'location': '', 'com.apple.quicktime.location.ISO6709': ''}
    return {key: '' for key in tags if re.search(r'location|iso6709|gps|\xa9xyz', key, re.I)}


# Audio codecs an override track is stream-copied in, per output container. Anything else is encoded to AAC, as every
# override was before 2026-12-08. Only what was MEASURED sample-exact through the copy path (decode cross-correlation,
# benchmarks/tools/av_drift.py: AAC 0.000 ms at head and tail, untrimmed and trimmed at 31 / 149 frames). MP3 copied
# fine but sat 0.98 ms off after a trim (its edit-list skip does not account for the MP3 decoder delay), so it stays on
# the exact AAC path. Deliberately narrower than what FFmpeg 8 will mux: it puts PCM in an MP4 as `ipcm` (ISO 23003-5),
# which browsers - the app's own output player - do not decode, so a WAV dub stays AAC.
_COPY_AUDIO = {
    '.mp4': frozenset({'aac'}),
    '.m4v': frozenset({'aac'}),
    '.mov': frozenset({'aac'}),
}


def _audio_codec(path: str):
    """codec_name of the first audio stream, or None."""
    from roop.ffmpeg_path import ffprobe_binary
    try:
        out = subprocess.run([ffprobe_binary() or 'ffprobe', '-v', 'error', '-select_streams', 'a:0',
                              '-show_entries', 'stream=codec_name', '-of', 'default=nw=1:nk=1', path],
                             capture_output=True, text=True, timeout=15, check=False).stdout
        return (out or '').strip().splitlines()[0].strip().lower() or None
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def _override_is_copyable(audio_file: str, final_video: str) -> bool:
    allowed = _COPY_AUDIO.get(os.path.splitext(final_video)[1].lower())
    if allowed is None:                     # mkv and friends carry anything FFmpeg can copy
        return _audio_codec(audio_file) is not None
    return _audio_codec(audio_file) in allowed


def mux_with_audio_track(intermediate_video: str, audio_file: str, timing_source: str, trim_frame_start,
                         trim_frame_end, final_video: str, audio_offset_ms: float = 0.0, metadata=None) -> bool:
    """Mux *audio_file* (an override track, or the source's own audio with a slip) onto *intermediate_video*.

    Stage 17. The stream-copy path in ``_restore_audio_impl`` is wrong for these two cases: it takes the trim point's
    frame rate from the file it is handed (``detect_fps`` of a ``.wav`` is the 24.0 fallback, so a 30 fps render
    trimmed at frame 150 cut its dub at 6.25 s, not 5.0 s - measured), and a slip needs a cut finer than a packet. This
    path takes the trim from *timing_source* (the real target video, VFR-aware like the other path) and re-encodes the
    AUDIO only to AAC; the video stays a stream copy.

    ``audio_offset_ms`` > 0 plays the audio LATER than the video (head silence), < 0 earlier (a later cut):
    ``mouth_custody.mux_trim_s``. The cut is sample-exact (decoded, not packet-aligned).
    """
    from core.cpu_topology import e_core_scope
    from roop import mouth_custody
    metadata = {**_without_location(timing_source), **(metadata or {})}
    with e_core_scope():
        fps = util.constant_frame_rate(util.detect_fps(timing_source))
        vfr_window = None
        try:
            from roop import vfr_timing
            vfr_window = vfr_timing.audio_window(timing_source, trim_frame_start, trim_frame_end)
        except Exception as _vfr_exc:
            _swallowed('roop/util_ffmpeg.py:vfr_window', _vfr_exc, 'audio window falls back to frame / constant fps')
        start_s = (trim_frame_start / fps) if (trim_frame_start and fps) else 0.0
        if vfr_window is not None and trim_frame_start:
            start_s = vfr_window.start_s
        cut_from, lead = mouth_custody.mux_trim_s(start_s, audio_offset_ms)
        video_s = _stream_duration(intermediate_video, 'v:0')
        late = _late_start(intermediate_video)
        cmd = ['-itsoffset', format(late, '.6f'), '-i', intermediate_video,
               '-ss', format(cut_from, '.6f'), '-i', audio_file,
               '-i', timing_source,
               '-map', '0:v:0', '-map', '1:a:0?',
               # Global metadata of the ORIGINAL video (input 2), as the stream-copy path carries from its input 1.
               '-map_metadata', '2',
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k']
        # first_pts=0: a decoder that swallows its first packets (WMA) leaves silence there, not an earlier sound.
        fill = 'aresample=async=1:first_pts=0'
        cmd += ['-af', fill + (',adelay=%d:all=1' % int(round(lead * 1000.0)) if lead > 0 else '')]
        # Bounded by the VIDEO's own length, never -shortest (see _restore_audio_impl: -shortest dropped frames).
        if video_s:
            cmd += ['-t', format(video_s + late, '.6f')]
        cmd += _metadata_args(metadata, final_video)
        return run_ffmpeg(cmd + [final_video])


def restore_audio(intermediate_video: str, original_video: str, trim_frame_start, trim_frame_end, final_video: str,
                  *, timing_source: str = None, audio_offset_ms: float = 0.0, metadata=None) -> bool:
    """Mux audio from *original_video* into *intermediate_video*, writing *final_video*.

    The VIDEO is always a stream copy. The audio:

      * the source's own audio, no slip: stream copy (``_restore_audio_impl``). When the output container cannot carry
        that codec (a WMV's wmav2, ADPCM, mu-law in an MP4: FFmpeg refuses the copy) the audio alone is encoded to AAC
        by ``mux_with_audio_track``. Before 2026-12-08 that refusal failed Stage 4 and the render was not delivered.
      * an override track (``timing_source`` = the target video, *original_video* = the track), no slip: stream copy
        when its codec is one the container plays (``_COPY_AUDIO``), cut on the VIDEO's timing; otherwise AAC.
      * a non-zero ``audio_offset_ms``: ``mux_with_audio_track`` (AAC, sample-exact slip).

    ``metadata``: global tags written by this mux (the synthetic-media label), see ``_metadata_args``.

    Uses -map 0:v:0 (video from the processed clip) and -map 1:a:0? (audio from
    the original source, optional so it silently succeeds on source-less files).
    trim_frame_start / trim_frame_end are used to seek the audio source to the
    correct position when the original was trimmed before processing.
    Also carries the original container's GLOBAL metadata (-map_metadata 1);
    stream-level rotation side data is deliberately left alone, see below.
    Returns True on success, False on failure.
    """
    from core.cpu_topology import e_core_scope
    slip = abs(float(audio_offset_ms or 0.0)) > 1e-9
    metadata = {**_without_location(timing_source or original_video), **(metadata or {})}
    override = timing_source is not None and os.path.abspath(timing_source) != os.path.abspath(original_video)
    if not slip and not override:
        with e_core_scope():
            if _restore_audio_impl(intermediate_video, original_video, trim_frame_start, trim_frame_end, final_video,
                                   metadata=metadata):
                return True
        if util.audio_sample_rate(original_video) is None:
            return False                    # no audio to encode: the copy failed for another reason
        print("[A/V] the source audio cannot be stream-copied into this container; encoding the audio to AAC "
              "(the video stays a stream copy)")
        return mux_with_audio_track(intermediate_video, original_video, original_video, trim_frame_start,
                                    trim_frame_end, final_video, 0.0, metadata=metadata)
    if not slip and _override_is_copyable(original_video, final_video):
        print("[A/V] stream-copying the override audio track (no re-encode)")
        with e_core_scope():
            if _restore_audio_impl(intermediate_video, timing_source, trim_frame_start, trim_frame_end, final_video,
                                   audio_file=original_video, metadata=metadata):
                return True
    return mux_with_audio_track(intermediate_video, original_video, timing_source or original_video,
                                trim_frame_start, trim_frame_end, final_video, audio_offset_ms, metadata=metadata)


def _first_audio_packet_s(path: str, at_s: float = 0.0):
    """Time of the first audio packet at or after ``at_s``, or None. Both count from the file's start, as ffmpeg's
    ``-ss`` does: the packets of a transport stream are stamped from 1.4 s on."""
    import json as _json
    from roop.ffmpeg_path import ffprobe_binary
    from roop.finalize_output import probe_container
    origin = (probe_container(path) or {}).get('start_s') or 0.0
    at_s += origin
    cmd = [ffprobe_binary(), '-v', 'error', '-select_streams', 'a:0', '-read_intervals', f'{max(0.0, at_s - 0.25):.6f}%+0.75',
           '-show_entries', 'packet=pts_time', '-of', 'json', path]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    times = sorted(float(p['pts_time']) for p in (_json.loads(out or '{}').get('packets') or []) if p.get('pts_time') not in (None, 'N/A'))
    later = [t for t in times if t >= at_s - 1e-6]
    return later[0] - origin if later else None


def _skip_audio_head(original_video: str, final_video: str, cut_from_s: float, start_s: float, video_s: float) -> None:
    """After a stream-copy audio cut that began `start_s - cut_from_s` before the trim point: make the trim point t = 0.

    The first kept source packet is the first one at/after `cut_from_s`; the muxer put it at the final file's first audio
    packet time. Skip (start_s - that packet) seconds of it by edit list and end the track with the video."""
    try:
        from roop import mp4_timing
        p_first = _first_audio_packet_s(original_video, cut_from_s)
        if p_first is None:
            return
        # The track's first packet is media time 0 (any shift the muxer applied is an edit-list delay, replaced below).
        skip = start_s - p_first                      # into the audio track's media
        if skip < 0 or skip > 1.0:
            return                                    # not the geometry this assumes: leave the packet-aligned cut
        # The video's first frame is not always at 0 (a B-frame delay shifts BOTH streams by the same amount): the
        # audio must begin where the video does.
        v0 = float(mp4_timing.presentation_seconds(final_video)[0])
        mp4_timing.trim_audio_head(final_video, skip, video_s, delay_s=v0)
    except Exception as _exc:
        _swallowed('roop/util_ffmpeg.py:skip_audio_head', _exc, 'audio keeps its packet-aligned start')


def _restore_audio_impl(intermediate_video: str, original_video: str, trim_frame_start, trim_frame_end, final_video: str,
                        audio_file: str = None, metadata=None) -> bool:
    """Stream-copy mux. *original_video* is the timing and global-metadata authority; the audio is read from
    *audio_file* (an override track) when given, else from *original_video* itself."""
    audio_in = audio_file or original_video
    fps = util.constant_frame_rate(util.detect_fps(original_video))
    is_mp4 = final_video.lower().endswith(('.mp4', '.mov', '.m4v'))
    # On a variable-frame-rate source `frame / constant_fps` is not where that frame is: use its real timestamp.
    vfr_window = None
    try:
        from roop import vfr_timing
        vfr_window = vfr_timing.audio_window(original_video, trim_frame_start, trim_frame_end)
    except Exception as _vfr_exc:
        _swallowed('roop/util_ffmpeg.py:vfr_window', _vfr_exc, 'audio window falls back to frame / constant fps')

    # Seek the audio source to match any trim that was applied before processing.
    # No seek at all for an untrimmed render: an input `-ss 0` is not a no-op. On an AVI source FFmpeg answers it with
    # "could not seek to position 0.000" and starts the audio 1.3 s late, and Stage 4 then rejected the render
    # (measured 2026-12-08: mp3-in-AVI, audio 1,296-1,306 ms after the video, untrimmed and trim_start=0).
    audio_seek = []
    if trim_frame_start:
        audio_seek += ['-ss', format(trim_frame_start / fps, ".2f")]
    duration = None
    if trim_frame_end is not None:
        duration = max(0.0, (trim_frame_end - (trim_frame_start or 0)) / fps)
        if vfr_window is not None and vfr_window.duration_s is not None:
            duration = vfr_window.duration_s

    rate = util.audio_sample_rate(audio_in)
    if rate is not None:
        print(f"[A/V] stream-copying {rate} Hz {'override' if audio_file else 'source'} audio with CFR video PTS")

    # A TRIMMED render cuts its audio in a separate, audio-only pass.
    #
    # The single command below seeks with `-ss` as an INPUT option, and with
    # `-c:a copy` that is not a cut: the demuxer seeks the whole file to the
    # VIDEO keyframe before the trim point and keeps the audio from there with
    # negative timestamps (ffmpeg's documented stream-copy behaviour), and
    # `-avoid_negative_ts make_zero` then shifts every stream by that amount.
    # The delivered file had its VIDEO start late by (trim point - preceding
    # source keyframe): b1.mp4 trimmed at frame 200 came out with video
    # start_time 3.788 s against audio at 0 (found 2026-09-24 through the output
    # player's compare view, which showed the two sides on different scenes).
    #
    # An OUTPUT-side `-ss` on an audio-only output is exact to the audio packet
    # (every AAC packet is a sync point) and still a stream copy, so the fix
    # costs no re-encode. Measured on that clip: both streams start together,
    # audio within 17.5 ms (one AAC packet) of an exact cut of the source.
    # Any failure (no audio stream, an odd container) falls through to the
    # original single command, which is right whenever trim_start is 0.
    start_s = (trim_frame_start / fps) if (trim_frame_start and fps) else 0.0
    if vfr_window is not None and trim_frame_start:
        start_s = vfr_window.start_s
    # ffmpeg counts a transport stream from the first stream it USES: sound that starts after the picture, read alone,
    # would start at once.
    from roop.finalize_output import probe_container
    probe = probe_container(audio_in) or {}
    sound_s = max(0.0, ((probe.get('audio') or {}).get('start_s') or 0.0) - probe.get('start_s', 0.0))
    gap = []
    if not audio_file and original_video.lower().endswith(('.ts', '.mts', '.m2ts')):
        gap = ['-itsoffset', format(sound_s, '.6f')]
    if start_s > 0:
        audio_cut = os.path.splitext(final_video)[0] + '.__audio_cut.mka'
        # A stream-copy cut can only begin on a packet boundary (AAC: 1024 samples = 23 ms at 44.1 kHz), and the muxer then
        # puts that first packet at t = 0: the audio came out EARLY by the gap between the trim point and the packet
        # (19.0 ms measured, 0..23 ms in general). In an MP4 the gap is repaired exactly: cut `lead` (3 packets) BEFORE
        # the trim point, and let the audio track's edit list skip the remainder, so the trim point is t = 0 to the
        # sample. Other containers keep the packet-aligned cut (no edit list to carry the skip).
        lead = min(start_s, 3.0 * 1024.0 / float(rate or 44100)) if is_mp4 else 0.0
        # Sound that begins after the trim point: nothing to skip, and ffmpeg moves the cut's first packet to 0, so the
        # silence before it has to be asked for again.
        silence = max(0.0, sound_s - start_s)
        if silence:
            lead = 0.0
        try:
            cut = gap + ['-i', audio_in, '-map', '0:a:0?', '-vn', '-sn', '-dn',
                   '-ss', format(start_s - lead, '.6f')]
            if duration is not None:
                cut += ['-t', format(duration + lead, '.6f')]
            cut += ['-c:a', 'copy', audio_cut]
            if run_ffmpeg(cut) and os.path.isfile(audio_cut) and os.path.getsize(audio_cut) > 0:
                muxed = (
                    ['-i', intermediate_video,
                     # Input 1 stays the ORIGINAL (global metadata, see below);
                     # the already-cut audio is input 2.
                     '-i', original_video,
                     '-itsoffset', format(silence, '.6f'), '-i', audio_cut,
                     '-map', '0:v:0',
                     '-map', '2:a:0?',
                     '-map_metadata', '1',
                     '-c:v', 'copy', '-c:a', 'copy',
                     '-avoid_negative_ts', 'make_zero']
                )
                # Bounded by the VIDEO's own length, not `-shortest`. The cut
                # audio is packet-aligned and so a few ms shorter than the
                # video, and `-shortest` (interleave-buffered) then dropped the
                # render's last 3 frames on b1.mp4 (120 -> 117). A render that
                # was STOPPED is shorter than its trim, and this bound keeps
                # its audio from running on past the last frame.
                video_s = _stream_duration(intermediate_video, 'v:0')
                if video_s:
                    muxed += ['-t', format(video_s + lead, '.6f')]
                muxed += _metadata_args(metadata, final_video)
                if run_ffmpeg(muxed + [final_video]):
                    if is_mp4 and lead > 0 and video_s:
                        _skip_audio_head(audio_in, final_video, start_s - lead, start_s, video_s)
                    return True
        finally:
            with contextlib.suppress(OSError):
                os.remove(audio_cut)

    # Input 1 is always the ORIGINAL (global metadata); an override track is input 2 and carries the seek.
    late = _late_start(intermediate_video)
    video_in = ['-itsoffset', format(late, '.6f'), '-i', intermediate_video]
    if audio_file:
        inputs, audio_map = video_in + ['-i', original_video] + audio_seek + ['-i', audio_file], '2:a:0?'
    else:
        inputs, audio_map = video_in + audio_seek + gap + ['-i', original_video], '1:a:0?'
    commands = (
        inputs
        + ['-map', '0:v:0',
           '-map', audio_map,
           # Carry the ORIGINAL container's global metadata (creation_time,
           # title, artist, ...) onto the render. Input 1 is the original, so
           # this is `1` and not `0` -- input 0 is the freshly encoded video,
           # whose only tags are the ones ffmpeg just invented for it, and
           # ffmpeg's default (map from input 0) is what silently dropped
           # creation_time on every render before this.
           #
           # GLOBAL metadata only. The rotation tag is not metadata this mux
           # takes from the original: it travels on the video stream it copies
           # (input 0), where carry_display_rotation put it.
           '-map_metadata', '1',
           '-c:v', 'copy', '-c:a', 'copy',
           '-fps_mode', 'cfr',          # (`-vsync cfr` beside it was the deprecated spelling of the same option)
          ]
    )
    # On an untrimmed MP4, the muxer's default edit list keeps AAC priming out of playback.
    # Forcing make_zero shifts the priming packets into the visible timeline, ahead of the video.
    if not is_mp4 or start_s > 0:
        commands += ['-avoid_negative_ts', 'make_zero']
    # Bounded by the VIDEO's own length, never `-shortest`. Source audio ends a
    # fraction of a frame before its video as a matter of course (AAC packets are
    # 21.3 ms), and `-shortest` then dropped the render's LAST frame: a 90-frame
    # 29.97 fps render came out as 89 (found 2026-10-03 by
    # tests/test_performance_regression.py; the trimmed branch above fixed the same
    # defect for b1.mp4, 120 -> 117, and this untrimmed branch kept it). A render
    # that was STOPPED early is shorter than its trim, so this bound still keeps the
    # audio from running on past the last frame.
    video_s = _stream_duration(intermediate_video, 'v:0')
    bounds = [b for b in (duration, video_s + late if video_s else None) if b is not None]
    if bounds:
        commands += ['-t', format(min(bounds), '.6f')]
    else:
        commands += ['-shortest']     # video length unknown: the old behaviour
    commands += _metadata_args(metadata, final_video)
    commands += [final_video]
    return run_ffmpeg(commands)
