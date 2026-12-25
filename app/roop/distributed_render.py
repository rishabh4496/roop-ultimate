"""GOP-aligned, multi-process project rendering.

The temporary MP4s are the timing authority.  Elementary streams are exported
as deliverables, but cannot be used as concat inputs: Annex B has no PTS/DTS.

WHAT THIS MODULE IS NOT.  It runs no model and decodes no frame.  It plans GOP
boundaries from packets, STREAM-COPIES each slice (``-c:v copy``: no decode, no
re-encode, so nothing for NVDEC/NVENC to do and a re-encode here would add a
generation of loss and break the IDR checks), launches one ``run.py --project
--render`` child per chunk, and joins the results with ``-f concat -c copy``.
Everything the render pipeline does - NVDEC decode, the configured NVENC encoder,
``create_strictly_accelerated_session``, cross-frame swap batching (sized per
card by ``perf_batch_swap='auto'``) - happens inside that child, which is the
ordinary pipeline, so it cannot bypass those stages.  Per-GPU isolation is the
process boundary: ``CUDA_VISIBLE_DEVICES=<uuid>`` plus ``--cuda_device_id 0`` gives
each worker its own CUDA context and ORT arenas, and the TensorRT engine cache
namespace (``backend_manager.cache_namespace``) already carries the GPU name,
SM version and driver.  A session factory or a batch loop added HERE would have
nothing to run.  Not exercised: a host with two GPUs (both development machines
have one), and two identical GPUs building the same missing engine into the one
shared cache directory at once on a cold cache.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

_ROOP_DIR = Path(__file__).resolve().parent
_APP_DIR = _ROOP_DIR.parent
while str(_ROOP_DIR) in sys.path:
    sys.path.remove(str(_ROOP_DIR))
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))
if str(_APP_DIR.parent) not in sys.path:
    sys.path.append(str(_APP_DIR.parent))           # face_engine, which signs the finished file

from roop.ffmpeg_path import ffmpeg_binary, ffprobe_binary
from roop import project_io
from roop import finalize_output
from roop.degrade import swallowed as _swallowed
from roop.journal import file_sha256, read_journal, write_journal
from roop.segment_commit import CommitKey, SegmentLedger, WorkerCost, assign_chunk, check_partition


# ── chunk sizing and worker count (2026-12-08, benchmarks/04_final_benchmark_report.md) ──────────────────────────
#
# Every chunk is a fresh `run.py` process: startup (~40 s after the Phase 2 probe memo), the Stage 1 analyser pool
# rebuild, a cold Stage 2 tracker and teardown, paid again per chunk, against ~45-55 ms of work per frame (S1 + S2 + S3
# on the 4070, 720p, Restore Ultra + RealityUX). The historical default of 10 s chunks (300 frames, ~16 s of work)
# spent ~3/4 of every GPU's time starting processes. MIN_CHUNK_FRAMES keeps that fixed cost near 10% of a chunk.
#
# Chunks are EQUAL and their count is a MULTIPLE of the worker count: with a shared queue (every worker pulls the next
# chunk when it finishes one) equal GPUs then finish together, and a slower GPU simply takes fewer chunks. Up to
# MAX_CHUNKS_PER_WORKER per worker when the clip is long enough, which bounds the straggler tail of a mixed pair to
# about one chunk of the slower card. (A 5-chunk plan on 2 equal GPUs makes one of them render 3/5 of the clip:
# a 20% longer wall clock than 2 chunks.)
PER_CHUNK_FIXED_S = 45.0
MIN_CHUNK_FRAMES = 9000
MAX_CHUNKS_PER_WORKER = 3
# One render process peaked at 16.7 GB RSS on the 3,000-frame slice (01_baseline_audit.md); two of them do not fit in
# a 32 GB host. Concurrent workers are limited to what the host's AVAILABLE memory holds.
WORKER_RAM_GB = 17.0

# ── several workers on ONE GPU (2026-12-08) ───────────────────────────────────────────────────────────────────────
#
# One render process cannot fill the GPU: Stage 3 is bound by the interpreter lock (GPU ~50% on the 4070 with the
# segment heap, roop/segment_heap.py). A second process has its own interpreter, so chunks rendered side by side on the
# same card add up. Each extra worker on a card is a LEAN process: model pools of one (LEAN_POOL_ENV; the app's
# automatic pools are 2 per model, ~7 GB VRAM and ~16.8 GB resident per process, so two default processes fit neither
# a 12 GB card nor a 32 GB host). A value the user exported wins over the lean default.
MAX_WORKERS_PER_GPU = 4
WORKER_VRAM_GB = 4.5            # lean process on the 4070, 720p, hyperswap + Restore Ultra + RealityUX (measured)
LEAN_WORKER_RAM_GB = 12.5       # its peak working set, same job (measured)
CHUNK_STALL_S = 30 * 60.0        # a cold TensorRT build prints nothing for minutes; half an hour of silence is a hang
RETRY_WAIT_S = 1.0               # how often a waiting card looks again
LEAN_POOL_ENV = {"ROOP_TRT_POOL": "1", "ROOP_DETECTOR_POOL": "1", "ROOP_DETMASK_POOL": "1", "ROOP_EXPR_POOL": "1"}


def workers_per_gpu_for(free_vram_gb: list[float | None], available_ram_gb: float | None,
                        worker_vram_gb: float = WORKER_VRAM_GB, worker_ram_gb: float = LEAN_WORKER_RAM_GB,
                        cap: int = MAX_WORKERS_PER_GPU,
                        conservative_on_unknown: bool = False) -> int:
    """Workers per GPU that the emptiest-fitting card's free VRAM and the host's free RAM both hold (>= 1).

    One number for every card (the smallest that fits all of them): the shared chunk queue already gives a faster card
    more chunks, so per-card counts are not needed to keep the cards busy.

    When ``conservative_on_unknown`` is True and any VRAM sensor or the RAM sensor is ``None``,
    concurrency is clamped to ``1`` instead of assuming unbounded memory.
    """
    if conservative_on_unknown and (not free_vram_gb or any(v is None for v in free_vram_gb)
                                    or available_ram_gb is None):
        return 1
    per_gpu = max(1, int(cap))
    known = [float(v) for v in free_vram_gb if v is not None]
    if known and worker_vram_gb > 0:
        per_gpu = min(per_gpu, int(min(known) // float(worker_vram_gb)))
    n_gpus = max(1, len(free_vram_gb))
    if available_ram_gb is not None and worker_ram_gb > 0:
        per_gpu = min(per_gpu, int(float(available_ram_gb) // float(worker_ram_gb)) // n_gpus)
    return max(1, per_gpu)


def worker_slots(gpus: list[str], per_gpu: int) -> list[str]:
    """One entry per concurrent worker, spread across cards first: ``[a, b, a, b]`` for 2 per GPU on two GPUs, so any
    prefix (a RAM cap or a short clip cutting the count) still uses every card before doubling up on one."""
    return [gpu for _ in range(max(1, int(per_gpu))) for gpu in gpus]


def _free_vram_gb(device: str) -> float | None:
    """Free memory of one card (by UUID) as nvidia-smi reports it, in GB; None when it cannot be read."""
    try:
        result = _run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], timeout=15)
    except Exception as error:
        print(f"[Distributed] free VRAM unknown ({type(error).__name__}: {error})", flush=True)
        return None
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == device:
            try:
                return float(parts[1]) / 1024.0
            except ValueError:
                return None
    return None


def auto_chunk_count(total_frames: int, n_workers: int, min_chunk_frames: int = MIN_CHUNK_FRAMES,
                     max_per_worker: int = MAX_CHUNKS_PER_WORKER) -> int:
    """How many equal chunks to cut `total_frames` into for `n_workers` concurrent GPU workers."""
    n_workers = max(1, int(n_workers))
    if n_workers == 1:
        return 1                    # one GPU: every extra chunk is only another process start and another seam
    per_worker = int(total_frames) // (n_workers * max(1, int(min_chunk_frames)))
    return n_workers * max(1, min(int(max_per_worker), per_worker))


def parallel_workers(n_gpus: int, n_chunks: int, available_gb: float | None,
                     worker_ram_gb: float = WORKER_RAM_GB,
                     conservative_on_unknown: bool = False) -> int:
    """GPU workers that may run at once: one per GPU, never more than chunks, never more than RAM holds (>= 1).

    When ``conservative_on_unknown`` is True and ``available_gb`` is ``None``, returns ``1``.
    """
    if conservative_on_unknown and available_gb is None:
        return 1
    workers = max(1, min(int(n_gpus), int(n_chunks)))
    if available_gb is not None and worker_ram_gb > 0:
        workers = max(1, min(workers, int(float(available_gb) // float(worker_ram_gb))))
    return workers


def _available_ram_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().available / 1024.0 ** 3
    except Exception as error:
        print(f"[Distributed] free RAM unknown ({type(error).__name__}: {error}); workers are not RAM-capped")
        return None


@dataclass(frozen=True)
class Chunk:
    index: int
    start_frame: int
    end_frame: int
    start_time: Fraction
    end_time: Fraction
    first_packet_hash: str = ""
    decode: Chunk | None = None
    post_roll: int = 0

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def pre_roll(self) -> int:
        return self.start_frame - self.decode.start_frame if self.decode else 0


class ChildFailed(RuntimeError):
    """A command that ended with an error. `returncode` 2 is a refusal: asking again gets the same answer."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


def _run(command: list[str], *, timeout: int | None = None,
         env: dict | None = None, cwd: str | None = None,
         log_path: str | None = None, stop: threading.Event | None = None) -> subprocess.CompletedProcess:
    """`log_path`: a render child. Its output goes there as it comes, and it is ended when it stops getting on, when
    `stop` is set, and when this process dies."""
    flags = 0x08000000 if os.name == "nt" else 0
    if log_path is not None:
        return _run_watched(command, env, cwd, log_path, stop, flags)
    # UTF-8 with replacement, not the locale: `text=True` decoded a render child's output with the Windows ANSI code
    # page, the first box-drawing / em-dash byte raised UnicodeDecodeError in the reader thread, `stdout` came back
    # None and every chunk "failed" with "'NoneType' object is not subscriptable" (2026-12-08, the first real
    # distributed run on this machine). The child is told to write UTF-8 (`_child_env`).
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=timeout, env=env, cwd=cwd, check=False, creationflags=flags)
    if result.returncode:
        raise ChildFailed(f"command failed ({result.returncode}): {' '.join(command)}\n"
                          f"{result.stdout[-1500:]}\n{result.stderr[-3000:]}", result.returncode)
    return result


def _run_watched(command, env, cwd, log_path, stop, flags) -> subprocess.CompletedProcess:
    job = None
    with open(log_path, "wb") as sink, open(log_path, "rb") as log:
        proc = subprocess.Popen(command, stdout=sink, stderr=subprocess.STDOUT, env=env, cwd=cwd, creationflags=flags)
        try:
            if os.name == "nt":
                from roop.segment_heap import _kill_on_close_job
                try:
                    job = _kill_on_close_job(proc)      # ends the child's own children too
                except OSError as exc:
                    _swallowed("roop/distributed_render.py:_run_watched", exc,
                               "a render child could outlive a killed dispatcher")
            progress, moved = b"", time.monotonic()
            while proc.poll() is None:
                if stop is not None and stop.is_set():
                    raise RuntimeError("stopped")
                for line in log.read().splitlines():
                    if line.strip() and line != progress:       # the 2 s status line repeats while nothing happens
                        progress, moved = line, time.monotonic()
                if time.monotonic() - moved > CHUNK_STALL_S:
                    raise RuntimeError(f"no progress for {CHUNK_STALL_S / 60:.0f} minutes; ended")
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
            if job is not None:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job))
            proc.wait()
    if proc.returncode:
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-4500:]
        raise ChildFailed(f"command failed ({proc.returncode}): {' '.join(command)}\n{tail}", proc.returncode)
    return subprocess.CompletedProcess(command, 0, "", "")


def _probe(path: str, *, packets: bool = False) -> dict:
    args = [ffprobe_binary(), "-v", "error", "-select_streams", "v:0",
            "-show_streams", "-show_format"]
    if packets:
        args += ["-show_packets", "-show_data_hash", "sha256", "-show_entries",
                 "stream=codec_name,avg_frame_rate,r_frame_rate,nb_frames,duration,time_base:"
                 "format=duration:packet=pts_time,flags,data_hash"]
    # A probe has been seen to exit 0 with its JSON cut off before the closing brace (2026-12-14, cause unknown, not
    # reproduced in 900 repeats). This runs after every chunk has rendered, so one more read-only probe is cheap
    # against losing the job. A second unreadable answer is raised with what ffprobe actually printed.
    for attempt in (1, 2):
        result = _run(args + ["-of", "json", path], timeout=600)
        try:
            data = json.loads(result.stdout)
            break
        except json.JSONDecodeError as error:
            detail = (f"ffprobe printed unreadable JSON for {path}: {error}; {len(result.stdout)} chars, "
                      f"stderr {(result.stderr or '')[-300:]!r}, output ends {result.stdout[-120:]!r}")
            if attempt == 2:
                raise ValueError(detail) from error
            print(f"[Distributed] {detail}; probing once more", file=sys.stderr, flush=True)
    if not data.get("streams"):
        raise ValueError(f"no video stream: {path}")
    return data


def plan_chunks(path: str, target_seconds: float | None = 10.0,
                frame_start: int = 0, frame_end: int = 0,
                n_chunks: int | None = None, n_workers: int | None = None,
                halo: int = 0) -> tuple[list[Chunk], str, Fraction]:
    """Scan encoded packets, never decoded frames; fail on non-CFR or unsafe trim.

    FFprobe's K flag is a random-access indication, not a proof of an H.264
    IDR NAL.  A separate first-access-unit NAL check in ``copy_slice`` is
    mandatory before the worker sees a chunk.

    ``n_chunks`` (instead of ``target_seconds``): cut at the keyframes NEAREST to n-1 evenly spaced frames, so the
    chunks are as equal as the GOP structure allows (fewer chunks when two goals land on the same keyframe).
    ``target_seconds=None`` with neither: ``auto_chunk_count`` for ``n_workers`` (default 1) concurrent workers.
    """
    data = _probe(path, packets=True)
    stream = data["streams"][0]
    codec = stream.get("codec_name")
    if codec not in ("h264", "hevc"):
        raise ValueError("GOP slicing supports H.264/H.265 sources only")
    rate = Fraction(stream.get("avg_frame_rate") or "0")
    if rate <= 0:
        raise ValueError("source has no usable frame rate")
    packets = data.get("packets") or []
    if not packets or any(p.get("pts_time") is None for p in packets):
        raise ValueError("source has missing video packet PTS")
    ordered = sorted(packets, key=lambda p: Fraction(p["pts_time"]))
    times = [Fraction(p["pts_time"]) for p in ordered]
    # The render engine is CFR.  Reject VFR rather than manufacturing a
    # frame/time mapping that would slip against audio after concat.
    period = 1 / rate
    if any(abs(float(b - a - period)) > max(0.0002, float(period) * 0.02)
           for a, b in zip(times, times[1:])):
        raise ValueError("variable-frame-rate source is not safe for CFR chunk rendering")
    end = len(ordered) if frame_end <= 0 else min(frame_end, len(ordered))
    if not 0 <= frame_start < end:
        raise ValueError("empty or invalid project trim")
    keys = {i for i, packet in enumerate(ordered) if "K" in packet.get("flags", "")}
    if frame_start not in keys:
        raise ValueError("trim start must be a random-access GOP boundary")
    if end < len(ordered) and end not in keys:
        raise ValueError("trim end must be a random-access GOP boundary")
    if n_chunks is None and target_seconds is None:
        n_chunks = auto_chunk_count(end - frame_start, n_workers or 1)
    edges = [frame_start]
    inner = sorted(k for k in keys if frame_start < k < end)
    if n_chunks is not None:
        total = end - frame_start
        for j in range(1, max(1, int(n_chunks))):
            goal = frame_start + round(j * total / int(n_chunks))
            candidates = [k for k in inner if k > edges[-1]]
            if not candidates:
                break
            edge = min(candidates, key=lambda k: (abs(k - goal), k))
            if edge not in edges:
                edges.append(edge)
    else:
        if target_seconds is None or target_seconds <= 0:
            raise ValueError("target_seconds must be positive")
        next_goal = times[frame_start] + Fraction(str(target_seconds))
        for i in inner:
            if times[i] >= next_goal:
                edges.append(i)
                next_goal = times[i] + Fraction(str(target_seconds))
    edges.append(end)
    if any(not ordered[index].get("data_hash") for index in edges[:-1]):
        raise ValueError("ffprobe did not provide keyframe packet hashes")
    keyframes = sorted(k for k in keys if frame_start <= k < end) + [end]

    def chunk_at(n, a, b, decode=None, post_roll=0):
        start_hash = ordered[a].get("data_hash", "")
        if not start_hash:
            raise ValueError("ffprobe did not provide the halo's keyframe packet hash")
        return Chunk(n, a, b, times[a], times[b] if b < len(times) else times[-1] + period,
                     start_hash, decode, post_roll)

    chunks = []
    for n, (a, b) in enumerate(zip(edges, edges[1:])):
        decode = None
        post_roll = min(max(0, halo), end - b)
        if halo > 0:
            low = keyframes[bisect_right(keyframes, max(frame_start, a - halo)) - 1]
            high = keyframes[bisect_left(keyframes, b + post_roll)]
            if (low, high) != (a, b):
                # Keep complete decode GOPs even when look-ahead ends within one.
                decode = chunk_at(n, low, high)
        chunks.append(chunk_at(n, a, b, decode, post_roll))
    # P8F: the logical windows must be one contiguous partition of [frame_start, end) (no gap, overlap or short tail).
    ok, reason = check_partition(frame_start, end, [(c.start_frame, c.end_frame) for c in chunks])
    if not ok:
        raise ValueError(f"chunk plan is not a partition: {reason}")
    return chunks, codec, rate


def detect_gpus() -> list[str]:
    """Return physical indices/UUIDs permitted by the parent's CUDA mask."""
    result = _run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], timeout=15)
    devices = [tuple(part.strip() for part in line.split(",", 1))
               for line in result.stdout.splitlines() if "," in line]
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed is not None:
        tokens = [s.strip() for s in allowed.split(",") if s.strip()]
        devices = [device for token in tokens for device in devices
                   if token in device or (token.startswith("GPU-") and device[1].startswith(token))]
    return [uuid for _, uuid in devices]


def _first_nal_is_idr(path: str, codec: str) -> bool:
    """Inspect the first copied access unit's Annex-B VCL NAL, not its K flag.

    FFmpeg's bitstream filter converts MP4 length-prefixed NALs to Annex B
    without decoding.  H.264 IDR is type 5; HEVC IDR is type 19/20.  CRA
    (type 21) is deliberately excluded because it can have leading pictures.
    """
    fmt, bsf = (("h264", "h264_mp4toannexb") if codec == "h264" else
                ("hevc", "hevc_mp4toannexb"))
    raw = subprocess.run([ffmpeg_binary(), "-v", "error", "-i", path,
                          "-map", "0:v:0", "-frames:v", "1", "-c:v", "copy",
                          "-bsf:v", bsf, "-f", fmt, "-"],
                         capture_output=True, timeout=30)
    if raw.returncode:
        return False
    units = re.split(rb"\x00\x00\x00\x01|\x00\x00\x01", raw.stdout)
    for nal in units:
        if not nal:
            continue
        kind = (nal[0] & 31) if codec == "h264" else ((nal[0] >> 1) & 63)
        if codec == "h264" and 1 <= kind <= 5:
            return kind == 5
        if codec == "hevc" and kind <= 31:
            return kind in (19, 20)
    return False


def _count(path: str) -> int:
    result = _run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0",
                   "-count_packets", "-show_entries", "stream=nb_read_packets",
                   "-of", "default=nw=1:nk=1", path], timeout=120)
    return int(result.stdout.strip())


def _timeline_problems(path: str, rate: Fraction, expected: int) -> list[str]:
    """Every video timestamp one frame period after the last: no duplicate, dropped or shifted frame at a seam.

    The frame count and total duration (checked after the concat) can both be right while two chunks overlap by a
    frame and leave a gap elsewhere, or while a seam carries a timestamp jump the player shows as a hitch."""
    result = _run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                   "-of", "csv=p=0", path], timeout=600)
    pts = sorted(Fraction(line.strip().rstrip(",")) for line in result.stdout.splitlines() if line.strip()
                 and line.strip().rstrip(",") not in ("N/A",))
    problems = []
    if len(pts) != expected:
        problems.append(f"{len(pts)} timestamps, expected {expected}")
    period = 1 / rate
    tol = max(Fraction(1, 5000), period / 50)
    bad = [(i, b - a) for i, (a, b) in enumerate(zip(pts, pts[1:])) if abs((b - a) - period) > tol]
    if bad:
        i, step = bad[0]
        problems.append(f"{len(bad)} irregular frame step(s); first after frame {i}: {float(step) * 1000:.3f} ms "
                        f"instead of {float(period) * 1000:.3f} ms")
    return problems


def _signature(path: str) -> tuple:
    stream = _probe(path)["streams"][0]
    return tuple(stream.get(key) for key in (
        "codec_name", "width", "height", "pix_fmt", "avg_frame_rate",
        "color_primaries", "color_transfer", "color_space"))


def _duration(path: str) -> float:
    stream = _probe(path)["streams"][0]
    return float(stream.get("duration") or 0)


def copy_slice(source: str, chunk: Chunk, codec: str, destination: str) -> None:
    _run([ffmpeg_binary(), "-hide_banner", "-v", "error", "-y",
          "-ss", str(float(chunk.start_time)), "-i", source,
          "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", str(chunk.frames),
          "-c:v", "copy", "-avoid_negative_ts", "make_zero", destination], timeout=300)
    actual = _count(destination)
    if actual != chunk.frames or not _first_nal_is_idr(destination, codec):
        raise RuntimeError(f"unsafe GOP slice {chunk.index}: {actual}/{chunk.frames} packets "
                           "or first access unit is not an IDR")
    if chunk.first_packet_hash:
        first = _run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0",
                      "-show_packets", "-show_data_hash", "sha256", "-show_entries",
                      "packet=data_hash", "-of", "compact=p=0:nk=1", destination],
                     timeout=120).stdout.splitlines()[0].strip()
        if first != chunk.first_packet_hash:
            raise RuntimeError(f"GOP slice {chunk.index} starts on the wrong IDR packet")


def _interp_entry(a: dict, b: dict, alpha: float, frame_key: str, target_frame: int) -> dict:
    """Linearly interpolate numeric fields between two automation keyframes."""
    out = copy.deepcopy(a)
    out[frame_key] = target_frame
    for k, va in a.items():
        if k == frame_key:
            continue
        vb = b.get(k)
        if isinstance(va, (int, float)) and not isinstance(va, bool) and isinstance(vb, (int, float)) and not isinstance(vb, bool):
            out[k] = float(va) + (float(vb) - float(va)) * alpha
    return out


def _slice_point_automation(entries: list, decode_start: int, decode_frames: int) -> list:
    """Rebase frame-indexed automation entries to [0, decode_frames) with boundary anchors."""
    if not entries or decode_frames <= 0:
        return []
    decode_end = decode_start + decode_frames - 1
    keyed = []
    passthrough = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fk = "frame" if "frame" in entry else ("index" if "index" in entry else None)
        if fk is None:
            passthrough.append(copy.deepcopy(entry))
            continue
        keyed.append((int(entry[fk]), fk, entry))
    if not keyed:
        return passthrough
    keyed.sort(key=lambda item: item[0])
    rebased = []
    # Anchor start boundary when prior keyframes exist before decode_start
    before = [k for k in keyed if k[0] < decode_start]
    inside = [k for k in keyed if decode_start <= k[0] <= decode_end]
    after = [k for k in keyed if k[0] > decode_end]
    if before and (not inside or inside[0][0] > decode_start):
        f0, fk0, e0 = before[-1]
        if inside:
            f1, _, e1 = inside[0]
            alpha = (decode_start - f0) / max(1, f1 - f0)
            rebased.append(_interp_entry(e0, e1, alpha, fk0, 0))
        elif after:
            f1, _, e1 = after[0]
            alpha = (decode_start - f0) / max(1, f1 - f0)
            rebased.append(_interp_entry(e0, e1, alpha, fk0, 0))
        else:
            held = copy.deepcopy(e0)
            held[fk0] = 0
            rebased.append(held)
    for f, fk, e in inside:
        shifted = copy.deepcopy(e)
        shifted[fk] = f - decode_start
        rebased.append(shifted)
    if after and (not inside or inside[-1][0] < decode_end):
        f1, fk1, e1 = after[0]
        prev = inside[-1] if inside else (before[-1] if before else None)
        if prev is not None:
            f0, _, e0 = prev
            alpha = (decode_end - f0) / max(1, f1 - f0)
            rebased.append(_interp_entry(e0, e1, alpha, fk1, decode_frames - 1))
    return passthrough + rebased


def _slice_ramps(ramps: list, decode_start: int, decode_frames: int) -> list:
    """Slice [in, out] fidelity ramps onto [0, decode_frames) with proportional value clipping."""
    if not ramps or decode_frames <= 0:
        return []
    decode_end = decode_start + decode_frames - 1
    out = []
    for ramp in ramps:
        if not isinstance(ramp, dict):
            continue
        k_in = "in" if "in" in ramp else ("start" if "start" in ramp else None)
        k_out = "out" if "out" in ramp else ("end" if "end" in ramp else None)
        if k_in is None or k_out is None:
            out.append(copy.deepcopy(ramp))
            continue
        r_in, r_out = int(ramp[k_in]), int(ramp[k_out])
        if r_out < decode_start or r_in > decode_end:
            continue
        c_in = max(r_in, decode_start)
        c_out = min(r_out, decode_end)
        sliced = copy.deepcopy(ramp)
        sliced[k_in] = c_in - decode_start
        sliced[k_out] = c_out - decode_start
        if ("from" in ramp and "to" in ramp and r_out > r_in
                and isinstance(ramp["from"], (int, float)) and isinstance(ramp["to"], (int, float))):
            v0, v1 = float(ramp["from"]), float(ramp["to"])
            span = float(r_out - r_in)
            sliced["from"] = v0 + (v1 - v0) * ((c_in - r_in) / span)
            sliced["to"] = v0 + (v1 - v0) * ((c_out - r_in) / span)
        out.append(sliced)
    return out


def _slice_mask_parameters(raw: object, decode_start: int, decode_frames: int):
    """Offset frame-indexed mask_parameters (list or frame-keyed dict) to chunk-local frames."""
    if isinstance(raw, list):
        if any(isinstance(x, dict) and ("in" in x or "start" in x) for x in raw):
            return _slice_ramps(raw, decode_start, decode_frames)
        return _slice_point_automation(raw, decode_start, decode_frames)
    if isinstance(raw, dict):
        decode_end = decode_start + decode_frames - 1
        out = {}
        for k, v in raw.items():
            try:
                kf = int(k)
            except (TypeError, ValueError):
                out[k] = copy.deepcopy(v)
                continue
            if decode_start <= kf <= decode_end:
                out[str(kf - decode_start) if isinstance(k, str) else (kf - decode_start)] = copy.deepcopy(v)
        return out
    return copy.deepcopy(raw)


def _project_for_chunk(document: dict, project_path: str, source: str,
                       chunk: Chunk, output: str, destination: str) -> None:
    item = copy.deepcopy(document)
    item["id"] = f"distributed_{uuid.uuid4().hex}"
    original_target = document["media"].get("target") or {}
    item["media"]["target"] = project_io.media_reference(source, destination, kind="target")
    # The settings payload names its target by `target_media_id` (the face bank's person ids and mappings belong to
    # it). Without the id on the slice's entry the headless loader registered the slice under a fresh id and the
    # render stopped at once: "target media is no longer loaded" (every chunk, 2026-12-08).
    if original_target.get("target_media_id"):
        item["media"]["target"]["target_media_id"] = original_target["target_media_id"]
    item["media"]["sources"] = [
        {**ref, **project_io.media_reference(
            project_io.resolve_media(ref, project_path), destination,
            kind="source", asset_id=ref.get("id"))}
        for ref in item["media"].get("sources", [])]
    decode_start = chunk.start_frame - chunk.pre_roll
    decode_frames = chunk.pre_roll + chunk.frames + chunk.post_roll
    item["timeline"]["frame_start"] = 0
    item["timeline"]["frame_end"] = decode_frames
    if item["timeline"].get("scene_cuts"):
        item["timeline"]["scene_cuts"] = [
            int(c) - decode_start for c in item["timeline"]["scene_cuts"]
            if decode_start < int(c) < decode_start + decode_frames
        ]
    if item["timeline"].get("markers"):
        item["timeline"]["markers"] = _slice_point_automation(
            item["timeline"]["markers"], decode_start, decode_frames)
    item["automation"] = copy.deepcopy(item.get("automation") or {})
    item["automation"]["in_out"] = {"in": 0, "out": decode_frames}
    if item["automation"].get("keyframes"):
        item["automation"]["keyframes"] = _slice_point_automation(
            item["automation"]["keyframes"], decode_start, decode_frames)
    if item["automation"].get("fidelity_ramps"):
        item["automation"]["fidelity_ramps"] = _slice_ramps(
            item["automation"]["fidelity_ramps"], decode_start, decode_frames)
    if item["automation"].get("mask_parameters"):
        item["automation"]["mask_parameters"] = _slice_mask_parameters(
            item["automation"]["mask_parameters"], decode_start, decode_frames)
    item["checkpoint"] = {"sequence": 0, "safe_frame": 0, "next_frame": 0, "segments": []}
    item["render"] = {"directory": str(Path(output).parent), "filename": Path(output).name}
    item["settings"] = copy.deepcopy(item.get("settings") or {})
    from roop import render_policy as _rp
    for _k, _v in _rp.ultramax_realism_settings(item["settings"]).items():
        if _k not in item["settings"] or item["settings"][_k] is None:
            item["settings"][_k] = _v
    item["settings"].update({"skip_audio": True, "keep_frames": False,
                             "wait_after_extraction": False})
    # Stage 17. The slice is stream-copied `-an` and starts at its own frame 0, so a worker that lip-syncs would find no
    # audio (source 'original') or read the track from t = 0 for EVERY chunk (an override track). Hand it the driving
    # audio of the WHOLE source and its chunk's absolute start: ProcessMgr adds that to its frame index.
    mode = item["settings"].get("mouth_custody_mode") or (
        "audio_driven_sync" if item["settings"].get("lipsync_enabled") else "off")
    if mode == "audio_driven_sync":
        driving = (item["settings"].get("override_audio_path") or item["settings"].get("lipsync_audio_path")
                   or project_io.resolve_media(original_target, project_path))
        item["settings"].update({"override_audio_path": driving,
                                 "lipsync_frame_offset": chunk.start_frame - chunk.pre_roll})
    # A project file is private to the worker; don't reuse an old checkpoint.
    project_io.save_project(destination, item, journal=False)


def _child_command(project: str, output: str) -> list[str]:
    return [sys.executable, str(_APP_DIR / "run.py"), "--project", project, "--render", "--output", output,
            "--cuda_device_id", "0"]


class _Dispatch:
    """Which card renders which chunk next.

    A free card takes the next chunk unless another card, by the speed measured in this render, would finish it sooner
    even after what it is doing now. A failed chunk gets one more try, on another card when there is one."""

    def __init__(self, chunks, slots, clock=time.monotonic) -> None:
        self.todo, self.slots, self.clock = list(chunks), list(slots), clock
        self.running: dict[int, Chunk] = {}
        self.started: dict[int, float] = {}
        self.rate: dict[str, float] = {}
        self.failed_on: dict[int, str] = {}
        self.error: BaseException | None = None
        self.changed = threading.Condition()

    def _left(self, slot: int) -> float:
        """Seconds until a card is free. Overdue counts up again, so a stuck card stops being the best choice."""
        chunk = self.running.get(slot)
        if chunk is None:
            return 0.0
        return abs(chunk.frames / self.rate[self.slots[slot]] - (self.clock() - self.started[slot]))

    def offer(self, slot: int):
        with self.changed:
            left = {s: self._left(s) for s, device in enumerate(self.slots) if device in self.rate}
            for chunk in self.todo:
                able = [s for s, device in enumerate(self.slots) if device != self.failed_on.get(chunk.index)]
                able = able or list(range(len(self.slots)))
                if slot not in able:
                    continue
                if slot in left:
                    order = sorted((s for s in able if s in left), key=lambda s: s != slot)      # a tie is ours
                    best = int(assign_chunk(chunk.frames, [
                        WorkerCost(str(s), self.rate[self.slots[s]], wait_s=left[s]) for s in order]))
                    if best != slot:
                        left[best] += chunk.frames / self.rate[self.slots[best]]
                        continue
                self.todo.remove(chunk)
                self.running[slot], self.started[slot] = chunk, self.clock()
                return chunk
            return None

    def take(self, slot: int):
        """The next chunk for this card, None when there is nothing left for it to do."""
        with self.changed:
            while self.error is None and (self.todo or self.running):
                chunk = self.offer(slot)
                if chunk is not None:
                    return chunk
                self.changed.wait(RETRY_WAIT_S)
            return None

    def halt(self) -> None:
        """Hand out nothing more: a chunk that ends now was stopped, it did not fail."""
        with self.changed:
            self.error = self.error or RuntimeError("stopped")
            self.changed.notify_all()

    def done(self, slot: int, chunk) -> None:
        with self.changed:
            del self.running[slot]
            self.rate[self.slots[slot]] = chunk.frames / max(self.clock() - self.started[slot], 1e-6)
            self.changed.notify_all()

    def failed(self, slot: int, chunk, exc: BaseException) -> None:
        with self.changed:
            del self.running[slot]
            # An errno is Windows holding a file for a moment; without one it is our own refusal.
            refusal = isinstance(exc, PermissionError) and exc.errno is None
            final = refusal or getattr(exc, "returncode", None) == 2
            if final or chunk.index in self.failed_on:
                self.error = self.error or exc
            else:
                self.failed_on[chunk.index] = self.slots[slot]
                self.todo.append(chunk)
            self.changed.notify_all()


def _discard(path) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        _swallowed("roop/distributed_render.py:_discard", exc, "a scratch file stays in the chunk folder")


def _discard_checkpoint(project: str) -> None:
    """Headless projects create durable checkpoints in app/projects; a chunk's is not a user project."""
    from project_checkpoint import project_path
    try:
        with open(project, encoding="utf-8") as fh:
            checkpoint = project_path(json.load(fh)["id"])
    except (OSError, ValueError, KeyError):
        return                              # never got that far
    _discard(checkpoint)


def _wait_tick(event: threading.Event) -> None:
    event.wait(0.5)


def _chunk_files(root: Path) -> list[Path]:
    """Everything a chunk render writes; its half-finished parts start with a dot."""
    return [path for pattern in ("chunk_*", ".chunk_*") for path in root.glob(pattern) if path.is_file()]


def _open_workspace(root: Path, identity: dict) -> dict:
    """The list of finished chunks in `root`: a new one, or the one a render of exactly this left behind."""
    if root.exists() and any(root.iterdir()):
        journal = read_journal(str(root))
        if not journal or journal.get("kind") != "distributed_chunks":
            raise FileExistsError(f"chunk workspace is not empty: {root}")
        changed = [key for key in identity if journal["identity"].get(key) != identity[key]]
        if changed:
            raise ValueError(f"{', '.join(changed)} changed since the chunks in {root} were rendered; "
                             "choose another --work-dir, or delete that folder to start over")
    else:
        root.mkdir(parents=True, exist_ok=True)
        journal = {"kind": "distributed_chunks", "identity": identity, "generation": 0, "chunks": {}}
    kept = {}
    for index, entry in journal["chunks"].items():
        path = root / entry["file"]
        if path.is_file() and file_sha256(str(path)) == entry["sha256"]:
            kept[index] = entry
        else:
            print(f"[Distributed] chunk {index} is missing or damaged; it is rendered again", flush=True)
    listed = {entry["file"] for entry in kept.values()}
    for path in _chunk_files(root):
        if path.name not in listed and path.suffix != ".log":
            _discard(path)                  # an attempt nobody finished
    journal.update(chunks=kept, generation=int(journal["generation"]) + 1)
    write_journal(str(root), journal)
    return journal


def _clear_workspace(root: Path) -> None:
    """Our own files only; the folder goes when nothing else is in it."""
    shutil.rmtree(root / "tracks", ignore_errors=True)
    for path in [*_chunk_files(root), *(root / name for name in ("concat.txt", "joined.mp4", "journal.json"))]:
        _discard(path)
    try:
        root.rmdir()
    except OSError as exc:
        _swallowed("roop/distributed_render.py:_clear_workspace", exc, "the chunk folder stays")


def _publish_new(staged: str, output: str) -> None:
    """Give the checked file its name; FileExistsError when something took that name meanwhile."""
    try:
        os.link(staged, output)
    except FileExistsError:
        raise
    except OSError:
        if os.name != "nt":
            raise
        os.rename(staged, output)           # no hard links here; a Windows rename refuses an existing name too
    else:
        os.remove(staged)


def _verify_chunks(paths: list[str]) -> list[str]:
    """Reasons the rendered chunks cannot be joined (empty = fine): missing, zero bytes, no
    decodable video stream. Shared with the queue's segment join (`roop.segment_output`)."""
    from roop import segment_output
    return segment_output.verify_segments(paths)


def render_distributed(project_path: str, output: str, *, target_seconds: float | None = None,
                       work_dir: str | None = None, worker_ram_gb: float = WORKER_RAM_GB,
                       workers_per_gpu: int | str = 1, consent_attested: bool = False) -> str:
    """One render at a time, and none during an update: this process holds that lock for all its children."""
    import update_lock
    lease = update_lock.try_acquire_runtime_lease()
    if lease is None:
        raise RuntimeError("another render or an update is active")
    try:
        return _render_distributed(project_path, output, target_seconds, work_dir, worker_ram_gb, workers_per_gpu,
                                   consent_attested)
    finally:
        lease.release()


def _render_distributed(project_path: str, output: str, target_seconds: float | None, work_dir: str | None,
                        worker_ram_gb: float, workers_per_gpu: int | str, consent_attested: bool) -> str:
    """``target_seconds=None`` (the default since 2026-12-08) sizes the chunks with ``auto_chunk_count``.

    ``workers_per_gpu``: concurrent render processes per card - an int, or ``"auto"`` (as many as free VRAM and RAM
    hold, up to ``MAX_WORKERS_PER_GPU``). With more than one, every worker is a lean process (``LEAN_POOL_ENV``) and
    the RAM guard uses ``LEAN_WORKER_RAM_GB`` unless ``worker_ram_gb`` was given explicitly.
    """
    if target_seconds is not None and target_seconds <= 0:
        raise ValueError("target_seconds must be positive")
    project_path = os.path.abspath(project_path)
    output = os.path.abspath(output)
    if Path(output).suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise ValueError("output must be MP4, MOV, or MKV")
    if os.path.exists(output):
        raise FileExistsError(output)
    document = project_io.load_project(project_path)
    source = project_io.resolve_media(document["media"]["target"], project_path)
    if not os.path.isfile(source):
        raise FileNotFoundError(source)
    timeline = document.get("timeline") or {}
    gpus = detect_gpus()
    if not gpus:
        raise RuntimeError("no NVIDIA GPU available for distributed render")
    available_gb = _available_ram_gb()
    auto_mode = str(workers_per_gpu).lower() == "auto"
    if auto_mode:
        per_gpu = workers_per_gpu_for([_free_vram_gb(g) for g in gpus], available_gb,
                                      conservative_on_unknown=True)
        print(f"[Distributed] workers per GPU: auto -> {per_gpu}", flush=True)
    else:
        per_gpu = max(1, int(workers_per_gpu))
    lean = per_gpu > 1
    if lean and worker_ram_gb == WORKER_RAM_GB:
        worker_ram_gb = LEAN_WORKER_RAM_GB
    slots = worker_slots(gpus, per_gpu)
    ram_workers = parallel_workers(len(slots), len(slots), available_gb, worker_ram_gb,
                                   conservative_on_unknown=auto_mode)
    from settings import Settings
    cfg = Settings(str(Path(__file__).resolve().parents[1] / "config.yaml"))
    # Frames of neighbouring GOPs each worker also processes, so temporal state is warm at a chunk edge.
    halo = max(0, int(getattr(cfg, "distributed_halo_frames", 12)))
    chunks, codec, rate = plan_chunks(source, target_seconds,
                                      int(timeline.get("frame_start") or 0),
                                      int(timeline.get("frame_end") or 0),
                                      n_workers=ram_workers, halo=halo)
    n_workers = parallel_workers(len(slots), len(chunks), available_gb, worker_ram_gb,
                                 conservative_on_unknown=auto_mode)
    if n_workers < min(len(slots), len(chunks)):
        _avail_str = "unknown" if available_gb is None else f"{available_gb:.1f}"
        print(f"[Distributed] {len(slots)} worker slot(s) but only {n_workers} run at once: "
              f"{_avail_str} GB RAM available, ~{worker_ram_gb:.1f} GB per render process", flush=True)
    print(f"[Distributed] plan: {len(chunks)} chunk(s) of "
          f"{', '.join(str(c.frames) for c in chunks)} frames on {n_workers} worker(s)"
          + (f", up to {per_gpu} per GPU (lean pools)" if lean else ""), flush=True)
    # The existing renderer writes a CFR stream at its configured codec; the join copies it, so there is one codec.
    encoder = cfg.output_video_codec
    output_codec = "h264" if encoder in ("libx264", "h264_nvenc") else (
        "hevc" if encoder in ("libx265", "hevc_nvenc") else "")
    if not output_codec:
        raise ValueError(f"configure an H.264/H.265 encoder first (got {encoder})")
    if cfg.output_video_format != "mp4":
        raise ValueError("distributed workers require MP4 output format in config.yaml")
    if cfg.clear_output:
        raise ValueError("disable clear_output before distributed rendering")
    if cfg.video_swapping_method != "In-Memory processing":
        raise ValueError("distributed render requires in-memory video processing")
    from roop import project_render, provenance
    if not provenance.is_provenance_enabled():
        raise RuntimeError("Verified output publication requires provenance signing to be enabled.")
    parent, plan = project_render.authorize_split(document, project_path, cfg, consent_attested=consent_attested)
    source_stat = os.stat(source)
    config = _APP_DIR / "config.yaml"
    root = Path(work_dir).resolve() if work_dir else Path(output + ".chunks")
    try:
        _source_bytes = os.path.getsize(source)
    except OSError:
        _source_bytes = 0
    _min_free = max(0, int(_source_bytes * 2))
    if _min_free > 0:
        for _check_dir, _label in ((root.parent, "chunk workspace"), (Path(output).parent, "output")):
            if _check_dir.is_dir():
                try:
                    _free = shutil.disk_usage(str(_check_dir)).free
                except OSError:
                    _free = None
                    print(f"[Distributed] free disk space for the {_label} is unknown; going on without that check",
                          flush=True)
                if _free is not None and _free < _min_free:
                    raise RuntimeError(
                        f"insufficient disk space for {_label} in {_check_dir}: "
                        f"{_free / (1024 ** 3):.2f} GiB free, require at least "
                        f"{_min_free / (1024 ** 3):.2f} GiB"
                    )
    journal = _open_workspace(root, {
        "project": plan, "settings": file_sha256(str(config)) if config.is_file() else "",
        "chunks": [[c.start_frame, c.end_frame, c.pre_roll, c.post_roll] for c in chunks], "codec": output_codec})
    generation = journal["generation"]
    ledger = SegmentLedger(generation)
    keys = [CommitKey(generation, plan, journal["identity"]["settings"], c.start_frame, c.end_frame) for c in chunks]
    containers: list[str] = [""] * len(chunks)
    timings: list[dict] = []
    lock, stop = threading.Lock(), threading.Event()
    for index, entry in journal["chunks"].items():
        ledger.reserve(keys[int(index)])
        ledger.commit(keys[int(index)], entry["sha256"])
        containers[int(index)] = str(root / entry["file"])
    if journal["chunks"]:
        print(f"[Distributed] {len(journal['chunks'])} of {len(chunks)} chunk(s) are already rendered", flush=True)
    todo = [c for c in chunks if not containers[c.index]]
    first_frame = chunks[0].start_frame - chunks[0].pre_roll
    tracks = root / "tracks"

    def child_env(device: str) -> dict:
        env = os.environ.copy()
        if lean:
            for name, value in LEAN_POOL_ENV.items():
                env.setdefault(name, value)        # an exported value is the user's choice
        env["CUDA_VISIBLE_DEVICES"] = device
        # NVML (and nvidia-smi) number GPUs in PCI order; make CUDA agree, so any integer index means one card.
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["PYTHONIOENCODING"] = "utf-8"
        env["ROOP_RUNTIME_LEASE_HOLDER"] = str(os.getpid())
        return env

    def track_whole_clip() -> bool:
        """Stage 1 and 2 once for all chunks: nobody is tracked twice, and a person does not change at a seam."""
        record = tracks / "tracks.json"
        if record.is_file():
            return "stage2" in json.loads(record.read_text(encoding="utf-8"))
        whole = Chunk(len(chunks), first_frame, chunks[-1].end_frame + chunks[-1].post_roll,
                      (chunks[0].decode or chunks[0]).start_time, chunks[-1].end_time,
                      (chunks[0].decode or chunks[0]).first_packet_hash)
        sliced, project = str(root / "chunk_tracks_source.mp4"), str(root / "chunk_tracks.roop")
        tracks.mkdir(exist_ok=True)
        t_tracks = time.perf_counter()
        try:
            copy_slice(source, whole, codec, sliced)
            _project_for_chunk(document, project_path, sliced, whole, str(root / "chunk_tracks_unused.mp4"), project)
            project_render.authorize_chunk(parent, project, cfg)
            _run(_child_command(project, str(root / "chunk_tracks_unused.mp4")),
                 env={**child_env(slots[0]), "ROOP_RESUME": "0", "ROOP_DISTRIBUTED_TRACKS": f"write:0:{tracks}"},
                 cwd=str(_APP_DIR), log_path=str(root / "chunk_tracks.log"), stop=stop)
        except ChildFailed as exc:
            _swallowed("roop/distributed_render.py:tracks", exc, "it always stops before the swap; the files decide")
        except PermissionError as exc:
            raise RuntimeError(f"the clip could not be tracked: {exc}") from exc
        finally:
            _discard_checkpoint(project)
            for path in (sliced, project, root / "chunk_tracks_unused.mp4"):
                _discard(path)
        try:
            done = "stage2" in json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            done = False
        if not done:
            record.write_text("{}", encoding="utf-8")            # tried: a render that is started again does not
        print(f"[Distributed] the whole clip is tracked once, in {time.perf_counter() - t_tracks:.0f} s" if done else
              f"[Distributed] no shared tracks (see {root / 'chunk_tracks.log'}); each chunk tracks its own part",
              flush=True)
        return done

    def render_chunk(device: str, chunk: Chunk, attempt: str) -> None:
        sliced, rendered = str(root / f"{attempt}_source.mp4"), str(root / f"{attempt}_render.mp4")
        child_project = str(root / f"{attempt}.roop")
        key, committed = keys[chunk.index], False
        try:
            ledger.reserve(key)
            copy_slice(source, chunk.decode or chunk, codec, sliced)
            now = os.stat(source)
            if (now.st_size, now.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
                raise PermissionError("the video changed while it was being rendered")
            _project_for_chunk(document, project_path, sliced, chunk, rendered, child_project)
            project_render.authorize_chunk(parent, child_project, cfg)
            env = child_env(device)
            if shared:
                offset = chunk.start_frame - chunk.pre_roll - first_frame
                env["ROOP_DISTRIBUTED_TRACKS"] = f"read:{offset}:{tracks}"
            if chunk.pre_roll or chunk.post_roll:
                env["ROOP_DISTRIBUTED_EMIT"] = f"{chunk.pre_roll}:{chunk.pre_roll + chunk.frames}"
                env["ROOP_RESUME"] = "0"  # writer cursor is relative to the emitted window
            t_chunk = time.perf_counter()
            _run(_child_command(child_project, rendered), env=env, cwd=str(_APP_DIR),
                 log_path=str(root / f"{attempt}.log"), stop=stop)
            wall = time.perf_counter() - t_chunk
            if not os.path.isfile(rendered) or _count(rendered) != chunk.frames:
                raise RuntimeError(f"worker {device} rendered wrong frame count for {attempt}")
            with open(rendered, "rb+") as fh:
                os.fsync(fh.fileno())
            digest = file_sha256(rendered)
            with lock:
                entry = {"file": os.path.basename(rendered), "sha256": digest, "generation": generation, "gpu": device}
                finished = {**journal["chunks"], str(chunk.index): entry}
                # This write finishes the chunk. A crash or a full disk before it is through renders the chunk again.
                write_journal(str(root), {**journal, "chunks": finished})
                journal["chunks"] = finished
                ledger.commit(key, digest)
                containers[chunk.index] = rendered
                committed = True
                timings.append({"gpu": device, "chunk": chunk.index, "frames": chunk.frames, "wall_s": wall})
            print(f"[Distributed] GPU {device} completed {attempt}: {chunk.frames} frames in {wall:.1f} s "
                  f"({chunk.frames / max(wall, 1e-9):.2f} fps incl. process start)", flush=True)
        finally:
            _discard_checkpoint(child_project)
            for path in (sliced, child_project, *(() if committed else (rendered,))):
                _discard(path)

    def worker(slot: int) -> None:
        while not stop.is_set():
            chunk = work.take(slot)
            if chunk is None:
                return
            attempt = f"chunk_{chunk.index:05d}.g{generation}a{2 if chunk.index in work.failed_on else 1}"
            try:
                render_chunk(work.slots[slot], chunk, attempt)
            except Exception as exc:
                print(f"[Distributed] GPU {work.slots[slot]} failed {attempt}: {exc}", file=sys.stderr, flush=True)
                work.failed(slot, chunk, exc)
            else:
                work.done(slot, chunk)

    follows = (document.get("settings") or {}).get("temporal_detection", getattr(cfg, "temporal_detection", True))
    shared = len(chunks) > 1 and bool(todo) and bool(follows) and track_whole_clip()
    work = _Dispatch(todo, slots[:n_workers])
    threads = [threading.Thread(target=worker, args=(slot,), daemon=True) for slot in range(n_workers)]
    t_render = time.perf_counter()
    try:
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            _wait_tick(stop)
    except BaseException:                   # Ctrl+C: end the children before leaving
        work.halt()
        raise
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    render_wall = time.perf_counter() - t_render
    if work.error is not None:
        raise RuntimeError(f"a chunk failed; the finished ones are kept in {root} and are used when this render is "
                           f"started again: {work.error}") from work.error
    if ledger.committed_count() != len(chunks):
        raise RuntimeError(f"only {ledger.committed_count()} of {len(chunks)} chunks were rendered; they are kept in {root}")
    # Every chunk must exist, be non-empty and hold a decodable video stream BEFORE the join
    # list is written: a worker that "finished" with a truncated file would otherwise be
    # discovered only by the frame-count check after a full concat.
    unusable = _verify_chunks(containers)
    if unusable:
        raise RuntimeError("chunk(s) unusable; intermediates retained in %s: %s"
                           % (root, "; ".join(unusable)))
    signatures = [_signature(path) for path in containers]
    if len(set(signatures)) != 1:
        raise RuntimeError(f"worker streams differ; cannot concat-copy: {signatures}")
    if signatures[0][0] != output_codec:
        raise RuntimeError(f"encoder produced {signatures[0][0]}, expected {output_codec}")
    listing = root / "concat.txt"
    with listing.open("w", encoding="utf-8") as fh:
        for container in containers:
            fh.write("file '%s'\n" % container.replace("\\", "/").replace("'", r"'\''"))
    joined = str(root / "joined.mp4")
    _run([ffmpeg_binary(), "-v", "error", "-y", "-f", "concat", "-safe", "0",
          "-i", str(listing), "-map", "0:v:0", "-c:v", "copy", joined], timeout=600)
    expected = sum(chunk.frames for chunk in chunks)
    if _count(joined) != expected:
        raise RuntimeError("concat frame count mismatch; intermediates retained")
    seams = _timeline_problems(joined, rate, expected)
    if seams:
        raise RuntimeError("concat timeline is not one frame per period (%s); intermediates retained"
                           % "; ".join(seams))
    expected_seconds = float(Fraction(expected, 1) / rate)
    if abs(_duration(joined) - expected_seconds) > max(0.002, float(1 / rate)):
        raise RuntimeError("concat timestamp duration mismatch; intermediates retained")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    audio_source = source
    settings = document.get("settings") or {}
    # Stage 17: the override track (or the legacy lip-sync upload) and the slip are applied ONCE, here, to the joined video;
    # the workers render with skip_audio and only read the track to drive their mouths (_project_for_chunk).
    override = settings.get("override_audio_path") or (
        settings.get("lipsync_audio_path")
        if settings.get("lipsync_enabled") and settings.get("lipsync_audio_source") == "upload" else None)
    if override:
        audio_source = override
    from roop import mouth_custody
    offset_ms = mouth_custody.clamp_offset_ms(settings.get("audio_offset_ms"))
    from roop import synthetic_label
    label = bool(getattr(cfg, "synthetic_label", True))
    # Checked under a private name (its extension tells ffmpeg the container), then given its own.
    staged = str(Path(output).parent / f".{uuid.uuid4().hex}.tmp.{Path(output).name}")
    skip_audio = bool(settings.get("skip_audio"))
    try:
        final = finalize_output.finalize_render(
            joined, staged, audio_source=None if skip_audio else audio_source, video_source=source,
            audio_offset_ms=offset_ms, trim_start=chunks[0].start_frame, trim_end=chunks[-1].end_frame,
            expected_frames=expected, skip_audio=skip_audio,
            metadata=synthetic_label.metadata_tags(getattr(cfg, "synthetic_label_text", None) or None) if label else None)
        if not final["ok"]:
            raise RuntimeError(f"the finished file failed its check ({'; '.join(final['problems'])}); "
                               f"the chunks are kept in {root}")
        for note in final["notes"]:
            print(f"[Distributed] {note}", flush=True)
        if label and not final["labelled"]:
            synthetic_label.label_file(staged)
        described = finalize_output.export_receipt(staged)
        _publish_new(staged, output)
    finally:
        Path(staged).unlink(missing_ok=True)
    from roop.provenance_v2 import publish_local_receipt
    publish_local_receipt(output, disclosure=provenance.get_provenance_disclosure(), generator_version="roop-ultimate-v5",
                          settings={"swap_model": str(settings.get("swap_model") or ""), "export": described})
    if not work_dir:
        _clear_workspace(root)
    for device in sorted({t["gpu"] for t in timings}):
        mine = [t for t in timings if t["gpu"] == device]
        frames, wall = sum(t["frames"] for t in mine), sum(t["wall_s"] for t in mine)
        print(f"[Distributed] GPU {device}: {len(mine)} chunk(s), {frames} frames, {wall:.1f} s summed over its "
              f"workers, {frames / max(wall, 1e-9):.2f} fps per worker", flush=True)
    # Wall clock of the chunk phase: with several workers per card, the summed worker time above is not elapsed time.
    rendered_now = sum(t["frames"] for t in timings)
    print(f"[Distributed] chunk phase: {rendered_now} frames in {render_wall:.1f} s = "
          f"{rendered_now / max(render_wall, 1e-9):.2f} fps across {len(threads)} worker(s), incl. process starts",
          flush=True)
    print(f"[Distributed] {len(chunks)} GOP chunks, {expected} frames, "
          f"{len(threads)} GPU worker(s) -> {output}", flush=True)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a .roop project across NVIDIA GPUs")
    parser.add_argument("--project", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-seconds", default="auto",
                        help="seconds per chunk, or 'auto' (default): equal chunks, a multiple of the GPU count, "
                             f"each >= {MIN_CHUNK_FRAMES} frames when the clip allows")
    parser.add_argument("--worker-ram-gb", type=float, default=WORKER_RAM_GB,
                        help="RAM one render process needs; limits how many GPUs run at once")
    parser.add_argument("--work-dir", help="render the chunks here and keep them; the same folder continues a render that stopped")
    parser.add_argument("--workers-per-gpu", default="1",
                        help="concurrent render processes per GPU: a number, or 'auto' (what free VRAM and RAM hold, "
                             f"up to {MAX_WORKERS_PER_GPU}); more than one makes every worker lean (model pools of 1)")
    parser.add_argument("--consent-attested", action="store_true",
                        help="record that you have permission for the people in this project, as run.py does")
    args = parser.parse_args(argv)
    seconds = None if str(args.chunk_seconds).lower() == "auto" else float(args.chunk_seconds)
    per_gpu = args.workers_per_gpu if str(args.workers_per_gpu).lower() == "auto" else int(args.workers_per_gpu)
    try:
        render_distributed(args.project, args.output, target_seconds=seconds, work_dir=args.work_dir,
                           worker_ram_gb=args.worker_ram_gb, workers_per_gpu=per_gpu,
                           consent_attested=args.consent_attested)
    except PermissionError as exc:
        print(f"project render refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
