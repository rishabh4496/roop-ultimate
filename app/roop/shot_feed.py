"""SAM 2 input windows built in memory: no files, and constant RAM and VRAM however long the video.

A window is a span of frames squashed to S x S on the GPU, with a sharpness score per frame. Consecutive
windows share their overlap: the frames already on the device are copied, not decoded again.
"""
from dataclasses import dataclass, field
import json
import os
import subprocess
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from roop import vfr_timing
from roop.ffmpeg_path import ffprobe_binary
from roop.hdr_pipeline import video_capture
from roop.range_seek import RangeSeeker, source_is_cfr
from roop.vfr_timing import frame_times

TAIL = 15        # frames a window hands to the next one: the default overlap of windows()
CHUNK = 4        # frames squashed and scored per GPU call; bounds the float staging copy
GRID = 32        # sharpness grid cells per side
_RGB_TO_GREY = (0.299, 0.587, 0.114)
_LAPLACIAN = ((0.0, 1.0, 0.0), (1.0, -4.0, 1.0), (0.0, 1.0, 0.0))
_POPEN = {"creationflags": 0x08000000} if os.name == "nt" else {}


def windows(first: int, last: int, size: int = 450, overlap: int = 15) -> List[Tuple[int, int]]:
    """Inclusive (a, b) spans covering first..last, each at most `size` frames, neighbours sharing `overlap`.

    The last span must bring at least overlap+1 new frames; a shorter one is all overlap, so the span before it is
    shortened instead. Both still fit, because size > 2 * overlap."""
    if size <= 2 * overlap or first > last:
        raise ValueError(f"need size > 2*overlap and first <= last, got size={size} overlap={overlap} "
                         f"first={first} last={last}")
    spans = []
    a = first
    while True:
        b = min(a + size - 1, last)
        spans.append((a, b))
        if b == last:
            break
        a = b - overlap + 1
    if len(spans) > 1 and last - spans[-2][1] < overlap + 1:
        spans[-2:] = [(spans[-2][0], last - overlap - 1), (last - 2 * overlap, last)]
    return spans


def _grey(rgb: torch.Tensor) -> torch.Tensor:
    """Grey (..., S, S) of RGB (..., 3, S, S), rounded to the 8-bit grey the sharpness score reads."""
    w = torch.tensor(_RGB_TO_GREY, device=rgb.device).view(3, 1, 1)
    return (rgb.float() * w).sum(-3).round()


def _sharp(rgb: torch.Tensor) -> torch.Tensor:
    """(N, GRID, GRID) mean of the squared Laplacian of each frame's grey picture, per grid cell."""
    kernel = torch.tensor(_LAPLACIAN, device=rgb.device).view(1, 1, 3, 3)
    lap = F.conv2d(_grey(rgb)[:, None], kernel, padding=1)
    return F.adaptive_avg_pool2d(lap.square(), GRID)[:, 0]


@dataclass
class Window:
    first: int               # the read() index of images[0]; gray() takes the same indices
    images: torch.Tensor     # (N, 3, S, S) uint8 RGB on the feed's device
    sharp: np.ndarray        # (N, GRID, GRID) float32
    times: np.ndarray        # (N,) float64 seconds of each frame in the source
    _gray_cache: Dict[int, np.ndarray] = field(default_factory=dict, repr=False, compare=False)

    def gray(self, frame: int) -> np.ndarray:
        """The grey S x S picture (uint8, C-contiguous) of read() index `frame`."""
        hit = self._gray_cache.get(frame)
        if hit is None:
            hit = np.ascontiguousarray(_grey(self.images[frame - self.first]).to(torch.uint8).cpu().numpy())
            self._gray_cache[frame] = hit
        return hit


class _ArrayDecoder:
    """Frames already in memory, BGR as cv2 holds them."""

    def __init__(self, frames: Sequence[np.ndarray], device: str):
        self._frames = frames
        self._device = device
        self.pos = 0

    def goto(self, pos: int) -> bool:
        self.pos = pos
        return True

    def take(self, k: int) -> List[torch.Tensor]:
        out = [torch.from_numpy(np.ascontiguousarray(f)).to(self._device).permute(2, 0, 1)
               for f in self._frames[self.pos:self.pos + k]]
        self.pos += len(out)
        return out

    def close(self) -> None:
        pass


class _CaptureDecoder:
    """The capture the render pipeline uses (hdr_pipeline.video_capture), positioned by RangeSeeker."""

    def __init__(self, path: str, sequential: bool, device: str):
        self._cap = video_capture(path)
        self._seeker = RangeSeeker(self._cap, sequential=sequential)
        self._device = device

    def goto(self, pos: int) -> bool:
        return self._seeker.goto(pos)

    def take(self, k: int) -> List[torch.Tensor]:
        out = []
        for _ in range(k):
            ok, frame = self._seeker.read()
            if not ok or frame is None:
                break
            # BGR is uploaded as cv2 gives it; _squash swaps the channels on the GPU, not with a host copy.
            out.append(torch.from_numpy(np.ascontiguousarray(frame)).to(self._device).permute(2, 0, 1))
        return out

    def close(self) -> None:
        self._cap.release()


class _Feed:
    """Shared windowing: the decoder yields frames, the feed squashes and scores them and keeps the tail."""

    _timing = None      # vfr_timing.SourceTiming of a video file; None = constant rate

    def __init__(self, size: int, device: str, keep_going: Callable[[], bool], fps: float):
        self.size = int(size)
        self.device = device
        self.keep_going = keep_going
        self._fps = float(fps)
        self.start = 0               # absolute index of read() index 0 (the trim start)
        self.end: Optional[int] = None
        self._dec: Any = None
        self._tail: Optional[Tuple[int, torch.Tensor, np.ndarray]] = None   # (absolute first, images, sharp)
        self._eof: Optional[int] = None   # first absolute frame past the stream, once a decoder has hit it

    def read(self, first: int, last: int) -> Window:
        """Frames first..last (0-based inside the trim, inclusive), fewer at the end of the stream or when
        keep_going() turns false. Only the frames the previous window did not hold are decoded."""
        if last < first:
            raise ValueError(f"last {last} is before first {first}")
        n_max = last - first + 1
        a0 = self.start + first
        images = torch.empty((n_max, 3, self.size, self.size), dtype=torch.uint8, device=self.device)
        host_sharp: List[np.ndarray] = []
        dev_sharp: List[torch.Tensor] = []
        count = 0
        if self._tail is not None:
            t0, t_images, t_sharp = self._tail
            if t0 <= a0 < t0 + len(t_images):
                count = min(a0 + n_max, t0 + len(t_images)) - a0
                off = a0 - t0
                images[:count] = t_images[off:off + count]
                host_sharp.append(t_sharp[off:off + count])
        while count < n_max and self.keep_going():
            pos = a0 + count
            if (self.end is not None and pos >= self.end) or (self._eof is not None and pos >= self._eof):
                break
            if self._dec is None:
                self._dec = self._new_decoder(pos)
            if not self._dec.goto(pos):
                break
            k = min(CHUNK, n_max - count, self.end - pos if self.end is not None else CHUNK)
            frames = self._dec.take(k)
            if len(frames) < k:
                self._eof = pos + len(frames)     # the stream ends here; never ask past it
            if not frames:
                break
            part = self._squash(frames)
            images[count:count + len(frames)] = part
            dev_sharp.append(_sharp(part))
            count += len(frames)
        if dev_sharp:
            host_sharp.append(torch.cat(dev_sharp).cpu().numpy())
        sharp = np.concatenate(host_sharp) if host_sharp else np.zeros((0, GRID, GRID), np.float32)
        images = images[:count]
        keep = max(0, count - TAIL)
        self._tail = (a0 + keep, images[keep:].clone(), sharp[keep:]) if count else None
        return Window(first, images, sharp, self._times(a0, count))

    def frames(self, first: int, last: int) -> Iterator[Tuple[int, torch.Tensor]]:
        """(index, picture) for frames first..last, the picture as decoded: (3, H, W) uint8 BGR on the feed's device.
        Same indices and same early end as read()."""
        for f in range(first, last + 1):
            pos = self.start + f
            if not self.keep_going() or (self.end is not None and pos >= self.end):
                return
            if self._dec is None:
                self._dec = self._new_decoder(pos)
            picture = self._dec.take(1) if self._dec.goto(pos) else []
            if not picture:
                return
            yield f, picture[0]

    def close(self) -> None:
        if self._dec is not None:
            self._dec.close()
            self._dec = None
        self._tail = None
        self._eof = None

    def __enter__(self):
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _squash(self, frames: List[torch.Tensor]) -> torch.Tensor:
        """BGR frames -> (n, 3, S, S) uint8 RGB, resized on the GPU (bilinear, antialiased, as SAM 2 squashes)."""
        x = torch.stack(frames).float().flip(1)
        y = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return y.round_().clamp_(0, 255).to(torch.uint8)

    def _times(self, a: int, n: int) -> np.ndarray:
        """Source seconds of absolute frames a..a+n-1: the clip's own timestamps when it has them."""
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        timing = self._timing
        ts = frame_times(timing, a, n) if timing is not None else None
        if ts is None and timing is not None and len(timing.pts) >= a + n:
            ts = [float(p) for p in timing.pts[a:a + n]]
        if ts is None:
            ts = (a + np.arange(n)) / self._fps
        return np.asarray(ts, dtype=np.float64)

    def _new_decoder(self, pos: int) -> Any:
        raise NotImplementedError


class ArrayFeed(_Feed):
    """Frames already in memory (BGR, as cv2 returns them): for tests and for callers that hold the clip."""

    def __init__(self, frames_bgr, size: int = 512, device: str = "cuda", fps: float = 30.0):
        super().__init__(size, device, lambda: True, fps)
        self._frames = frames_bgr
        self.end = len(frames_bgr)
        self.shape = (int(frames_bgr[0].shape[0]), int(frames_bgr[0].shape[1]))

    def _new_decoder(self, pos: int) -> _ArrayDecoder:
        return _ArrayDecoder(self._frames, self.device)


class VideoFeed(_Feed):
    """Frames of a video file, decoded on demand by the render pipeline's own capture (hdr_pipeline.video_capture,
    positioned by RangeSeeker), so the pictures and frame numbers are the ones the SAM 2 pass used before.
    Rotation metadata is not applied (the capture returns raw frames); HDR is not tonemapped here either.

    NVDEC was measured and not used: its RGB output differs from that capture by a colour offset (mean 1.6/255,
    p99 7) on the 8-bit SDR 1080p clip, and it does not tonemap HDR or apply rotation metadata."""

    def __init__(self, path: str, frame_start: int = 0, frame_count: Optional[int] = None, size: int = 512,
                 device: str = "cuda", keep_going: Callable[[], bool] = lambda: True):
        self.path = path
        s = json.loads(subprocess.check_output(
            [ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", path],
            timeout=60, **_POPEN))["streams"][0]
        num, den = (s.get("r_frame_rate") or "0/1").split("/")
        fps = float(num) / float(den) if float(den or 0) else 0.0
        super().__init__(size, device, keep_going, fps)
        self.start = int(frame_start)
        self.end = None if frame_count is None else self.start + int(frame_count)
        self.shape = (int(s["height"]), int(s["width"]))     # the capture does not autorotate: raw, as SAM 2 saw it
        self._timing = vfr_timing.probe_source_timing(path)
        self._sequential = source_is_cfr(path, fps) is False     # the same rule seeker_for applies

    def _new_decoder(self, pos: int) -> _CaptureDecoder:
        return _CaptureDecoder(self.path, self._sequential, self.device)
