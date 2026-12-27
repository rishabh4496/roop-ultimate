"""TAPNext++ on a face: 24 points followed through a hard stretch, forward from a clear frame and backward from one.

The network never sees the whole picture. It gets a square around the face (`crop_tube`) and the exact way back to
picture pixels is kept for every frame. It is causal, one frame at a time with a state, so the two directions run side
by side as a batch of two.

The weights were trained on pictures of 512 pixels. Fed with 256 the points followed only half of a head that tilts to
one side and back (17 degrees off at worst, 512: 0.5), which no test with a one-way turn showed. So the scale is always
that of 512, and a smaller `size` is the middle of that picture: 320 gives 0.7 degrees in a third of the time.

Google DeepMind's TAPNext++ (Apache-2.0) through its PyTorch network only. `TAPNextPP.track_frame` is not used: it says
only yes or no about visibility and takes one stream. Weights come from `tracking_models.weight_path` and nowhere else.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from roop import tracking_models, vram_governor
from roop.hard_spans import Stretch

GRID = 256                   # the network's own coordinates for a picture of FULL pixels
FULL, PATCH = 512, 8         # what it was trained on
MARGIN = 2.2                 # side of the FULL picture in face boxes
SMOOTH = 9                   # frames the crop's path is averaged over
WINDOW = 300                 # frames of crops held at once
ANCHOR_CHOICES = 15          # an anchor is one of so many clear frames nearest to the covered part
EDGE = 4                     # the clear frames next to a hard part: a cover that slides in is noticed late
SLACK = 0.3                  # face boxes a covered face's box may be off the path before the crop follows it
HIDDEN = 0.5
_NAME = "tapnextpp"
_checked: List[tuple] = []     # the file `unavailable_reason` has just checked: the 1.6 s are not spent twice in a job
_NEEDS_MB = {320: 1800}


@dataclass(frozen=True)
class PointTrack:
    first: int                       # frame of points[0]
    points: np.ndarray               # (N, 24, 2) picture pixels
    visibility: np.ndarray           # (N, 24) 0..1
    occlusion_ratio: np.ndarray      # (N,) share of the points that are hidden
    anchors: Tuple[int, ...]         # where forward and backward started


def _stamp(path: str) -> tuple:
    now = os.stat(path)
    return path, now.st_size, now.st_mtime_ns


def unavailable_reason() -> Optional[str]:
    """Why points cannot be tracked on this PC, or None. Checks the file and its approval, loads nothing."""
    if not torch.cuda.is_available():
        return "no NVIDIA GPU"
    if importlib.util.find_spec("tapnet") is None:
        return "the tapnet package is not installed"
    _checked.clear()
    try:
        _checked.append(_stamp(tracking_models.weight_path(tracking_models.TAPNEXTPP)))
    except Exception as exc:                 # blocked, missing or damaged: the caller prints the reason
        return "%s: %s" % (type(exc).__name__, exc)
    return None


def crop_tube(frame: torch.Tensor, centre: Sequence[float], side: float, size: int) -> Tuple[torch.Tensor, np.ndarray]:
    """A square of `side` picture pixels around `centre` from a (3, H, W) BGR frame, as (3, size, size) RGB, and the
    2x3 matrix picture -> crop. The square sits on whole pixels, so that is exact; past the edge the edge repeats."""
    _, h, w = frame.shape
    n = max(8, int(round(side)))
    x0, y0 = int(round(centre[0] - n / 2)), int(round(centre[1] - n / 2))
    xs = torch.arange(x0, x0 + n, device=frame.device).clamp_(0, w - 1)
    ys = torch.arange(y0, y0 + n, device=frame.device).clamp_(0, h - 1)
    square = frame[:, ys][:, :, xs].flip(0)[None].float()
    crop = F.interpolate(square, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    s = size / n
    M = np.array([[s, 0.0, (0.5 - x0) * s - 0.5], [0.0, s, (0.5 - y0) * s - 0.5]])
    return crop[0].round_().clamp_(0, 255).to(torch.uint8), M


def _network(path: str) -> Any:
    """The network alone. Three fifths of the file are training state, and the package reads that too and fills the
    network with random numbers first."""
    from tapnet.tapnext import tapnext_torch
    with torch.device("meta"):
        net = tapnext_torch.TAPNext(image_size=(GRID, GRID))
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    net.load_state_dict({k.removeprefix("tapnext."): v for k, v in weights.items()}, assign=True)
    return net.eval()


def _look_at_the_middle(net: Any, size: int) -> None:
    """Give the patches of a `size` crop the positions they have in the middle of a FULL picture."""
    all_, some = FULL // PATCH, size // PATCH
    a = (all_ - some) // 2
    table = net._video_pos_emb(all_, all_)
    middle = table.reshape(1, 1, all_, all_, -1)[:, :, a:a + some, a:a + some].flatten(2, 3)
    net._video_pos_emb = lambda _h, _w: middle


def _path(boxes: Mapping[int, Any], stretch: Stretch, margin: float) -> Tuple[np.ndarray, np.ndarray]:
    """The crop's centre and side per frame of the stretch, smoothed. `margin`: the side in face boxes.

    The box of a covered or blurred face shrinks and slides, and the network lags behind a crop that moves for no
    reason. So the clear frames give the path, straight from one to the next, and other boxes count only for what
    they are further away than SLACK: a face that really moves on while it is covered stays in the crop."""
    at = np.arange(stretch.first, stretch.last + 1)
    seen = np.array(sorted(f for f in boxes if stretch.first <= f <= stretch.last))
    b = np.array([np.asarray(boxes[f], np.float64) for f in seen])
    middle, size = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).max(1)
    steady = np.isin(seen, stretch.clear)
    if not steady.any():
        steady[:] = True
    size = np.interp(at, seen[steady], size[steady])
    path = np.column_stack([np.interp(at, seen[steady], m) for m in middle[steady].T])
    away = np.column_stack([np.interp(at, seen, m) for m in middle.T]) - path
    far = np.linalg.norm(away, axis=1)
    path += away * np.clip(1.0 - SLACK * size / np.maximum(far, 1e-9), 0.0, None)[:, None]
    half = SMOOTH // 2
    cx, cy, side = (np.convolve(np.pad(v, half, mode="edge"), np.ones(SMOOTH) / SMOOTH, "valid")
                    for v in (*path.T, margin * size))
    return np.column_stack([cx, cy]), side


def _anchor(clear: Sequence[int], edge: int, quality: Mapping[int, float]) -> int:
    """A clear frame that is good and near the covered part: the points drift with every frame in between."""
    near = sorted(clear, key=lambda f: abs(f - edge))[:ANCHOR_CHOICES]
    return max(near, key=lambda f: quality.get(f, 0.0) / (1.0 + abs(f - edge) / ANCHOR_CHOICES))


def _keep_lanes(state: Any, keep: Sequence[int]) -> Any:
    """Slice a TAPNextTrackingState along its batch axis, or return None for an unknown state shape."""
    query = getattr(state, "query_points", None)
    hidden = getattr(state, "hidden_state", None)
    step = getattr(state, "step", None)
    if query is None or hidden is None or step is None or not hasattr(query, "shape"):
        return None
    batch = int(query.shape[0])
    idx = torch.as_tensor(list(keep), dtype=torch.long, device=query.device)
    new_hidden = []
    for layer in hidden:
        if not (hasattr(layer, "rg_lru_state") and hasattr(layer, "conv1d_state")):
            return None
        lru, conv = layer.rg_lru_state, layer.conv1d_state
        if lru.shape[0] % batch != 0 or conv.shape[0] % batch != 0:
            return None
        new_hidden.append(type(layer)(
            rg_lru_state=lru.reshape(batch, -1, *lru.shape[1:])[idx].reshape(-1, *lru.shape[1:]),
            conv1d_state=conv.reshape(batch, -1, *conv.shape[1:])[idx].reshape(-1, *conv.shape[1:]),
        ))
    return type(state)(step=step, query_points=query[idx], hidden_state=new_hidden)


class TapNextFaceTubeTracker:
    """Loads the network on the first stretch that needs it and keeps it until `close()`."""

    def __init__(self, size: int = 320, device: Optional[str] = None, window: int = WINDOW):
        self.size = int(size)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.window = int(window)
        self._net: Any = None

    def load(self) -> Any:
        if self._net is None:
            gpu = self.device.type == "cuda"
            if gpu and not vram_governor.admit_transient(_NAME, _NEEDS_MB.get(self.size, 3100)):
                raise MemoryError("not enough free video memory")
            try:
                known = _checked.pop() if _checked else None
                same = known is not None and os.path.isfile(known[0]) and _stamp(known[0]) == known
                net = _network(known[0] if same else tracking_models.weight_path(tracking_models.TAPNEXTPP))
                self._net = (net.half() if gpu else net).to(self.device)
                _look_at_the_middle(self._net, self.size)
            except BaseException:
                self.close()
                raise
        return self._net

    def close(self) -> None:
        self._net = None
        if self.device.type == "cuda":
            vram_governor.release_transient(_NAME)
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def track(self, feed: Any, stretch: Stretch, boxes: Mapping[int, Any], seeds: Mapping[int, np.ndarray],
              quality: Mapping[int, float], between_anchors: bool = True) -> Optional[PointTrack]:
        """The 24 points on every frame of `stretch`. `seeds` holds their picture positions on clear frames, `quality`
        how good each of those is to start from. None when there is none, or when the video stops early.
        `between_anchors`: stop each direction at the opposite anchor (frames beyond it are unused by point_stage)."""
        clear = [f for f in stretch.clear if f in seeds and np.isfinite(seeds[f]).all()]
        if not clear or not boxes:
            return None
        # Each direction starts on its own side of the covered part when that side has a clear frame.
        before = [f for f in clear if f < stretch.hard_first]
        after = [f for f in clear if f > stretch.hard_last]
        before = [f for f in before if f < stretch.hard_first - EDGE] or before or clear
        after = [f for f in after if f > stretch.hard_last + EDGE] or after or clear
        ahead, back = _anchor(before, stretch.hard_first, quality), _anchor(after, stretch.hard_last, quality)
        if ahead > back:
            # When only one side has clear seeds, keep anchors ordered so neither lane is empty.
            ahead, back = back, ahead
        # point_stage only consumes outputs between the opposite anchor bounds when they
        # lie outside the hard interval; skip trailing rollout steps that would be discarded.
        lo, hi = (ahead if ahead < stretch.hard_first and ahead <= back else stretch.first,
                  back if back > stretch.hard_last and back >= ahead else stretch.last) if between_anchors else (stretch.first, stretch.last)
        lanes = [(list(range(ahead, hi + 1)), seeds[ahead]),
                 (list(range(back, lo - 1, -1)), seeds[back])]
        centres, sides = _path(boxes, stretch, MARGIN * self.size / FULL)
        n = stretch.last - stretch.first + 1
        points, vis = np.zeros((2, n, 24, 2)), np.zeros((2, n, 24))
        together = (hi - lo + 1) <= self.window
        for group in ([0, 1],) if together else ([0], [1]):
            if not self._run(feed, [lanes[i] for i in group], stretch.first, centres, sides, points, vis, group):
                return None
        # a hair of weight where a direction has been, so that a point hidden from both still has a place
        w = vis + 1e-6 * (vis.sum(2, keepdims=True) > 0)
        if ahead < back:
            # Each direction follows a turn a little too slowly, so it is further off the further it is from its clear
            # frame. Between the two clear frames the nearer one counts more, and that lag cancels out.
            near = np.clip((back - np.arange(stretch.first, stretch.last + 1)) / (back - ahead), 0.0, 1.0)
            w *= np.stack([near, 1.0 - near])[..., None] + 1e-6
        joined = (points * w[..., None]).sum(0) / np.maximum(w.sum(0), 1e-12)[..., None]
        seen = vis.max(0)
        return PointTrack(stretch.first, joined, seen, (seen < HIDDEN).mean(1), (ahead, back))

    def _run(self, feed: Any, lanes: List[Tuple[List[int], np.ndarray]], first: int, centres: np.ndarray,
             sides: np.ndarray, points: np.ndarray, vis: np.ndarray, out: List[int]) -> bool:
        """Lanes side by side, dropping finished lanes when state supports batch slicing (else repeating last frame)."""
        steps = max(len(order) for order, _ in lanes)
        live = list(range(len(lanes)))
        state = None
        for a in range(0, steps, self.window):
            now = range(a, min(a + self.window, steps))
            if state is not None:
                keep_pos = [pos for pos, k in enumerate(live) if a < len(lanes[k][0])]
                if 0 < len(keep_pos) < len(live):
                    shrunk = _keep_lanes(state, keep_pos)
                    if shrunk is not None:
                        state = shrunk
                        live = [live[pos] for pos in keep_pos]
            part = [[lanes[k][0][min(i, len(lanes[k][0]) - 1)] for i in now] for k in live]
            crops = self._crops(feed, {f for p in part for f in p}, first, centres, sides)
            if crops is None:
                return False
            net, half = self.load(), self.device.type == "cuda"
            to_net, edge = GRID / FULL, (FULL - self.size) / 2          # crop pixels to its coordinates
            query = None
            if state is None:
                q = []
                for p, k in zip(part, live):
                    M = crops[p[0]][1]
                    x, y = ((np.asarray(lanes[k][1], np.float64) @ M[:, :2].T + M[:, 2] + 0.5 + edge) * to_net).T
                    q.append(np.column_stack([np.zeros(24), y, x]))
                query = torch.tensor(np.stack(q), dtype=torch.float16 if half else torch.float32, device=self.device)
            xy_by_lane: Dict[int, List[torch.Tensor]] = {k: [] for k in live}
            vis_by_lane: Dict[int, List[torch.Tensor]] = {k: [] for k in live}
            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.float16, enabled=half):
                # Frame by frame: 2, 4 and 8 at once are no faster (50 to 62 ms a frame, 50 like this) and move points by up to 4 px.
                for i in range(len(part[0])):
                    if state is not None:
                        keep_pos = [pos for pos, k in enumerate(live) if a + i < len(lanes[k][0])]
                        if 0 < len(keep_pos) < len(live):
                            shrunk = _keep_lanes(state, keep_pos)
                            if shrunk is not None:
                                state = shrunk
                                live = [live[pos] for pos in keep_pos]
                                part = [part[pos] for pos in keep_pos]
                    video = torch.stack([crops[p[i]][0] for p in part]).permute(0, 2, 3, 1)[:, None]
                    video = (video.half() if half else video.float()).div_(127.5).sub_(1.0)
                    yx, _, seen, state = net(video=video, query_points=query, state=state)
                    query = None
                    for pos, k in enumerate(live):
                        if a + i < len(lanes[k][0]):
                            xy_by_lane[k].append(yx[pos, 0].double())
                            vis_by_lane[k].append(seen[pos, 0, :, 0].double())
                for k, tracks in xy_by_lane.items():
                    if not tracks:
                        continue
                    xy = torch.stack(tracks, 0).flip(-1).cpu().numpy() / to_net - edge - 0.5
                    p_seen = torch.stack(vis_by_lane[k], 0).sigmoid().cpu().numpy()
                    for i, f in enumerate(lanes[k][0][a:a + len(tracks)]):
                        M = crops[f][1]
                        points[out[k], f - first] = (xy[i] - M[:, 2]) / M[0, 0]
                        vis[out[k], f - first] = p_seen[i]
        return True

    def _crops(self, feed: Any, frames: set, first: int, centres: np.ndarray, sides: np.ndarray
               ) -> Optional[Dict[int, Tuple[torch.Tensor, np.ndarray]]]:
        lo, hi = min(frames), max(frames)
        crops = {f: crop_tube(picture, centres[f - first], sides[f - first], self.size)
                 for f, picture in feed.frames(lo, hi) if f in frames}
        return {f: (c.to(self.device), M) for f, (c, M) in crops.items()} if len(crops) == len(frames) else None
