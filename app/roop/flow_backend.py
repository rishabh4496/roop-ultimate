"""Point-tracking back ends for the pre-pass's optical-flow chain (`flow_coast.FlowCoaster`).

`FlowCoaster` carries one face's landmark cloud from frame to frame: it tracks ~70 points forward, tracks them
back as a consistency check, fits a similarity to the survivors and refuses the step when the fit is not one rigid
head. The only thing in that loop that touches pixels is "where did these N points go between two small grayscale
crops". That call is what a back end supplies, with `cv2.calcOpticalFlowPyrLK`'s contract:

    track(prev, nxt, pts) -> (new_pts, status, err)       pts / new_pts (N, 1, 2) float32, status (N, 1) uint8

THE LADDER (`select`, ``ROOP_FLOW_BACKEND`` = auto | neuflow_v2 | cv | torch | nvof; auto = neuflow_v2 when its weights
are allowed and a GPU provider runs it, else nvof when it is really there, else cv):

    neuflow_v2  `NeuFlowV2Backend`: a small dense-flow network (Apache-2.0) on TensorRT FP16 or CUDA. It follows a face
            that jumps further than Lucas-Kanade's search window, and marks the pixels something in front has covered.
    nvof    `NvofPointTracker`: dense flow on the NVIDIA optical-flow ASIC (`cv2.cuda_NvidiaOpticalFlow_2_0`),
            sampled at the points. Needs a CUDA-enabled OpenCV build AND an NVIDIA GPU with the engine. The
            opencv-python wheels do not ship CUDA, so it is `None` on a stock install (this repo's venv:
            `cv2.cuda.getCudaEnabledDeviceCount() == 0`). UNVERIFIED ON HARDWARE: the wrapper follows the call
            sequence `HighFrequencyFlowStabilizer._flow_nvof` already uses and is unit-tested against a fake engine
            (the dispatch, the sampling and the refusal rules), not against a real OFA.
    torch   `TorchLK`: pyramidal Lucas-Kanade on a torch device, batched over every point of a step. Runs wherever
            torch does (CUDA, and ROCm / MPS builds), so it is the GPU option on non-NVIDIA hardware. MEASURED, not
            assumed: see `tests/probe_phase14_prepass.py --section flow` for how it compares with the CPU call on
            this workload (small crops, ~70 points: kernel-launch bound, so the CPU call is not slower).
    cv      `CvLK`: `cv2.calcOpticalFlowPyrLK`, exactly what `FlowCoaster` called before. The default fallback and the
            behaviour of every render that does not ask for another.

Below the flow ladder, `tracker.FaceTracker`'s constant-velocity Kalman prediction still covers a gap flow refused;
that fallback is unchanged and needs no pixels.
"""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple

import numpy as np

from roop.degrade import swallowed as _swallowed

try:
    import cv2
except ImportError:                                           # pragma: no cover - cv2 is a hard dependency
    cv2 = None


class PointTracker:
    """The contract. `name` is what the pre-pass prints."""

    name = "base"

    def track(self, prev: np.ndarray, nxt: np.ndarray, pts: np.ndarray
              ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        raise NotImplementedError


# ── cv: the CPU call FlowCoaster always made ─────────────────────────────────────────────────────────
class CvLK(PointTracker):
    name = "cv"

    def __init__(self, win: int = 15, levels: int = 3, iters: int = 20, eps: float = 0.01):
        self.win, self.levels = int(win), int(levels)
        self._lk = dict(winSize=(self.win, self.win), maxLevel=self.levels,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(iters), float(eps)))

    def track(self, prev, nxt, pts):
        return cv2.calcOpticalFlowPyrLK(prev, nxt, pts, None, **self._lk)


# ── torch: batched pyramidal Lucas-Kanade ────────────────────────────────────────────────────────────
def _torch():
    import sys
    return sys.modules.get("torch")


class TorchLK(PointTracker):
    """Pyramidal LK on a torch device. Forward-additive, one 2x2 solve per point per iteration, every point of the
    call at once. Border handling is replicate (grid_sample 'border'); a point whose window leaves the image, or whose
    gradient matrix is singular (no texture), comes back with status 0, as OpenCV reports it."""

    name = "torch"

    def __init__(self, win: int = 15, levels: int = 3, iters: int = 20, eps: float = 0.01,
                 device: Optional[str] = None, min_eig: float = 1e-3):
        import torch
        self._t = torch
        self.win, self.levels, self.iters, self.eps = int(win), int(levels), int(iters), float(eps)
        self.min_eig = float(min_eig)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        half = (self.win - 1) / 2.0
        ax = torch.arange(self.win, dtype=torch.float32, device=self.device) - half
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        self._offs = torch.stack([xx, yy], dim=-1).reshape(1, self.win * self.win, 2)    # (1, W*W, 2) in px
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=self.device) / 8.0
        self._kx = k.reshape(1, 1, 3, 3)
        self._ky = k.t().reshape(1, 1, 3, 3)

    # one image -> pyramid of (image, Ix, Iy), each (1, 1, H, W)
    def _pyramid(self, gray: np.ndarray):
        torch, F = self._t, self._t.nn.functional
        img = torch.as_tensor(np.ascontiguousarray(gray), dtype=torch.float32, device=self.device)[None, None]
        out = []
        for lv in range(self.levels + 1):
            pad = F.pad(img, (1, 1, 1, 1), mode="replicate")
            out.append((img, F.conv2d(pad, self._kx), F.conv2d(pad, self._ky)))
            if lv < self.levels:
                img = F.avg_pool2d(F.pad(img, (0, img.shape[3] % 2, 0, img.shape[2] % 2), mode="replicate"), 2)
        return out

    def _sample(self, tex, centres):
        """(N, W*W) samples of `tex` (1,1,H,W) in a win x win window around each centre (N, 2) px."""
        F = self._t.nn.functional
        h, w = tex.shape[2], tex.shape[3]
        pos = centres[:, None, :] + self._offs                                   # (N, W*W, 2)
        gx = (pos[..., 0] + 0.5) / w * 2.0 - 1.0
        gy = (pos[..., 1] + 0.5) / h * 2.0 - 1.0
        grid = self._t.stack([gx, gy], dim=-1)[None]                             # (1, N, W*W, 2)
        got = F.grid_sample(tex, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return got[0, 0]

    def track(self, prev, nxt, pts):
        torch = self._t
        if prev.shape != nxt.shape or prev.ndim != 2:
            return None, None, None
        p0 = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        n = len(p0)
        if n == 0:
            return pts.copy(), np.zeros((0, 1), np.uint8), np.zeros((0, 1), np.float32)
        with torch.no_grad():
            pa, pb = self._pyramid(prev), self._pyramid(nxt)
            base = torch.as_tensor(p0, device=self.device)
            flow = torch.zeros(n, 2, device=self.device)
            ok = torch.ones(n, dtype=torch.bool, device=self.device)
            for lv in range(self.levels, -1, -1):
                img_a, ix, iy = pa[lv]
                img_b = pb[lv][0]
                scale = 2.0 ** lv
                centre = base / scale
                a = self._sample(img_a, centre)
                gx, gy = self._sample(ix, centre), self._sample(iy, centre)
                gxx, gxy, gyy = (gx * gx).sum(1), (gx * gy).sum(1), (gy * gy).sum(1)
                det = gxx * gyy - gxy * gxy
                tr = gxx + gyy
                # smallest eigenvalue of the 2x2 normal matrix, per window pixel (OpenCV's minEigThreshold)
                min_eig = (tr - torch.sqrt(torch.clamp(tr * tr - 4.0 * det, min=0.0))) / (2.0 * self.win * self.win)
                good = (min_eig > self.min_eig) & (det > 1e-9)
                inv_det = torch.where(good, 1.0 / det.clamp(min=1e-9), torch.zeros_like(det))
                d = flow.clone()
                for _ in range(self.iters):
                    b = self._sample(img_b, centre + d)
                    it = b - a
                    bx, by = -(gx * it).sum(1), -(gy * it).sum(1)
                    dx = (gyy * bx - gxy * by) * inv_det
                    dy = (gxx * by - gxy * bx) * inv_det
                    step = torch.stack([dx, dy], dim=1)
                    d = d + step
                    if float(step.abs().max()) < self.eps:
                        break
                ok &= good
                flow = d * 2.0 if lv > 0 else d
            new = base + flow
            h, w = prev.shape
            inside = (new[:, 0] >= 0) & (new[:, 0] <= w - 1) & (new[:, 1] >= 0) & (new[:, 1] <= h - 1)
            ok &= inside
            # per-point patch error at the finest level: mean absolute grey difference, like OpenCV's err
            img_a0, _, _ = pa[0]
            err = (self._sample(img_a0, base) - self._sample(pb[0][0], new)).abs().mean(1)
            new_np = new.detach().cpu().numpy().astype(np.float32).reshape(-1, 1, 2)
            st = ok.detach().cpu().numpy().astype(np.uint8).reshape(-1, 1)
            er = err.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        return new_np, st, er


# ── nvof: the NVIDIA optical-flow engine, sampled at the points ──────────────────────────────────────
def nvof_class() -> Optional[Any]:
    """The binding class, or None. The same two spellings `HighFrequencyFlowStabilizer._nvof_class` accepts."""
    if cv2 is None:
        return None
    cuda = getattr(cv2, "cuda", None)
    return getattr(cuda, "NvidiaOpticalFlow_2_0", None) or getattr(cv2, "cuda_NvidiaOpticalFlow_2_0", None)


def cuda_opencv_available() -> bool:
    try:
        return bool(cv2 is not None and hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0)
    except Exception as exc:                                # cv2.error on a build without the module
        _swallowed("roop/flow_backend.py:cuda_opencv_available", exc, "the NVOF rung is not offered")
        return False


def nvof_unavailable_reason() -> Optional[str]:
    """Why the NVOF rung is not usable here, in words (None when it is)."""
    if cv2 is None:
        return "OpenCV is not importable"
    if not cuda_opencv_available():
        return "this OpenCV build has no CUDA device (the opencv-python wheels ship without CUDA)"
    if nvof_class() is None:
        return "this OpenCV build has no NvidiaOpticalFlow_2_0 binding"
    return None


class NvofPointTracker(PointTracker):
    """Dense flow on the OFA engine for the crop pair, read at each point (bilinear), forward only.

    NVOF returns S10.5 fixed-point vectors; `convertToFloat` brings them to float pixels. The engine sees the
    two crops FlowCoaster already cuts (a face, at most ~192 px a side), so this is a small dense job, not a
    whole-frame one. `engine_factory(size)` is injectable so the dispatch and sampling can be tested without a
    GPU; the default builds the real engine and so raises on a machine without one.
    """

    name = "nvof"

    def __init__(self, engine_factory=None):
        self._factory = engine_factory or self._real_engine
        self._engines = {}

    @staticmethod
    def _real_engine(size):                                  # pragma: no cover - needs a CUDA OpenCV + an NVIDIA GPU
        cls = nvof_class()
        const = lambda name, default: getattr(cls, name, getattr(getattr(cv2, "cuda", None), name, default))  # noqa: E731
        try:
            return cls.create(size, const("NV_OF_PERF_LEVEL_FAST", 20), const("NV_OF_OUTPUT_VECTOR_GRID_SIZE_1", 1),
                              const("NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED", 0), False, False, False, 0)
        except TypeError:
            return cls.create(size)

    def _engine(self, shape):
        key = (int(shape[1]), int(shape[0]))                 # OpenCV Size is (width, height)
        if key not in self._engines:
            self._engines[key] = self._factory(key)
        return self._engines[key]

    def _dense(self, prev, nxt):                             # pragma: no cover - needs the real engine
        engine = self._engine(prev.shape)
        a, b, out = cv2.cuda_GpuMat(), cv2.cuda_GpuMat(), cv2.cuda_GpuMat()
        a.upload(prev)
        b.upload(nxt)
        raw = engine.calc(a, b, None)
        flow = engine.convertToFloat(raw, out)
        return np.asarray((flow if flow is not None else out).download(), dtype=np.float32)

    def track(self, prev, nxt, pts):
        flow = self._dense(prev, nxt)
        return self.sample(flow, pts, prev.shape)

    @staticmethod
    def sample(flow, pts, shape):
        """Move each point by the flow under it (bilinear). status 0 outside the image or where flow is not finite."""
        if flow is None or flow.ndim != 3 or flow.shape[2] != 2 or flow.shape[:2] != tuple(shape[:2]):
            return None, None, None
        p = np.asarray(pts, np.float32).reshape(-1, 2)
        h, w = shape[:2]
        inside = (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
        x0 = np.clip(np.floor(p[:, 0]).astype(int), 0, w - 2)
        y0 = np.clip(np.floor(p[:, 1]).astype(int), 0, h - 2)
        fx, fy = (p[:, 0] - x0)[:, None], (p[:, 1] - y0)[:, None]
        v = ((1 - fx) * (1 - fy) * flow[y0, x0] + fx * (1 - fy) * flow[y0, x0 + 1]
             + (1 - fx) * fy * flow[y0 + 1, x0] + fx * fy * flow[y0 + 1, x0 + 1])
        finite = np.isfinite(v).all(axis=1)
        ok = (inside & finite).astype(np.uint8).reshape(-1, 1)
        new = (p + np.where(finite[:, None], v, 0.0)).astype(np.float32).reshape(-1, 1, 2)
        return new, ok, np.zeros((len(p), 1), np.float32)


# ── neuflow_v2: a dense-flow network with a forward-backward check ───────────────────────────────────
NEUFLOW_VRAM_MB = 400.0             # what the backend may take; asked of the VRAM governor before it is built
NEUFLOW_FB_TAU = 1.5                # round-trip tolerance of `track_checked`, in network pixels


def _neuflow_weights() -> str:
    """The verified weight file. Raises model_integrity.DownloadError while its rights record does not allow it."""
    from roop import tracking_models
    return tracking_models.weight_path(tracking_models.NEUFLOW)


class _Fit:
    """Where a frame sits inside the network input: scaled to fit, centred, edges repeated around it."""

    def __init__(self, shape, net_w, net_h):
        self.h, self.w = int(shape[0]), int(shape[1])
        s = min(net_w / self.w, net_h / self.h)
        self.nw, self.nh = max(1, min(net_w, round(self.w * s))), max(1, min(net_h, round(self.h * s)))
        self.x, self.y = (net_w - self.nw) // 2, (net_h - self.nh) // 2
        self.scale = np.array([self.nw / self.w, self.nh / self.h], np.float32)      # whole pixels, so per axis

    def to_net(self, pts):
        return (pts + 0.5) * self.scale - 0.5 + (self.x, self.y)

    def crop(self, field):                                   # (..., net_h, net_w) -> the part that is picture
        return field[..., self.y:self.y + self.nh, self.x:self.x + self.nw]


class NeuFlowV2Backend(PointTracker):
    """NeuFlow v2 between two pictures of the same size (BGR or grey uint8). One owner thread; `close()` frees it.

    On CUDA / TensorRT the pictures go up as bytes and are resized there, both directions read the same device buffers,
    and only what the caller asks for comes back, so `track_checked` moves a few points instead of two flow fields. The
    network's inputs and outputs are made once. Other providers (DirectML, CoreML, OpenVINO) use host arrays.
    """

    name = "neuflow_v2"

    def __init__(self, size: Tuple[int, int] = (512, 384), iters: int = 3, providers=None):
        import torch
        import roop.globals
        from roop import neuflow_graph
        from roop.model_lifecycle import TrackModelLifecycle
        from roop.precision_policy import providers_for
        from roop.strict_session import create_strictly_accelerated_session, has_gpu_provider

        self._t, self._session = torch, None
        path = neuflow_graph.ensure(_neuflow_weights(), int(size[0]), int(size[1]), int(iters))
        precision = "as given"
        if providers is None:
            providers, decision = providers_for("flow:neuflow_v2", roop.globals.execution_providers, path)
            precision = decision.effective
        # Isolate NeuFlow's cached TRT engine prefix from other `main_graph` models
        # (e.g. VQFRv2) so aux_canary's engine-hash lookup does not invalidate them.
        providers = [
            (p[0], {**dict(p[1]), "trt_engine_cache_prefix": dict(p[1]).get("trt_engine_cache_prefix") or "neuflow_v2"})
            if isinstance(p, (tuple, list)) and p[0] == "TensorrtExecutionProvider"
            else p
            for p in (providers or ())
        ]
        gpu = has_gpu_provider(providers) and torch.cuda.is_available()
        device = "cuda:%d" % int(getattr(roop.globals, "cuda_device_id", 0) or 0) if gpu else "cpu"
        with TrackModelLifecycle(self.name, device=device, precision=precision) as life:
            session = life.session = create_strictly_accelerated_session(path, providers=providers, tag="flow:neuflow_v2")
        self.provider = session.get_providers()[0]
        self._inputs = [i.name for i in session.get_inputs()]
        self._output = session.get_outputs()[0].name
        net_h, net_w = (int(v) for v in session.get_inputs()[0].shape[2:])     # the file decides, not the request
        self.size, self._device = (net_w, net_h), torch.device(device)

        self._in = [torch.empty((1, 3, net_h, net_w), device=device) for _ in range(2)]
        self._out = [torch.empty((1, 2, net_h, net_w), device=device) for _ in range(2)]
        yy, xx = torch.meshgrid(torch.arange(net_h, device=device), torch.arange(net_w, device=device), indexing="ij")
        self._grid = torch.stack([xx, yy], dim=-1).float()[None]                                  # (1, H, W, 2) px
        self._span = torch.tensor([net_w - 1.0, net_h - 1.0], device=device)
        self._bind = []
        if gpu:
            for k in range(2):                               # k = 0 forward, 1 backward: the same pictures, swapped
                iob = session.io_binding()
                for name, tensor in zip(self._inputs, (self._in[k], self._in[1 - k])):
                    iob.bind_input(name, "cuda", self._device.index, np.float32, tuple(tensor.shape), tensor.data_ptr())
                iob.bind_output(self._output, "cuda", self._device.index, np.float32, tuple(self._out[k].shape),
                                self._out[k].data_ptr())
                self._bind.append(iob)
        self._session = session

    # -- the network ----------------------------------------------------------
    def _put(self, k, image, fit):
        torch, grow = self._t, self._t.nn.functional
        t = torch.from_numpy(np.ascontiguousarray(image)).to(self._device)
        t = (t[None, None] if t.ndim == 2 else t.permute(2, 0, 1)[None]).float()
        if (fit.nw, fit.nh) != (fit.w, fit.h):
            t = grow.interpolate(t, (fit.nh, fit.nw), mode="bilinear", antialias=True, align_corners=False)
        net_w, net_h = self.size
        edges = (fit.x, net_w - fit.nw - fit.x, fit.y, net_h - fit.nh - fit.y)
        self._in[k].copy_(grow.pad(t, edges, mode="replicate") if any(edges) else t).div_(255.0)       # grey: 3 x alike

    def _run(self, k):
        if self._bind:
            self._t.cuda.current_stream(self._device).synchronize()            # ORT runs on a stream of its own
            self._session.run_with_iobinding(self._bind[k])
            self._bind[k].synchronize_outputs()
        else:
            feed = dict(zip(self._inputs, (self._in[k].numpy(), self._in[1 - k].numpy())))
            self._out[k].copy_(self._t.from_numpy(self._session.run([self._output], feed)[0]))
        return self._out[k]

    def infer(self, prev, curr):
        """Forward flow in network pixels, left on the device: (1, 2, net_h, net_w). Overwritten by the next call."""
        if self._session is None:
            raise RuntimeError("NeuFlowV2Backend is closed")
        if prev.shape != curr.shape or prev.dtype != np.uint8 or curr.dtype != np.uint8:
            raise ValueError("NeuFlow needs two uint8 pictures of one size")
        self._fit = _Fit(prev.shape, *self.size)
        self._put(0, prev, self._fit)
        self._put(1, curr, self._fit)
        return self._run(0)

    def _sample(self, field, at):                            # field (1, C, H, W) read at (1, h, w, 2) network px
        return self._t.nn.functional.grid_sample(field, at / self._span * 2.0 - 1.0, align_corners=True,
                                                 padding_mode="border")

    def _checked(self, prev, curr, tau):
        """(forward flow, backward flow, valid (net_h, net_w)); `tau` in network pixels."""
        fwd = self.infer(prev, curr)
        bwd, fit = self._run(1), self._fit
        to = self._grid + fwd.permute(0, 2, 3, 1)
        trip = (fwd + self._sample(bwd, self._t.nan_to_num(to))).norm(dim=1)[0]
        x, y = to[0, ..., 0], to[0, ..., 1]
        inside = (x >= fit.x) & (x <= fit.x + fit.nw - 1) & (y >= fit.y) & (y <= fit.y + fit.nh - 1)
        return fwd, bwd, (trip < tau) & inside               # a NaN round trip compares False

    # -- what callers use -----------------------------------------------------
    def _to_frame(self, flow):
        fit, torch = self._fit, self._t
        part = torch.nan_to_num(fit.crop(flow), posinf=0.0, neginf=0.0)
        part = torch.nn.functional.interpolate(part, (fit.h, fit.w), mode="bilinear", align_corners=False)
        return (part[0].permute(1, 2, 0) / torch.from_numpy(fit.scale).to(self._device)).cpu().numpy()

    def compute_flow(self, prev_bgr, curr_bgr) -> np.ndarray:
        """(H, W, 2) float32: where each pixel of `prev_bgr` went, in frame pixels."""
        return self._to_frame(self.infer(prev_bgr, curr_bgr))

    def compute_bidirectional_flow(self, prev_bgr, curr_bgr, tau: float = 1.5):
        """(fwd, bwd, valid). `valid` is False where |fwd(p) + bwd(p + fwd(p))| >= `tau` frame pixels: covered by
        something, uncovered, or out of the picture. A large frame is checked no finer than half a network pixel."""
        fit = _Fit(prev_bgr.shape, *self.size)
        fwd, bwd, ok = self._checked(prev_bgr, curr_bgr, max(0.5, float(tau) * float(fit.scale.min())))
        part = fit.crop(ok).cpu().numpy().astype(np.uint8)
        valid = cv2.resize(part, (fit.w, fit.h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return self._to_frame(fwd), self._to_frame(bwd), valid

    def track_checked(self, prev, nxt, pts):
        """`track`, with status 0 for every point that fails the forward-backward check."""
        fwd, _bwd, ok = self._checked(prev, nxt, NEUFLOW_FB_TAU)
        fit, p = self._fit, np.asarray(pts, np.float32).reshape(-1, 2)
        at = self._t.from_numpy(fit.to_net(p).astype(np.float32)).to(self._device)[None, None]
        got = self._t.cat([self._sample(fwd, at), self._sample(ok[None, None].float(), at)], dim=1)[0, :, 0].cpu().numpy()
        inside = (p >= 0).all(1) & (p[:, 0] <= fit.w - 1) & (p[:, 1] <= fit.h - 1)
        good = inside & np.isfinite(got).all(0) & (got[2] > 0.99)              # all four neighbours are valid
        new = p + np.where(good[:, None], got[:2].T / fit.scale, 0.0)
        return (new.astype(np.float32).reshape(-1, 1, 2), good.astype(np.uint8).reshape(-1, 1),
                np.zeros((len(p), 1), np.float32))

    track = track_checked

    def close(self) -> None:
        if self._session is None:
            return
        self._bind, self._session = [], None
        self._in = self._out = self._grid = self._span = None
        if self._device.type == "cuda":
            self._t.cuda.empty_cache()


# ── selection ────────────────────────────────────────────────────────────────────────────────────────
_CHOICES = ("auto", "neuflow_v2", "cv", "torch", "nvof")


def requested() -> str:
    raw = str(os.environ.get("ROOP_FLOW_BACKEND", "auto") or "auto").strip().lower()
    return raw if raw in _CHOICES else "auto"


class _NotAvailable(RuntimeError):
    """An ordinary reason not to use a back end on this machine, not a fault."""


def _open_neuflow() -> NeuFlowV2Backend:
    """Build it for the running stage: asks the VRAM governor first, and `model_lifecycle.end_stage` closes it."""
    import roop.globals
    from roop import model_lifecycle, vram_governor
    if all("CPU" in str(p) for p in (roop.globals.execution_providers or ())):
        raise _NotAvailable("no GPU provider is active")
    if not vram_governor.admit_transient("neuflow_v2", NEUFLOW_VRAM_MB):
        raise _NotAvailable("not enough free video memory")
    try:
        backend = NeuFlowV2Backend()
    except BaseException:
        vram_governor.release_transient("neuflow_v2")
        raise

    def release():
        backend.close()
        vram_governor.release_transient("neuflow_v2")
    model_lifecycle.hold_for_stage("stage2", "neuflow_v2", release)
    return backend


def select(choice: Optional[str] = None, *, win: int = 15, levels: int = 3, log=None) -> PointTracker:
    """The back end for this run. Anything that cannot be built falls DOWN the ladder (never raises) and says so."""
    choice = (choice or requested()).lower()
    say = log or (lambda *_a, **_k: None)

    def cv_tracker():
        return CvLK(win=win, levels=levels)

    if choice in ("neuflow_v2", "auto"):
        try:
            return _open_neuflow()
        except Exception as exc:
            from roop.model_integrity import DownloadError
            if not isinstance(exc, (_NotAvailable, DownloadError)):          # DownloadError: blocked or missing weights
                _swallowed("roop/flow_backend.py:neuflow_v2", exc, "falling back to another flow back end")
            if choice == "neuflow_v2":
                say("[Flow] ROOP_FLOW_BACKEND=neuflow_v2 is not available (%s); using CPU Lucas-Kanade." % exc)
                return cv_tracker()
            say("[Flow] NeuFlow v2 is not available (%s)." % exc)
    if choice in ("nvof", "auto"):
        reason = nvof_unavailable_reason()
        if reason is None:
            try:
                return NvofPointTracker()
            except Exception as exc:                                 # pragma: no cover - needs a CUDA OpenCV
                _swallowed("roop/flow_backend.py:nvof", exc, "falling back to CPU Lucas-Kanade")
                reason = "%s: %s" % (type(exc).__name__, exc)
        if choice == "nvof":
            say("[Flow] ROOP_FLOW_BACKEND=nvof is not available (%s); using CPU Lucas-Kanade." % reason)
    if choice == "torch":
        try:
            return TorchLK(win=win, levels=levels)
        except Exception as exc:
            _swallowed("roop/flow_backend.py:torch", exc, "falling back to CPU Lucas-Kanade")
            say("[Flow] ROOP_FLOW_BACKEND=torch could not start (%s); using CPU Lucas-Kanade." % exc)
    return cv_tracker()
