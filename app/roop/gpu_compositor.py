"""GPU-accelerated Stage 4/5 camera matching and linear-light compositing via PyTorch CUDA.

Moves the high-cost CPU pixel passes in ``roop.procmgr_masking.paste_upscale``
(``match_defocus``, ``_grain(curve=True)``, ``_chromatic``, ``laplacian_blend`` /
``linear_blend``) onto the GPU in FP32 tensors so a single device round-trip
handles the entire ROI composite without CPU thread stalls.

Always falls back cleanly to the CPU implementations in ``roop.compositor`` when
CUDA is unavailable, disabled via ``ROOP_GPU_COMPOSITOR=0``, or the ROI is too
small for padded convolutions.
"""
from __future__ import annotations

import functools
import math
import os
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from roop.degrade import swallowed as _swallowed

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


_MIN_GPU_SIDE = 16
_LAPLACIAN_3X3 = (0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0)
_IMMERKAER_3X3 = (1.0, -2.0, 1.0, -2.0, 4.0, -2.0, 1.0, -2.0, 1.0)
_PYR_1D = (1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0)
_CURVE_BINS = 4
_CURVE_MIN = 64
_MAX_SAMPLES = 16384
_GRAIN_G = np.array([math.exp(-0.5 / (0.7 * 0.7)), 1.0, math.exp(-0.5 / (0.7 * 0.7))], dtype=np.float32)
_GRAIN_G /= _GRAIN_G.sum()
_GRAIN_IMPULSE_GAIN = float(np.linalg.norm(
    np.outer(np.array([0.0, 1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    - np.outer(_GRAIN_G, _GRAIN_G)
))


def is_enabled() -> bool:
    if not _HAS_TORCH:
        return False
    if os.environ.get("ROOP_GPU_COMPOSITOR", "1").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        import roop.globals
        eps = getattr(roop.globals, "execution_providers", None) or []
        if eps and all("CPU" in str(p) and "CUDA" not in str(p) and "Tensorrt" not in str(p) for p in eps):
            return False
    except Exception as exc:
        _swallowed("roop/gpu_compositor.py:is_enabled_ep", exc, "check torch CUDA anyway")
    try:
        return bool(torch.cuda.is_available())
    except Exception as exc:
        _swallowed("roop/gpu_compositor.py:is_enabled_cuda", exc, "GPU compositor disabled")
        return False


def _device():
    try:
        import roop.globals
        idx = int(getattr(roop.globals, "cuda_device_id", 0) or 0)
    except Exception as exc:
        _swallowed("roop/gpu_compositor.py:device", exc, "default cuda:0")
        idx = 0
    return torch.device(f"cuda:{idx}")


def _pad_reflect_2d(x: "torch.Tensor", pad_y: int, pad_x: int) -> "torch.Tensor":
    """Reflect-pad ``x`` safely even when kernel radius exceeds small dimension."""
    h, w = x.shape[-2], x.shape[-1]
    py = min(pad_y, max(0, h - 1))
    px = min(pad_x, max(0, w - 1))
    if py < pad_y or px < pad_x:
        if py > 0 or px > 0:
            x = F.pad(x, (px, px, py, py), mode="reflect")
        ry, rx = pad_y - py, pad_x - px
        if ry > 0 or rx > 0:
            x = F.pad(x, (rx, rx, ry, ry), mode="replicate")
        return x
    return F.pad(x, (px, px, py, py), mode="reflect")


def _gauss_kernel_1d(sigma: float, ksize: int = 0) -> "torch.Tensor":
    """Match OpenCV's ``getGaussianKernel`` float32 sigma/ksize rule."""
    if ksize <= 0:
        r = max(1, int(math.ceil(sigma * 3.0)))
        ksize = 2 * r + 1
    if ksize % 2 == 0:
        ksize += 1
    half = ksize // 2
    idx = torch.arange(-half, half + 1, dtype=torch.float32)
    if sigma <= 0.0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8
    k = torch.exp(-(idx * idx) / (2.0 * sigma * sigma))
    return k / k.sum()


_KERNEL_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def _cached_gauss(device_str: str, sigma_q: float, ksize: int = 0) -> Tuple["torch.Tensor", "torch.Tensor", int]:
    key = (device_str, sigma_q, ksize)
    with _CACHE_LOCK:
        hit = _KERNEL_CACHE.get(key)
        if hit is not None:
            return hit
        k1 = _gauss_kernel_1d(sigma_q, ksize).to(torch.device(device_str))
        pad = len(k1) // 2
        kx = k1.view(1, 1, 1, -1)
        ky = k1.view(1, 1, -1, 1)
        if len(_KERNEL_CACHE) > 256:
            _KERNEL_CACHE.clear()
        _KERNEL_CACHE[key] = (kx, ky, pad)
        return kx, ky, pad


_STATIC_CACHE: dict = {}


def _static_kernels(device_str: str):
    with _CACHE_LOCK:
        hit = _STATIC_CACHE.get(device_str)
        if hit is not None:
            return hit
        dev = torch.device(device_str)
        lap3 = torch.tensor(_LAPLACIAN_3X3, dtype=torch.float32, device=dev).view(1, 1, 3, 3)
        imm3 = torch.tensor(_IMMERKAER_3X3, dtype=torch.float32, device=dev).view(1, 1, 3, 3)
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                               dtype=torch.float32, device=dev).view(1, 1, 3, 3) / 8.0
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                               dtype=torch.float32, device=dev).view(1, 1, 3, 3) / 8.0
        p1 = torch.tensor(_PYR_1D, dtype=torch.float32, device=dev)
        pyr5 = torch.outer(p1, p1).view(1, 1, 5, 5)
        pyr5_3 = pyr5.expand(3, 1, 5, 5).contiguous()
        w_bgr = torch.tensor([0.114, 0.587, 0.299], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        rec709 = torch.tensor([0.0722, 0.7152, 0.2126], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        lab_m = torch.tensor(
            [[0.412453, 0.357580, 0.180423],
             [0.212671, 0.715160, 0.072169],
             [0.019334, 0.119193, 0.950227]],
            dtype=torch.float32, device=dev,
        )
        lab_m_inv = torch.tensor(
            [[3.2404542, -1.5371385, -0.4985314],
             [-0.9692660, 1.8760108, 0.0415560],
             [0.0556434, -0.2040259, 1.0572252]],
            dtype=torch.float32, device=dev,
        )
        lab_white = torch.tensor([0.950456, 1.0, 1.088754], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        res = {
            "lap3": lap3, "imm3": imm3,
            "sobel_x": sobel_x, "sobel_y": sobel_y,
            "pyr5": pyr5, "pyr5_3": pyr5_3,
            "w_bgr": w_bgr, "rec709": rec709,
            "lab_m": lab_m, "lab_m_inv": lab_m_inv, "lab_white": lab_white,
        }
        _STATIC_CACHE[device_str] = res
        return res


def _gaussian_blur_t(x: "torch.Tensor", sigma: float, ksize: int = 0) -> "torch.Tensor":
    """Separable 2D Gaussian blur on ``(1, C, H, W)`` CUDA float32 tensor."""
    if sigma <= 0.0 and ksize <= 0:
        return x
    sigma_q = round(float(sigma), 4)
    c = x.shape[1]
    kx, ky, pad = _cached_gauss(str(x.device), sigma_q, ksize)
    if c > 1:
        kx = kx.expand(c, 1, 1, -1)
        ky = ky.expand(c, 1, -1, 1)
    padded = _pad_reflect_2d(x, pad, pad)
    h_pass = F.conv2d(padded, kx, padding=0, groups=c)
    return F.conv2d(h_pass, ky, padding=0, groups=c)


def _detail_energy_t(gray: "torch.Tensor", where_flat: "torch.Tensor", kernels: dict) -> float:
    clean = _gaussian_blur_t(gray, 0.65, 3)
    lap = F.conv2d(_pad_reflect_2d(clean, 1, 1), kernels["lap3"])
    vals = lap.view(-1)[where_flat]
    return float(vals.var(unbiased=False).item())


def _noise_sigma_t(gray_bt601: "torch.Tensor", where_flat: "torch.Tensor", kernels: dict) -> Optional[float]:
    if int(where_flat.numel()) < 400:
        return None
    resp = F.conv2d(_pad_reflect_2d(gray_bt601, 1, 1), kernels["imm3"])
    vals = resp.view(-1)[where_flat]
    n = int(vals.numel())
    if n > _MAX_SAMPLES:
        vals = vals[::max(1, n // _MAX_SAMPLES)]
    med = torch.median(vals)
    mad = torch.median(torch.abs(vals - med))
    return float(1.4826 * mad.item() / 6.0)


@functools.lru_cache(maxsize=256)
def _noise_energy_cached(sigma_q: float, blur_q: float) -> float:
    impulse = np.zeros((25, 25), np.float32)
    impulse[12, 12] = 1.0
    if blur_q > 0.0:
        impulse = cv2.GaussianBlur(impulse, (0, 0), blur_q)
    k = cv2.Laplacian(cv2.GaussianBlur(impulse, (3, 3), 0.65), cv2.CV_32F)
    return float(sigma_q) ** 2 * float((k * k).sum())


def _solve_sigma_t(src_gray: "torch.Tensor", where_flat: "torch.Tensor",
                   target_energy: float, src_noise: float, kernels: dict) -> float:
    """Batch-solve Gaussian defocus sigma without per-iteration GPU->CPU sync stalls."""
    src_noise_q = round(float(src_noise), 4)
    # Check sigma=0 first (single scalar)
    if _detail_energy_t(src_gray, where_flat, kernels) - _noise_energy_cached(src_noise_q, 0.0) <= target_energy * 1.1:
        return 0.0

    # Two batched log-spaced sweeps (8 candidates each -> 64 effective steps in [0.2, 8.0])
    # execute all candidates per sweep in one grouped conv2d with a single .tolist() sync.
    lo, hi = 0.2, 8.0
    dev = src_gray.device
    _, _, h, w = src_gray.shape
    for _sweep in range(2):
        sigmas = np.geomspace(lo, hi, 8).tolist()
        max_r = min(max(1, int(math.ceil(max(sigmas) * 3.0))), max(1, min(h, w) - 1))
        ksize = 2 * max_r + 1
        idx = torch.arange(-max_r, max_r + 1, dtype=torch.float32, device=dev)
        weights = []
        for s in sigmas:
            k = torch.exp(-(idx * idx) / (2.0 * s * s))
            weights.append(k / k.sum())
        kx = torch.stack(weights).view(8, 1, 1, ksize)
        ky = torch.stack(weights).view(8, 1, ksize, 1)

        padded = _pad_reflect_2d(src_gray.expand(1, 8, h, w), max_r, max_r)
        blurred = F.conv2d(F.conv2d(padded, kx, groups=8), ky, groups=8)  # (1, 8, h, w)
        # Apply 3x3 Gaussian(0.65) + 3x3 Laplacian batched (8 groups)
        gkx, gky, gpad = _cached_gauss(str(dev), 0.65, 3)
        b_pad = _pad_reflect_2d(blurred, gpad, gpad)
        clean = F.conv2d(F.conv2d(b_pad, gkx.expand(8, 1, 1, -1), groups=8), gky.expand(8, 1, -1, 1), groups=8)
        lap = F.conv2d(_pad_reflect_2d(clean, 1, 1), kernels["lap3"].expand(8, 1, 3, 3), groups=8)
        vals = lap.view(8, -1)[:, where_flat]
        energies = vals.var(dim=1, unbiased=False).tolist()

        # Find bracket where signal(s) crosses target_energy cleanly
        signals = [e - _noise_energy_cached(src_noise_q, round(s, 4)) for e, s in zip(energies, sigmas)]
        lo_next, hi_next = sigmas[0], sigmas[-1]
        for j in range(len(sigmas) - 1):
            if signals[j] >= target_energy >= signals[j + 1]:
                lo_next, hi_next = sigmas[j], sigmas[j + 1]
                break
        else:
            if signals[-1] > target_energy:
                lo_next = hi_next = sigmas[-1]
            elif signals[0] <= target_energy:
                lo_next = hi_next = sigmas[0]
        lo, hi = lo_next, hi_next
    return (lo * hi) ** 0.5


def _match_defocus_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor",
                     src_where: "torch.Tensor", ref_where: "torch.Tensor",
                     strength: float, kernels: dict) -> "torch.Tensor":
    """GPU port of ``roop.motion_blur.match_defocus``."""
    if strength <= 0.0:
        return src_t
    src_count, ref_count = torch.stack((src_where.sum(), ref_where.sum())).tolist()
    if src_count < 32 or ref_count < 32:
        return src_t

    # Exact BT.601 luma for both gray (BGR2GRAY) and noise_sigma
    w_bgr = kernels["w_bgr"]
    src_gray = (src_t * w_bgr).sum(dim=1, keepdim=True)
    dst_gray = (tgt_t * w_bgr).sum(dim=1, keepdim=True)

    src_flat_all = src_where.view(-1).nonzero(as_tuple=False).view(-1)
    ref_flat_all = ref_where.view(-1).nonzero(as_tuple=False).view(-1)
    src_noise = _noise_sigma_t(src_gray, src_flat_all, kernels) or 0.0
    dst_noise = _noise_sigma_t(dst_gray, ref_flat_all, kernels) or 0.0
    dst_noise_q = round(float(dst_noise), 4)

    _, _, h, w = src_t.shape
    coords = src_where.nonzero(as_tuple=False).to(torch.float32)
    ys, xs = coords[:, 0], coords[:, 1]
    cy, cx, span_y, span_x = torch.stack((
        ys.mean(), xs.mean(), ys.max() - ys.min(), xs.max() - xs.min()
    )).tolist()
    half = 0.5 * max(float(span_y), float(span_x), 1.0)

    yy = torch.arange(h, dtype=torch.float32, device=src_t.device).view(h, 1) - cy
    xx = torch.arange(w, dtype=torch.float32, device=src_t.device).view(1, w) - cx
    radial = torch.clamp(torch.sqrt(yy * yy + xx * xx) / half, 0.0, 1.0)
    centre = radial < 0.5

    parts_s = (src_where & centre, src_where & (~centre))
    parts_r = (ref_where & centre, ref_where & (~centre))
    p_counts = torch.stack((
        parts_s[0].sum(), parts_r[0].sum(), parts_s[1].sum(), parts_r[1].sum()
    )).tolist()
    split_ok = all(c >= 200 for c in p_counts)
    if split_ok:
        sigmas = []
        for s_m, r_m in zip(parts_s, parts_r):
            sf = s_m.view(-1).nonzero(as_tuple=False).view(-1)
            rf = r_m.view(-1).nonzero(as_tuple=False).view(-1)
            e = max(_detail_energy_t(dst_gray, rf, kernels) - _noise_energy_cached(dst_noise_q, 0.0), 0.0)
            sigmas.append(_solve_sigma_t(src_gray, sf, e, src_noise, kernels))
    else:
        e = max(_detail_energy_t(dst_gray, ref_flat_all, kernels) - _noise_energy_cached(dst_noise_q, 0.0), 0.0)
        sig = _solve_sigma_t(src_gray, src_flat_all, e, src_noise, kernels)
        sigmas = [sig, sig]

    if max(sigmas) <= 0.0:
        return src_t
    b0 = _gaussian_blur_t(src_t, sigmas[0]) if sigmas[0] > 0.0 else src_t
    if abs(sigmas[0] - sigmas[1]) < 1e-6:
        softened = b0
    else:
        b1 = _gaussian_blur_t(src_t, sigmas[1]) if sigmas[1] > 0.0 else src_t
        mix = (radial * radial * (3.0 - 2.0 * radial)).view(1, 1, h, w)
        softened = b0 + (b1 - b0) * mix
    return src_t + (softened - src_t) * float(min(strength, 1.0))


def _limit_delta_t(image: "torch.Tensor", delta: "torch.Tensor") -> "torch.Tensor":
    headroom = torch.where(delta > 0.0, 255.0 - image, image)
    scale = torch.where(
        delta.abs() > 1e-6,
        headroom / torch.clamp(delta.abs(), min=1e-6),
        torch.ones_like(delta),
    )
    return image + delta * torch.clamp(scale.min(dim=1, keepdim=True).values, 0.0, 1.0)


def _bgr_to_ycrcb_t(bgr: "torch.Tensor") -> "torch.Tensor":
    b, g, r = bgr[:, 0:1], bgr[:, 1:2], bgr[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 0.5
    cb = (b - y) * 0.564 + 0.5
    return torch.cat((y, cr, cb), dim=1)


def _mad_per_channel(vals: "torch.Tensor") -> "torch.Tensor":
    med = torch.median(vals, dim=0).values
    mad = torch.median(torch.abs(vals - med), dim=0).values
    return 1.4826 * mad


def _grain_curve_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor",
                   skin_t: "torch.Tensor", ref_t: "torch.Tensor",
                   strength: float, seed: int) -> "torch.Tensor":
    """GPU port of ``compositor._grain(..., curve=True)``."""
    if strength <= 0.0:
        return src_t
    skin_n, ref_n = torch.stack((skin_t.sum(), ref_t.sum())).tolist()
    if skin_n < 32 or ref_n < 32:
        return src_t

    src_ycc = _bgr_to_ycrcb_t(src_t)
    dst_ycc = _bgr_to_ycrcb_t(tgt_t)
    res_src = (src_ycc - _gaussian_blur_t(src_ycc, 0.7, 3))[0].permute(1, 2, 0)  # (H,W,3)
    res_dst = (dst_ycc - _gaussian_blur_t(dst_ycc, 0.7, 3))[0].permute(1, 2, 0)
    lev_src = _gaussian_blur_t(src_ycc[:, 0:1], 2.0)[0, 0]
    lev_dst = _gaussian_blur_t(dst_ycc[:, 0:1], 2.0)[0, 0]

    edges = torch.quantile(lev_dst[ref_t], torch.linspace(0.0, 1.0, _CURVE_BINS + 1, device=src_t.device))

    def _curve(res: "torch.Tensor", lev: "torch.Tensor", where: "torch.Tensor") -> "torch.Tensor":
        vals = res[where]
        lv = lev[where]
        if vals.shape[0] > _MAX_SAMPLES:
            stride = max(1, vals.shape[0] // _MAX_SAMPLES)
            vals = vals[::stride]
            lv = lv[::stride]
        overall = _mad_per_channel(vals)
        # Sort once + searchsorted avoids per-bin boolean mask nonzero() CUDA syncs.
        order = torch.argsort(lv)
        lv_s = lv[order]
        vals_s = vals[order]
        starts = torch.searchsorted(lv_s, edges[:-1], right=False)
        ends = torch.searchsorted(lv_s, edges[1:], right=True)
        bounds = torch.stack((starts, ends), dim=1).tolist()
        rows = [
            _mad_per_channel(vals_s[s_i:e_i]) if (e_i - s_i) >= _CURVE_MIN else overall
            for s_i, e_i in bounds
        ]
        return torch.stack(rows, dim=0)

    src_curve = _curve(res_src, lev_src, skin_t)
    dst_curve = _curve(res_dst, lev_dst, ref_t)
    add = torch.clamp(torch.sqrt(torch.clamp(dst_curve * dst_curve - src_curve * src_curve, min=0.0)) * strength,
                      max=5.0)
    if not bool((add > 0.05).any().item()):
        return src_t

    centres = 0.5 * (edges[:-1] + edges[1:])
    flat_l = lev_src.reshape(-1)
    # Piecewise linear interpolation over 4 centres, clamped at ends (matches np.interp)
    idx = torch.searchsorted(centres, flat_l).clamp(1, _CURVE_BINS - 1)
    x0 = centres[idx - 1]
    x1 = centres[idx]
    t = torch.clamp((flat_l - x0) / torch.clamp(x1 - x0, min=1e-6), 0.0, 1.0).unsqueeze(1)
    y0 = add[idx - 1]
    y1 = add[idx]
    sigma_hw3 = (y0 + (y1 - y0) * t).view(lev_src.shape[0], lev_src.shape[1], 3).permute(2, 0, 1).unsqueeze(0)

    gen = torch.Generator(device=src_t.device)
    gen.manual_seed(int(seed) & 0xFFFFFFFF)
    noise = torch.randn(src_t.shape, dtype=torch.float32, device=src_t.device, generator=gen) * sigma_hw3
    noise = noise / _GRAIN_IMPULSE_GAIN

    ny, ncr, ncb = noise[:, 0:1], noise[:, 1:2], noise[:, 2:3]
    delta = torch.cat((ny + 1.773 * ncb, ny - 0.714 * ncr - 0.344 * ncb, ny + 1.403 * ncr), dim=1)
    return _limit_delta_t(src_t, delta)


def _shift_grid(h: int, w: int, dx: float, dy: float, device: "torch.Tensor") -> "torch.Tensor":
    """Return sampling grid aligning cv2.warpAffine shift (+dx, +dy) in [-1, 1] align_corners=False coords."""
    xs = (torch.arange(w, dtype=torch.float32, device=device) + 0.5 - dx) * (2.0 / w) - 1.0
    ys = (torch.arange(h, dtype=torch.float32, device=device) + 0.5 - dy) * (2.0 / h) - 1.0
    gy = ys.view(h, 1).expand(h, w)
    gx = xs.view(1, w).expand(h, w)
    return torch.stack((gx, gy), dim=-1).unsqueeze(0)


def _chromatic_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor",
                 ref_t: "torch.Tensor", kernels: dict) -> "torch.Tensor":
    """GPU port of ``grain_match.lateral_shift`` + ``compositor._chromatic``."""
    coords = ref_t.nonzero(as_tuple=False)
    if coords.shape[0] < 400:
        return src_t
    y0, y1_m, x0, x1_m = torch.stack((
        coords[:, 0].min(), coords[:, 0].max(), coords[:, 1].min(), coords[:, 1].max()
    )).tolist()
    y1, x1 = int(y1_m) + 1, int(x1_m) + 1
    y0, x0 = int(y0), int(x0)
    rh, rw = y1 - y0, x1 - x0
    if min(rh, rw) < 16:
        return src_t

    roi = tgt_t[:, :, y0:y1, x0:x1]
    means = roi.mean(dim=(2, 3), keepdim=True)
    stds = torch.clamp(roi.std(dim=(2, 3), unbiased=False, keepdim=True), min=1e-3)
    planes = (roi - means) / stds
    g = planes[:, 1:2]
    gp = _pad_reflect_2d(g, 1, 1)
    gx = F.conv2d(gp, kernels["sobel_x"])[:, :, 4:-4, 4:-4]
    gy = F.conv2d(gp, kernels["sobel_y"])[:, :, 4:-4, 4:-4]

    a00, a01, a11 = torch.stack((
        (gx * gx).sum(dtype=torch.float64),
        (gx * gy).sum(dtype=torch.float64),
        (gy * gy).sum(dtype=torch.float64),
    )).tolist()
    trace = a00 + a11
    det = a00 * a11 - a01 * a01
    disc = math.sqrt(max(0.0, trace * trace - 4.0 * det))
    min_eig = 0.5 * (trace - disc)
    n_core = gx.numel()
    if min_eig < 1e-3 * n_core or abs(det) < 1e-12:
        return src_t
    inv00, inv01, inv11 = a11 / det, -a01 / det, a00 / det

    g_core = g[:, :, 4:-4, 4:-4]
    out = None
    _, _, h, w = src_t.shape
    ys_g = (torch.arange(rh, dtype=torch.float32, device=src_t.device) + 0.5) * (2.0 / rh) - 1.0
    xs_g = (torch.arange(rw, dtype=torch.float32, device=src_t.device) + 0.5) * (2.0 / rw) - 1.0
    base_gy = ys_g.view(rh, 1).expand(rh, rw)
    base_gx = xs_g.view(1, rw).expand(rh, rw)
    sx_scale = 2.0 / rw
    sy_scale = 2.0 / rh

    planes_02 = planes[0, (0, 2)].unsqueeze(1)
    g_core_2 = g_core.expand(2, 1, -1, -1)
    gx_2 = gx.expand(2, 1, -1, -1)
    gy_2 = gy.expand(2, 1, -1, -1)
    dx_t = torch.zeros(2, dtype=torch.float64, device=src_t.device)
    dy_t = torch.zeros(2, dtype=torch.float64, device=src_t.device)
    for _ in range(3):
        grid = torch.stack((
            base_gx.unsqueeze(0) + dx_t.float().view(2, 1, 1) * sx_scale,
            base_gy.unsqueeze(0) + dy_t.float().view(2, 1, 1) * sy_scale,
        ), dim=-1)
        back = F.grid_sample(planes_02, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        diff = back[:, :, 4:-4, 4:-4] - g_core_2
        bx_t = (gx_2 * diff).sum(dim=(1, 2, 3), dtype=torch.float64)
        by_t = (gy_2 * diff).sum(dim=(1, 2, 3), dtype=torch.float64)
        dx_t = dx_t - (inv00 * bx_t + inv01 * by_t)
        dy_t = dy_t - (inv01 * bx_t + inv11 * by_t)
    for c, (dx, dy) in zip((0, 2), torch.stack((dx_t, dy_t), dim=1).tolist()):
        if abs(dx) < 4.0 and abs(dy) < 4.0 and 0.1 <= math.hypot(dx, dy) <= 3.0:
            if out is None:
                out = src_t.clone()
            full_grid = _shift_grid(h, w, dx, dy, src_t.device)
            out[:, c:c + 1] = F.grid_sample(out[:, c:c + 1], full_grid, mode="bilinear",
                                            padding_mode="reflection", align_corners=False)
    return src_t if out is None else out


def _pyr_down(x: "torch.Tensor", kernel: "torch.Tensor", groups: int) -> "torch.Tensor":
    return F.conv2d(_pad_reflect_2d(x, 2, 2), kernel, stride=2, groups=groups)


def _pyr_up(x: "torch.Tensor", target_hw: Tuple[int, int], kernel: "torch.Tensor", groups: int) -> "torch.Tensor":
    th, tw = target_hw
    h, w = x.shape[-2], x.shape[-1]
    up = torch.zeros((x.shape[0], x.shape[1], h * 2, w * 2), dtype=x.dtype, device=x.device)
    up[:, :, ::2, ::2] = x * 4.0
    if up.shape[-2] != th or up.shape[-1] != tw:
        up = up[:, :, :th, :tw]
        if up.shape[-2] < th or up.shape[-1] < tw:
            up = F.pad(up, (0, max(0, tw - up.shape[-1]), 0, max(0, th - up.shape[-2])), mode="replicate")
    return F.conv2d(_pad_reflect_2d(up, 2, 2), kernel, groups=groups)


def _laplacian_blend_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor", alpha_t: "torch.Tensor",
                       levels: int, kernels: dict) -> "torch.Tensor":
    """GPU port of ``roop.compositor.laplacian_blend``."""
    s = (torch.clamp(torch.nan_to_num(src_t, nan=0.0), 0.0, 255.0) * (1.0 / 255.0))
    t = (torch.clamp(torch.nan_to_num(tgt_t, nan=0.0), 0.0, 255.0) * (1.0 / 255.0))
    s = s * s
    t = t * t
    a = alpha_t
    delta = s - t
    matte = a
    k3, k1 = kernels["pyr5_3"], kernels["pyr5"]
    bands = []
    for _ in range(levels - 1):
        if min(matte.shape[-2], matte.shape[-1]) < 3:
            break
        down = _pyr_down(delta, k3, 3)
        up = _pyr_up(down, (matte.shape[-2], matte.shape[-1]), k3, 3)
        bands.append((delta - up) * matte)
        delta = down
        matte = _pyr_down(matte, k1, 1)
    mixed = delta * matte
    for band in reversed(bands):
        mixed = _pyr_up(mixed, (band.shape[-2], band.shape[-1]), k3, 3) + band
    soft = (s - t) * a
    mixed = t + soft + (mixed - soft) * (4.0 * a * (1.0 - a))
    mixed = torch.clamp(mixed, torch.minimum(s, t), torch.maximum(s, t))
    out = torch.round(torch.sqrt(torch.clamp(mixed, min=0.0)) * 255.0).clamp(0.0, 255.0).to(torch.uint8)
    tgt_u8 = torch.round(torch.clamp(torch.nan_to_num(tgt_t, nan=0.0), 0.0, 255.0)).to(torch.uint8)
    out = torch.where(alpha_t <= 0.0, tgt_u8, out)
    return out[0].permute(1, 2, 0).contiguous()


def _linear_blend_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor", alpha_t: "torch.Tensor") -> "torch.Tensor":
    s = (torch.clamp(torch.nan_to_num(src_t, nan=0.0), 0.0, 255.0) * (1.0 / 255.0))
    t = (torch.clamp(torch.nan_to_num(tgt_t, nan=0.0), 0.0, 255.0) * (1.0 / 255.0))
    mixed = alpha_t * (s * s) + (1.0 - alpha_t) * (t * t)
    out = torch.round(torch.sqrt(torch.clamp(mixed, min=0.0)) * 255.0).clamp(0.0, 255.0).to(torch.uint8)
    tgt_u8 = torch.round(torch.clamp(torch.nan_to_num(tgt_t, nan=0.0), 0.0, 255.0)).to(torch.uint8)
    out = torch.where(alpha_t <= 0.0, tgt_u8, out)
    return out[0].permute(1, 2, 0).contiguous()


def _acuity_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor",
              skin_t: "torch.Tensor", strength: float, kernels: dict) -> "torch.Tensor":
    """GPU port of ``compositor._acuity`` for ``lens=False``."""
    if strength <= 0.0 or int(skin_t.sum().item()) < 32:
        return src_t
    w_bgr = torch.tensor([0.114, 0.587, 0.299], dtype=torch.float32, device=src_t.device).view(1, 3, 1, 1)
    src_g = (src_t * w_bgr).sum(dim=1, keepdim=True)
    dst_g = (tgt_t * w_bgr).sum(dim=1, keepdim=True)
    sf = skin_t.view(-1).nonzero(as_tuple=False).view(-1)
    e_src = _detail_energy_t(src_g, sf, kernels)
    e_dst = _detail_energy_t(dst_g, sf, kernels)
    ratio = (e_dst + 0.25) / (e_src + 0.25)
    if ratio >= 0.9:
        return src_t
    sigma = min(1.6, 0.45 + 0.9 * (1.0 - math.sqrt(ratio)))
    softened = _gaussian_blur_t(src_t, sigma)
    gp = _pad_reflect_2d(dst_g, 1, 1)
    gx = F.conv2d(gp, kernels["sobel_x"] * 8.0)[0, 0][skin_t]
    gy = F.conv2d(gp, kernels["sobel_y"] * 8.0)[0, 0][skin_t]
    m00 = float((gx * gx).sum().item())
    m01 = float((gx * gy).sum().item())
    m11 = float((gy * gy).sum().item())
    eig_vals, eig_vecs = np.linalg.eigh(np.array([[m00, m01], [m01, m11]], np.float64))
    if eig_vals[1] > 6.0 * (eig_vals[0] + 1.0):
        dx = int(round(float(eig_vecs[0, 0])))
        dy = int(round(float(eig_vecs[1, 0])))
        ker = np.zeros((3, 3), np.float32)
        ker[1, 1] = 0.5
        ker[1 + dy, 1 + dx] = ker[1 - dy, 1 - dx] = 0.25
        kt = torch.from_numpy(ker).to(src_t.device).view(1, 1, 3, 3).expand(3, 1, 3, 3)
        softened = F.conv2d(_pad_reflect_2d(softened, 1, 1), kt, groups=3)
    return src_t * (1.0 - strength) + softened * strength


def _grain_flat_t(src_t: "torch.Tensor", tgt_t: "torch.Tensor",
                  skin_t: "torch.Tensor", ref_t: "torch.Tensor",
                  strength: float, seed: int) -> "torch.Tensor":
    """GPU port of ``compositor._grain(..., curve=False)``."""
    if strength <= 0.0 or int(skin_t.sum().item()) < 32:
        return src_t
    src_ycc = _bgr_to_ycrcb_t(src_t)
    dst_ycc = _bgr_to_ycrcb_t(tgt_t)
    res_src = (src_ycc - _gaussian_blur_t(src_ycc, 0.7, 3))[0].permute(1, 2, 0)
    res_dst = (dst_ycc - _gaussian_blur_t(dst_ycc, 0.7, 3))[0].permute(1, 2, 0)
    s_sig = _mad_per_channel(res_src[skin_t])
    d_sig = _mad_per_channel(res_dst[ref_t] if int(ref_t.sum().item()) >= 32 else res_dst[skin_t])
    sigma = torch.clamp(torch.sqrt(torch.clamp(d_sig * d_sig - s_sig * s_sig, min=0.0)) * strength, max=5.0)
    if not bool((sigma > 0.05).any().item()):
        return src_t
    gen = torch.Generator(device=src_t.device)
    gen.manual_seed(int(seed) & 0xFFFFFFFF)
    noise = torch.randn(src_t.shape, dtype=torch.float32, device=src_t.device, generator=gen) * sigma.view(1, 3, 1, 1)
    g = np.array([math.exp(-0.5 / (0.7 * 0.7)), 1.0, math.exp(-0.5 / (0.7 * 0.7))], dtype=np.float32)
    g /= g.sum()
    imp = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    noise = noise / float(np.linalg.norm(np.outer(imp, imp) - np.outer(g, g)))
    ny, ncr, ncb = noise[:, 0:1], noise[:, 1:2], noise[:, 2:3]
    delta = torch.cat((ny + 1.773 * ncb, ny - 0.714 * ncr - 0.344 * ncb, ny + 1.403 * ncr), dim=1)
    return _limit_delta_t(src_t, delta)


def _affine_grid_t(inv_m: np.ndarray, dst_h: int, dst_w: int, src_h: int, src_w: int,
                   dev: "torch.device") -> "torch.Tensor":
    """Normalized ``F.grid_sample`` grid equivalent to ``cv2.warpAffine(src, M, (dst_w, dst_h))``."""
    m00, m01, m02 = float(inv_m[0, 0]), float(inv_m[0, 1]), float(inv_m[0, 2])
    m10, m11, m12 = float(inv_m[1, 0]), float(inv_m[1, 1]), float(inv_m[1, 2])
    xs = torch.arange(dst_w, dtype=torch.float32, device=dev).view(1, dst_w)
    ys = torch.arange(dst_h, dtype=torch.float32, device=dev).view(dst_h, 1)
    sx = m00 * xs + m01 * ys + m02
    sy = m10 * xs + m11 * ys + m12
    gx = (sx + 0.5) * (2.0 / src_w) - 1.0
    gy = (sy + 0.5) * (2.0 / src_h) - 1.0
    return torch.stack((gx, gy), dim=-1).unsqueeze(0)


def _erode5_t(mask: "torch.Tensor") -> "torch.Tensor":
    """Bit-exact GPU equivalent of ``cv2.erode(mask, np.ones((5, 5), np.uint8))``."""
    x = mask.float().view(1, 1, mask.shape[0], mask.shape[1])
    padded = F.pad(-x, (2, 2, 2, 2), mode="constant", value=-1.0)
    return (-F.max_pool2d(padded, kernel_size=5, stride=1, padding=0))[0, 0] > 0.5


def _camera_and_blend_tensors(
    src_t: "torch.Tensor",
    plt_t: "torch.Tensor",
    tgt_t: "torch.Tensor",
    alpha_t: "torch.Tensor",
    skin_t: "torch.Tensor",
    ref_t: "torch.Tensor",
    *,
    acuity: float,
    grain: float,
    seed: int,
    lens: bool,
    mode: str,
    levels: int,
) -> "torch.Tensor":
    kernels = _static_kernels(str(src_t.device))
    if lens:
        matched = _match_defocus_t(src_t, plt_t, skin_t, ref_t, float(acuity), kernels)
        matched = _grain_curve_t(matched, plt_t, skin_t, ref_t, float(grain), int(seed))
        matched = _chromatic_t(matched, plt_t, ref_t, kernels)
    else:
        matched = _acuity_t(src_t, plt_t, skin_t, float(acuity), kernels)
        matched = _grain_flat_t(matched, plt_t, skin_t, ref_t, float(grain), int(seed))

    if mode == "multiband":
        return _laplacian_blend_t(matched, tgt_t, alpha_t, int(levels), kernels)
    return _linear_blend_t(matched, tgt_t, alpha_t)


def warp_camera_and_blend_gpu(
    wb_src: np.ndarray,
    roi_im: np.ndarray,
    paste_cubic: bool,
    round_paste: bool,
    crop_skin: np.ndarray,
    crop_neck: np.ndarray,
    crop_roi: np.ndarray,
    plate_roi: np.ndarray,
    roi_target: np.ndarray,
    roi_matte: np.ndarray,
    *,
    acuity: float,
    grain: float,
    seed: int,
    lens: bool,
    mode: str,
    levels: int = 4,
) -> Optional[np.ndarray]:
    """Warp aligned face + masks, run ``camera_match`` and ``laplacian_blend``/``linear_blend`` in one GPU pass."""
    if not is_enabled():
        return None
    h, w = roi_target.shape[:2]
    if min(h, w) < _MIN_GPU_SIDE:
        return None

    dev = _device()
    inv_im = cv2.invertAffineTransform(np.asarray(roi_im, dtype=np.float64))
    inv_crop = cv2.invertAffineTransform(np.asarray(crop_roi, dtype=np.float64))

    with torch.no_grad():
        def _to_t(arr: np.ndarray) -> "torch.Tensor":
            a = np.ascontiguousarray(arr)
            t = torch.from_numpy(a).to(dev, non_blocking=True)
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
            return t.permute(2, 0, 1).unsqueeze(0)

        m2d = roi_matte[:, :, 0] if roi_matte.ndim == 3 else roi_matte
        if m2d.shape[:2] != (h, w):
            m2d = cv2.resize(np.asarray(m2d, dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        alpha_t = torch.from_numpy(np.ascontiguousarray(m2d, dtype=np.float32)).to(dev, non_blocking=True)
        alpha_t = torch.clamp(torch.nan_to_num(alpha_t, nan=0.0), 0.0, 1.0).view(1, 1, h, w)
        if not bool(alpha_t.any().item()):
            return np.asarray(roi_target, dtype=np.uint8).copy()

        wb_t = _to_t(wb_src)
        paste_grid = _affine_grid_t(inv_im, h, w, wb_src.shape[0], wb_src.shape[1], dev)
        src_t = F.grid_sample(
            wb_t, paste_grid,
            mode="bicubic" if paste_cubic else "bilinear",
            padding_mode="border", align_corners=False,
        )
        src_t = torch.clamp(src_t, 0.0, 255.0)
        if round_paste:
            src_t = torch.round(src_t)

        samp_np = np.stack((crop_skin, crop_neck), axis=0).astype(np.float32)
        samp_t = torch.from_numpy(np.ascontiguousarray(samp_np)).to(dev, non_blocking=True).unsqueeze(0)
        samp_grid = _affine_grid_t(inv_crop, h, w, crop_skin.shape[0], crop_skin.shape[1], dev)
        roi_samp = F.grid_sample(samp_t, samp_grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        skin_raw = (roi_samp[0, 0] >= 0.999) & (alpha_t[0, 0] > 0.8)
        neck_raw = (roi_samp[0, 1] >= 0.999)
        skin_t = _erode5_t(skin_raw)
        ref_t = _erode5_t(skin_raw | neck_raw)

        plt_t = _to_t(plate_roi)
        tgt_t = _to_t(roi_target)
        blended_t = _camera_and_blend_tensors(
            src_t, plt_t, tgt_t, alpha_t, skin_t, ref_t,
            acuity=acuity, grain=grain, seed=seed, lens=lens, mode=mode, levels=levels,
        )
        return blended_t.cpu().numpy()


def camera_and_blend_gpu(
    roi_paste: np.ndarray,
    plate_roi: np.ndarray,
    roi_target: np.ndarray,
    roi_matte: np.ndarray,
    skin_mask: np.ndarray,
    neck_mask: np.ndarray,
    *,
    acuity: float,
    grain: float,
    seed: int,
    lens: bool,
    mode: str,
    levels: int = 4,
) -> Optional[np.ndarray]:
    """Run ``camera_match`` + final ``laplacian_blend``/``linear_blend`` on CUDA GPU.

    Returns a contiguous uint8 BGR array, or ``None`` if the caller should run
    the CPU fallback (CUDA unavailable/disabled, tiny ROI, or non-standard mode).
    """
    if not is_enabled():
        return None
    h, w = roi_paste.shape[:2]
    if min(h, w) < _MIN_GPU_SIDE:
        return None

    dev = _device()
    k5 = np.ones((5, 5), np.uint8)
    safe_np = cv2.erode(skin_mask.astype(np.uint8), k5).astype(bool)
    ref_np = cv2.erode((skin_mask | neck_mask).astype(np.uint8), k5).astype(bool)

    with torch.no_grad():
        def _to_t(arr: np.ndarray) -> "torch.Tensor":
            a = np.ascontiguousarray(arr)
            t = torch.from_numpy(a).to(dev, non_blocking=True)
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
            return t.permute(2, 0, 1).unsqueeze(0)

        m2d = roi_matte[:, :, 0] if roi_matte.ndim == 3 else roi_matte
        if m2d.shape[:2] != (h, w):
            m2d = cv2.resize(np.asarray(m2d, dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        alpha_t = torch.from_numpy(np.ascontiguousarray(m2d, dtype=np.float32)).to(dev, non_blocking=True)
        alpha_t = torch.clamp(torch.nan_to_num(alpha_t, nan=0.0), 0.0, 1.0).view(1, 1, h, w)
        if not bool(alpha_t.any().item()):
            return np.asarray(roi_target, dtype=np.uint8).copy()

        src_t = _to_t(roi_paste)
        plt_t = _to_t(plate_roi)
        tgt_t = _to_t(roi_target)
        skin_t = torch.from_numpy(safe_np).to(dev, non_blocking=True)
        ref_t = torch.from_numpy(ref_np).to(dev, non_blocking=True)

        blended_t = _camera_and_blend_tensors(
            src_t, plt_t, tgt_t, alpha_t, skin_t, ref_t,
            acuity=acuity, grain=grain, seed=seed, lens=lens, mode=mode, levels=levels,
        )
        return blended_t.cpu().numpy()


def _bgr01_to_lab_t(bgr: "torch.Tensor", kernels: Optional[dict] = None) -> "torch.Tensor":
    """Convert ``(1, 3, H, W)`` float32 BGR in ``[0, 1]`` to CIE L*a*b* matching OpenCV ``COLOR_BGR2Lab``."""
    k = kernels if kernels is not None else _static_kernels(str(bgr.device))
    rgb = torch.clamp(bgr[:, (2, 1, 0)], 0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb * (1.0 / 12.92), torch.pow((rgb + 0.055) * (1.0 / 1.055), 2.4))
    xyz = torch.einsum("ij,bjhw->bihw", k["lab_m"], lin) / k["lab_white"]
    thresh = (6.0 / 29.0) ** 3
    slope = 1.0 / (3.0 * (6.0 / 29.0) ** 2)
    f = torch.where(xyz > thresh, torch.pow(torch.clamp(xyz, min=1e-9), 1.0 / 3.0), xyz * slope + (4.0 / 29.0))
    fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return torch.cat((L, a, b), dim=1)


def _lab_to_bgr01_t(lab: "torch.Tensor", kernels: Optional[dict] = None) -> "torch.Tensor":
    """Convert ``(1, 3, H, W)`` float32 CIE L*a*b* back to BGR in ``[0, 1]``."""
    k = kernels if kernels is not None else _static_kernels(str(lab.device))
    L, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    fy = (L + 16.0) * (1.0 / 116.0)
    fx = fy + a * (1.0 / 500.0)
    fz = fy - b * (1.0 / 200.0)
    f = torch.cat((fx, fy, fz), dim=1)
    delta = 6.0 / 29.0
    scale = 3.0 * delta * delta
    xyz = torch.where(f > delta, f * f * f, (f - 4.0 / 29.0) * scale)
    xyz = xyz * k["lab_white"]
    rgb = torch.einsum("ij,bjhw->bihw", k["lab_m_inv"], xyz)
    rgb = torch.clamp(rgb, 0.0, 1.0)
    srgb = torch.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * torch.pow(torch.clamp(rgb, min=1e-9), 1.0 / 2.4) - 0.055)
    return torch.clamp(srgb[:, (2, 1, 0)], 0.0, 1.0)


def _prepare_undertone_masks(alpha: np.ndarray, labels: np.ndarray):
    from roop.mask_engine import SIZE, fit_mask

    a = fit_mask(alpha)
    inner = (a > 0.5).astype(np.uint8)
    reach = 0.12 * SIZE
    outside = cv2.distanceTransform(1 - inner, cv2.DIST_L2, 3)
    inside = cv2.distanceTransform(inner, cv2.DIST_L2, 3)
    ring = np.isin(labels, (1, 7, 8, 14)) & (a < 0.05) & (outside < reach)
    band = (labels == 1) & (a > 0.9) & (inside < reach)
    if np.count_nonzero(ring) < 64 or np.count_nonzero(band) < 64:
        return None
    return a, inside, ring.astype(np.float32), band.astype(np.float32), SIZE


def _undertone_continuity_t(
    f_full: "torch.Tensor",
    p_full: "torch.Tensor",
    masks: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
    kernels: dict,
) -> "torch.Tensor":
    a, inside, ring_f, band_f, size = masks
    dev = f_full.device
    sigma = 0.06 * size
    out_hw = f_full.shape[-2:]
    f_t = F.interpolate(f_full, size=(size, size), mode="area") if out_hw != (size, size) else f_full
    p_t = F.interpolate(p_full, size=(size, size), mode="area") if p_full.shape[-2:] != (size, size) else p_full
    stacked = torch.from_numpy(np.ascontiguousarray(np.stack((a, inside, ring_f, band_f), axis=0))).to(dev, non_blocking=True).unsqueeze(0)
    a_t, in_t, ring_t, band_t = stacked[:, 0:1], stacked[:, 1:2], stacked[:, 2:3], stacked[:, 3:4]

    lab_f = _bgr01_to_lab_t(f_t * (1.0 / 255.0), kernels)
    lab_p = _bgr01_to_lab_t(p_t * (1.0 / 255.0), kernels)

    blurred = _gaussian_blur_t(
        torch.cat((ring_t, lab_p * ring_t, band_t, lab_f * band_t), dim=1),
        sigma,
    )
    w_ring = blurred[:, 0:1]
    target = blurred[:, 1:4] / torch.clamp(w_ring, min=1e-6)
    w_band = blurred[:, 4:5]
    own = blurred[:, 5:8] / torch.clamp(w_band, min=1e-6)

    confidence = torch.clamp(torch.minimum(w_ring, w_band) / 0.05, 0.0, 1.0)
    fade = torch.exp(-torch.pow(in_t / (0.08 * size), 2))
    delta = torch.clamp(target - own, -8.0, 8.0) * (a_t * confidence * fade)
    delta[:, 0:1].zero_()

    shifted = _lab_to_bgr01_t(lab_f + delta, kernels) * 255.0
    diff_s = shifted - f_t
    if diff_s.shape[-2:] != out_hw:
        diff_s = F.interpolate(diff_s, size=out_hw, mode="bilinear", align_corners=False)
    return torch.clamp(f_full + diff_s, 0.0, 255.0)


def undertone_continuity_gpu(
    face: np.ndarray,
    plate: np.ndarray,
    alpha: np.ndarray,
    labels: np.ndarray,
) -> Optional[np.ndarray]:
    """GPU port of ``roop.light_harmonizer.undertone_continuity``."""
    if not is_enabled() or labels is None:
        return None
    masks = _prepare_undertone_masks(alpha, labels)
    if masks is None:
        return np.asarray(face, np.float32)

    dev = _device()
    kernels = _static_kernels(str(dev))
    with torch.no_grad():
        f_full = torch.from_numpy(np.ascontiguousarray(face, dtype=np.float32)).to(dev, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
        p_full = torch.from_numpy(np.ascontiguousarray(plate, dtype=np.float32)).to(dev, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
        out = _undertone_continuity_t(f_full, p_full, masks, kernels)
        return out[0].permute(1, 2, 0).contiguous().cpu().numpy()


def _box_filter_t(x: "torch.Tensor", radius: int) -> "torch.Tensor":
    """Reflect-padded normalized 2D box filter matching ``cv2.boxFilter(..., BORDER_REFLECT)``."""
    r = int(radius)
    if r <= 0:
        return x
    k = 2 * r + 1
    return F.avg_pool2d(_pad_reflect_2d(x, r, r), kernel_size=k, stride=1, padding=0)


def _guided_filter_t(image: "torch.Tensor", radius: int, eps: float,
                     guide: Optional["torch.Tensor"] = None) -> "torch.Tensor":
    G = image if guide is None else guide
    mean_G = _box_filter_t(G, radius)
    corr_G = _box_filter_t(G * G, radius)
    var_G = torch.clamp(corr_G - mean_G * mean_G, min=0.0)
    if guide is None:
        mean_I, cov = mean_G, var_G
    else:
        mean_I = _box_filter_t(image, radius)
        cov = _box_filter_t(G * image, radius) - mean_G * mean_I
    a = cov / (var_G + float(eps) + 1e-6)
    b = mean_I - a * mean_G
    return _box_filter_t(a, radius) * G + _box_filter_t(b, radius)


def _view_to_linear_t(code: "torch.Tensor", headroom: float) -> "torch.Tensor":
    lin = torch.pow(torch.clamp(code * (1.0 / 255.0), 0.0, 1.0), 2.4)
    if headroom > 1.0:
        knee = 0.6
        L = (headroom - knee) / (1.0 - knee)
        t = (lin - knee) / (1.0 - knee)
        one_m = 1.0 - t
        u = 2.0 * t / torch.clamp(one_m + torch.sqrt(torch.clamp(one_m * one_m + 4.0 * torch.clamp(t, min=0.0) / (L * L), min=1e-12)), min=1e-12)
        lin = torch.where(lin <= knee, lin, knee + (1.0 - knee) * u)
    return lin


def _linear_to_view_t(lin: "torch.Tensor", headroom: float) -> "torch.Tensor":
    x = torch.clamp(lin, min=0.0)
    if headroom > 1.0:
        knee = 0.6
        L = (headroom - knee) / (1.0 - knee)
        u = torch.clamp(torch.clamp(x - knee, min=0.0) / (1.0 - knee), max=L)
        f = u * (1.0 + u / (L * L)) / (1.0 + u)
        x = torch.where(x <= knee, x, knee + (1.0 - knee) * f)
    else:
        x = torch.clamp(x, max=1.0)
    return torch.pow(x, 1.0 / 2.4) * 255.0


def _shading_ratio_t(face: "torch.Tensor", plate: "torch.Tensor", sample: "torch.Tensor",
                     weight: "torch.Tensor", kernels: Optional[dict] = None,
                     knee: float = 0.9, peak: float = 1.0) -> "torch.Tensor":
    if int(sample.sum().item()) < 64:
        return face
    k = kernels if kernels is not None else _static_kernels(str(face.device))
    _, _, h, w = face.shape
    specular = torch.clamp(face - knee, min=0.0)
    diffuse = face - specular
    scale = min(1.0, 256.0 / max(h, w))
    gh, gw = max(1, round(h * scale)), max(1, round(w * scale))
    small = (lambda x: F.interpolate(x, size=(gh, gw), mode="area")) if scale < 1.0 else (lambda x: x)
    keep = small(sample.float().view(1, 1, h, w)) > 0.5
    radius = max(2, int(round(0.10 * min(gh, gw))))
    rec709 = k["rec709"]

    y_p = small((plate * rec709).sum(dim=1, keepdim=True))
    y_f = small((face * rec709).sum(dim=1, keepdim=True))
    own_p = keep & (small((plate.max(dim=1, keepdim=True).values <= knee).float()) > 0.99)
    own_f = keep & (small((face.max(dim=1, keepdim=True).values <= knee).float()) > 0.99)
    own_p_n, own_f_n = torch.stack((own_p.sum(), own_f.sum())).tolist()
    if own_p_n < 16:
        own_p = keep
    if own_f_n < 16:
        own_f = keep
    ow_p = own_p.float()
    ow_f = own_f.float()

    sig = 3.0 * radius
    stack = torch.cat((y_p * ow_p, ow_p, y_f * ow_f, ow_f), dim=1)
    if sig >= 16.0 and min(gh, gw) >= 128:
        sh, sw = max(8, gh // 4), max(8, gw // 4)
        blurred = F.interpolate(
            _gaussian_blur_t(F.interpolate(stack, size=(sh, sw), mode="area"), sig * (sh / gh)),
            size=(gh, gw), mode="bilinear", align_corners=False,
        )
    else:
        blurred = _gaussian_blur_t(stack, sig)
    low_p, norm_p = blurred[:, 0:1], torch.clamp(blurred[:, 1:2], min=1e-6)
    low_f, norm_f = blurred[:, 2:3], torch.clamp(blurred[:, 3:4], min=1e-6)
    log_p = torch.log(torch.clamp(torch.where(own_p, y_p, low_p / norm_p), min=1e-4))
    log_f = torch.log(torch.clamp(torch.where(own_f, y_f, low_f / norm_f), min=1e-4))

    base_p = _guided_filter_t(log_p, radius, eps=0.01)
    base_f = _guided_filter_t(log_f, radius, eps=0.01, guide=log_p)
    log_ratio = torch.clamp(base_p - base_f, math.log(1.0 / 8.0), math.log(1.1))
    if scale < 1.0:
        log_ratio = F.interpolate(log_ratio, size=(h, w), mode="bilinear", align_corners=False)
    ratio = torch.exp(log_ratio * weight.view(1, 1, h, w))
    out = diffuse * ratio + specular
    if bool(((ratio.max() > 1.0) & (out.max(dim=1, keepdim=True).values > peak).any()).item()):
        over = out.max(dim=1, keepdim=True).values > peak
        delta = out - face
        room = torch.where(delta > 0.0, torch.clamp(peak - face, min=0.0), torch.full_like(delta, float("inf")))
        lim = torch.clamp((room / torch.clamp(delta, min=1e-12)).min(dim=1, keepdim=True).values, max=1.0)
        out = torch.where(over, face + delta * lim, out)
    return out


def _quotient_detail_t(face_lin: "torch.Tensor", plate_lin: "torch.Tensor",
                       regions: "torch.Tensor", strength: float,
                       kernels: Optional[dict] = None) -> "torch.Tensor":
    _, _, h, w = face_lin.shape
    if strength <= 0.0 or not bool((regions > 1e-3).any().item()):
        return face_lin
    k = kernels if kernels is not None else _static_kernels(str(face_lin.device))
    radius = max(2, int(round(0.025 * w)))
    pore = max(0.7, 0.004 * w)
    rec709 = k["rec709"]

    def band(lin: "torch.Tensor") -> "torch.Tensor":
        y = torch.log(torch.clamp((lin * rec709).sum(dim=1, keepdim=True), min=1e-3))
        return _gaussian_blur_t(y - _guided_filter_t(y, radius, eps=0.002), pore)

    plate_band = band(plate_lin)
    qh, qw = max(1, h // 4), max(1, w // 4)
    e_small = _gaussian_blur_t(F.interpolate(plate_band * plate_band, size=(qh, qw), mode="area"), 0.0075 * w)
    energy = F.interpolate(e_small, size=(h, w), mode="bilinear", align_corners=False)
    t = torch.clamp((energy - 0.0008) / (0.004 - 0.0008), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    delta = torch.clamp((plate_band - band(face_lin)) * gate * regions.view(1, 1, h, w) * float(strength), -0.4, 0.4)
    return face_lin * torch.exp(delta)


def _transfer_catchlights_t(face_lin: "torch.Tensor", plate_lin: "torch.Tensor",
                            weight: "torch.Tensor", kernels: Optional[dict] = None) -> "torch.Tensor":
    if not bool((weight > 1e-3).any().item()):
        return face_lin
    k = kernels if kernels is not None else _static_kernels(str(face_lin.device))
    _, _, h, w = face_lin.shape
    sigma = max(1.5, 0.03 * w)
    luma = (plate_lin * k["rec709"]).sum(dim=1, keepdim=True)
    is_glint = ((luma > 2.0 * _gaussian_blur_t(luma, sigma)) & (luma > 0.05)).float()
    lack = torch.clamp(plate_lin - face_lin, min=0.0)
    return face_lin + (weight.view(1, 1, h, w) * is_glint) * lack


def _masked_low_pair_t(sy: "torch.Tensor", dy: "torch.Tensor", wf: "torch.Tensor", sigma: float) -> Tuple["torch.Tensor", "torch.Tensor"]:
    h, w = sy.shape[-2], sy.shape[-1]
    shrink = min(4, max(1, int(sigma / 3.0)))
    fields = torch.cat((sy * wf, dy * wf, wf), dim=1)
    if shrink > 1:
        fields = F.interpolate(fields, size=(max(1, h // shrink), max(1, w // shrink)), mode="area")
    fields = _gaussian_blur_t(fields, sigma / shrink)
    if shrink > 1:
        fields = F.interpolate(fields, size=(h, w), mode="bilinear", align_corners=False)
    norm = fields[:, 2:3]
    safe = torch.clamp(norm, min=1e-4)
    low_s = torch.where(norm > 1e-4, fields[:, 0:1] / safe, sy)
    low_d = torch.where(norm > 1e-4, fields[:, 1:2] / safe, dy)
    return low_s, low_d


def _match_lighting_t(src_t: "torch.Tensor", plt_t: "torch.Tensor",
                      skin_t: "torch.Tensor", edge_t: "torch.Tensor",
                      strength: float, kernels: dict) -> "torch.Tensor":
    """GPU port of ``color_engine.match_lighting``."""
    if strength <= 0.0:
        return src_t
    _, _, h, w = src_t.shape
    w_bgr = kernels["w_bgr"]
    src_y = (src_t * w_bgr).sum(dim=1, keepdim=True)
    dst_y = (plt_t * w_bgr).sum(dim=1, keepdim=True)
    wf = skin_t.float().view(1, 1, h, w)
    sigma = max(2.0, min(h, w) * 0.065)
    low_src, low_dst = _masked_low_pair_t(src_y, dst_y, wf, sigma)
    shadow = torch.clamp(low_dst - low_src, -40.0, 40.0)
    highlight_scale = max(1.0, sigma * 0.22)
    hi_src, hi_dst = _masked_low_pair_t(src_y, dst_y, wf, highlight_scale)
    spec = (hi_dst - low_dst) - (hi_src - low_src)
    spec = torch.clamp(spec, 0.0, 12.0) * torch.clamp((dst_y - 155.0) / 80.0, 0.0, 1.0)
    delta = (shadow + spec * 0.25) * edge_t.view(1, 1, h, w) * float(strength)
    return _limit_delta_t(src_t, delta.expand_as(src_t))


def _linear_light_t(
    face_t: "torch.Tensor",
    plate_t: "torch.Tensor",
    w_t: "torch.Tensor",
    skin_t: "torch.Tensor",
    detail: float,
    *,
    peak: float,
    shadow: bool,
    wrinkle_regions_t: Optional["torch.Tensor"],
    eye_weight_t: Optional["torch.Tensor"],
    kernels: dict,
) -> "torch.Tensor":
    face_lin = _view_to_linear_t(face_t, peak)
    plate_lin = _view_to_linear_t(plate_t, peak)
    if shadow:
        face_lin = _shading_ratio_t(face_lin, plate_lin, skin_t, w_t, kernels=kernels, peak=peak)
    if wrinkle_regions_t is not None:
        safe_t = _erode5_t(skin_t).float() * wrinkle_regions_t
        face_lin = _quotient_detail_t(face_lin, plate_lin, safe_t, float(detail), kernels=kernels)
    if eye_weight_t is not None:
        face_lin = _transfer_catchlights_t(face_lin, plate_lin, eye_weight_t * w_t, kernels=kernels)
    return _linear_to_view_t(face_lin, peak)


def linear_light_gpu(
    result: np.ndarray,
    plate: np.ndarray,
    weight: np.ndarray,
    skin: np.ndarray,
    detail: float,
    *,
    peak: float,
    shadow: bool,
    wrinkle_regions_np: Optional[np.ndarray],
    eye_weight_np: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """GPU port of ``roop.compositor._linear_light`` (shadows + wrinkles + catchlights)."""
    if not is_enabled():
        return None
    h, w = skin.shape[:2]
    if min(h, w) < _MIN_GPU_SIDE:
        return None
    dev = _device()
    kernels = _static_kernels(str(dev))
    with torch.no_grad():
        def _img(arr: np.ndarray) -> "torch.Tensor":
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, non_blocking=True)
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
            return t.permute(2, 0, 1).unsqueeze(0)

        w_t = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32)).to(dev, non_blocking=True)
        skin_t = torch.from_numpy(np.ascontiguousarray(skin)).to(dev, non_blocking=True)
        reg_t = torch.from_numpy(np.ascontiguousarray(wrinkle_regions_np, dtype=np.float32)).to(dev, non_blocking=True) if wrinkle_regions_np is not None else None
        eye_t = torch.from_numpy(np.ascontiguousarray(eye_weight_np, dtype=np.float32)).to(dev, non_blocking=True) if eye_weight_np is not None else None
        out_t = _linear_light_t(
            _img(result), _img(plate), w_t, skin_t, detail,
            peak=peak, shadow=shadow, wrinkle_regions_t=reg_t, eye_weight_t=eye_t, kernels=kernels,
        )
        return out_t[0].permute(1, 2, 0).contiguous().cpu().numpy()


def crop_grade_gpu(
    result: np.ndarray,
    plate: np.ndarray,
    weight: np.ndarray,
    skin: np.ndarray,
    alpha: np.ndarray,
    labels: Optional[np.ndarray],
    *,
    lighting: float,
    undertone: bool,
    detail: float,
    peak: float,
    shadow: bool,
    wrinkle_regions_np: Optional[np.ndarray],
    eye_weight_np: Optional[np.ndarray],
    return_uint8: bool = True,
) -> Optional[np.ndarray]:
    """Run Stage 4 lighting + undertone + Stage 5 linear-light in one CUDA round-trip."""
    if not is_enabled():
        return None
    h, w = skin.shape[:2]
    if min(h, w) < _MIN_GPU_SIDE:
        return None

    has_skin = bool(skin.any())
    edge_np = np.minimum(cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 3) / 3.0, 1.0) if (lighting > 0 and has_skin) else None
    ut_masks = _prepare_undertone_masks(alpha, labels) if (undertone and labels is not None) else None

    dev = _device()
    kernels = _static_kernels(str(dev))
    with torch.no_grad():
        def _img(arr: np.ndarray) -> "torch.Tensor":
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, non_blocking=True)
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
            return t.permute(2, 0, 1).unsqueeze(0)

        face_t = _img(result)
        plt_t = _img(plate)

        if edge_np is not None:
            skin_t = torch.from_numpy(np.ascontiguousarray(skin)).to(dev, non_blocking=True)
            edge_t = torch.from_numpy(np.ascontiguousarray(edge_np, dtype=np.float32)).to(dev, non_blocking=True)
            face_t = _match_lighting_t(face_t, plt_t, skin_t, edge_t, float(lighting), kernels)
        else:
            skin_t = None

        if ut_masks is not None:
            face_t = _undertone_continuity_t(face_t, plt_t, ut_masks, kernels)

        if shadow or wrinkle_regions_np is not None or eye_weight_np is not None:
            if skin_t is None:
                skin_t = torch.from_numpy(np.ascontiguousarray(skin)).to(dev, non_blocking=True)
            w_t = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32)).to(dev, non_blocking=True)
            reg_t = torch.from_numpy(np.ascontiguousarray(wrinkle_regions_np, dtype=np.float32)).to(dev, non_blocking=True) if wrinkle_regions_np is not None else None
            eye_t = torch.from_numpy(np.ascontiguousarray(eye_weight_np, dtype=np.float32)).to(dev, non_blocking=True) if eye_weight_np is not None else None
            face_t = _linear_light_t(
                face_t, plt_t, w_t, skin_t, detail,
                peak=peak, shadow=shadow, wrinkle_regions_t=reg_t, eye_weight_t=eye_t, kernels=kernels,
            )

        if return_uint8:
            face_t = torch.round(face_t).clamp(0.0, 255.0).to(torch.uint8)
        return face_t[0].permute(1, 2, 0).contiguous().cpu().numpy()
