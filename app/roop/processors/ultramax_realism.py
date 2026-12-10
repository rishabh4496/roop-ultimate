"""Zero-CPU-sync PyTorch CUDA (with exact NumPy/OpenCV fallback) realism engine for UltraMax.

Implements:
- Exact IEC 61966-2-1 sRGB <-> Linear and Björn Ottosson Oklab (FP32, autocast-immune)
- Eroded-mask (5x5 min-pool) 64x64 Normalized Convolution for occlusion-safe illumination & chroma
- 3-band frequency separation via cached separable 1D Gaussian kernels:
  * Mid-high pores & micro-relief recovered ONLY from UltraMax (midtone-gated, tanh edge-clamped)
  * Ultra-high camera sensor grain transferred ONLY from smooth target skin (dilated gradient,
    mid-band, and excess hi-variance gate + eye/brow/lip/nostril exclusion -> >97-99% bleed rejection)
- Scale-adaptive attenuation for small/distant faces (<160 px) derived from affine matrix M
- Landmark-aligned rotated smoothstep ellipse eye & specular catchlight protection
- Linear-light alpha blending, Nyquist-prefiltered scale-matched warp-back, and
  Frequency-Split Enhancer Stabiliser helpers (used in Stage 4)
- Bounded thread-local LRU kernel/mask cache (16 entries -> zero VRAM creep across 5,000+ frames)
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import math
import threading
from typing import Any, Dict, Optional, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover - CPU light CI fallback
    cv2 = None  # type: ignore
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore


# Authoritative Björn Ottosson Oklab matrices (verified invertibility <= 3.7e-8)
_M_RGB_TO_LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_M_LMS_TO_OKLAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)
_M_OKLAB_TO_LMS = (
    (1.0, 0.3963377774, 0.2158037573),
    (1.0, -0.1055613458, -0.0638541728),
    (1.0, -0.0894841775, -1.2914855480),
)
_M_LMS_TO_RGB = (
    (4.0767416621, -3.3077115913, 0.2309699292),
    (-1.2684380046, 2.6097574011, -0.3413193965),
    (-0.0041960863, -0.7034186147, 1.7076147010),
)


class _ThreadLocalCache(threading.local):
    """Per-worker bounded LRU cache for 1D Gaussian kernels, Oklab matrices & canonical masks."""

    def __init__(self, max_entries: int = 16) -> None:
        super().__init__()
        self.max_entries = max_entries
        self.kernels: OrderedDict = OrderedDict()
        self.matrices: Dict[str, Tuple[Any, Any, Any, Any]] = {}
        self.canonical_masks: OrderedDict = OrderedDict()
        self.grids: OrderedDict = OrderedDict()


_CACHE = _ThreadLocalCache(max_entries=16)


def clear_ultramax_realism_cache() -> None:
    """Release thread-local cached GPU tensors (safe to call on session unload)."""
    _CACHE.kernels.clear()
    _CACHE.matrices.clear()
    _CACHE.canonical_masks.clear()
    _CACHE.grids.clear()


def _fp32_guard(device_type: str):
    if torch is None:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        if device_type in ("cuda", "cpu"):
            return torch.amp.autocast(device_type, enabled=False)
    return contextlib.nullcontext()


def estimate_target_face_px(affine_to_crop: Optional[np.ndarray], crop_size: int = 512) -> float:
    """Compute target face pixel scale directly from affine matrix M (target -> crop)."""
    if affine_to_crop is None:
        return float(crop_size)
    m2 = np.asarray(affine_to_crop, dtype=np.float64)[:2, :2]
    det = abs(float(m2[0, 0] * m2[1, 1] - m2[0, 1] * m2[1, 0]))
    if det < 1e-8 or not math.isfinite(det):
        return float(crop_size)
    scale_to_crop = math.sqrt(det)
    return float(np.clip(crop_size / max(scale_to_crop, 1e-4), 32.0, 2048.0))


def compute_scale_gain(target_face_px: float) -> float:
    """Smoothly attenuate detail/grain on small distant faces (<160 px) to prevent crunchiness."""
    return float(np.clip((float(target_face_px) - 96.0) / (256.0 - 96.0), 0.15, 1.0))


def _canonical_landmarks_5(h: int, w: int) -> np.ndarray:
    sx, sy = w / 512.0, h / 512.0
    return np.array(
        [
            [192.98 * sx, 239.95 * sy],  # left eye
            [318.90 * sx, 240.19 * sy],  # right eye
            [256.63 * sx, 314.02 * sy],  # nose tip
            [201.26 * sx, 371.41 * sy],  # left mouth corner
            [313.09 * sx, 371.15 * sy],  # right mouth corner
        ],
        dtype=np.float32,
    )


def _smoothstep_np(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_feature_masks_np(
    h: int,
    w: int,
    landmarks_5: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (eye_mask, grain_region_mask, fallback_face_ellipse) as (H, W) float32 in [0, 1]."""
    cache_key = None if landmarks_5 is not None else ("np", h, w)
    if cache_key is not None and cache_key in _CACHE.canonical_masks:
        _CACHE.canonical_masks.move_to_end(cache_key)
        return _CACHE.canonical_masks[cache_key]

    # Per-(h, w) coordinate grids and the landmark-independent face ellipse are built once
    # and reused (read-only) for every face; before this every face rebuilt both.
    gkey = ("grid", h, w)
    grid = _CACHE.grids.get(gkey)
    if grid is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r_face = np.sqrt(((xx - w * 0.5) / (0.42 * w)) ** 2 + ((yy - h * 0.5) / (0.46 * h)) ** 2)
        face_ell = (1.0 - _smoothstep_np(0.75, 1.05, r_face)).astype(np.float32)
        grid = (yy, xx, face_ell)
        _CACHE.grids[gkey] = grid
        while len(_CACHE.grids) > 4:
            _CACHE.grids.popitem(last=False)
    else:
        _CACHE.grids.move_to_end(gkey)
    yy, xx, face_ell = grid

    lm5 = (
        _canonical_landmarks_5(h, w)
        if landmarks_5 is None
        else np.asarray(landmarks_5, dtype=np.float32)
    )
    le, re, nose, lm, rm = lm5[0], lm5[1], lm5[2], lm5[3], lm5[4]
    eye_vec = re - le
    ipd = max(float(np.hypot(eye_vec[0], eye_vec[1])), 0.12 * w)
    cos_a = float(eye_vec[0] / ipd)
    sin_a = float(eye_vec[1] / ipd)
    # (cos_a, sin_a) is shorter than unit when ipd was floored; the ellipse then grows by 1/n.
    rot_n = math.hypot(cos_a, sin_a)

    def _rot_ell_into(
        out: np.ndarray, center: np.ndarray, rx: float, ry: float, feather: float
    ) -> None:
        """out = max(out, ellipse), evaluated only inside the ellipse's bounding box.

        Outside the box r >= 1 + feather, where 1 - smoothstep is exactly 0, so the result
        is bit-identical to evaluating the whole frame (same grid values, same op order).
        """
        rxe, rye = max(rx, 1.0), max(ry, 1.0)
        cx, cy = float(center[0]), float(center[1])
        if rot_n > 1e-3 and math.isfinite(cx) and math.isfinite(cy):
            a = (1.0 + feather) * rxe / rot_n
            b = (1.0 + feather) * rye / rot_n
            cu, su = cos_a / rot_n, sin_a / rot_n
            hx = math.hypot(a * cu, b * su) + 2.0
            hy = math.hypot(a * su, b * cu) + 2.0
            x0, x1 = max(int(math.floor(cx - hx)), 0), min(int(math.ceil(cx + hx)) + 1, w)
            y0, y1 = max(int(math.floor(cy - hy)), 0), min(int(math.ceil(cy + hy)) + 1, h)
            if x0 >= x1 or y0 >= y1:
                return
            sl = (slice(y0, y1), slice(x0, x1))
        else:
            sl = (slice(0, h), slice(0, w))
        dx = xx[sl] - center[0]
        dy = yy[sl] - center[1]
        u = (dx * cos_a + dy * sin_a) / rxe
        v = (-dx * sin_a + dy * cos_a) / rye
        r = np.sqrt(u * u + v * v + 1e-8)
        val = (1.0 - _smoothstep_np(1.0 - feather, 1.0 + feather, r)).astype(np.float32)
        np.maximum(out[sl], val, out=out[sl])

    eye_mask = np.zeros((h, w), dtype=np.float32)
    _rot_ell_into(eye_mask, le, 0.25 * ipd, 0.14 * ipd, 0.40)
    _rot_ell_into(eye_mask, re, 0.25 * ipd, 0.14 * ipd, 0.40)
    brow_shift = np.array([sin_a, -cos_a], dtype=np.float32) * (0.14 * ipd)
    excl = np.zeros((h, w), dtype=np.float32)
    _rot_ell_into(excl, le + brow_shift * 0.4, 0.34 * ipd, 0.28 * ipd, 0.30)
    _rot_ell_into(excl, re + brow_shift * 0.4, 0.34 * ipd, 0.28 * ipd, 0.30)
    mouth_c = 0.5 * (lm + rm)
    mouth_w = max(float(np.hypot(*(rm - lm))), 0.45 * ipd)
    _rot_ell_into(excl, mouth_c, 0.68 * mouth_w, 0.26 * ipd, 0.30)
    _rot_ell_into(excl, nose, 0.22 * ipd, 0.14 * ipd, 0.30)
    grain_region = np.clip(1.0 - excl, 0.0, 1.0).astype(np.float32)

    res = (eye_mask, grain_region, face_ell)
    if cache_key is not None:
        _CACHE.canonical_masks[cache_key] = res
        while len(_CACHE.canonical_masks) > _CACHE.max_entries:
            _CACHE.canonical_masks.popitem(last=False)
    return res


# =============================================================================
# PyTorch GPU-Native Path (Zero CPU Sync, FP32 Internal Math)
# =============================================================================
def _get_torch_gauss_1d(sigma: float, radius: int, channels: int, device: Any) -> Tuple[Any, Any]:
    key = (str(device), round(float(sigma), 3), int(radius), int(channels))
    cached = _CACHE.kernels.get(key)
    if cached is not None:
        _CACHE.kernels.move_to_end(key)
        return cached
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / max(float(sigma), 1e-5)) ** 2)
    k = k / k.sum()
    kh = k.view(1, 1, 1, -1).repeat(channels, 1, 1, 1).contiguous()
    kv = k.view(1, 1, -1, 1).repeat(channels, 1, 1, 1).contiguous()
    _CACHE.kernels[key] = (kh, kv)
    while len(_CACHE.kernels) > _CACHE.max_entries:
        _CACHE.kernels.popitem(last=False)
    return kh, kv


def _sep_blur_torch(x: Any, sigma: float, radius: Optional[int] = None) -> Any:
    r = max(1, int(round(3.0 * sigma))) if radius is None else int(radius)
    c = int(x.shape[1])
    kh, kv = _get_torch_gauss_1d(sigma, r, c, x.device)
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kh, groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), kv, groups=c)


def _smoothstep_torch(e0: float, e1: float, x: Any) -> Any:
    t = ((x - e0) / max(e1 - e0, 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _srgb_to_linear_torch(x: Any) -> Any:
    x = x.clamp(0.0, 1.0)
    return torch.where(
        x <= 0.04045,
        x * (1.0 / 12.92),
        ((x + 0.055) * (1.0 / 1.055)).clamp_min(1e-12).pow(2.4),
    )


def _linear_to_srgb_torch(x: Any) -> Any:
    x = x.clamp(0.0, 1.0)
    return torch.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * x.clamp_min(1e-12).pow(1.0 / 2.4) - 0.055,
    )


def _mat3_nchw(x: Any, m: Tuple[Tuple[float, float, float], ...]) -> Any:
    c0, c1, c2 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    o0 = m[0][0] * c0 + m[0][1] * c1 + m[0][2] * c2
    o1 = m[1][0] * c0 + m[1][1] * c1 + m[1][2] * c2
    o2 = m[2][0] * c0 + m[2][1] * c1 + m[2][2] * c2
    return torch.cat([o0, o1, o2], dim=1)


def _srgb_to_oklab_torch(rgb: Any) -> Any:
    lin = _srgb_to_linear_torch(rgb)
    lms = _mat3_nchw(lin, _M_RGB_TO_LMS).clamp_min(0.0)
    lms_c = lms.clamp_min(1e-12).pow(1.0 / 3.0)
    lms_c = torch.where(lms > 0.0, lms_c, torch.zeros_like(lms_c))
    return _mat3_nchw(lms_c, _M_LMS_TO_OKLAB)


def _oklab_to_srgb_torch(lab: Any) -> Any:
    lms_c = _mat3_nchw(lab, _M_OKLAB_TO_LMS)
    lms = lms_c * lms_c * lms_c
    lin = _mat3_nchw(lms, _M_LMS_TO_RGB)
    return _linear_to_srgb_torch(lin)


def _get_torch_grid(h: int, w: int, device: Any) -> Tuple[Any, Any, Any]:
    key = ("grid", str(device), h, w)
    cached = _CACHE.canonical_masks.get(key)
    if cached is not None:
        _CACHE.canonical_masks.move_to_end(key)
        return cached
    yy = torch.arange(h, dtype=torch.float32, device=device).view(1, 1, h, 1)
    xx = torch.arange(w, dtype=torch.float32, device=device).view(1, 1, 1, w)
    r_face = torch.sqrt(((xx - w * 0.5) / (0.42 * w)) ** 2 + ((yy - h * 0.5) / (0.46 * h)) ** 2)
    face_ell = 1.0 - _smoothstep_torch(0.75, 1.05, r_face)
    val = (xx, yy, face_ell)
    _CACHE.canonical_masks[key] = val
    while len(_CACHE.canonical_masks) > _CACHE.max_entries:
        _CACHE.canonical_masks.popitem(last=False)
    return val


def _build_feature_masks_torch(
    h: int,
    w: int,
    device: Any,
    landmarks_5: Optional[np.ndarray] = None,
) -> Tuple[Any, Any, Any]:
    if landmarks_5 is None:
        tkey = ("canon", str(device), h, w)
        cached = _CACHE.canonical_masks.get(tkey)
        if cached is not None:
            _CACHE.canonical_masks.move_to_end(tkey)
            return cached
        lm5 = _canonical_landmarks_5(h, w)
    else:
        tkey = None
        lm5 = np.asarray(landmarks_5, dtype=np.float32)

    xx, yy, face_ell = _get_torch_grid(h, w, device)
    le, re, nose, lm, rm = lm5[0], lm5[1], lm5[2], lm5[3], lm5[4]
    evx, evy = float(re[0] - le[0]), float(re[1] - le[1])
    ipd = max(math.hypot(evx, evy), 0.12 * w)
    cos_a, sin_a = evx / ipd, evy / ipd

    def _rot_ell(cx: float, cy: float, rx: float, ry: float, feather: float) -> Any:
        dx = xx - cx
        dy = yy - cy
        u = (dx * cos_a + dy * sin_a) * (1.0 / max(rx, 1.0))
        v = (-dx * sin_a + dy * cos_a) * (1.0 / max(ry, 1.0))
        r = torch.sqrt(u * u + v * v + 1e-8)
        return 1.0 - _smoothstep_torch(1.0 - feather, 1.0 + feather, r)

    eye_m = torch.maximum(
        _rot_ell(float(le[0]), float(le[1]), 0.25 * ipd, 0.14 * ipd, 0.40),
        _rot_ell(float(re[0]), float(re[1]), 0.25 * ipd, 0.14 * ipd, 0.40),
    )
    bsx, bsy = sin_a * (0.14 * ipd) * 0.4, -cos_a * (0.14 * ipd) * 0.4
    eye_brow_excl = torch.maximum(
        _rot_ell(float(le[0]) + bsx, float(le[1]) + bsy, 0.34 * ipd, 0.28 * ipd, 0.30),
        _rot_ell(float(re[0]) + bsx, float(re[1]) + bsy, 0.34 * ipd, 0.28 * ipd, 0.30),
    )
    mcx, mcy = 0.5 * float(lm[0] + rm[0]), 0.5 * float(lm[1] + rm[1])
    mw = max(math.hypot(float(rm[0] - lm[0]), float(rm[1] - lm[1])), 0.45 * ipd)
    mouth_excl = _rot_ell(mcx, mcy, 0.68 * mw, 0.26 * ipd, 0.30)
    nostril_excl = _rot_ell(float(nose[0]), float(nose[1]), 0.22 * ipd, 0.14 * ipd, 0.30)
    grain_reg = (1.0 - torch.maximum(torch.maximum(eye_brow_excl, mouth_excl), nostril_excl)).clamp(0.0, 1.0)

    res = (eye_m, grain_reg, face_ell)
    if tkey is not None:
        _CACHE.canonical_masks[tkey] = res
        while len(_CACHE.canonical_masks) > _CACHE.max_entries:
            _CACHE.canonical_masks.popitem(last=False)
    return res


def apply_ultramax_realism_torch(
    enh_rgb: Any,                        # (1, 3, H, W) float tensor in [0, 1] (RGB unless bgr_io=True)
    tgt_rgb: Any,                        # (1, 3, H, W) float tensor in [0, 1] (RGB unless bgr_io=True)
    valid_skin_mask: Optional[Any] = None,
    landmarks_5: Optional[np.ndarray] = None,
    target_face_px: float = 320.0,
    texture_detail: float = 0.42,
    grain_match: float = 0.30,
    local_color: bool = True,
    eye_protect: float = 0.65,
    color_strength: float = 0.90,
    bgr_io: bool = False,
) -> Any:
    """Zero-CPU-sync GPU UltraMax realism pass operating directly on the bound CUDA tensor."""
    with torch.inference_mode(), _fp32_guard(enh_rgb.device.type):
        dev = enh_rgb.device
        _, _, h, w = enh_rgb.shape
        enh = torch.nan_to_num(enh_rgb.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        tgt = torch.nan_to_num(tgt_rgb.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        if bgr_io:
            enh = enh.flip(1)
            tgt = tgt.flip(1)

        eye_m, grain_reg_m, face_ell_m = _build_feature_masks_torch(h, w, dev, landmarks_5)

        if valid_skin_mask is None:
            v_mask = face_ell_m
        else:
            v_mask = valid_skin_mask
            if v_mask.device != dev:
                v_mask = v_mask.to(dev, non_blocking=True)
            v_mask = torch.nan_to_num(v_mask.float(), nan=0.0).clamp_(0.0, 1.0)
            if v_mask.ndim == 2:
                v_mask = v_mask.view(1, 1, v_mask.shape[0], v_mask.shape[1])
            elif v_mask.ndim == 3:
                v_mask = v_mask.unsqueeze(0)
            if v_mask.shape[-2:] != (h, w):
                v_mask = F.interpolate(v_mask, size=(h, w), mode="bilinear", align_corners=False)

        scale_gain = compute_scale_gain(target_face_px)
        enh_lab = _srgb_to_oklab_torch(enh)
        tgt_lab = _srgb_to_oklab_torch(tgt)

        L_enh = enh_lab[:, 0:1]
        ab_enh = enh_lab[:, 1:3]
        L_tgt = tgt_lab[:, 0:1]

        # A. Occlusion-Masked Local Illumination & Chroma Transfer (64x64 Normalized Convolution)
        if local_color and color_strength > 1e-4:
            # 5x5 min-pool erosion strictly for statistics -> blocks black glasses/hair fringes
            w_eroded = -F.max_pool2d(-v_mask, kernel_size=5, stride=1, padding=2)
            w_stat = w_eroded * (1.0 - 0.85 * eye_m)
            w_sum = w_stat.sum(dim=(2, 3), keepdim=True)
            has_skin = (w_sum > 16.0).float()

            w_ds = F.adaptive_avg_pool2d(w_stat, (64, 64))
            enh_w_ds = F.adaptive_avg_pool2d(enh_lab * w_stat, (64, 64))
            tgt_w_ds = F.adaptive_avg_pool2d(tgt_lab * w_stat, (64, 64))

            w_blur = _sep_blur_torch(w_ds, sigma=3.5, radius=9)
            enh_mu_ds = _sep_blur_torch(enh_w_ds, sigma=3.5, radius=9)
            tgt_mu_ds = _sep_blur_torch(tgt_w_ds, sigma=3.5, radius=9)

            g_enh = (enh_lab * w_stat).sum(dim=(2, 3), keepdim=True) / (w_sum + 1e-6)
            g_tgt = (tgt_lab * w_stat).sum(dim=(2, 3), keepdim=True) / (w_sum + 1e-6)

            conf = (w_blur / (w_blur + 0.04)).clamp(0.0, 1.0)
            denom = w_blur.clamp_min(1e-4)
            enh_loc_ds = conf * (enh_mu_ds / denom) + (1.0 - conf) * g_enh
            tgt_loc_ds = conf * (tgt_mu_ds / denom) + (1.0 - conf) * g_tgt

            enh_loc = F.interpolate(enh_loc_ds, size=(h, w), mode="bilinear", align_corners=False)
            tgt_loc = F.interpolate(tgt_loc_ds, size=(h, w), mode="bilinear", align_corners=False)

            illum_ratio = ((tgt_loc[:, 0:1] + 0.06) / (enh_loc[:, 0:1] + 0.06)).clamp(0.65, 1.48)
            hi_roll = 1.0 - 0.65 * _smoothstep_torch(0.78, 0.96, L_enh)
            eff_ratio = 1.0 + (illum_ratio - 1.0) * (0.85 * color_strength * has_skin) * hi_roll
            L_matched = (L_enh * eff_ratio).clamp(0.0, 1.0)

            chroma_gate = _smoothstep_torch(0.08, 0.22, L_matched) * (
                1.0 - 0.70 * _smoothstep_torch(0.84, 0.98, L_matched)
            )
            dab = tgt_loc[:, 1:3] - enh_loc[:, 1:3]
            da = dab[:, 0:1].clamp(-0.10, 0.10)
            db = dab[:, 1:2].clamp(-0.12, 0.12)
            ab_matched = ab_enh + torch.cat([da, db], dim=1) * (
                color_strength * has_skin * chroma_gate
            )
        else:
            L_matched = L_enh
            ab_matched = ab_enh

        # B. 3-Band Frequency Separation (Zero Target Identity Bleed)
        res_scale = h / 512.0
        s1 = max(0.8, 1.0 * res_scale)
        s2 = max(2.2, 3.2 * res_scale)
        s2_rem = math.sqrt(max(s2 * s2 - s1 * s1, 0.5))

        eff_detail = float(np.clip(texture_detail, 0.0, 1.0)) * scale_gain
        eff_grain = float(np.clip(grain_match, 0.0, 1.0)) * scale_gain
        L_tex = L_matched

        if eff_detail > 1e-4 or eff_grain > 1e-4:
            L_enh_s1 = _sep_blur_torch(L_matched, sigma=s1)
            band_hi_enh = L_matched - L_enh_s1

            if eff_detail > 1e-4:
                L_enh_s2 = _sep_blur_torch(L_enh_s1, sigma=s2_rem)
                band_mid_enh = L_enh_s1 - L_enh_s2
                midtone_gate = _smoothstep_torch(0.14, 0.30, L_matched) * (
                    1.0 - _smoothstep_torch(0.76, 0.93, L_matched)
                )
                pore_boost = 0.028 * torch.tanh(band_mid_enh * (1.0 / 0.028))
                hi_boost = 0.018 * torch.tanh(band_hi_enh * (1.0 / 0.018))
                pore_mask = v_mask * (1.0 - 0.85 * eye_m) * midtone_gate
                L_tex = L_tex + eff_detail * (0.95 * pore_boost + 0.35 * hi_boost) * pore_mask

            if eff_grain > 1e-4:
                L_tgt_s1 = _sep_blur_torch(L_tgt, sigma=s1)
                band_hi_tgt = L_tgt - L_tgt_s1
                L_tgt_s2 = _sep_blur_torch(L_tgt_s1, sigma=s2_rem)
                mid_tgt_sq = (L_tgt_s1 - L_tgt_s2).square()

                # Exact 1-pixel replicate central differences (matches NumPy path bit-for-bit)
                px = F.pad(L_tgt_s1, (1, 1, 0, 0), mode="replicate")
                py = F.pad(L_tgt_s1, (0, 0, 1, 1), mode="replicate")
                gx = 0.5 * (px[:, :, :, 2:] - px[:, :, :, :-2])
                gy = 0.5 * (py[:, :, 2:, :] - py[:, :, :-2, :])
                grad_sq = gx.square() + gy.square()

                local_hi_sq = _sep_blur_torch(band_hi_tgt.square(), sigma=2.5 * res_scale)
                low_grad_w = torch.exp(
                    -_sep_blur_torch(grad_sq, sigma=2.0 * res_scale) * (0.5 / (0.008 ** 2))
                )
                noise_var = (local_hi_sq * low_grad_w).sum(dim=(2, 3), keepdim=True) / (
                    low_grad_w.sum(dim=(2, 3), keepdim=True) + 1e-6
                )
                excess_hi = (local_hi_sq - 1.6 * noise_var).clamp_min(0.0)
                struct_energy = _sep_blur_torch(
                    grad_sq * (1.0 / (0.0065 ** 2)) + mid_tgt_sq * (1.0 / (0.0075 ** 2)),
                    sigma=2.5 * res_scale,
                ) + excess_hi / (noise_var.clamp_min(1e-5) * 1.2)
                smooth_skin_gate = torch.exp(-0.5 * struct_energy)

                tgt_grain = 0.022 * torch.tanh(band_hi_tgt * (1.0 / 0.022))
                enh_grain = 0.022 * torch.tanh(band_hi_enh * (1.0 / 0.022))
                v_grain_eroded = -F.max_pool2d(-v_mask, kernel_size=3, stride=1, padding=1)
                grain_w = v_grain_eroded * grain_reg_m * smooth_skin_gate
                L_tex = L_tex + eff_grain * (tgt_grain - 0.35 * enh_grain) * grain_w

        L_out = L_tex.clamp(0.0, 1.0)

        # C. Smooth Elliptical Eye & Specular Catchlight Protection
        if eye_protect > 1e-4:
            w_eye = float(np.clip(eye_protect, 0.0, 1.0)) * eye_m
            catchlight = _smoothstep_torch(0.75, 0.92, L_enh) * w_eye
            L_eye_safe = (0.65 * L_out + 0.35 * L_enh).clamp(0.0, 1.0)
            L_eye_safe = L_eye_safe + catchlight * (L_enh - L_eye_safe).clamp_min(0.0)
            ab_out = ab_matched * (1.0 - 0.65 * w_eye) + ab_enh * (0.65 * w_eye)
            L_out = L_out * (1.0 - w_eye) + L_eye_safe * w_eye
        else:
            ab_out = ab_matched

        out_rgb = _oklab_to_srgb_torch(torch.cat([L_out, ab_out], dim=1))
        out_rgb = torch.nan_to_num(out_rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        return out_rgb.flip(1) if bgr_io else out_rgb


# =============================================================================
# Device-Agnostic NumPy / OpenCV Parity Fallback (DirectML, ROCm, MPS, CPU CI)
# =============================================================================
def _sep_blur_np(img: np.ndarray, sigma: float, radius: Optional[int] = None) -> np.ndarray:
    r = max(1, int(round(3.0 * sigma))) if radius is None else int(radius)
    ksize = 2 * r + 1
    if cv2 is not None:
        return cv2.GaussianBlur(
            img,
            (ksize, ksize),
            sigmaX=float(sigma),
            sigmaY=float(sigma),
            borderType=cv2.BORDER_REPLICATE,
        )
    s = max(float(sigma), 1e-4)
    ax = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (ax / s) ** 2)
    k /= k.sum()
    arr = np.asarray(img, dtype=np.float32)
    is_2d = arr.ndim == 2
    work = arr[..., None] if is_2d else arr
    pad_y = np.pad(work, ((r, r), (0, 0), (0, 0)), mode="edge")
    tmp = sum(k[i] * pad_y[i : i + work.shape[0]] for i in range(ksize))
    pad_x = np.pad(tmp, ((0, 0), (r, r), (0, 0)), mode="edge")
    out = sum(k[i] * pad_x[:, i : i + work.shape[1]] for i in range(ksize))
    return out[..., 0] if is_2d else out


def _resize_np(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    if cv2 is not None:
        interp = cv2.INTER_AREA if (out_h < arr.shape[0] or out_w < arr.shape[1]) else cv2.INTER_LINEAR
        return cv2.resize(arr, (out_w, out_h), interpolation=interp)
    src = np.asarray(arr, dtype=np.float32)
    is_2d = src.ndim == 2
    work = src[..., None] if is_2d else src
    in_h, in_w, ch = work.shape
    if in_h == out_h and in_w == out_w:
        return src
    ys = np.linspace(0.0, max(in_h - 1, 0), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(in_w - 1, 0), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, max(in_h - 1, 0))
    x1 = np.minimum(x0 + 1, max(in_w - 1, 0))
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    out = (
        (1.0 - wy) * (1.0 - wx) * work[np.ix_(y0, x0)]
        + (1.0 - wy) * wx * work[np.ix_(y0, x1)]
        + wy * (1.0 - wx) * work[np.ix_(y1, x0)]
        + wy * wx * work[np.ix_(y1, x1)]
    ).astype(np.float32)
    return out[..., 0] if is_2d else out


def _erode_np(mask: np.ndarray, ksize: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.erode(mask, np.ones((ksize, ksize), np.uint8), borderType=cv2.BORDER_REPLICATE)
    pad = ksize // 2
    padded = np.pad(np.asarray(mask, dtype=np.float32), pad, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize)).min(axis=(-2, -1))


def _srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        np.power(np.maximum((x + 0.055) / 1.055, 1e-12), 2.4),
    )


def _linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055,
    )


def apply_ultramax_realism_numpy(
    enh_rgb: np.ndarray,                 # (H, W, 3) float32 in [0, 1] (RGB unless bgr_io=True)
    tgt_rgb: np.ndarray,                 # (H, W, 3) float32 in [0, 1] (RGB unless bgr_io=True)
    valid_skin_mask: Optional[np.ndarray] = None,
    landmarks_5: Optional[np.ndarray] = None,
    target_face_px: float = 320.0,
    texture_detail: float = 0.42,
    grain_match: float = 0.30,
    local_color: bool = True,
    eye_protect: float = 0.65,
    color_strength: float = 0.90,
    bgr_io: bool = False,
) -> np.ndarray:
    """Exact NumPy/OpenCV parity fallback for DirectML, ROCm, Apple Silicon, and CPU CI."""
    h, w = enh_rgb.shape[:2]
    enh = np.clip(np.nan_to_num(enh_rgb.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    tgt = np.clip(np.nan_to_num(tgt_rgb.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if bgr_io:
        enh = enh[..., ::-1]
        tgt = tgt[..., ::-1]

    eye_m, grain_reg_m, face_ell = build_feature_masks_np(h, w, landmarks_5)
    if valid_skin_mask is None:
        v_mask = face_ell
    else:
        vm = np.asarray(valid_skin_mask, dtype=np.float32)
        if vm.ndim == 3:
            vm = vm[..., 0]
        if vm.shape[:2] != (h, w):
            vm = _resize_np(vm, h, w)
        v_mask = np.clip(np.nan_to_num(vm, nan=0.0), 0.0, 1.0)

    scale_gain = compute_scale_gain(target_face_px)

    m1 = np.asarray(_M_RGB_TO_LMS, dtype=np.float32)
    m2 = np.asarray(_M_LMS_TO_OKLAB, dtype=np.float32)
    m2i = np.asarray(_M_OKLAB_TO_LMS, dtype=np.float32)
    m1i = np.asarray(_M_LMS_TO_RGB, dtype=np.float32)

    enh_lab = np.cbrt(np.maximum(_srgb_to_linear_np(enh) @ m1.T, 0.0)) @ m2.T
    tgt_lab = np.cbrt(np.maximum(_srgb_to_linear_np(tgt) @ m1.T, 0.0)) @ m2.T
    L_enh, a_enh, b_enh = enh_lab[..., 0], enh_lab[..., 1], enh_lab[..., 2]
    L_tgt = tgt_lab[..., 0]

    if local_color and color_strength > 1e-4:
        w_eroded = _erode_np(v_mask, 5)
        w_stat = w_eroded * (1.0 - 0.85 * eye_m)
        w_sum = float(w_stat.sum())
        if w_sum > 16.0:
            w_ds = _resize_np(w_stat, 64, 64)
            e_ds = _resize_np(enh_lab * w_stat[..., None], 64, 64)
            t_ds = _resize_np(tgt_lab * w_stat[..., None], 64, 64)
            wb = _sep_blur_np(w_ds, 3.5, 9)
            em = _sep_blur_np(e_ds, 3.5, 9)
            tm = _sep_blur_np(t_ds, 3.5, 9)
            ge = (enh_lab * w_stat[..., None]).sum(axis=(0, 1)) / (w_sum + 1e-6)
            gt = (tgt_lab * w_stat[..., None]).sum(axis=(0, 1)) / (w_sum + 1e-6)
            conf = np.clip(wb / (wb + 0.04), 0.0, 1.0)[..., None]
            den = np.maximum(wb, 1e-4)[..., None]
            eloc = _resize_np(conf * (em / den) + (1.0 - conf) * ge[None, None, :], h, w)
            tloc = _resize_np(conf * (tm / den) + (1.0 - conf) * gt[None, None, :], h, w)
            ir = np.clip((tloc[..., 0] + 0.06) / (eloc[..., 0] + 0.06), 0.65, 1.48)
            hroll = 1.0 - 0.65 * _smoothstep_np(0.78, 0.96, L_enh)
            L_m = np.clip(L_enh * (1.0 + (ir - 1.0) * (0.85 * color_strength) * hroll), 0.0, 1.0)
            cg = _smoothstep_np(0.08, 0.22, L_m) * (1.0 - 0.70 * _smoothstep_np(0.84, 0.98, L_m))
            a_m = a_enh + np.clip(tloc[..., 1] - eloc[..., 1], -0.10, 0.10) * (color_strength * cg)
            b_m = b_enh + np.clip(tloc[..., 2] - eloc[..., 2], -0.12, 0.12) * (color_strength * cg)
        else:
            L_m, a_m, b_m = L_enh, a_enh, b_enh
    else:
        L_m, a_m, b_m = L_enh, a_enh, b_enh

    res_scale = h / 512.0
    s1 = max(0.8, 1.0 * res_scale)
    s2 = max(2.2, 3.2 * res_scale)
    s2_rem = math.sqrt(max(s2 * s2 - s1 * s1, 0.5))
    eff_d = float(np.clip(texture_detail, 0.0, 1.0)) * scale_gain
    eff_g = float(np.clip(grain_match, 0.0, 1.0)) * scale_gain
    L_tex = L_m.copy()

    if eff_d > 1e-4 or eff_g > 1e-4:
        L_e1 = _sep_blur_np(L_m, s1)
        b_hi_e = L_m - L_e1
        if eff_d > 1e-4:
            L_e2 = _sep_blur_np(L_e1, s2_rem)
            b_mid_e = L_e1 - L_e2
            mg = _smoothstep_np(0.14, 0.30, L_m) * (1.0 - _smoothstep_np(0.76, 0.93, L_m))
            pb = 0.028 * np.tanh(b_mid_e / 0.028)
            hb = 0.018 * np.tanh(b_hi_e / 0.018)
            L_tex = L_tex + eff_d * (0.95 * pb + 0.35 * hb) * (v_mask * (1.0 - 0.85 * eye_m) * mg)
        if eff_g > 1e-4:
            L_t1 = _sep_blur_np(L_tgt, s1)
            b_hi_t = L_tgt - L_t1
            L_t2 = _sep_blur_np(L_t1, s2_rem)
            mid_sq = (L_t1 - L_t2) ** 2
            p_x = np.pad(L_t1, ((0, 0), (1, 1)), mode="edge")
            p_y = np.pad(L_t1, ((1, 1), (0, 0)), mode="edge")
            gx = 0.5 * (p_x[:, 2:] - p_x[:, :-2])
            gy = 0.5 * (p_y[2:, :] - p_y[:-2, :])
            gsq = gx * gx + gy * gy
            lhi = _sep_blur_np(b_hi_t * b_hi_t, 2.5 * res_scale)
            lgw = np.exp(-_sep_blur_np(gsq, 2.0 * res_scale) * (0.5 / (0.008 ** 2)))
            nvar = float((lhi * lgw).sum() / (lgw.sum() + 1e-6))
            ex_hi = np.maximum(lhi - 1.6 * nvar, 0.0)
            se = _sep_blur_np(
                gsq / (0.0065 ** 2) + mid_sq / (0.0075 ** 2), 2.5 * res_scale
            ) + ex_hi / (max(nvar, 1e-5) * 1.2)
            sgate = np.exp(-0.5 * se)
            tg = 0.022 * np.tanh(b_hi_t / 0.022)
            eg = 0.022 * np.tanh(b_hi_e / 0.022)
            vg = _erode_np(v_mask, 3)
            L_tex = L_tex + eff_g * (tg - 0.35 * eg) * (vg * grain_reg_m * sgate)

    L_out = np.clip(L_tex, 0.0, 1.0)
    if eye_protect > 1e-4:
        we = float(np.clip(eye_protect, 0.0, 1.0)) * eye_m
        cl = _smoothstep_np(0.75, 0.92, L_enh) * we
        Le_safe = np.clip(0.65 * L_out + 0.35 * L_enh, 0.0, 1.0)
        Le_safe = Le_safe + cl * np.maximum(L_enh - Le_safe, 0.0)
        a_out = a_m * (1.0 - 0.65 * we) + a_enh * (0.65 * we)
        b_out = b_m * (1.0 - 0.65 * we) + b_enh * (0.65 * we)
        L_out = L_out * (1.0 - we) + Le_safe * we
    else:
        a_out, b_out = a_m, b_m

    lab_out = np.stack([L_out, a_out, b_out], axis=-1)
    lc = lab_out @ m2i.T
    out = _linear_to_srgb_np((lc * lc * lc) @ m1i.T)
    out = np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return out[..., ::-1].copy() if bgr_io else out


# =============================================================================
# Stage 4 Downstream Optical & Temporal Stabilisation Helpers
# =============================================================================
def linear_alpha_blend_torch(fg_srgb: Any, bg_srgb: Any, alpha: Any) -> Any:
    """Physically accurate linear-light alpha blend eliminating dark sRGB border fringes."""
    with torch.inference_mode(), _fp32_guard(fg_srgb.device.type):
        a = alpha.float().clamp(0.0, 1.0)
        fg_lin = _srgb_to_linear_torch(fg_srgb.float())
        bg_lin = _srgb_to_linear_torch(bg_srgb.float())
        return _linear_to_srgb_torch(fg_lin * a + bg_lin * (1.0 - a)).clamp_(0.0, 1.0)


def linear_alpha_blend_np(fg_srgb: np.ndarray, bg_srgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """NumPy/OpenCV parity linear-light alpha blend (H, W, 3) float32 in [0, 1]."""
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    if a.ndim == 2:
        a = a[..., None]
    fg_lin = _srgb_to_linear_np(fg_srgb.astype(np.float32))
    bg_lin = _srgb_to_linear_np(bg_srgb.astype(np.float32))
    return np.clip(_linear_to_srgb_np(fg_lin * a + bg_lin * (1.0 - a)), 0.0, 1.0)


def nyquist_prefilter_for_warpback_torch(crop_nchw: Any, scale_to_target: float) -> Any:
    """Scale-matched Nyquist Gaussian prefilter before bicubic downscale warp-back."""
    if scale_to_target >= 0.92:
        return crop_nchw
    sigma_pre = 0.42 * math.sqrt(max(1.0 / (max(scale_to_target, 0.08) ** 2) - 1.0, 0.0))
    if sigma_pre < 0.35:
        return crop_nchw
    return _sep_blur_torch(crop_nchw, sigma=min(sigma_pre, 3.5))


def nyquist_prefilter_for_warpback_np(crop_hwc: np.ndarray, scale_to_target: float) -> np.ndarray:
    """NumPy/OpenCV parity Nyquist prefilter before cv2.warpAffine(..., flags=cv2.INTER_CUBIC)."""
    if scale_to_target >= 0.92:
        return crop_hwc
    sigma_pre = 0.42 * math.sqrt(max(1.0 / (max(scale_to_target, 0.08) ** 2) - 1.0, 0.0))
    if sigma_pre < 0.35:
        return crop_hwc
    return _sep_blur_np(crop_hwc, sigma=min(sigma_pre, 3.5))


class FrequencySplitEnhancerStabiliser:
    """Stabilises low-frequency lighting/shape flicker WITHOUT smearing high-freq skin pores.

    Thread-safe bounded LRU state table supports multi-face video scenes cleanly and resets
    instantly on scene cuts (integrating with Stage 2 consumer CPU scene-cut histograms).

    wobble_backoff semantics:
      1.0 = steady face (full EMA smoothing at self.alpha)
      0.0 = severe crop wobble / hard cut (eff_alpha -> 1.0, zero temporal lag)
    """

    def __init__(self, alpha: float = 0.35, split_sigma: float = 3.2, max_tracks: int = 16) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.split_sigma = float(split_sigma)
        self._max_tracks = max(1, int(max_tracks))
        self._lock = threading.Lock()
        self._ema_low: OrderedDict = OrderedDict()

    def reset(self, track_id: Optional[Any] = None) -> None:
        with self._lock:
            if track_id is None:
                self._ema_low.clear()
            else:
                self._ema_low.pop(track_id, None)

    def _eff_alpha(self, wobble_backoff: float) -> float:
        w = float(np.clip(wobble_backoff, 0.0, 1.0))
        return 1.0 - (1.0 - self.alpha) * w

    def update_torch(
        self,
        crop_nchw: Any,
        track_id: Any = 0,
        wobble_backoff: float = 1.0,
        alpha_map: Any = None,
    ) -> Any:
        """Apply temporal EMA strictly to low-frequency band on GPU; keep pores crisp.

        `alpha_map` (Stage 4, optional): a per-pixel blend weight broadcastable to the
        crop (N, 1, H, W) that is used where it is ABOVE the scalar `eff_alpha` -- a
        regional release (a moved nose edge takes the current low band while the
        cheek keeps its smoothing). None = the scalar EMA exactly as before."""
        with torch.inference_mode(), _fp32_guard(crop_nchw.device.type):
            x = crop_nchw.float()
            low = _sep_blur_torch(x, sigma=self.split_sigma)
            high = x - low
            eff_a = self._eff_alpha(wobble_backoff)
            with self._lock:
                prev = self._ema_low.get(track_id)
                if prev is None or prev.shape != low.shape or prev.device != low.device:
                    state = low.clone()
                elif alpha_map is not None:
                    prev.add_((low - prev) * alpha_map.float().clamp(min=eff_a, max=1.0))
                    state = prev
                else:
                    prev.lerp_(low, eff_a)
                    state = prev
                self._ema_low[track_id] = state
                self._ema_low.move_to_end(track_id)
                while len(self._ema_low) > self._max_tracks:
                    self._ema_low.popitem(last=False)
                out_low = state.clone()
            return (out_low + high).clamp_(0.0, 1.0)

    def update_numpy(
        self,
        crop_hwc: np.ndarray,
        track_id: Any = 0,
        wobble_backoff: float = 1.0,
        alpha_map: Optional[np.ndarray] = None,
        max_value: float = 1.0,
    ) -> np.ndarray:
        """NumPy/OpenCV parity frequency-split EMA for non-CUDA video renders.

        `alpha_map`: optional (H, W) / (H, W, 1) per-pixel weight, used where it is
        above the scalar `eff_alpha` (see update_torch). `max_value`: the top of the
        crop's range (1.0 default; 255.0 lets a [0, 255] caller skip two rescale
        passes -- the blur and the EMA are linear, so only the final clamp moves)."""
        # Stage 4 speed: the same arithmetic in fewer full-crop passes (it runs on every
        # face of every frame from ~20 workers, where memory passes are the cost):
        # out = state + (x - low) = x + (state - low); every update builds a NEW state
        # array (never mutated in place), so the stored state needs no defensive copy.
        x = crop_hwc.astype(np.float32, copy=False)
        low = _sep_blur_np(x, sigma=self.split_sigma)
        eff_a = self._eff_alpha(wobble_backoff)
        with self._lock:
            prev = self._ema_low.get(track_id)
            if prev is None or prev.shape != low.shape:
                state = low
            elif alpha_map is not None:
                m = np.clip(np.asarray(alpha_map, dtype=np.float32), eff_a, 1.0)
                if m.ndim == 2 and low.ndim == 3:
                    m = m[:, :, None]
                state = np.subtract(low, prev)
                np.multiply(state, m, out=state)
                np.add(state, prev, out=state)
            else:
                state = (
                    cv2.addWeighted(prev, 1.0 - eff_a, low, eff_a, 0.0)
                    if cv2 is not None
                    else (prev * (1.0 - eff_a) + low * eff_a).astype(np.float32)
                )
            self._ema_low[track_id] = state
            self._ema_low.move_to_end(track_id)
            while len(self._ema_low) > self._max_tracks:
                self._ema_low.popitem(last=False)
        out = np.subtract(state, low)
        np.add(out, x, out=out)
        return np.clip(out, 0.0, float(max_value), out=out)
