"""Eyeglass frame, nose-pad, subtle lens tint & linear specular glare preservation.

Short-circuits in < 0.05 ms when no spectacles are detected (`has_glasses_fast`).
When spectacles are present, refines BiSeNet class 6 (`GLASSES_CLASS`) with
photographic frame-edge geometry, composites the original rims/bridge/nose-pads
over the swapped face, and transfers subtle lens tint + additive linear-space
specular glare peaks over the swapped eyes so eyes sit naturally behind glass.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

import roop.globals
from roop import hdr_color
from roop.processors.Mask_FaceParser import (
    GLASSES_CLASS,
    _EYE_CLASSES,
    _MAX_GLASSES_FRAC,
    _MIN_GLASSES_PX,
    _eye_socket,
)
from roop.processors.frequency_split import guided_filter

_STRIDE_FAST = 4


def eyeglass_preservation_enabled(mode: Optional[str] = None) -> bool:
    if mode is None:
        mode = getattr(roop.globals, "eyeglass_preservation", "auto")
    return str(mode or "auto").strip().lower() not in ("0", "off", "false", "no", "none")


def has_glasses_fast(labels: Optional[np.ndarray], mode: Optional[str] = None) -> bool:
    """~0.013 ms pre-check on 512x512 labels; short-circuits immediately when absent."""
    if labels is None or not eyeglass_preservation_enabled(mode):
        return False
    arr = np.asarray(labels)
    if arr.ndim != 2 or arr.size == 0:
        return False
    return bool((arr[::_STRIDE_FAST, ::_STRIDE_FAST] == GLASSES_CLASS).any())


def detect_eyeglass_geometry(
    plate_bgr: np.ndarray,
    labels: np.ndarray,
    *,
    crop_size: Optional[int] = None,
    mode: str = "arcface",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return `(frame_alpha, lens_mask)` at `plate_bgr.shape[:2]`, or `(None, None)`.

    `frame_alpha`: opaque eyeglass rims, bridge, and nose-pads (`1.0` = keep plate).
    `lens_mask`: translucent lens interiors (`1.0` = inside lens, excluding rims).
    """
    if plate_bgr is None or plate_bgr.size == 0 or labels is None or np.asarray(labels).size == 0:
        return None, None
    h, w = plate_bgr.shape[:2]
    if h < 8 or w < 8:
        return None, None
    lbl = labels if labels.shape[:2] == (h, w) else cv2.resize(
        labels, (w, h), interpolation=cv2.INTER_NEAREST)
    gl = (lbl == GLASSES_CLASS).astype(np.uint8)
    n = int(gl.sum())
    min_px = max(32, int(round(_MIN_GLASSES_PX * (h * w) / (512.0 * 512.0))))
    if n < min_px or n > _MAX_GLASSES_FRAC * gl.size:
        return None, None

    csize = int(crop_size or w)
    socket = _eye_socket((h, w), csize, mode=mode)
    if socket is None:
        return None, None
    eyes = np.isin(lbl, _EYE_CLASSES).astype(np.uint8)
    if eyes.any():
        socket = socket | eyes

    # Morphological black-hat / top-hat + edge magnitude isolate thin dark or
    # metallic rims, bridge, and nose-pads inside/along the class-6 glasses blob
    # without claiming translucent lens interiors outside the eye socket.
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_hat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    gl_band = cv2.dilate(gl, k_rim, iterations=1)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx * gx + gy * gy)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_hat)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_hat)
    rim_contrast = np.maximum(blackhat, tophat)

    inner_eye = cv2.erode(socket, k_rim, iterations=1)
    support = cv2.bitwise_and(gl_band, 1 - inner_eye).astype(np.float32)
    band_edges = edge_mag * support
    band_contrast = rim_contrast * support

    # Thin outer border / bridge fallback for low-contrast or rimless frames.
    thin_border = cv2.bitwise_and(gl, 1 - cv2.erode(gl, k_rim, iterations=1))
    thin_prior = cv2.bitwise_and(thin_border, 1 - socket).astype(np.float32)

    max_c = float(band_contrast.max())
    max_e = float(band_edges.max())
    if max_c > 0.08:
        rim_seed = np.clip(band_contrast / max(0.18, 0.45 * max_c), 0.0, 1.0)
        if max_e > 1e-4:
            rim_seed = np.maximum(rim_seed, np.clip(band_edges / max(0.25, 0.65 * max_e), 0.0, 1.0) * 0.7)
    elif max_e > 1e-4:
        rim_seed = np.maximum(thin_prior * 0.85, np.clip(band_edges / max(0.18, 0.45 * max_e), 0.0, 1.0))
    else:
        rim_seed = thin_prior

    # Snap frame mask cleanly to photographic rim boundaries with guided filter.
    r_gf = max(1, int(round(min(h, w) / 256.0)))
    frame_alpha = np.clip(guided_filter(rim_seed, radius=r_gf, eps=1e-3, guide=gray), 0.0, 1.0)
    # Never let the opaque frame cover the inner eye aperture.
    eye_guard = cv2.GaussianBlur((1 - inner_eye).astype(np.float32), (0, 0), max(1.0, r_gf * 0.75))
    frame_alpha = np.clip(frame_alpha * eye_guard, 0.0, 1.0).astype(np.float32)

    lens_bin = ((gl > 0) & (frame_alpha < 0.35)).astype(np.float32)
    lens_mask = np.clip(cv2.GaussianBlur(lens_bin, (0, 0), max(1.0, min(h, w) / 256.0)), 0.0, 1.0).astype(np.float32)
    lens_mask *= (1.0 - frame_alpha)

    if float(frame_alpha.max()) < 0.05 and float(lens_mask.max()) < 0.05:
        return None, None
    return frame_alpha, lens_mask


def preserve_eyeglasses(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    labels: Optional[np.ndarray],
    *,
    mode: Optional[str] = None,
    crop_size: Optional[int] = None,
    headroom: float = 1.0,
    frame_alpha: Optional[np.ndarray] = None,
    lens_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Preserve target eyeglass frames, nose-pads, lens tint, and linear specular glare.

    Short-circuits in < 0.05 ms when no spectacles are present.
    """
    if swapped_bgr is None or target_bgr is None:
        return swapped_bgr
    if frame_alpha is None and not has_glasses_fast(labels, mode=mode):
        return swapped_bgr

    h, w = swapped_bgr.shape[:2]
    tgt = target_bgr if target_bgr.shape[:2] == (h, w) else cv2.resize(
        target_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    if frame_alpha is None or lens_mask is None:
        frame_alpha, lens_mask = detect_eyeglass_geometry(tgt, labels, crop_size=crop_size)
    if frame_alpha is None:
        return swapped_bgr

    swapped_lin = hdr_color.view_to_linear(swapped_bgr, headroom).astype(np.float32)
    plate_lin = hdr_color.view_to_linear(tgt, headroom).astype(np.float32)

    out_lin = swapped_lin.copy()
    rec709 = np.array([[0.0722, 0.7152, 0.2126]], np.float32)

    # 1. Subtle lens tint + additive linear-space specular lens glare.
    if lens_mask is not None and float(lens_mask.max()) > 0.05:
        lm = lens_mask if lens_mask.shape[:2] == (h, w) else cv2.resize(
            lens_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        ys, xs = np.nonzero(lm > 0.2)
        if ys.size >= 16:
            sl = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
            p_sub = plate_lin[sl]
            s_sub = out_lin[sl]
            lm_sub = lm[sl]

            p_luma = cv2.transform(p_sub, rec709)
            sigma_g = max(2.0, 0.04 * w)
            surround = cv2.GaussianBlur(p_luma, (0, 0), sigma_g)
            # Specular glare: bright peaks above local lens surround (or high-intensity reflection).
            glare_ratio = p_luma / np.maximum(surround, 0.04)
            glare_mask = np.clip((glare_ratio - 1.25) / 0.35, 0.0, 1.0) * (p_luma > 0.25)
            # Also catch broad studio glare patches whose intensity exceeds swapped eye skin.
            broad_glare = np.clip((p_luma - 0.65) / 0.20, 0.0, 1.0)
            glare_w = np.maximum(glare_mask, broad_glare) * lm_sub

            # Subtle lens tint estimated from non-glare, non-dark-pupil lens pixels.
            s_luma = cv2.transform(s_sub, rec709)
            tint_sample = (lm_sub > 0.5) & (glare_w < 0.2) & (p_luma > 0.04) & (s_luma > 0.04)
            if int(tint_sample.sum()) >= 16:
                p_med = np.median(p_sub[tint_sample], axis=0)
                s_med = np.median(s_sub[tint_sample], axis=0)
                tint = np.clip(p_med / np.maximum(s_med, 1e-4), 0.55, 1.05).astype(np.float32)
                # Keep tint subtle so swapped irises remain crisp behind glass.
                tint_blend = 0.45 * lm_sub[..., None]
                s_sub = s_sub * ((1.0 - tint_blend) + tint_blend * tint[None, None, :])

            # Additive linear-space specular lens glare transfer over swapped eyes.
            lack = np.maximum(p_sub - s_sub, 0.0)
            out_lin[sl] = s_sub + glare_w[..., None] * lack

    # 2. Composite original target eyeglass rims, bridge, and nose-pads over swapped face.
    fa = frame_alpha if frame_alpha.shape[:2] == (h, w) else cv2.resize(
        frame_alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    fa3 = np.clip(fa, 0.0, 1.0)[..., None]
    out_lin = out_lin * (1.0 - fa3) + plate_lin * fa3

    out_view = hdr_color.linear_to_view(out_lin, headroom)
    return np.clip(np.rint(out_view), 0, 255).astype(np.uint8)
