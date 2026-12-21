"""Bounded, plate-aware pasting for Stage 4."""

from dataclasses import dataclass

import cv2
import numpy as np

from roop import color_engine, linear_blend
from roop.mask_engine import MaskBundle, fit_mask
from roop.stage4_settings import Stage4Settings


@dataclass(frozen=True)
class Stage4Layer:
    settings: Stage4Settings
    masks: MaskBundle
    alpha: np.ndarray
    aligned_plate: np.ndarray
    plate: np.ndarray


def laplacian_blend(source, target, alpha, levels=4):
    """Reconstruct on exact odd ROI sizes while honoring hard plate ownership."""
    if not 3 <= levels <= 5:
        raise ValueError("Laplacian levels must be between 3 and 5")
    a = fit_mask(alpha, target.shape[:2])
    if not a.any():
        return target.copy()
    a = a[..., None]
    source = np.asarray(source, dtype=np.float32)
    plate = np.asarray(target, dtype=np.float32)
    # Work in linear light, then anchor the reconstruction at exact alpha
    # endpoints so coarse pyramid levels cannot leak into protected pixels.
    s = linear_blend._to_work(source)
    t = linear_blend._to_work(plate)
    delta = s - t
    matte = a[..., 0]
    bands = []
    for _ in range(levels - 1):
        if min(matte.shape) < 3:
            break
        down = cv2.pyrDown(delta)
        up = cv2.pyrUp(down, dstsize=matte.shape[::-1])
        bands.append((delta - up) * matte[..., None])
        delta, matte = down, cv2.pyrDown(matte)
    mixed = delta * matte[..., None]
    for band in reversed(bands):
        mixed = cv2.pyrUp(mixed, dstsize=band.shape[1::-1]) + band
    soft = (s - t) * a
    mixed = t + soft + (mixed - soft) * (4 * a * (1 - a))
    # A local convex envelope eliminates pyramid ringing at a high-contrast
    # edge even when the ROI ends in the middle of the feather.
    mixed = np.clip(mixed, np.minimum(s, t), np.maximum(s, t))
    return cv2.convertScaleAbs(cv2.sqrt(mixed), alpha=255.0)


@dataclass(frozen=True)
class ProtectedResult:
    image: np.ndarray
    contributing: int   # pixels that took foreground or fill
    restored: int       # requested edits refused because the pixel was hard-protected or outside the allowed support


def _unit_map(name, value, shape):
    out = np.asarray(value, dtype=np.float32)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite {shape} map")
    return np.clip(out, 0.0, 1.0)


def _flag_map(name, value, shape, default):
    if value is None:
        return np.full(shape, default, bool)
    out = np.asarray(value, dtype=bool)
    if out.shape != shape:
        raise ValueError(f"{name} must be a {shape} map")
    return out


def protected_compose(plate, foreground, alpha, *, hard=None, soft=None, allowed=None, fill=None):
    """Protected-pixel algebra: J=(1-V)I+V*C on a permitted vacated sliver, then O=(1-A)J+A*F.

    A = alpha*(1-soft) and V = clip(T-S)*Q*(1-soft) are exactly zero on hard-protected or outside-allowed pixels,
    so those keep the plate bit for bit. Only contributing pixels are read from F and C: a NaN elsewhere is never
    multiplied, and a non-finite contributing pixel is rejected. `fill` is (target_skin, source_skin, confidence,
    fill_allowed, candidate) or None. Work is in the caller's working space; nothing is gamma-mixed here."""
    plate = np.asarray(plate)
    shape = plate.shape[:2]
    protected = _flag_map("hard", hard, shape, False)
    open_ = _flag_map("allowed", allowed, shape, True) & ~protected
    keep = 1.0 - (np.zeros(shape, np.float32) if soft is None else _unit_map("soft", soft, shape))
    want = _unit_map("alpha", alpha, shape)
    a = np.where(open_, want * keep, 0.0).astype(np.float32)
    v = np.zeros(shape, np.float32)
    asked = want > 0
    if fill is not None:
        target, source, conf, permit, candidate = fill
        t, s_, q = (_unit_map(n, x, shape) for n, x in (("target", target), ("source", source), ("confidence", conf)))
        v_want = np.clip(t - s_, 0.0, 1.0) * q * keep
        asked |= v_want > 0
        v = np.where(open_ & _flag_map("fill_allowed", permit, shape, False), v_want, 0.0).astype(np.float32)
    base = plate.astype(np.float32)
    joined = base.copy()
    vi = v > 0
    if vi.any():
        cand = np.asarray(candidate, dtype=np.float32)
        if cand.shape != base.shape or not np.isfinite(cand[vi]).all():
            raise ValueError("fill candidate is not finite where it contributes")
        joined[vi] = (1.0 - v[vi, None]) * base[vi] + v[vi, None] * cand[vi]
    out = joined
    ai = a > 0
    if ai.any():
        fg = np.asarray(foreground, dtype=np.float32)
        if fg.shape != base.shape or not np.isfinite(fg[ai]).all():
            raise ValueError("foreground is not finite where it contributes")
        out = joined.copy()
        out[ai] = (1.0 - a[ai, None]) * joined[ai] + a[ai, None] * fg[ai]
    changed = vi | ai
    result = plate.copy()
    if np.issubdtype(plate.dtype, np.integer):
        info = np.iinfo(plate.dtype)
        result[changed] = np.rint(out[changed]).clip(info.min, info.max).astype(plate.dtype)
    else:
        result[changed] = out[changed].astype(plate.dtype)
    return ProtectedResult(result, int(changed.sum()), int((asked & ~open_).sum()))


def warp_matte(alpha, matrix, shape, *, full_frame=False):
    """Inverse warp a crop matte to the smallest canvas covering its footprint."""
    h, w = shape[:2]
    if full_frame:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        ah, aw = alpha.shape
        corners = np.array([[[-1., -1.], [aw, -1.], [aw, ah], [-1., ah]]], np.float32)
        points = cv2.transform(corners, matrix)[0]
        low = np.floor(points.min(axis=0)).astype(int) - 3
        high = np.ceil(points.max(axis=0)).astype(int) + 4
        x0, y0 = np.clip(low, 0, [w, h])
        x1, y1 = np.clip(high, 0, [w, h])
    if x0 >= x1 or y0 >= y1:
        return None
    local = matrix.copy()
    local[:, 2] -= (x0, y0)
    matte = cv2.warpAffine(alpha, local, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
    return matte, int(x0), int(y0)


def crop_grade(face, aligned_plate, bundle, alpha, points, settings):
    h, w = face.shape[:2]
    plate = cv2.resize(aligned_plate, (w, h), interpolation=cv2.INTER_LINEAR)
    weight = fit_mask(alpha, (h, w))
    skin = (fit_mask(bundle.skin, (h, w)) >= .999) & (weight > .7)
    result = color_engine.transfer(face, plate, skin, settings.color_mode)
    result = color_engine.match_lighting(result, plate, skin, settings.lighting)
    result = color_engine.expression_detail(result, plate, skin, points, settings.dynamic_detail)
    if bundle.labels is not None and any(any(grade) for grade in settings.grades.values()):
        labels = cv2.resize(bundle.labels, (w, h), interpolation=cv2.INTER_NEAREST)
        result = color_engine.grade_regions(result, labels, weight, settings.grades)
    return np.rint(result).clip(0, 255).astype(np.uint8)


def _acuity(source, target, skin, strength):
    if np.count_nonzero(skin) < 32 or strength <= 0:
        return source
    src = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    dst = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    def energy(gray):
        # Denoise the metric so sensor grain does not read as sharp geometry.
        clean = cv2.GaussianBlur(gray, (3, 3), .65)
        return float(cv2.Laplacian(clean, cv2.CV_32F)[skin].var())
    ratio = (energy(dst) + .25) / (energy(src) + .25)
    if ratio >= .9:
        return source
    sigma = min(1.6, .45 + .9 * (1 - np.sqrt(ratio)))
    softened = cv2.GaussianBlur(source, (0, 0), sigma)
    # A dominant direction of plate gradients indicates lower acuity along
    # the orthogonal axis. Add a short directional pass only at high coherence.
    gx = cv2.Sobel(dst, cv2.CV_32F, 1, 0)[skin]
    gy = cv2.Sobel(dst, cv2.CV_32F, 0, 1)[skin]
    values, axes = np.linalg.eigh([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])
    if values[1] > 6 * (values[0] + 1):
        dx, dy = np.rint(axes[:, 0]).astype(int)
        kernel = np.zeros((3, 3), np.float32)
        kernel[1, 1] = .5
        kernel[1 + dy, 1 + dx] = kernel[1 - dy, 1 - dx] = .25
        softened = cv2.filter2D(softened, -1, kernel)
    return cv2.addWeighted(source, 1 - strength, softened, strength, 0)


def _grain(source, target, skin, target_skin, strength, seed):
    if np.count_nonzero(skin) < 32 or strength <= 0:
        return source
    src = cv2.cvtColor(source, cv2.COLOR_BGR2YCrCb)
    dst = cv2.cvtColor(target, cv2.COLOR_BGR2YCrCb)

    def deviation(image, where):
        residual = (image - cv2.GaussianBlur(image, (3, 3), .7))[where]
        return 1.4826 * np.median(np.abs(residual - np.median(residual, axis=0)), axis=0)

    source_sigma = deviation(src, skin)
    target_sigma = deviation(dst, target_skin)
    sigma = np.minimum(5.0, np.sqrt(np.maximum(0, target_sigma ** 2 - source_sigma ** 2)) * strength)
    if not np.any(sigma > .05):
        return source
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(src.shape, dtype=np.float32) * sigma.astype(np.float32)
    # The residual measurement observes a high-pass response; normalize the
    # synthesis by the L2 gain of the same impulse response.
    g = cv2.getGaussianKernel(3, .7).ravel()
    impulse = np.array([0.0, 1.0, 0.0])
    gain = np.linalg.norm(np.outer(impulse, impulse) - np.outer(g, g))
    noise /= gain
    y, cr, cb = np.moveaxis(noise, -1, 0)
    delta = np.stack((y + 1.773 * cb, y - .714 * cr - .344 * cb, y + 1.403 * cr), axis=-1)
    return color_engine.limit_delta(source, delta)


def camera_match(source, target, skin, neck, *, acuity, grain, seed):
    """Estimate acuity and noise from visible skin at the actual paste scale."""
    kernel = np.ones((5, 5), np.uint8)
    safe = cv2.erode(skin.astype(np.uint8), kernel).astype(bool)
    reference = cv2.erode((skin | neck).astype(np.uint8), kernel).astype(bool)
    out = _acuity(source, target, safe, acuity)
    return _grain(out, target, safe, reference, grain, seed)
