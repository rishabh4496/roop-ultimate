"""Bounded, plate-aware pasting for Stage 4."""

from dataclasses import dataclass

import cv2
import numpy as np

from roop import color_engine, linear_blend
from roop.mask_engine import REGIONS, MaskBundle, fit_mask
from roop.stage4_settings import Stage4Settings


@dataclass(frozen=True)
class Stage4Layer:
    settings: Stage4Settings
    masks: MaskBundle
    alpha: np.ndarray
    aligned_plate: np.ndarray
    plate: np.ndarray
    options: object = None              # ProcessOptions: the Stage 5/6 flags
    eye_gates: tuple = (1.0, 1.0)       # Stage 3 per-eye pose gates, image-left eye first
    hair_alpha: object = None           # Optional (alpha_roi, roi_box) from Mask_HairMatte
    glasses_labels: object = None       # Optional BiSeNet label map for eyeglass_preserver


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


def crop_grade(face, aligned_plate, bundle, alpha, points, settings, options=None, eye_gates=(1.0, 1.0)):
    def flag(key):
        return bool(getattr(options, key, False))

    h, w = face.shape[:2]
    plate = cv2.resize(aligned_plate, (w, h), interpolation=cv2.INTER_LINEAR)
    weight = fit_mask(alpha, (h, w))
    skin = (fit_mask(bundle.skin, (h, w)) >= .999) & (weight > .7)
    result = color_engine.transfer(face, plate, skin, settings.color_mode)
    undertone = flag("skin_undertone_continuity") and bundle.labels is not None
    wrinkles = flag("expression_micro_wrinkles") and settings.dynamic_detail > 0
    shadow, catchlights = flag("hdr_cast_shadow_transfer"), flag("corneal_catchlight_transfer")
    has_grades = bundle.labels is not None and any(any(grade) for grade in settings.grades.values())
    if wrinkles or settings.dynamic_detail <= 0:
        try:
            from roop import gpu_compositor, hdr_pipeline
            if gpu_compositor.is_enabled():
                wr = None
                if wrinkles:
                    found = color_engine.wrinkle_regions((h, w), points)
                    wr = found[0] if found is not None else None
                ew = _eye_weight(bundle.labels, (h, w), points, eye_gates) if (catchlights and bundle.labels is not None) else None
                out_gpu = gpu_compositor.crop_grade_gpu(
                    result, plate, weight, skin, alpha, bundle.labels,
                    lighting=settings.lighting,
                    undertone=undertone,
                    detail=settings.dynamic_detail,
                    peak=hdr_pipeline.view_headroom(),
                    shadow=shadow,
                    wrinkle_regions_np=wr,
                    eye_weight_np=ew,
                    return_uint8=not has_grades,
                )
                if out_gpu is not None:
                    if has_grades:
                        labels = cv2.resize(bundle.labels, (w, h), interpolation=cv2.INTER_NEAREST)
                        out_gpu = color_engine.grade_regions(out_gpu, labels, weight, settings.grades)
                        return np.rint(out_gpu).clip(0, 255).astype(np.uint8)
                    return out_gpu
        except Exception as exc:
            from roop.degrade import swallowed as _swallowed
            _swallowed("roop/compositor.py:crop_grade", exc, "CPU fallback")
    result = color_engine.match_lighting(result, plate, skin, settings.lighting)
    if undertone:
        from roop.light_harmonizer import undertone_continuity
        result = undertone_continuity(result, plate, alpha, bundle.labels)
    if not wrinkles:
        result = color_engine.expression_detail(result, plate, skin, points, settings.dynamic_detail)
    if shadow or wrinkles or catchlights:
        result = _linear_light(result, plate, bundle, weight, skin, points, settings.dynamic_detail,
                               shadow=shadow, wrinkles=wrinkles, catchlights=catchlights, eye_gates=eye_gates)
    if has_grades:
        labels = cv2.resize(bundle.labels, (w, h), interpolation=cv2.INTER_NEAREST)
        result = color_engine.grade_regions(result, labels, weight, settings.grades)
    return np.rint(result).clip(0, 255).astype(np.uint8)


def _eye_weight(labels, shape, points, gates):
    """Parser eye classes, eroded off the lash line and tear duct and feathered, times each eye's pose gate."""
    eyes = cv2.erode(np.isin(labels, REGIONS["eyes"]).astype(np.uint8), np.ones((3, 3), np.uint8))
    soft = cv2.resize(cv2.GaussianBlur(eyes.astype(np.float32), (0, 0), 1.0), shape[::-1],
                      interpolation=cv2.INTER_LINEAR)
    if points is not None and min(gates) < 1.0:
        mid = 0.5 * (float(points[0][0]) + float(points[1][0]))
        soft *= np.where(np.arange(shape[1]) < mid, gates[0], gates[1]).astype(np.float32)[None, :]
    return soft


def _linear_light(result, plate, bundle, weight, skin, points, detail, *, shadow, wrinkles, catchlights, eye_gates):
    """Stage 5 photometric ops in linear FP32 light: decoded once through the session's own view curve
    (BT.1886, plus the HDR roll-off inside a managed HDR session) and encoded once through its inverse."""
    from roop import hdr_color, hdr_pipeline

    peak = hdr_pipeline.view_headroom()
    shape = skin.shape
    try:
        from roop import gpu_compositor
        if gpu_compositor.is_enabled():
            wr = None
            if wrinkles:
                found = color_engine.wrinkle_regions(shape, points)
                wr = found[0] if found is not None else None
            ew = _eye_weight(bundle.labels, shape, points, eye_gates) if (catchlights and bundle.labels is not None) else None
            out_gpu = gpu_compositor.linear_light_gpu(
                result, plate, weight, skin, detail,
                peak=peak, shadow=bool(shadow),
                wrinkle_regions_np=wr, eye_weight_np=ew,
            )
            if out_gpu is not None:
                return out_gpu
    except Exception as exc:
        from roop.degrade import swallowed as _swallowed
        _swallowed("roop/compositor.py:_linear_light", exc, "CPU fallback")
    face_lin = hdr_color.view_to_linear(result, peak)
    plate_lin = hdr_color.view_to_linear(plate, peak)
    if shadow:
        from roop.light_harmonizer import shading_ratio_transfer
        face_lin = shading_ratio_transfer(face_lin, plate_lin, skin, weight, peak=peak)
    if wrinkles:
        found = color_engine.wrinkle_regions(shape, points)
        if found is not None:
            from roop.processors.frequency_split import quotient_detail
            safe = cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            face_lin = quotient_detail(face_lin, plate_lin, found[0] * safe, detail)
    if catchlights and bundle.labels is not None:
        from roop.eyelid_preserver import transfer_catchlights
        face_lin = transfer_catchlights(face_lin, plate_lin,
                                        _eye_weight(bundle.labels, shape, points, eye_gates) * weight)
    return hdr_color.linear_to_view(face_lin, peak)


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


def _grain(source, target, skin, target_skin, strength, seed, curve=False):
    if np.count_nonzero(skin) < 32 or strength <= 0:
        return source
    src = cv2.cvtColor(source, cv2.COLOR_BGR2YCrCb)
    dst = cv2.cvtColor(target, cv2.COLOR_BGR2YCrCb)

    def deviation(image, where):
        residual = (image - cv2.GaussianBlur(image, (3, 3), .7))[where]
        return 1.4826 * np.median(np.abs(residual - np.median(residual, axis=0)), axis=0)

    if curve and np.count_nonzero(target_skin) >= 32:
        # Sensor noise rises in the shadows: luma and chroma sigma per brightness bin, interpolated per pixel.
        from roop.grain_match import CURVE_BINS, noise_curve
        level_src = cv2.GaussianBlur(src[..., 0], (0, 0), 2.0)
        level_dst = cv2.GaussianBlur(dst[..., 0], (0, 0), 2.0)
        edges = np.quantile(level_dst[target_skin], np.linspace(0.0, 1.0, CURVE_BINS + 1))
        source_curve = noise_curve(src - cv2.GaussianBlur(src, (3, 3), .7), level_src, skin, edges)
        target_curve = noise_curve(dst - cv2.GaussianBlur(dst, (3, 3), .7), level_dst, target_skin, edges)
        add = np.minimum(5.0, np.sqrt(np.maximum(0, target_curve ** 2 - source_curve ** 2)) * strength)
        if not np.any(add > .05):
            return source
        centres = 0.5 * (edges[:-1] + edges[1:])
        sigma = np.stack([np.interp(level_src, centres, add[:, c]) for c in range(3)], axis=-1)
    else:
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


def _chromatic(source, target, where):
    """Give the paste the plate's local lateral chromatic aberration (B and R offsets against G). The swap is a
    network output resampled from an aligned crop, so it carries none of its own: the plate's offset is applied
    whole."""
    from roop.grain_match import lateral_shift

    out = None
    for c, d in zip((0, 2), lateral_shift(target, where)):
        if d is None or not 0.1 <= float(np.hypot(*d)) <= 3.0:
            continue
        if out is None:
            out = np.array(source, dtype=np.float32)
        out[..., c] = cv2.warpAffine(out[..., c], np.float32([[1, 0, d[0]], [0, 1, d[1]]]),
                                     out.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return source if out is None else out


def camera_match(source, target, skin, neck, *, acuity, grain, seed, lens=False):
    """Estimate acuity and noise from visible skin at the actual paste scale.

    `lens` (camera_lens_grain_match): the PSF is solved against the plate's head / neck skin with a depth-of-field
    falloff (motion_blur.match_defocus), grain follows the plate's brightness-dependent luma + chroma curve, and the
    plate's local lateral chromatic aberration is applied."""
    kernel = np.ones((5, 5), np.uint8)
    safe = cv2.erode(skin.astype(np.uint8), kernel).astype(bool)
    reference = cv2.erode((skin | neck).astype(np.uint8), kernel).astype(bool)
    if not lens:
        out = _acuity(source, target, safe, acuity)
        return _grain(out, target, safe, reference, grain, seed)
    from roop.motion_blur import match_defocus

    out = match_defocus(source, target, safe, reference, acuity)
    out = _grain(np.asarray(out, np.float32), target, safe, reference, grain, seed, curve=True)
    return _chromatic(out, target, reference)
