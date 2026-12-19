"""Masked color, lighting and expression shading for aligned BGR crops."""

import cv2
import numpy as np

def limit_delta(image, delta):
    """Compress the displacement as a unit when it would leave the gamut."""
    if delta.shape[-1] == 1:
        darkest, brightest = image.min(axis=-1, keepdims=True), image.max(axis=-1, keepdims=True)
        return image + np.clip(delta, -darkest, 255.0 - brightest)
    headroom = np.where(delta > 0, 255.0 - image, image)
    scale = np.where(np.abs(delta) > 1e-6,
                     headroom / np.maximum(np.abs(delta), 1e-6), 1.0)
    return image + delta * np.clip(scale.min(axis=-1, keepdims=True), 0, 1)


def _matrix_root(matrix, power):
    values, axes = np.linalg.eigh(matrix)
    return (axes * np.maximum(values, 1e-6) ** power) @ axes.T


def _mkl(samples, target):
    # A two-code-value variance floor regularizes flat and monochromatic plates.
    ridge = 4.0 * np.eye(3)
    source_cov = np.cov(samples, rowvar=False) + ridge
    target_cov = np.cov(target, rowvar=False) + ridge
    root = _matrix_root(source_cov, .5)
    inv = _matrix_root(source_cov, -.5)
    transform = inv @ _matrix_root(root @ target_cov @ root, .5) @ inv
    return (samples - samples.mean(axis=0)) @ transform + target.mean(axis=0)


def _quantile_map(values, reference, query):
    quantiles = np.linspace(0.0, 1.0, 129)
    xp, first, counts = np.unique(np.quantile(values, quantiles),
                                  return_index=True, return_counts=True)
    cumulative = np.r_[0.0, np.quantile(reference, quantiles).cumsum()]
    yp = (cumulative[first + counts] - cumulative[first]) / counts
    return np.interp(query, xp, yp) + query - np.clip(query, xp[0], xp[-1])


def _iterative(samples, target, mode):
    rng = np.random.default_rng(1337)
    out = samples - samples.mean(axis=0)
    centre = target.mean(axis=0)
    target = target - centre
    for _ in range(6):
        if mode == "SOT":
            # Average scalar transports over independently sampled unit slices.
            axes = rng.standard_normal((3, 6))
            axes /= np.linalg.norm(axes, axis=0)
            gain = .65 * 3 / axes.shape[1]
        else:
            # IDT remaps all components of a randomly rotated orthogonal basis.
            axes, _ = np.linalg.qr(rng.standard_normal((3, 3)))
            gain = .8
        projected, desired = out @ axes, target @ axes
        delta = np.column_stack([_quantile_map(p, t, p) - p
                                 for p, t in zip(projected.T, desired.T)])
        out += (delta @ axes.T) * gain
    return out - out.mean(axis=0) + centre


def _reinhard(source, target):
    src = cv2.cvtColor(source[None] / 255.0, cv2.COLOR_BGR2LAB)[0]
    dst = cv2.cvtColor(target[None] / 255.0, cv2.COLOR_BGR2LAB)[0]
    gain = np.clip(dst.std(axis=0) / np.maximum(1.0, src.std(axis=0)), .5, 2.0)
    lab = (src - src.mean(axis=0)) * gain + dst.mean(axis=0)
    # Float Lab -> XYZ -> sRGB without channel-wise clipping.
    fy = (lab[:, 0] + 16) / 116
    f = np.column_stack((fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200))
    xyz = np.where(f > 6 / 29, f ** 3, (f - 4 / 29) * (3 * (6 / 29) ** 2))
    xyz *= [0.95047, 1.0, 1.08883]
    rgb = xyz @ np.array([[3.2404542, -0.9692660, 0.0556434],
                          [-1.5371385, 1.8760108, -0.2040259],
                          [-0.4985314, 0.0415560, 1.0572252]])
    return 255 * np.where(rgb > .0031308, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4)
                          - .055, 12.92 * rgb)[:, ::-1]


def transfer(source, target, skin, mode="DFL_MKL"):
    """Fit and apply the transfer exclusively on paired, valid skin samples."""
    image = source.astype(np.float32)
    mode = str(mode).upper()
    if mode == "NONE" or np.count_nonzero(skin) < 16:
        return image
    src, dst = image[skin], target[skin].astype(np.float32)
    if mode == "DFL_MKL":
        mapped = _mkl(src, dst)
    elif mode == "HM_MVGD_CFG":
        gaussian = _mkl(src, dst)
        histogram = np.column_stack([_quantile_map(p, t, p) for p, t in
                                     zip(gaussian.T, dst.T)])
        mapped = gaussian * .55 + histogram * .45
    elif mode in ("RCT", "LAB_REINHARD"):
        mapped = _reinhard(src, dst)
    elif mode in ("SOT", "IDT"):
        mapped = _iterative(src, dst, mode)
    else:
        raise ValueError(f"Unknown Stage 4 color mode: {mode}")

    distance = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.minimum(distance[skin] / max(1.0, .008 * min(skin.shape)), 1.0)
    image[skin] = limit_delta(src, (mapped - src).astype(np.float32) * weight[:, None])
    return image


def _luma(image):
    return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)


def _masked_low(luma, weights, sigma):
    fields = cv2.merge((luma * weights, weights))
    size = fields.shape[1::-1]
    shrink = min(4, max(1, int(sigma / 3)))
    if shrink > 1:
        fields = cv2.resize(fields, tuple(max(1, d // shrink) for d in size),
                            interpolation=cv2.INTER_AREA)
    fields = cv2.GaussianBlur(fields, (0, 0), sigma / shrink)
    if shrink > 1:
        fields = cv2.resize(fields, size, interpolation=cv2.INTER_LINEAR)
    low, norm = cv2.split(fields)
    return np.divide(low, norm, out=luma.copy(), where=norm > 1e-4)


def match_lighting(source, target, skin, strength=.6):
    """Transfer broad shadows and a bounded soft specular band."""
    if strength <= 0 or not skin.any():
        return source
    src, dst = _luma(source), _luma(target)
    weights = skin.astype(np.float32)
    sigma = max(2.0, min(skin.shape) * .065)
    low_src, low_dst = (_masked_low(y, weights, sigma) for y in (src, dst))
    shadow = np.clip(low_dst - low_src, -40, 40)
    highlight_scale = max(1.0, sigma * .22)
    spec = (_masked_low(dst, weights, highlight_scale) - low_dst
            - _masked_low(src, weights, highlight_scale) + low_src)
    spec = np.clip(spec, 0, 12) * np.clip((dst - 155) / 80, 0, 1)
    edge = np.minimum(cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 3) / 3, 1)
    return limit_delta(source, ((shadow + spec * .25) * edge * strength)[..., None])


def wrinkle_regions(shape, kps):
    """Soft landmark bands where expression creases form (crow's feet, under-eye, glabella, nasolabial folds).
    Returns (regions 0..1, inter-eye width), or None without a usable eye line."""
    if kps is None:
        return None
    eye_l, eye_r, nose, lip_l, lip_r = np.asarray(kps, dtype=np.float32)
    axis = eye_r - eye_l
    width = float(np.linalg.norm(axis))
    if width < 4:
        return None
    up = ((eye_l + eye_r) - (lip_l + lip_r)) * .5
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    regions = np.zeros(shape, np.float32)
    centres = (eye_l - axis * .19, eye_r + axis * .19,
               eye_l - up * .19, eye_r - up * .19,
               (eye_l + eye_r) * .5 + up * .23,
               (nose + lip_l) * .5 - axis * .16, (nose + lip_r) * .5 + axis * .16)
    for centre in centres:
        cv2.ellipse(regions, tuple(np.rint(centre).astype(int)),
                    (max(1, round(width * .21)), max(1, round(width * .13))),
                    angle, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(regions, (0, 0), max(1.0, width * .055)), width


def expression_detail(source, target, skin, kps, strength=.35):
    """Add bounded wrinkle-band luminance around landmarks."""
    if strength <= 0 or not skin.any():
        return source
    found = wrinkle_regions(skin.shape, kps)
    if found is None:
        return source
    regions, width = found
    safe_skin = cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8))
    gray = _luma(target)
    guide = _masked_low(gray, skin.astype(np.float32), max(1.5, width * .055))
    filled = np.where(skin, gray, guide)
    fine = cv2.GaussianBlur(filled, (0, 0), max(.65, width * .012))
    base = cv2.bilateralFilter(filled, 9, 12.0, max(1.4, width * .045))
    wrinkle = np.clip(fine - base, -10, 10) * regions * safe_skin
    return limit_delta(source, wrinkle[..., None] * strength)


def grade_regions(source, labels, alpha, grades):
    """Apply RGB code offsets, exposure in stops and relative saturation."""
    if labels is None:
        return source
    from roop.mask_engine import REGIONS

    out = source.copy()
    for region, (red, green, blue, exposure, saturation) in grades.items():
        if not any((red, green, blue, exposure, saturation)):
            continue
        classes = REGIONS["upper_lip"] + REGIONS["lower_lip"] if region == "lips" else REGIONS[region]
        mask = np.isin(labels, classes) & (alpha > 0)
        values = source[mask]
        lum = values @ np.array([.114, .587, .299], np.float32)
        graded = lum[:, None] + (values - lum[:, None]) * (1 + saturation)
        graded = graded * (2.0 ** (.5 * exposure)) + np.array([blue, green, red], np.float32)
        out[mask] = limit_delta(values, graded - values)
    return out
