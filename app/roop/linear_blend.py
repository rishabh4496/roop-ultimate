"""Alpha blending of BGR crops in (approximately) LINEAR LIGHT, rounded to nearest.

Every mask composite in the face pipeline (the matte paste into the frame, the
XSeg / RealityUX / SAM 2 crop composite, the paint / erase brush) used to mix
the two images' sRGB CODE VALUES and then cast the float result to uint8 by
TRUNCATION. Two defects, both strictly at the mask edge:

1. Gamma darkening. sRGB code values are not proportional to light, so a
   50 % mix of a bright and a dark pixel lands darker than either side's
   light would: black/white at alpha 0.5 is 128 in sRGB but 188 in linear
   light; skin 180 against hair 60 is 120 against 137. Wherever a soft matte
   edge meets a contrasting occluder (a hand, hair, a microphone) that reads
   as a dark fringe around it.
2. Truncation bias. ``float.astype(uint8)`` floors, so every partially masked
   pixel lost 0.5 level on average -- a second, uniform darkening of the very
   same band. Pixels at alpha 0 or 1 are integers and were never affected.

THE WORKING SPACE IS GAMMA 2.0, NOT THE EXACT sRGB CURVE -- a speed decision,
measured 2026-12-10. The exact IEC 61966-2-1 inverse needs a `pow(1/2.4)` and a
branch per pixel: on a 512 x 512 composite that cost 9.4 ms against the old sRGB
mix's 4.0 ms, and in the 600-frame regression render it showed up as +1 ms per
mask call and +1.6 ms per paste (the pipeline lost ~5%). Gamma 2.0 is a 256-entry
squaring LUT forward and one `cv2.sqrt` back: as fast as the old mix single
threaded, ~4 % slower with 20 workers. Over every pair of code values it lands a
mean 1.9 levels from the exact sRGB result (max 8-10) where the old sRGB mix was
12.4 off (max 60-73): black/white at 0.5 gives 180, skin/hair 134.

It is EXACT where the mask is 0 or 1 -- the square / square-root round trip returns
each of the 256 code values unchanged, for every pair (pinned exhaustively by
``tests/test_ultramax_stage2_fixes.py``) -- so only the transition band moves.
Float inputs (a paste after grain / illumination match) are squared directly, not
rounded first. NaN in the mask keeps the base; NaN in an image reads as 0.
``ROOP_LINEAR_BLEND=0`` restores the sRGB mix (still rounded, not truncated),
for A/B only.
"""
import os

import cv2
import numpy as np

# code value -> (v / 255)^2, the gamma-2.0 "linear" working value
SQUARE_LUT = ((np.arange(256, dtype=np.float64) / 255.0) ** 2).astype(np.float32)
_INV_255_SQ = 1.0 / (255.0 * 255.0)


def enabled():
    return os.environ.get('ROOP_LINEAR_BLEND', '1').strip().lower() not in (
        '0', 'off', 'false', 'no')


def exact():
    """ROOP_LINEAR_BLEND=exact: mix on the exact IEC 61966-2-1 curve
    (ultramax_realism.linear_alpha_blend_np, Stage 4) instead of gamma 2.0.
    Opt-in only: the 2026-12-10 measurement above (+1.6 ms per paste, ~5% of
    the pipeline) is why gamma 2.0 is the default."""
    return os.environ.get('ROOP_LINEAR_BLEND', '').strip().lower() == 'exact'


def blend_exact(top, base, alpha):
    """``blend`` on the exact sRGB curve: uint8 out, rounded. Same NaN rules."""
    from roop.processors.ultramax_realism import linear_alpha_blend_np
    a = _alpha3(alpha, top.shape)[:, :, :1]
    t = _float_img(top) * (1.0 / 255.0)
    b = _float_img(base) * (1.0 / 255.0)
    return cv2.convertScaleAbs(linear_alpha_blend_np(t, b, a), alpha=255.0)


# These run on every face of every frame from ~20 workers at once, where they are
# bound by MEMORY BANDWIDTH, not arithmetic: every full-image pass counts. So the
# range / NaN guards are one read-only `sum` (non-finite propagates through it) and
# the sanitising copy is made only when that finds something.

def _float_img(img):
    """float32 copy in [0, 255]; NaN -> 0 (np.clip keeps NaN, patchNaNs removes it)."""
    f = np.clip(np.asarray(img, dtype=np.float32), 0.0, 255.0)
    if not f.flags.writeable or not f.flags.c_contiguous:
        f = np.ascontiguousarray(f).copy()
    cv2.patchNaNs(f, 0.0)
    return f


def _to_work(img):
    """Image -> float32 gamma-2.0 working values (a new array).

    Out-of-range floats need no clip: the output conversion saturates, and a small
    negative (grain noise below black) squares to a value under one level.
    """
    if img.dtype == np.uint8:
        return cv2.LUT(np.ascontiguousarray(img), SQUARE_LUT)
    f = np.asarray(img, dtype=np.float32)
    if not np.isfinite(f.sum(dtype=np.float64)):
        f = _float_img(f)
    return cv2.multiply(f, f, scale=_INV_255_SQ)


def _alpha3(alpha, shape):
    """HxWx3 float32 weights in [0, 1]; NaN reads as 0 (keep the base)."""
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 3:
        a = a[:, :, 0]
    if a.shape != tuple(shape[:2]):
        raise ValueError(f'alpha {a.shape} does not match image {tuple(shape[:2])}')
    a = np.ascontiguousarray(a)
    lo, hi = float(a.min()), float(a.max())       # NaN propagates into both
    if not (0.0 <= lo and hi <= 1.0):
        a = np.clip(a, 0.0, 1.0)                  # a fresh array; NaN survives the clip ...
        cv2.patchNaNs(a, 0.0)                     # ... and is zeroed here
    return cv2.merge((a, a, a))


def blend(top, base, alpha):
    """``alpha * top + (1 - alpha) * base`` as uint8 BGR, mixed in gamma-2.0 light.

    ``top`` / ``base``: HxWx3, uint8 or float in [0, 255]. ``alpha``: HxW or HxWx1
    weight of ``top`` in [0, 1]. Returns a new uint8 array.
    """
    if top.shape != base.shape:
        raise ValueError(f'top {top.shape} and base {base.shape} differ')
    if exact():
        return blend_exact(top, base, alpha)
    a3 = _alpha3(alpha, top.shape)
    if not enabled():
        t = top if top.dtype == np.uint8 else _float_img(top)
        b = base if base.dtype == np.uint8 else _float_img(base)
        t = cv2.multiply(t, a3, dtype=cv2.CV_32F)
        b = cv2.multiply(b, cv2.subtract(np.ones_like(a3), a3), dtype=cv2.CV_32F)
        return cv2.convertScaleAbs(cv2.add(t, b))
    t = _to_work(top)
    b = _to_work(base)
    # b + a * (t - b): exact at a = 0 (b) and, after the rounding below, at a = 1
    # (t - b + b is t to within an ulp, i.e. ~1e-5 of a level).
    cv2.subtract(t, b, dst=t)
    cv2.multiply(t, a3, dst=t)
    cv2.add(t, b, dst=t)
    # No clamp at 0: an ulp-negative sum only occurs where t and b are ~0, its sqrt
    # is NaN, and the saturating conversion below turns NaN into 0 -- the right answer.
    cv2.sqrt(t, dst=t)
    return cv2.convertScaleAbs(t, alpha=255.0)   # saturating, rounds to nearest
