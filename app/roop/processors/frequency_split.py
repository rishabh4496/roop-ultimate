"""Dual-stream frequency splitting and Reinhard colour transfer.

Shared by `Enhance_UltraMax`'s dual-stream engine and driven directly by
`tests/test_restorers.py`. Kept out of the processor so the operators can be
graded on their own, without a GPU or a model load.

WHY A SPLIT AT ALL, in this repo's own measured terms. Two restorers are good
at different halves of the problem, and the numbers are already on record
(`Enhance_GPENRealistic`, high-frequency std carried through to the paste):

    swap input 2.67 | GPEN-256 2.82 | CodeFormer-512 4.11 | GPEN-512 5.14

GPEN-512 synthesises ~25% more high-frequency detail than CodeFormer. But
CodeFormer's discrete codebook is the better STRUCTURE prior -- it is what
draws a clean iris rim, a correct tooth boundary and symmetric lids -- and
GPEN is the model with the colour cast. Neither is strictly better, so taking
the low band from one and the high band from the other is not a stylistic
choice; it is picking each network's measured strength.

THE FILTER HAS TO BE EDGE-AWARE. A Gaussian split leaks structure across every
strong boundary, so the "high" band of a Gaussian split at a jawline carries
the jaw itself, and re-adding it at a gain > 1 is exactly the halo this project
already had to remove from UltraMax once (the sigma 1.0-2.5 band that drew a
second lower eyelid). A guided filter's band is bounded by the edges in its own
guide, so the high band carries pores and lashes and NOT the silhouette.

`cv2.ximgproc.guidedFilter` is contrib-only and is NOT present in the
opencv-python build this app ships (4.9.0, verified), so the filter is
implemented here on `cv2.boxFilter`. That is He et al. exactly, not an
approximation of it -- the O(1) box-filter formulation IS the published
algorithm.
"""

import cv2
import numpy as np

# Guard for the variance divisions below. Small enough not to bias `a` on real
# image variance, large enough that a perfectly flat patch cannot divide by 0.
_EPS = 1e-6
_SRGB = np.arange(256, dtype=np.float32) / 255.0
_LINEAR = np.where(_SRGB <= .04045, _SRGB / 12.92, ((_SRGB + .055) / 1.055) ** 2.4)


def guided_filter(image, radius=8, eps=0.04, guide=None):
    """Edge-preserving smoother (He et al. 2010), O(1) box-filter form.

    `image` float32 in [0, 1], HxW or HxWxC. `guide` defaults to `image`
    (self-guided), which is what the frequency split uses: each stream is
    smoothed by its own edges.

    `eps` is in the SQUARED units of the guide, so it only means "0.04" for a
    [0, 1] input, and getting that wrong fails SILENTLY IN BOTH DIRECTIONS.
    Feed it [0, 255] data and the variance term dominates everywhere, `a` -> 1,
    and the filter becomes the IDENTITY: `frequency_split` then computes
    `d - d == 0` and injects no detail at all while looking like it ran
    (measured: max |guided - box| = 120 levels on a step edge, i.e. nothing was
    smoothed). Push eps far the other way and `a` -> 0 and it degenerates to a
    plain box blur, whose high band carries the silhouette and rings. Callers
    here always normalise to [0, 1] first.
    """
    I = np.ascontiguousarray(image, dtype=np.float32)
    G = I if guide is None else np.ascontiguousarray(guide, dtype=np.float32)
    if G.shape[:2] != I.shape[:2]:
        raise ValueError("guide and image must share spatial dimensions")

    # ksize must be odd; radius is the half-width, matching the reference.
    k = (int(radius) * 2 + 1, int(radius) * 2 + 1)

    def _box(x):
        return cv2.boxFilter(x, -1, k, normalize=True,
                             borderType=cv2.BORDER_REFLECT)

    mean_G = _box(G)
    corr_G = _box(G * G)
    var_G = np.maximum(corr_G - mean_G * mean_G, 0.0)

    if guide is None:
        mean_I = mean_G
        cov = var_G
    else:
        mean_I = _box(I)
        cov = _box(G * I) - mean_G * mean_I

    a = cov / (var_G + float(eps) + _EPS)
    b = mean_I - a * mean_G
    return _box(a) * G + _box(b)


def carry_detail(image, temporal):
    """Keep the current linear-light structure and carry only flow-aligned detail."""
    flow, previous, current = temporal
    linear = _LINEAR[image]
    low = guided_filter(linear, radius=2, eps=.0008)
    high = linear - low
    luma = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
    old = previous.get("detail")
    if flow is None or old is None or old[0].shape != high.shape:
        current["detail"] = high, luma
        return image
    delta = np.abs(flow.warp(old[1], luma.shape) - luma)
    weight = (.8 * flow.weight(luma.shape) * np.clip((.025 - delta) / .018, 0, 1))[..., None]
    warped_high = flow.warp(old[0], luma.shape)
    high += weight * np.clip(warped_high - high, -.025, .025)
    current["detail"] = high, luma
    rgb = np.clip(low + high, 0.0, 1.0)
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1.0 / 2.4) - .055)
    return np.rint(srgb * 255.0).astype(np.uint8)


def frequency_split(structural, detail, radius=8, eps=0.04, gain=1.25,
                    clamp=None):
    """Low band from `structural`, high band from `detail`.

        I_low  = GuidedFilter(I_structural)
        I_high = I_detail - GuidedFilter(I_detail)
        out    = I_low + gain * I_high

    Both inputs are uint8 BGR of identical shape; the result is uint8 BGR.

    `clamp` bounds the injected high band in 0-255 levels BEFORE the gain.
    This is not cosmetic. The two streams are separate networks run on the same
    crop, so a feature can land a pixel apart between them; without a bound, a
    disagreement at a lash line or an iris rim is re-added at `gain` and reads
    as a double edge. Same reasoning -- and the same order of magnitude -- as
    `MergerMixin.apply_clarity`'s +-18 clamp, which exists to stop exactly this
    on the L channel. None disables it.
    """
    s = np.ascontiguousarray(structural, dtype=np.float32) / 255.0
    d = np.ascontiguousarray(detail, dtype=np.float32) / 255.0
    if s.shape != d.shape:
        raise ValueError(f"stream shape mismatch: {s.shape} vs {d.shape}")

    low = guided_filter(s, radius, eps)
    high = d - guided_filter(d, radius, eps)

    if clamp is not None:
        lim = float(clamp) / 255.0
        np.clip(high, -lim, lim, out=high)

    out = low + float(gain) * high
    return cv2.convertScaleAbs(out, alpha=255.0, beta=0.0)


def frequency_split_luma(structural, detail, radius=8, eps=0.04, gain=1.25,
                         clamp=None):
    """The split, but on LUMINANCE ONLY -- structure and texture are luma.

    MEASURED, and this is why it exists. The 3-channel `frequency_split`
    above, graded on 40 aligned crops of s1.mp4 against `Enhance_UltraMax`'s
    single-stream path:

        arm                       ms/face   chroma drift
        UltraMax single              40.0           0.45
        dual, 3-channel + Reinhard  151.9           1.79

    Two separate defects, both fixed here:

    1. COLOUR. Splitting in BGR injects the detail network's CHROMA high band
       as well as its luma, which is precisely GPEN's known pink/magenta cast
       arriving through the back door -- and a Reinhard transfer cannot undo
       it, because Reinhard matches global mean/std while the cast is
       per-pixel. Restoring luminance and taking chrominance from the crop is
       the operator that measures 0.44-0.45 on both GPEN processors, and it
       is what this uses.

    2. COST. Three channels of guided filter, run over both streams, is ~82 ms
       of host work on a 512 crop -- more than either network. Luminance is one
       channel, so the filter does a third of the work.

    Detail is not lost by going luma-only: a restorer's pore, lash and lip
    texture is luminance structure. Chroma high-frequency at these scales is
    mostly the network's own tint, which is the thing being removed.
    """
    s = np.ascontiguousarray(structural, dtype=np.uint8)
    d = np.ascontiguousarray(detail, dtype=np.uint8)
    if s.shape != d.shape:
        raise ValueError(f"stream shape mismatch: {s.shape} vs {d.shape}")

    s_l = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    d_l = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    low = guided_filter(s_l, radius, eps)
    high = d_l - guided_filter(d_l, radius, eps)
    if clamp is not None:
        lim = float(clamp) / 255.0
        np.clip(high, -lim, lim, out=high)

    # The new luminance, as a SIGNED OFFSET applied to the structural image.
    # A luminance-only edit is the same delta on all three channels, so this
    # moves brightness and leaves the structural stream's hue and saturation
    # exactly where they were -- the same identity `luma_only_recolour` uses.
    delta = ((low + float(gain) * high) - s_l) * 255.0
    out = s.astype(np.float32) + delta[:, :, None]
    return cv2.convertScaleAbs(out)




# Local energy of the log-quotient band (squared log units): below E0 the plate is at rest (pores, skin texture),
# above E1 it is creasing (laughter, squint). shortcut: set from synthetic creases, not a measured distribution of
# real plates; measure the distribution on real footage before tuning.
_CREASE_E0, _CREASE_E1 = 0.0008, 0.004


def quotient_detail(face_lin, plate_lin, regions, strength):
    """Expression micro-wrinkles from the plate, as a luminance QUOTIENT in linear light.

    The plate's log luminance minus its own guided-filter base is its crease band (crow's feet, nasolabial folds,
    forehead lines), with pores removed by a small blur. Where the band's local energy says the target is expressing
    (smoothstep between `_CREASE_E0` and `_CREASE_E1`) the face takes the plate's band in place of its own, inside the
    landmark `regions` (0..1), scaled by `strength`. A multiplicative change of all three channels: no hue shift, and
    a neutral plate adds nothing, so a resting face is not textured with the target's skin."""
    w = face_lin.shape[1]
    ys, xs = np.nonzero(regions > 1e-3)
    if ys.size == 0 or strength <= 0:
        return face_lin
    radius = max(2, int(round(0.025 * w)))
    pore = max(0.7, 0.004 * w)
    pad = 2 * radius
    sl = (slice(max(0, ys.min() - pad), ys.max() + 1 + pad), slice(max(0, xs.min() - pad), xs.max() + 1 + pad))

    def band(lin):
        y = np.log(np.maximum(lin[..., 0] * 0.0722 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.2126, 1e-3))
        y = y.astype(np.float32)
        return cv2.GaussianBlur(y - guided_filter(y, radius, eps=0.002), (0, 0), pore)

    plate_band = band(plate_lin[sl])
    # The energy is a broad local mean: taken on a quarter grid, which is all its blur leaves anyway.
    hh, ww = plate_band.shape
    quarter = (max(1, ww // 4), max(1, hh // 4))
    energy = cv2.resize(cv2.GaussianBlur(cv2.resize(plate_band * plate_band, quarter, interpolation=cv2.INTER_AREA),
                                         (0, 0), 0.0075 * w), (ww, hh), interpolation=cv2.INTER_LINEAR)
    t = np.clip((energy - _CREASE_E0) / (_CREASE_E1 - _CREASE_E0), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    delta = np.clip((plate_band - band(face_lin[sl])) * gate * regions[sl] * float(strength), -0.4, 0.4)
    out = face_lin.copy()
    out[sl] = face_lin[sl] * np.exp(delta)[..., None]
    return out
