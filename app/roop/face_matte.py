"""Who owns a pixel on a turned face: the swap's own silhouette, not the target's.

Profile ghost audit (docs/audits/PROFILE_GHOST_AUDIT_2026-12-06.md), F1.

Every mask in the chain is cut to the TARGET's face: RealityUX/XSeg and the Face
Occluder segment the original crop, and the paste hull is built from the
target's landmarks. The pixels inside it are the SOURCE's face, which on a
turned head has a different silhouette - a longer or shorter nose, fuller or
thinner lips, another chin line. So at profile:

  region B  swap face where the target has none: the swap's nose tip and lips
            are clipped back to the target's outline (85-97% overwritten by
            the plate, measured);
  region A  target face where the swap has none: the swap passes its input
            through there, so the target's own nose tip / lip border stays,
            standing proud of the swapped profile;
  features  the paste hull's feather runs ACROSS nose and lips once they are
            the silhouette, so a share of the plate's nose shows through.

This module decides ownership once, from both silhouettes:

    matte = build_matte(plate_crop, swap_crop, yaw_deg=..., segment=...)
    keep  = matte.keep(keep)          # each "keep original" mask, before compositing
    crop  = matte.fill(crop)          # region A gets background, not the target face
    paste_upscale(..., extend=matte.extend)   # the paste matte covers what the swap owns

`segment(crop) -> keep map` (1 = not face, 0 = face, the XSeg convention) is the
seam: the live adapter is the mask engine's own XSeg, the tests use geometry.
`target_keep` passes the segmentation the mask engine already made of the plate,
so only the swap crop costs a segmenter call.

Bounded on purpose, because the segmenter is the weak link:
  * frontal heads are untouched (the result is the identity matte below |yaw| 25
    and ramps in to 45 degrees) - region B is 1-5% of a frontal face and the
    reported defect is a profile one;
  * B only grows OUTSIDE the target's filled silhouette, within a band of it, so a
    hand or hair strand enclosed by the face (a hole in the target mask) is never
    reclaimed; A only takes target face OUTSIDE the swap's filled silhouette, so
    the swap's open mouth or glasses (holes in the swap mask) are never filled;
  * a disagreement too large to be a silhouette difference (A over 20% of the
    face, B over 50%) is treated as a segmentation failure and ignored.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

import cv2
import numpy as np

#: |yaw| (degrees) where reconciliation starts, and where it is at full strength.
YAW_START = 25.0
YAW_FULL = 45.0

#: How far outside the target silhouette the swap may claim pixels (region B),
#: and how deep inside it region A is looked for, as fractions of the crop.
BAND_FRAC = 0.06

#: Above these shares of the target face the two silhouettes are not two faces
#: disagreeing about a nose; one of the segmentations failed.
MAX_A_SHARE = 0.20
MAX_B_SHARE = 0.50

#: Anti-alias for the ownership edges, in pixels at a 256 crop.
EDGE_SIGMA_256 = 1.2

#: How much more than the target's segmentation a mask must keep before the
#: excess counts as a protection (glasses frame, restored mouth, occluder).
EXTRA_FLOOR = 0.3

#: The target's silhouette rim (px at a 256 crop) where its segmentation is only
#: an edge, not a verdict: the swap's own face probability decides there.
RIM_FRAC_256 = 3.0

#: Feature cores (106-point indices): nose, mouth, and the two eyes.
_NOSE = [72, 73, 74, 86, 78, 79, 80, 85, 84]
_MOUTH = [52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55]
_EYE_L = [35, 41, 42, 39, 37, 36]
_EYE_R = [89, 95, 96, 93, 91, 90]
#: Feature core dilation, fraction of the crop.
FEATURE_PAD_FRAC = 0.04


def enabled() -> bool:
    """ROOP_FACE_MATTE=0 turns the module off (the A/B arm)."""
    import os
    return os.environ.get('ROOP_FACE_MATTE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def fill_enabled() -> bool:
    """ROOP_FACE_MATTE_FILL=1 turns on the region A background fill. Off by
    default: on real profiles it painted a background strip over the jaw (what is
    behind a jaw is neck, which an inpaint cannot know) and grey blobs under the
    lower lip (s6 f610, s7 f100, 2026-12-06), while the plate share it targets
    is not measurable from the composite weights at all."""
    import os
    return os.environ.get('ROOP_FACE_MATTE_FILL', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def strength_for_yaw(yaw_deg: float) -> float:
    a = abs(float(yaw_deg))
    if not np.isfinite(a):
        return 0.0
    return float(np.clip((a - YAW_START) / (YAW_FULL - YAW_START), 0.0, 1.0))


class FaceMatte:
    """Ownership corrections for one face in one frame. Crop space throughout.

    `own_swap`  where the swap owns pixels the target masks would keep (region B)
    `fill_alpha`/`fill_img`  region A and the background that replaces it
    `extend`    the share of the paste matte the swap must at least have
    The identity matte (`FaceMatte.none()`) changes nothing.
    """

    __slots__ = ('own_swap', 'fill_alpha', 'fill_img', 'extend', 'strength', 'reason',
                 'target_keep', '_sized')

    def __init__(self, own_swap=None, fill_alpha=None, fill_img=None, extend=None,
                 strength=0.0, reason='frontal', target_keep=None):
        self.target_keep = target_keep
        self._sized = {}
        self.own_swap = own_swap
        self.fill_alpha = fill_alpha
        self.fill_img = fill_img
        self.extend = extend
        self.strength = float(strength)
        self.reason = reason

    @classmethod
    def none(cls, reason='frontal'):
        return cls(reason=reason)

    @property
    def active(self) -> bool:
        return self.extend is not None

    def keep(self, keep_mask):
        """A "keep original" mask (1 = plate) with regions A and B handed to the
        (filled) swap crop.

        Only the target's SILHOUETTE is released. A mask engine keeps the plate
        for other reasons too - a glasses frame, a restored mouth, an occluder
        its segmenter saw and XSeg did not - and wherever the mask keeps more
        than the target's own segmentation does, that excess stays."""
        if (self.own_swap is None and self.fill_alpha is None) or keep_mask is None:
            return keep_mask
        m = np.asarray(keep_mask, dtype=np.float32)
        squeeze = m.ndim == 3
        m2 = m[..., 0] if squeeze else m
        own, kt = self._at(m2.shape)
        out = m2 * own                      # own holds 1 - ownership
        if kt is not None:
            # A protection is a mask keeping clearly MORE than the target's
            # segmentation. Differences under EXTRA_FLOOR are two soft edges
            # disagreeing (the occluder's hard step against XSeg's ramp), and
            # treating them as protections kept a quarter of region B.
            extra = m2 - kt
            extra *= 1.0 / (1.0 - EXTRA_FLOOR)
            np.maximum(out, extra, out=out)
        return out[..., None] if squeeze else out

    def _at(self, shape):
        """(1 - ownership, target keep + EXTRA_FLOOR) at `shape`, built once per size:
        keep() runs once per mask engine on the same 512 mask."""
        key = tuple(shape[:2])
        hit = self._sized.get(key)
        if hit is None:
            if self.own_swap is None:
                own = self.fill_alpha
            elif self.fill_alpha is None:
                own = self.own_swap
            else:
                own = np.maximum(self.own_swap, self.fill_alpha)
            inv = 1.0 - _fit(own, key)
            kt = None if self.target_keep is None else _fit(self.target_keep, key) + EXTRA_FLOOR
            hit = self._sized[key] = (inv, kt)
        return hit

    def fill(self, crop):
        """`crop` (swap or enhanced, any size) with region A replaced by background."""
        if self.fill_alpha is None or crop is None:
            return crop
        h, w = crop.shape[:2]
        a = _fit(self.fill_alpha, (h, w))[..., None]
        bg = self.fill_img
        if bg.shape[:2] != (h, w):
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        from roop import linear_blend
        if linear_blend.enabled():
            # Stage 4: mixed in LINEAR light (exact sRGB curve), not on code
            # values -- a bright skin crop meeting a dark background fill used
            # to leave a dark grey band along region A's soft edge. Exact at
            # a = 0 and 1. ROOP_LINEAR_BLEND=0 restores the code-value mix.
            from roop.processors.ultramax_realism import linear_alpha_blend_np
            out = linear_alpha_blend_np(bg.astype(np.float32) * (1.0 / 255.0),
                                        crop.astype(np.float32) * (1.0 / 255.0), a) * 255.0
        else:
            out = crop.astype(np.float32) * (1.0 - a) + bg.astype(np.float32) * a
        return np.clip(out + 0.5, 0, 255).astype(crop.dtype) if crop.dtype == np.uint8 else out.astype(crop.dtype)


def _fit(m, shape):
    if m.shape[:2] != tuple(shape[:2]):
        return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return m


def _filled(face):
    """`face` (bool) with every enclosed hole filled: the silhouette."""
    h, w = face.shape
    ff = np.ones((h + 2, w + 2), np.uint8)       # a background ring, so the seed reaches every side
    ff[1:-1, 1:-1] = (~face).astype(np.uint8)
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    return ff[1:-1, 1:-1] != 2


def _feature_cores(lm_crop, shape, pad_px):
    """Nose, mouth and both eye polygons of the TARGET, dilated, as one bool map."""
    out = np.zeros(shape, np.uint8)
    if lm_crop is None:
        return out > 0
    lm = np.asarray(lm_crop, np.float32)
    if lm.ndim != 2 or lm.shape[0] < 106 or not np.isfinite(lm).all():
        return out > 0
    for idx in (_NOSE, _MOUTH, _EYE_L, _EYE_R):
        pts = np.round(lm[idx, :2]).astype(np.int32)
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 255)
    if pad_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
        out = cv2.dilate(out, k)
    return out > 0


def _background_fill(plate, face_filled):
    """Inpaint the plate's face away from the surrounding background, at half size."""
    h, w = plate.shape[:2]
    hh, ww = max(8, h // 2), max(8, w // 2)
    small = cv2.resize(plate, (ww, hh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(face_filled.astype(np.uint8) * 255, (ww, hh), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, m, 3, cv2.INPAINT_TELEA)
    return cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)


def build_matte(plate_crop: np.ndarray, swap_crop: np.ndarray, *, yaw_deg: float,
                segment: Optional[Callable[[np.ndarray], np.ndarray]],
                target_keep: Optional[np.ndarray] = None,
                landmarks_crop: Optional[np.ndarray] = None,
                stats: Optional[dict] = None, fill: Optional[bool] = None,
                protect: Optional[np.ndarray] = None) -> FaceMatte:
    """Reconcile the target's and the swap's silhouettes for one face.

    plate_crop     the aligned ORIGINAL crop (what the mask engine segmented)
    swap_crop      the swapped crop, pre-mask, same size as plate_crop
    yaw_deg        head yaw; below YAW_START the identity matte is returned
    segment        crop -> keep map (1 = not face); None disables the module
    target_keep    the mask engine's own segmentation of plate_crop, if it has one
    landmarks_crop the target's 106 landmarks in crop pixels (feature cores)
    protect        map (any size, 1 = never hand to the swap): glasses, hair, hat
    """
    st = stats if stats is not None else {}
    s = strength_for_yaw(yaw_deg)
    if s <= 0.0 or segment is None or plate_crop is None or swap_crop is None:
        return FaceMatte.none('frontal' if s <= 0.0 else 'no segmenter')
    st['faces'] = st.get('faces', 0) + 1
    try:
        kt = target_keep if target_keep is not None else segment(plate_crop)
        ks = segment(swap_crop)
    except Exception as e:
        st['failed'] = st.get('failed', 0) + 1
        from roop.degrade import swallowed
        swallowed("roop/face_matte.py:build_matte", e, "segmenter failed; face left to the target-shaped masks")
        return FaceMatte.none('segmenter failed')
    kt = np.squeeze(np.asarray(kt, np.float32))
    ks = np.squeeze(np.asarray(ks, np.float32))
    n = kt.shape[0]
    if ks.shape != kt.shape:
        ks = cv2.resize(ks, (kt.shape[1], kt.shape[0]), interpolation=cv2.INTER_LINEAR)

    T = kt < 0.5
    S = ks < 0.5
    t_area = int(T.sum())
    if t_area < 0.02 * n * n:
        st['rejected'] = st.get('rejected', 0) + 1
        return FaceMatte.none('no target face')
    Tf = _filled(T)
    Sf = _filled(S)
    band = max(2, int(round(BAND_FRAC * n)))
    # distance (px) from the target silhouette, outside and inside it
    d_out = cv2.distanceTransform((~Tf).astype(np.uint8), cv2.DIST_L2, 3)
    d_in = cv2.distanceTransform(Tf.astype(np.uint8), cv2.DIST_L2, 3)

    open_k = np.ones((3, 3), np.uint8)
    # Region B is often a strip 1-3 px wide along the nose and lips: no opening,
    # it would delete exactly the strips that are the visible second edge.
    B = S & ~Tf & (d_out <= band)
    A = T & ~Sf & (d_in <= band)
    A = cv2.morphologyEx(A.astype(np.uint8), cv2.MORPH_OPEN, open_k) > 0

    a_share = A.sum() / t_area
    b_share = B.sum() / t_area
    st['a_share_sum'] = st.get('a_share_sum', 0.0) + float(a_share)
    st['b_share_sum'] = st.get('b_share_sum', 0.0) + float(b_share)
    if a_share > MAX_A_SHARE or b_share > MAX_B_SHARE:
        st['rejected'] = st.get('rejected', 0) + 1
        return FaceMatte.none('silhouettes disagree too much')

    sig = EDGE_SIGMA_256 * n / 256.0
    pad = max(1, int(round(FEATURE_PAD_FRAC * n)))
    lm = None
    if landmarks_crop is not None:
        lm = np.asarray(landmarks_crop, np.float32) * (n / float(plate_crop.shape[0]))
    F_raw = _feature_cores(lm, (n, n), pad)
    F = F_raw & (Tf | Sf)

    # Ownership follows the swap's own face probability wherever the target's
    # verdict is only its silhouette: outside the target's solid core (its outer
    # RIM_PX included - XSeg's soft edge there kept 30-50% plate where the swap's
    # face carries on), within the band, plus soft target-XSeg dips (kt < 0.5,
    # away from any enclosed occluder) inside the nose/mouth feature cores.
    rim = max(1, int(round(RIM_FRAC_256 * n / 256.0)))
    holes = Tf & ~T
    if holes.any():
        holes = cv2.dilate(
            holes.astype(np.uint8),
            np.ones((2 * rim + 1, 2 * rim + 1), np.uint8),
        ) > 0
    outer = (d_in <= rim) | ~Tf | ((F_raw | (ks < 0.25)) & T & ~holes)
    fs = np.clip((0.7 - ks) / 0.25, 0.0, 1.0)              # 0 at keep 0.7, 1 at keep 0.45
    own_b = fs * (outer & (d_out <= band)).astype(np.float32) * s
    if protect is not None:
        pr = np.squeeze(np.asarray(protect, np.float32))
        pr = cv2.resize(pr, (n, n), interpolation=cv2.INTER_LINEAR) if pr.shape != (n, n) else pr
        pr = cv2.dilate((pr > 0.5).astype(np.uint8), np.ones((2 * rim + 1, 2 * rim + 1), np.uint8))
        own_b *= (1.0 - pr.astype(np.float32))
        B &= pr == 0

    if fill is None:
        fill = fill_enabled()
    fill_alpha = fill_img = None
    a_soft = None
    if fill and A.any():
        # Feather A INTO the swap side so its edge sits on the swap's silhouette.
        a_soft = np.clip(cv2.GaussianBlur(A.astype(np.float32), (0, 0), sig), 0.0, 1.0)
        a_soft = np.maximum(a_soft, A.astype(np.float32))
        fill_alpha = a_soft * s
        plate_small = plate_crop if plate_crop.shape[0] == n else cv2.resize(
            plate_crop, (n, n), interpolation=cv2.INTER_AREA)
        fill_img = _background_fill(plate_small, Tf)
        st['filled'] = st.get('filled', 0) + 1

    # What the paste matte must reach: region B, region A, and the feature cores
    # inside the target face, so the paste feather never crosses nose/lips/eyes.
    core = (B | (A if fill_alpha is not None else False) | F | (own_b > 0.5 * s)).astype(np.float32)
    extend = np.clip(cv2.GaussianBlur(core, (0, 0), sig), 0.0, 1.0)
    extend = np.maximum(extend, core) * s

    if B.any():
        st['claimed'] = st.get('claimed', 0) + 1
    return FaceMatte(own_swap=own_b if own_b.max() > 0.01 else None, fill_alpha=fill_alpha,
                     fill_img=fill_img, extend=extend, strength=s, reason='reconciled',
                     target_keep=kt)


def _crop_to_crop(M_prev, M_cur, scale):
    """Affine taking map pixels of the previous frame's crop to this frame's
    (both crops cut from their frame by M, 2x3 frame -> crop; maps at `scale`
    of the crop). Going through frame coordinates removes the aligned crop's
    own frame-to-frame wobble, which is ~1.4 px a frame at profile."""
    P = np.vstack([np.asarray(M_prev, np.float64)[:2], [0.0, 0.0, 1.0]])
    C = np.vstack([np.asarray(M_cur, np.float64)[:2], [0.0, 0.0, 1.0]])
    S = np.diag([scale, scale, 1.0])
    return (S @ C @ np.linalg.inv(P) @ np.linalg.inv(S))[:2]


class MatteSmoother:
    """Temporal state for the ownership edge (audit F2b).

    `build_matte` decides ownership per frame from two segmentations; on a held
    profile that edge jitters (s3: +6% flicker, and the enhancer stabiliser's
    structure release fired on 52% of blends against 38%). This keeps, per track,
    the previous frame's ownership and paste extension, REGISTERED into this
    frame's crop through the two alignment matrices (so the crop's own wobble is
    not averaged in - the mistake F2a fixed in the enhancer stabiliser), and
    blends: out = alpha * now + (1 - alpha) * previous. Default alpha 0.3
    (ROOP_FACE_MATTE_SMOOTH_ALPHA); 0.5 and 0.2 measured within run-to-run noise
    of it. Smoothing the target segmentation that keep() reads as well was
    measured and dropped: no change (s3 1.502 vs 1.496, noise 0.009).

    Only consecutive frames of one track are blended; anything else (a gap, a
    face that dropped below the yaw gate, a scene cut via reset()) starts over.
    One instance per stabilisation block, like the other stabilisers.

    REACH. Registering through M cancels the FACE's motion, not the head
    outline's: on a turning head the silhouette sweeps across the crop, and an
    unrestricted EMA left each frame's outline behind where it had been --
    2-3 stacked head contours at 70%/49%/34%, measured on a real clip
    (2026-12-09, frames 3057-3061 of a 60k render; switching the smoother off
    removed every one, flow-warping the mask stabiliser removed none). The
    previous map now counts only within `reach` (fraction of the map side) of
    where THIS frame's map has support, fading to nothing at twice that: a
    jittering edge (a few px) is still steadied, an outline that moved away is
    dropped instead of painted.
    """

    def __init__(self, alpha: float = 0.3, stats: Optional[dict] = None,
                 reach: float = 0.03):
        self.alpha = float(alpha)
        self.reach = float(reach)
        self._prev = {}
        self.stats = stats if stats is not None else {}

    def _near(self, now: np.ndarray) -> Optional[np.ndarray]:
        """1 within `reach` of `now`'s support, 0 beyond twice that; None = no limit.

        A map with no support at all this frame is not limited: the whole region
        dropping out for one frame is the flicker the EMA is here to hold."""
        n = now.shape[0]
        r = self.reach * n
        if r <= 0:
            return None
        outside = (now <= 0.05).astype(np.uint8)
        if outside.all():
            return None
        d = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
        return np.clip((2.0 * r - d) / r, 0.0, 1.0).astype(np.float32)

    def reset(self):
        self._prev.clear()

    def apply(self, matte: FaceMatte, key, t: int, M, crop_size: int) -> FaceMatte:
        if key is None or M is None:
            return matte
        if not matte.active:
            self._prev.pop(key, None)
            return matte
        n = matte.extend.shape[0]
        own = matte.own_swap if matte.own_swap is not None else np.zeros_like(matte.extend)
        ext = matte.extend
        prev = self._prev.get(key)
        if prev is not None and prev[0] == t - 1 and prev[2].shape == own.shape:
            A = _crop_to_crop(prev[1], M, n / float(crop_size))
            if np.isfinite(A).all():
                warp = lambda m: cv2.warpAffine(m, A, (n, n), flags=cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                a = self.alpha
                p_own, p_ext = warp(prev[2]), warp(prev[3])
                g_own, g_ext = self._near(own), self._near(ext)
                if g_own is not None:
                    p_own = p_own * g_own
                if g_ext is not None:
                    p_ext = p_ext * g_ext
                # Let rising ownership claim moving profile nose/lip edges promptly
                # instead of dragging stale un-owned plate halo behind a turning head.
                a_rise = max(a, 0.7)
                a_own = np.where(own > p_own, a_rise, a).astype(np.float32)
                a_ext = np.where(ext > p_ext, a_rise, a).astype(np.float32)
                own = a_own * own + (1.0 - a_own) * p_own
                ext = a_ext * ext + (1.0 - a_ext) * p_ext
                self.stats['smoothed'] = self.stats.get('smoothed', 0) + 1
        self._prev[key] = (t, np.asarray(M, np.float64).copy(), own, ext)
        matte.own_swap = own if own.max() > 0.01 else None
        matte.extend = ext
        matte._sized = {}
        return matte


class Stats:
    """Thread-safe counters shared by every worker, for the end-of-run line."""

    def __init__(self):
        self._lock = threading.Lock()
        self.d = {}

    def merge(self, local: dict):
        with self._lock:
            for k, v in local.items():
                self.d[k] = self.d.get(k, 0) + v

    def summary_line(self) -> str:
        d = self.d
        n = int(d.get('faces', 0))
        if n == 0:
            return ('[FaceMatte] no face past %d deg of yaw reached the matte; it had no effect '
                    'on this run' % int(YAW_START))
        return ('[FaceMatte] %d turned faces: swap silhouette claimed on %d, target-only strip '
                'filled on %d, mean region B %.1f%% / A %.1f%% of the face, %d rejected '
                '(segmentations disagreed), %d segmenter failures'
                % (n, int(d.get('claimed', 0)), int(d.get('filled', 0)),
                   100.0 * d.get('b_share_sum', 0.0) / max(1, n),
                   100.0 * d.get('a_share_sum', 0.0) / max(1, n),
                   int(d.get('rejected', 0)), int(d.get('failed', 0)))
                + ('; ownership smoothed over time on %d' % int(d.get('smoothed', 0))))
