"""Mask construction, feathering and paste-back for ProcessMgr.

Everything here decides WHERE a swapped face is allowed to show: the alignment
crop box, the landmark hull, the mouth cut-out, the feathering, and the final
composite back into the frame.

A mixin rather than a module of functions, so the method bodies move verbatim
and `self` keeps meaning exactly what it meant. `process_mask` calls
`self.apply_color_transfer`, which lives on ColorTransferMixin — that resolves
through the MRO, since both are bases of the same class.
"""
from roop.degrade import swallowed as _swallowed

import os
import threading as _threading

import cv2
import numpy as np

import roop.globals
from roop import foreground_cutout, mask_roi
from roop import track_lock, tracking_config
from roop import grain_match
from roop import linear_blend
from roop.enhance_blend import restorer_weight
from roop.mask_engine import fit_mask
from roop.motion_blur import follow_motion
from roop.occlusion_mask import OCCLUDER_FAMILY
from roop.typing import Frame, Face
from roop.face_util import clamp_cut_values
from roop.procmgr_runtime import _prof
from roop.nonfrontal import nonfrontal_score
from roop.temporal_compositing import (boundary_contrast, composite_multiband,
                                       refine_alpha,
                                       warn_compositing_fallback)

try:
    import torch
    import torch.nn.functional as _F
    _TORCH_CUDA = torch.cuda.is_available()
except (ImportError, AttributeError):
    _TORCH_CUDA = False




# Per-face angle/mask-routing diagnostic (ROOP_DEBUG_ANGLE=1). Prints the yaw and
# pitch proxies, the non-frontal verdict, which masking path ran, and how much of
# the canonical crop the unwarped box covers. Use on a single preview frame — it
# prints per face per processor, so it is noisy on a video.
_DEBUG_ANGLE = os.environ.get('ROOP_DEBUG_ANGLE') == '1'

# Isolation switch for the routing latch (ROOP_NONFRONTAL_HYST=0). Falls back to
# the bare per-frame threshold, which is what shipped before — use it to check
# whether a routing decision you disagree with came from the latch holding on to
# a stale verdict, or from the score itself.
_NO_HYST = os.environ.get('ROOP_NONFRONTAL_HYST', '1').strip().lower() in ('0', 'off', 'false')

# Bounded fallback reporting for the optional mask-edge paths. These sit on the
# per-face path, so an unbounded print is one line per face per frame -- 120,000
# on a long render, which is a defect of its own (Session Log 2026-09-01, #5).
# Same shape as temporal_compositing.warn_compositing_fallback.
_MASK_WARN_SEEN = {}
_MASK_WARN_LOCK = _threading.RLock()


_PASTE_INTERP = {'cubic': cv2.INTER_CUBIC, 'lanczos4': cv2.INTER_LANCZOS4}


def _paste_interp():
    """Interpolation of the inverse warp that carries the swapped face back into the frame.

    ``ROOP_PASTE_INTERP=lanczos4`` selects an 8x8 sinc kernel; anything else, including a typo, is the shipped bicubic
    (a misspelling must not silently pick a different filter). See ``tests/test_paste_interp.py`` for what it changes.
    """
    return _PASTE_INTERP.get(os.environ.get('ROOP_PASTE_INTERP', 'cubic').strip().lower(), cv2.INTER_CUBIC)


_WARPBACK_COUNT = [0]


def _count_warpback_prefilter():
    """Count faces whose warp-back was Nyquist-prefiltered (Stage 4); say so once per process."""
    with _MASK_WARN_LOCK:
        _WARPBACK_COUNT[0] += 1
        first = _WARPBACK_COUNT[0] == 1
    if first:
        print('[Paste] Nyquist prefilter before the downscaling warp-back is active '
              '(ROOP_WARPBACK_PREFILTER=0 turns it off).', flush=True)


def warpback_prefilter_count():
    """Faces prefiltered before the warp-back in this process (harness / test read-out)."""
    with _MASK_WARN_LOCK:
        return _WARPBACK_COUNT[0]


def _warn_once(key, message):
    """Print `message` the first time `key` occurs; count every occurrence."""
    with _MASK_WARN_LOCK:
        seen = key in _MASK_WARN_SEEN
        _MASK_WARN_SEEN[key] = _MASK_WARN_SEEN.get(key, 0) + 1
    if not seen:
        print(message + ' Further occurrences are counted, not printed.',
              flush=True)


def mask_warn_counts():
    """Per-cause fallback totals, for harness and test reporting."""
    with _MASK_WARN_LOCK:
        return dict(_MASK_WARN_SEEN)


def reset_mask_warnings():
    """Clear the once-per-process record. Used by tests."""
    with _MASK_WARN_LOCK:
        _MASK_WARN_SEEN.clear()


def nonfrontal_mask_mode():
    """Routing mode for the unwarped-crop mask path: '0' (default), 'auto', or '1'."""
    return os.environ.get('ROOP_NONFRONTAL_MASK', '0').strip().lower()


def nonfrontal_routing_enabled():
    """Whether the pose router's verdict can change anything."""
    return nonfrontal_mask_mode() == 'auto'


def _unknown_keeps_original(mask):
    """NaN or inf from a mask engine becomes 1.0, "keep the original".

    Both consumers downstream read a non-finite value as "nothing there": the
    occluder's `> 0.35` test is False for it and linear_blend weighs it as 0, so
    the swap was painted over a region the engine could not read.
    """
    arr = np.asarray(mask)
    finite = np.isfinite(arr)
    return mask if finite.all() else np.where(finite, arr, 1.0).astype(np.float32)


def _open_in_blur(mask, face, M, crop_shape):
    """The mask models take a smeared face for a covered one and cut half of it out. Where the point tracker saw that
    nothing covers it, they have no say between chin and brows, from a sharpness of 0.5 fading to 0.3."""
    if not isinstance(face, dict) or M is None or face.get('landmark_2d_106') is None:
        return mask
    share = float(np.clip((0.5 - float(face.get('_sharpness', 1.0))) / 0.2, 0.0, 1.0))
    if share <= 0.0 or float(face.get('_visible_anchors', 0.0)) < track_lock.UNCOVERED:
        return mask
    h, w = np.shape(mask)[:2]
    M = np.asarray(M, np.float64)
    points = (np.asarray(face['landmark_2d_106'], np.float64)[:, :2] @ M[:, :2].T + M[:, 2]) * (w / crop_shape[1], h / crop_shape[0])
    middle = points.mean(0)
    face_area = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(face_area, cv2.convexHull((middle + 0.92 * (points - middle)).round().astype(np.int32)), 1.0)
    face_area = cv2.GaussianBlur(face_area, (0, 0), max(0.03 * np.ptp(points[:, 0]), 0.5))
    mask = np.asarray(mask, np.float32)
    return mask * (1.0 - share * face_area).reshape(h, w, *[1] * (mask.ndim - 2))


def _region_owner_in_crop(region, orig_frame, matrix, shape, src_shape=None):
    """Warp face-overlap ownership from full-frame coordinates into crop space.

    ``matrix`` maps full-frame coordinates into ``src_shape`` (defaulting to
    ``shape`` when omitted).  When the target mask crop ``shape`` differs in
    resolution from ``src_shape`` (for example RealityUX returning a 512x512
    mask for a 256x256 swap crop), scale the affine output rows to match
    ``shape`` instead of warping into the top-left quadrant.
    """
    if region is None or orig_frame is None or matrix is None or shape is None:
        return None
    try:
        h, w = int(orig_frame.shape[0]), int(orig_frame.shape[1])
        owner = np.ones((h, w), dtype=np.float32)
        x0, y0 = max(0, int(region.x0)), max(0, int(region.y0))
        x1, y1 = min(w, int(region.x1)), min(h, int(region.y1))
        if x1 <= x0 or y1 <= y0:
            return None
        own = np.asarray(region.own, dtype=np.float32)
        expected = (int(region.y1 - region.y0), int(region.x1 - region.x0))
        if own.shape[:2] != expected:
            own = cv2.resize(own, (expected[1], expected[0]),
                             interpolation=cv2.INTER_LINEAR)
        sx0, sy0 = x0 - int(region.x0), y0 - int(region.y0)
        owner[y0:y1, x0:x1] = own[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
        ch, cw = int(shape[0]), int(shape[1])
        mat = np.array(matrix, dtype=np.float32, copy=True)
        if src_shape is not None and len(src_shape) >= 2:
            sh, sw = int(src_shape[0]), int(src_shape[1])
            if sh > 0 and sw > 0 and (ch != sh or cw != sw):
                mat[0, :] *= float(cw) / float(sw)
                mat[1, :] *= float(ch) / float(sh)
        return cv2.warpAffine(owner, mat,
                              (cw, ch), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_masking.py:125", _degrade_error, "fallback continued")
        return None


# Extra context around the aligned crop's footprint in the unwarped mask box, as
# a fraction of its size per side. Enough that a hand or a microphone entering
# from outside the crop is visible to the segmenter — it has to see the object to
# label it — without shrinking the face back down toward the size that made the
# masks unreliable in the first place.
_MASK_BOX_MARGIN = float(os.environ.get('ROOP_MASK_BOX_MARGIN', '0.15') or 0.15)

# How wide the boundary between a foreign object and the swap should be once it
# lands on the frame, in FRAME pixels. Small enough to read as an edge, wide
# enough that the mask's own resolution does not staircase along it.
OCCLUDER_EDGE_PX = float(os.environ.get('ROOP_OCCLUDER_EDGE_PX', '5') or 5)


# ── Undersized-mask recovery ─────────────────────────────────────────────────
# A learned mask model (XSeg etc.) can under-segment at a pose it saw little of
# in training. Measured on a real clip: at ~-42deg pitch (head tilted sharply
# back), XSeg predicted a "keep original" region covering the entire forehead
# and hairline, leaving only a small eyebrows-to-mouth island actually swapped
# — the un-swapped forehead then shows through, which reads as "the swapped
# face is small". This is a mask-model generalisation gap, not an alignment
# bug: the aligned crop itself is geometrically correct (a similarity
# transform cannot distort it — see the anisotropy note above), only the
# LEARNED segmentation is unreliable at this pose.
#
# Fix is a sanity check against known-good geometry, not a different mask
# model: the 5 keypoints, warped through the SAME M that built this crop, are
# exactly where the face's core features actually landed for this face this
# frame — accounting for whatever residual the alignment fit itself has, which
# matters most exactly on the degenerate poses this targets. A face-oval
# built from them is a hard floor of "this is definitely face" that any
# correct mask should already cover. Only widens the swap region — where the
# floor says face but the model disagreed — never narrows it, so a mask that
# already covers the floor (the overwhelmingly common case) is untouched,
# bit-identical. ROOP_MASK_RECOVER=0 disables it.
_MASK_RECOVER = os.environ.get('ROOP_MASK_RECOVER', '1').strip().lower() not in ('0', 'off', 'false')

# Trigger only when the model's own swap region is well below the floor's
# area — a small gap is normal (eyes/mouth cutouts, minor under-coverage);
# this is for the gross failure the measurement above describes (XSeg covered
# roughly the middle third of the floor, not a modest shortfall).
_MASK_RECOVER_TRIGGER = float(os.environ.get('ROOP_MASK_RECOVER_TRIGGER', '0.5') or 0.5)


def _face_floor_ellipse(kps, M, shape):
    """Soft-edged 'definitely face' ellipse in crop space, from this face's own
    keypoints warped through the crop's own alignment matrix. Pose-specific by
    construction (unlike a static template), so it stays a valid floor even
    when the alignment fit has residual error — which is exactly when this
    matters."""
    try:
        pts = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] != 5:
            return None
        warped = cv2.transform(pts.reshape(1, -1, 2), np.asarray(M, dtype=np.float64))[0]
        eyes = warped[0:2]
        mouth = warped[3:5]
        eye_mid = eyes.mean(axis=0)
        mouth_mid = mouth.mean(axis=0)
        eye_dist = float(np.hypot(*(eyes[1] - eyes[0])))
        face_h = float(np.hypot(*(mouth_mid - eye_mid)))
        if eye_dist <= 1.0 or face_h <= 1.0:
            return None
        center = ((eye_mid + mouth_mid) / 2.0)
        # Generous on purpose — this only has to sit INSIDE a correct mask's
        # true boundary, not trace it. Wide enough for cheeks/jaw, tall enough
        # to reach the brow and chin from eye/mouth landmarks alone.
        axis_x = eye_dist * 1.3
        axis_y = face_h * 2.0
        h, w = shape[:2]
        ref = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(ref, (int(round(center[0])), int(round(center[1]))),
                   (int(round(axis_x)), int(round(axis_y))), 0, 0, 360, 1.0, -1)
        k = max(3, (min(h, w) // 16) | 1)
        return cv2.GaussianBlur(ref, (k, k), 0)
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_masking.py:203", _degrade_error, "fallback continued")
        return None


def keep_union(keep, mask):
    """`keep` (1 = keep the original; None = nothing yet) grown by another crop-space mask."""
    mask = 1.0 - fit_mask(1.0 - np.asarray(mask, dtype=np.float32))     # NaN keeps the original
    return mask if keep is None else np.maximum(keep, mask)


class EditSupport:
    """`region` for the steps that write AFTER the paste (mouth, eyes, iris, creases, teeth, lip-sync).

    They multiply their mask by `crop()`. Ownership alone let them recolour a hand lying over the
    mouth, so this also takes out what the object masks hid. Nothing was pasted outside the crop,
    so nothing may be edited there either.
    """

    def __init__(self, region, keep, M, crop_size):
        self._region = region
        self._visible = 1.0 - keep
        self._to_frame = cv2.invertAffineTransform(np.asarray(M, np.float64) * (keep.shape[1] / crop_size))

    def crop(self, x0, y0, x1, y1):
        if x1 <= x0 or y1 <= y0:
            return None
        matrix = self._to_frame.copy()
        matrix[:, 2] -= (x0, y0)
        out = cv2.warpAffine(self._visible, matrix, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        own = self._region.crop(x0, y0, x1, y1) if self._region is not None else None
        return out if own is None else out * own


def _recover_undersized_mask(img_mask, kps, M):
    """Widen `img_mask` (1.0 = restore original, 0.0 = swap) toward a
    geometric floor when the model's predicted swap region falls well short of
    it. See the module note above for the measured failure this targets.

    Some mask engines (XSeg's raw ONNX output, seen in practice) return a
    trailing singleton channel — (256, 256, 1) rather than (256, 256). Squash
    to 2D for the comparison and restore the original shape on the way out;
    without this, `np.minimum` against a bare (h, w) reference broadcasts the
    mismatched ranks into an (h, w, h) monster instead of raising, since both
    (h, w, 1) and (h, w) are individually valid broadcast shapes."""
    if not _MASK_RECOVER:
        return img_mask
    orig_shape = img_mask.shape
    flat = np.squeeze(img_mask)
    if flat.ndim != 2:
        return img_mask
    ref = _face_floor_ellipse(kps, M, flat.shape)
    if ref is None:
        return img_mask
    ref = np.squeeze(ref)
    if ref.ndim != 2 or ref.shape != flat.shape:
        return img_mask
    floor_area = float((ref > 0.5).sum())
    if floor_area <= 0:
        return img_mask
    swap_area = float((flat < 0.5).sum())
    if swap_area >= _MASK_RECOVER_TRIGGER * floor_area:
        return img_mask
    # Only ever pulls toward "swap" (lower), and only where the floor says
    # face — never raises img_mask above what the model itself predicted.
    recovered = np.minimum(flat, 1.0 - ref)
    return recovered.reshape(orig_shape) if recovered.shape != orig_shape else recovered


# Guided-filter edge refinement for DFL XSeg (setting `mask_guided_filter`).
# XSeg predicts at 256x256 and the wrapper zeroes everything under 0.1, so its
# boundary is a coarse, stair-stepped ramp that knows nothing about where the
# hair strand, the glasses frame or the jawline actually is in THIS crop. A
# guided filter (He et al.) with the aligned crop as guide re-fits the mask
# locally as a linear function of the image: where the mask is flat (the face
# interior, the background) the window has no covariance and the output is the
# mask's own local mean -- unchanged -- so only the transition band moves, and
# it moves onto the photographic edge.
#
# CPU, not CUDA, on purpose: the mask is consumed by NumPy compositing and a
# per-face GPU round trip was measured 1.1-40x SLOWER than OpenCV for ops of
# this size (gpu_math.py, reverted bf96c1f). At 256x256 with a grey guide this
# is four box filters, ~1 ms of one worker thread, off the GPU entirely.
#
# radius / eps are in 256-mask pixels and [0,1]^2 guide units. See
# tests/xseg_refine_bench.py for how they were chosen.
XSEG_GF_RADIUS = 4
XSEG_GF_EPS = 1e-3


def mask_guided_filter_enabled():
    return bool(getattr(roop.globals, 'mask_guided_filter', False))


def refine_mask_edges(mask, crop, radius=XSEG_GF_RADIUS, eps=XSEG_GF_EPS):
    """Snap a [0,1] float mask's transition band to the edges of `crop`.

    `crop` is the aligned BGR crop the mask was predicted from, any size; it is
    resized to the mask. Returns float32 in [0, 1], same shape as `mask`.
    """
    from roop.processors.frequency_split import guided_filter
    m = np.asarray(mask, dtype=np.float32)
    squeeze = m.ndim == 3
    if squeeze:
        m = m[..., 0]
    h, w = m.shape[:2]
    g = crop
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    if g.shape[:2] != (h, w):
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32) * (1.0 / 255.0)
    out = np.clip(guided_filter(m, radius=radius, eps=eps, guide=g), 0.0, 1.0)
    return out[..., None] if squeeze else out


def _without_specks(binary):
    """`binary` without the small spots of "object" that have face all around them: a hand or a cup reaches the face
    from outside, but the occluder model also takes a shining lip corner for one, and the original showed through it.
    Thin pieces (a strand of hair, a glasses frame) stay."""
    height, width = binary.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.reshape(height, width).astype(np.uint8))
    if count < 3:                                       # the face, and one thing
        return binary
    x, y, w, h, area = stats.T
    speck = ((x > 0) & (y > 0) & (x + w < width) & (y + h < height)
             & (area < 0.01 * area[0]) & (area > 0.2 * np.maximum(w, h) ** 2))
    return np.where(speck[labels].reshape(binary.shape), 0, binary).astype(binary.dtype) if speck.any() else binary


def _edge_blur_kernel(M, crop_shape, mask_shape, target_px=None):
    """Odd GaussianBlur kernel, in MASK pixels, that puts an occluder's edge at
    roughly `target_px` frame pixels wide. 1 means "do not blur".

    The occluder family thresholds its output to a hard 0/1 and then softens it,
    and that softening used to be a fixed 5x5 — applied in CROP space, which is
    not a fixed size on screen. The crop is a constant 256 or 512 px whatever the
    face's real size, so the kernel's width in the finished frame is whatever the
    crop-to-frame magnification happens to be. Measured ramp width around a hand
    or a microphone, at the default 256 px pixel-boost:

        face width in frame   120px   250px   500px   900px   1400px
        crop px per frame px   0.73    1.51    3.02    5.44     8.46
        5x5 blur ends up as    3.6px   7.6px  15.1px  27.2px   42.3px

    So the closer the shot, the wider the halo — a 42 px glow bleeding the swap
    across the object it is supposed to stop at, and moving frame to frame with
    the model's own noise. That is the wrong way round: a close-up is where the
    boundary should be tightest.

    Linear upsampling of the mask already contributes about one mask pixel of
    ramp on its own, so the blur only has to make up the difference — which on a
    big close-up is nothing at all, and on a small distant face is several
    pixels, exactly inverting the old behaviour.

    Falls back to the historic 5x5 when the geometry is unreadable, so nothing
    here can turn into a crash on a degenerate matrix.
    """
    target_px = OCCLUDER_EDGE_PX if target_px is None else target_px
    try:
        if M is None:
            return 5
        m = np.asarray(M, dtype=np.float64)
        # Crop pixels per frame pixel, from the area scale of the 2x3 affine.
        det = abs(float(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]))
        if not (det > 1e-12):
            return 5
        crop_per_frame = det ** 0.5
        # ...then mask pixels per crop pixel, since the engine's output is not
        # necessarily the crop's own resolution (256 for xseg/occluder, and the
        # unwarped-box path hands back a mask the size of the crop instead).
        ch = float(crop_shape[0]) or 1.0
        mh = float(mask_shape[0]) or 1.0
        frame_per_mask = (1.0 / crop_per_frame) * (ch / mh)
        if not (frame_per_mask > 1e-9):
            return 5
        # One mask pixel of ramp comes free from the upsample; ask the kernel for
        # whatever is still missing.
        radius = int(round(target_px / frame_per_mask / 2.0 - 0.5))
        radius = max(0, min(radius, 8))
        return 2 * radius + 1
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_masking.py:292", _degrade_error, "fallback continued")
        return 5


def external_occluder(face, M, size):
    """float32 size x size, 1 = a person or object is in front of `face` in this crop; None when nothing is.

    Reads the people cut-outs (roop.foreground_cutout) and `face['_ext_fg_mask']`, a full-frame mask.
    """
    if face is None or M is None:
        return None
    try:
        M = np.asarray(M, np.float64).reshape(2, 3)
        out = None
        if isinstance(face, dict):
            front = foreground_cutout.over_crop(face, M, size)
            if front is not None:
                out = front.astype(np.float32) / 255.0
        ext = face.get('_ext_fg_mask') if isinstance(face, dict) else getattr(face, '_ext_fg_mask', None)
        if ext is not None:
            ext = np.asarray(ext).astype(np.float32)
            if ext.ndim == 2 and ext.size:
                if ext.max() > 1.0:
                    ext /= 255.0
                part = cv2.warpAffine(ext, M, (size, size), flags=cv2.INTER_LINEAR)
                out = part if out is None else np.maximum(out, part)
        return out if out is not None and (out > 0.5).any() else None
    except Exception as exc:
        _swallowed("roop/procmgr_masking.py:external_occluder", exc, "no occluder assumed")
        return None


def inner_face(face, M, size):
    """float32 size x size, 1 = inside this face's 106 landmarks, brows to chin, a little in from the edge; else None.

    An occluder engine marks hair and background too. Beside a narrow or turned head those fall inside any fixed oval,
    and a crop with skin painted over them comes back from the swapper as the original person. No forehead: where it ends
    and the hair begins is not measured (`landmark_hull` guesses it)."""
    if face is None or M is None:
        return None
    read = face.get if isinstance(face, dict) else lambda key: getattr(face, key, None)
    try:
        points = np.asarray(read('landmark_2d_106'), np.float32)[:, :2]
        if len(points) != 106 or not np.isfinite(points).all():
            return None
        hull = cv2.convexHull(cv2.transform(points[None], np.asarray(M, np.float64).reshape(2, 3))[0])
    except (TypeError, ValueError, IndexError, cv2.error):
        return None
    region = np.zeros((size, size), np.float32)
    cv2.ellipse(region, (size // 2, size // 2), (int(size * 0.36), int(size * 0.45)), 0, 0, 360, 1.0, -1)
    outline = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(outline, np.rint(hull).astype(np.int32), 1)
    edge = max(2, round(size / 32))         # landmark error plus the fill's own feather
    return region * cv2.erode(outline, np.ones((2 * edge + 1,) * 2, np.uint8), borderValue=1)


def front_shapes(face, plate):
    """Full-frame float32, 1 = what stands in front of `face` and must stay the original; None when nothing does."""
    out = None
    kept = foreground_cutout.before_painting(plate, face, copy=False) if isinstance(face, dict) else []
    ext = face.get('_ext_fg_mask') if isinstance(face, dict) else None
    if ext is not None and np.shape(ext) == plate.shape[:2]:
        out = np.array(ext, np.float32)             # a copy: the shapes below are written into it
        if out.max() > 1.0:
            out /= 255.0
    for x, y, soft, _ in kept:
        if out is None:
            out = np.zeros(plate.shape[:2], np.float32)
        here = out[y:y + soft.shape[0], x:x + soft.shape[1]]
        np.maximum(here, soft / np.float32(255.0), out=here)
    return out


def build_layer(painted, plate, sink, face):
    """(rgb, alpha, box, None) of one face pasted alone onto a copy of `plate`; None when nothing changed.

    `painted` = plate*(1-alpha) + rgb*alpha inside `box` (x0, y0, x1, y1), so compositing this one layer onto
    `plate` gives `painted` back. `rgb` is in the frame's channel order. Pixels changed outside the paste matte
    (mouth, eyes, reshape) get alpha 1. What stands in front is taken out of alpha here, so no separate
    occluder mask is returned: the compositor would apply it a second time.
    """
    changed = cv2.inRange(cv2.absdiff(painted, plate), (0, 0, 0), (0, 0, 0)) == 0
    boxes = [(x, y, x + m.shape[1], y + m.shape[0]) for x, y, m in sink]
    bx, by, bw, bh = cv2.boundingRect(changed.astype(np.uint8))
    if bw:
        boxes.append((bx, by, bx + bw, by + bh))
    if not boxes:
        return None
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    alpha = np.zeros((y1 - y0, x1 - x0), np.float32)
    for x, y, matte in sink:
        here = alpha[y - y0:y - y0 + matte.shape[0], x - x0:x - x0 + matte.shape[1]]
        np.maximum(here, matte, out=here)
    changed = changed[y0:y1, x0:x1]
    alpha[changed & (alpha < 1.0 / 255.0)] = 1.0
    under = plate[y0:y1, x0:x1].astype(np.float32)
    delta = painted[y0:y1, x0:x1].astype(np.float32) - under
    rgb = under + delta / np.maximum(alpha, 1.0 / 255.0)[:, :, None]
    rgb = np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
    front = front_shapes(face, plate)
    if front is not None:
        front = front[y0:y1, x0:x1]
        alpha *= 1.0 - front
    return rgb, alpha, (x0, y0, x1, y1), None


def alpha_over(plate, layers):
    """Plain back-to-front paint of `layers` onto a copy of `plate`; used when the layer compositor fails."""
    out = plate.copy()
    for layer in sorted(layers, key=lambda item: item.depth):
        x0, y0, x1, y1 = layer.box
        under = out[y0:y1, x0:x1].astype(np.float32)
        mixed = under + (layer.rgb.astype(np.float32) - under) * layer.alpha[:, :, None]
        out[y0:y1, x0:x1] = np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8)
    return out


def _stamp_occlusion_state(target_face, occluder_mask, M):
    """Record what the occluder mask says about THIS face's landmarks.

    Stamps three fields on the face and returns nothing:

        occlusion_state          'visible' | 'partial' | 'occluded' (see roop.tracker)
        _occluded_landmark_frac  share of landmarks behind the occluder
        _landmarks_symmetric     landmarks repaired by bilateral symmetry, or
                                 absent when the repair was refused

    WHY THE REPAIR IS STAMPED RATHER THAN APPLIED.  By the time any mask engine
    runs, alignment has already happened -- the crop this mask lives in was
    built from the very landmarks in question. Overwriting them here would
    change nothing about this frame's crop and would silently corrupt the track
    geometry every later frame is smoothed against. The repaired set is
    published for consumers that can use it (the hull, the mouth cut-out, a
    later frame's stabiliser) and the measurement is published for everyone
    else. `roop.tracker.symmetry_inpaint_landmarks` refuses on strong yaw and
    when both halves are hidden, so an absent field means "not answerable",
    never "no occlusion".

    Failure here must never take a render down: this is a diagnostic layer over
    a mask that is already correct without it.
    """
    if target_face is None or M is None or occluder_mask is None:
        return
    try:
        from roop import tracker as _tracker

        landmarks = getattr(target_face, 'landmark_2d_106', None)
        if landmarks is None:
            landmarks = getattr(target_face, 'kps', None)
        if landmarks is None:
            return
        points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        # Frame space -> this crop's space, the coordinates img_mask is in.
        affine = np.asarray(M, dtype=np.float32).reshape(2, 3)
        in_crop = points @ affine[:, :2].T + affine[:, 2]

        visible = _tracker.landmark_visibility(in_crop, occluder_mask,
                                               threshold=0.5)
        if visible.size != len(points):
            return
        state = _tracker.occlusion_state_for(visible)
        gated_visible = _tracker.occlusion_gate_population(visible)
        if gated_visible.size and not gated_visible.any():
            state = 'occluded'
        target_face['occlusion_state'] = state
        # The same population the gate reads (interior landmarks on 2d106).
        target_face['_occluded_landmark_frac'] = _tracker.occlusion_hidden_fraction(visible)
        # Which landmarks the occluder hid -- diagnostic only, read by the
        # [Occlusion] log line so a refusal can be attributed to a region
        # (jaw contour under hair/collar vs. an object across the face).
        target_face['_occluded_landmark_indices'] = [
            int(i) for i in np.flatnonzero(~np.asarray(visible, dtype=bool))]
        if state != _tracker.STATE_PARTIAL:
            return
        kps = getattr(target_face, 'kps', None)
        repaired, filled = _tracker.symmetry_inpaint_landmarks(
            points, visible, kps=kps,
            pose=getattr(target_face, 'pose', None))
        if filled.any():
            target_face['_landmarks_symmetric'] = repaired
            target_face['_landmarks_symmetric_filled'] = filled
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_masking.py:353", _degrade_error, "fallback continued")
        pass


def landmark_hull(landmarks_2d, kps=None):
    """Convex hull of the 106-pt face landmarks, plus a forehead extension.

    Returns ``(hull, face_h, face_w)`` in frame coordinates — the polygon that
    says where this face IS. `create_landmark_mask` rasterises it for the paste
    matte; `roop.face_overlap` competes two of them against each other to decide
    which face owns a pixel when they overlap. Both must use the same shape, or
    the demarcation would be drawn somewhere the matte does not agree with.

    The forehead extension exists because the 106-pt model only reaches the
    eyebrow line; we project along the head's own up-axis by ~60 % of the
    brow-to-chin distance so the full forehead is covered on frontal faces
    without over-extending on profiles.

    The up-axis comes from the 5 keypoints (mouth_mid -> eye_mid) when they are
    supplied. Projecting straight up in IMAGE space — the fallback when *kps* is
    None — is only correct for an upright head: on a tilted one the forehead
    polygon lands off-axis, so the hull swallows background on one side while
    clipping real forehead on the other. Everything below is expressed in
    (u, v) — along and across that axis — which reduces to the old y/x
    arithmetic exactly when the head is upright, so frontal faces are
    bit-identical to before.
    """
    pts = np.asarray(landmarks_2d, dtype=np.float32)
    if pts.ndim == 2 and pts.shape[1] >= 2:
        pts = pts[:, :2]
    pts = pts.astype(np.int32)

    # Head "up" unit vector. Image y grows downward, so an upright head
    # yields (0, -1) and every projection below collapses to the original
    # image-space form.
    u = np.array([0.0, -1.0], dtype=np.float64)
    if kps is not None:
        try:
            k = np.asarray(kps, dtype=np.float64)
            if k.shape[0] == 5:
                axis = ((k[0] + k[1]) / 2.0) - ((k[3] + k[4]) / 2.0)
                n = float(np.linalg.norm(axis))
                if n > 1e-6:
                    u = axis / n
        except Exception as _degrade_error:
            _swallowed("roop/procmgr_masking.py:397", _degrade_error, "fallback continued")
            pass
    v = np.array([-u[1], u[0]], dtype=np.float64)   # across-face axis

    along  = pts.astype(np.float64) @ u    # higher = closer to the crown
    across = pts.astype(np.float64) @ v

    # Eyebrow region is roughly indices 33-52; find its topmost point along u.
    top_brow_s = float(np.max(along[33:53]))
    chin_s     = float(np.min(along))
    face_h     = max(1.0, top_brow_s - chin_s)

    # Extend along the head axis to cover the forehead. The int() truncations
    # here and on the top-zone band are not cosmetic: they reproduce the
    # original image-space arithmetic exactly, so an upright head produces a
    # bit-identical mask (verified over 300 randomised faces) rather than
    # drifting by a fraction of a pixel along the boundary.
    forehead_s = top_brow_s + int(face_h * 0.6)

    # Lateral extent of the top of the face (near brow line).
    top_zone = across[along > top_brow_s - int(face_h * 0.15)]
    if len(top_zone) >= 2:
        left_t, right_t = float(np.min(top_zone)), float(np.max(top_zone))
    else:
        left_t, right_t = float(np.min(across)), float(np.max(across))

    # Back to image space. Points may fall outside the frame; convexHull and
    # fillConvexPoly clip against the mask bounds, so no clamping is needed.
    # The original clamped the forehead to y >= 0, which did NOT merely trim
    # the polygon — it dragged the top vertices down to the frame edge and
    # skewed the hull's upper edges inward, eating real forehead on any face
    # framed close to the top of the shot. Letting the vertices sit off-frame
    # and be clipped keeps the correct edge slope.
    forehead_pts = np.array([
        np.floor(forehead_s * u + t * v)
        for t in (left_t, np.floor((left_t + right_t) / 2.0), right_t)
    ], dtype=np.int32)

    all_pts = np.vstack([pts, forehead_pts])
    return cv2.convexHull(all_pts), face_h, max(1.0, right_t - left_t)


class MaskingMixin:
    def cutout(self, frame:Frame, start_x, start_y, end_x, end_y):
        if start_x < 0:
            start_x = 0
        if start_y < 0:
            start_y = 0
        if end_x > frame.shape[1]:
            end_x = frame.shape[1]
        if end_y > frame.shape[0]:
            end_y = frame.shape[0]
        return frame[start_y:end_y, start_x:end_x], start_x, start_y, end_x, end_y

    def paste_simple(self, src:Frame, dest:Frame, start_x, start_y):
        end_x = start_x + src.shape[1]
        end_y = start_y + src.shape[0]
        start_x, end_x, start_y, end_y = clamp_cut_values(start_x, end_x, start_y, end_y, dest)
        dest[start_y:end_y, start_x:end_x] = src
        return dest

    def simple_blend_with_mask(self, image1, image2, mask):
        # mask may be 2-D (H×W) or 3-D (H×W×3); normalise to H×W×1 so it
        # broadcasts cleanly against BGR images without needing an explicit loop.
        if mask.ndim == 2:
            mask = mask[:, :, np.newaxis]
        elif mask.shape[2] == 3:
            mask = mask[:, :, :1]   # collapse to single channel
        # Keep one float destination and one float overlay. The chained
        # expression allocated both products and their sum at full-frame size.
        blended_image = image1.astype(np.float32)
        np.multiply(blended_image, 1.0 - mask, out=blended_image)
        overlay = image2.astype(np.float32)
        np.multiply(overlay, mask, out=overlay)
        blended_image += overlay
        return np.clip(blended_image, 0, 255).astype(np.uint8)

    # ── Matte on the face's neighbourhood instead of the whole frame ─────────────────────────────────────────────────
    # `paste_upscale` built its matte on a full-frame canvas: a zeroed uint8 frame, a full-frame warp of the ellipse, a
    # second zeroed frame for the landmark hull, np.minimum, np.where over the frame, and a full-frame float32 divide
    # (33 MB at 4K) -- to produce a matte that is non-zero over ~230 px. Measured (real paste_upscale, one 230 px face,
    # cv2 on one thread, 2026-10-22): 15.5 ms at 720p, 25.8 at 1080p, 75.3 ms at 4K per face. `mask_roi` had already
    # made the blur / erode / dilate themselves region-bounded; this removes the rest.
    #
    # The same functions run on a canvas that is the warped crop's bounding box grown by the widest thing in the chain
    # (the feather: blend_px = mask_size * blend / 200, plus the 3x3 anti-alias), so every output pixel has the whole of
    # its support inside the canvas (nothing non-zero is ever left outside it), and the frame's own 1-pixel border is
    # zeroed only where the canvas touches it. If the matte still reaches a canvas edge that is not a frame edge, the
    # result is thrown away and the full-frame path runs. ROOP_BLEND_ROI_MATTE=0 forces the full-frame path.
    #
    # NOT BIT-IDENTICAL, and that is cv2's doing, not the geometry's: warpAffine rounds its source coordinates in fixed
    # point (1/1024 px, then 1/32 px for the interpolation weight), and translating the destination origin changes
    # which side of a rounding boundary a few edge pixels fall on. Measured over 36 randomised faces (frame edges,
    # rotation, scale, blend 0..100): 10 differ, by ONE level, at 4..29 matte-edge pixels, 2 pixels or fewer in the
    # composited frame; the render-to-render pixel noise floor is 0.71/255 mean, 22/255 max (AGENTS.md).
    # `tests/test_matte_roi.py` bounds it (max 1 level, <= 64 pixels).
    #
    # Only where nothing needs the matte in FRAME space: the temporal compositor (per-track matte state), a face-overlap
    # region, a swap model's own mask, other faces to protect, the overlay, and the distance-transform edge mode.
    _MATTE_ROI_GUARD = 4

    def _matte_roi_eligible(self, region, mm_matte, temporal_compositor, target_face):
        if os.environ.get('ROOP_BLEND_ROI_MATTE', '1').strip().lower() in ('0', 'false', 'no', 'off'):
            return False
        # Neither an overlap `region` nor other faces in the frame refuse the canvas: both trims run on it
        # (FaceRegion.trim_canvas, and the non-target protection built for the canvas window only).
        if mm_matte is not None or self.options.show_face_area_overlay:
            return False
        if temporal_compositor is not None and getattr(temporal_compositor, 'enabled', False):
            return False
        if str(getattr(roop.globals, 'mask_edge_mode', 'gaussian') or 'gaussian').lower() == 'distance':
            return False
        return True

    def _matte_roi(self, ellipse, IM, frame_shape, face_landmarks, face_kps, mask_offsets):
        """``(matte float32 0..1 on the canvas, canvas_x0, canvas_y0)`` or None to use the full-frame path."""
        fh, fw = frame_shape[:2]
        ch, cw = ellipse.shape[:2]
        corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float64)
        pts = corners @ np.asarray(IM, np.float64)[:, :2].T + np.asarray(IM, np.float64)[:, 2]
        if not np.isfinite(pts).all():
            return None
        xmin, ymin = pts.min(0)
        xmax, ymax = pts.max(0)
        extent = float(np.sqrt(max(xmax - xmin, 1.0) * max(ymax - ymin, 1.0)))
        blend = max(0.0, float(mask_offsets[4]))
        margin = int(np.ceil(extent * blend / 200.0)) + 8            # widest reach of the chain, see blur_area
        cx0, cy0 = max(0, int(np.floor(xmin)) - margin), max(0, int(np.floor(ymin)) - margin)
        cx1, cy1 = min(fw, int(np.ceil(xmax)) + margin), min(fh, int(np.ceil(ymax)) + margin)
        if cx1 <= cx0 or cy1 <= cy0 or (cx1 - cx0) * (cy1 - cy0) > 0.6 * fh * fw:
            return None                                              # off-frame, or no saving: full-frame path
        IMc = np.array(IM, np.float64)
        IMc[0, 2] -= cx0
        IMc[1, 2] -= cy0
        canvas = cv2.warpAffine(ellipse, IMc, (cx1 - cx0, cy1 - cy0), flags=cv2.INTER_LINEAR, borderValue=0.0)
        # the full-frame path zeroes the FRAME's border row/column; here only the sides the canvas shares with it
        if cy0 == 0:
            canvas[:1, :] = 0
        if cy1 == fh:
            canvas[-1:, :] = 0
        if cx0 == 0:
            canvas[:, :1] = 0
        if cx1 == fw:
            canvas[:, -1:] = 0
        if face_landmarks is not None:
            lm_mask = self.create_landmark_mask(face_landmarks, (cy1 - cy0, cx1 - cx0), mask_offsets[4],
                                                kps=face_kps, origin=(cx0, cy0))
            canvas = np.minimum(canvas, lm_mask)
        canvas = self.blur_area(canvas, mask_offsets[4])
        g = self._MATTE_ROI_GUARD
        if ((cy0 > 0 and canvas[:g, :].any()) or (cy1 < fh and canvas[-g:, :].any())
                or (cx0 > 0 and canvas[:, :g].any()) or (cx1 < fw and canvas[:, -g:].any())):
            _warn_once('matte_roi_guard', '[Mask] the face matte reached the edge of its working canvas; '
                       'this face used the full-frame path (exact, slower)')
            return None
        return canvas.astype(np.float32) / 255, cx0, cy0

    def _warpback_prefilter_scale(self, IM, crop):
        """crop -> frame scale of the warp-back when it is to be Nyquist-prefiltered, else None.

        None unless on: ROOP_WARPBACK_PREFILTER=0/1 wins, else `roop.globals.warpback_prefilter`
        when set, else on exactly when UltraMax is among this run's processors. Also None at
        >= 0.92x (no real downscale) or for a malformed crop / matrix."""
        env = os.environ.get('ROOP_WARPBACK_PREFILTER', '').strip().lower()
        if env in ('0', 'off', 'false', 'no'):
            return None
        if env not in ('1', 'on', 'true', 'yes'):
            g = getattr(roop.globals, 'warpback_prefilter', None)
            if g is None:
                procs = getattr(getattr(self, 'options', None), 'processors', None) or {}
                if 'ultramax' not in procs:
                    return None
            elif not g:
                return None
        if crop is None or getattr(crop, 'ndim', 0) < 2:
            return None
        try:
            from roop.processors.ultramax_realism import estimate_target_face_px
            size = int(max(crop.shape[0], crop.shape[1]))
            scale = estimate_target_face_px(cv2.invertAffineTransform(
                np.asarray(IM, np.float64)), size) / float(size)
        except (cv2.error, TypeError, ValueError) as _scale_err:
            _swallowed('roop/procmgr_masking.py:target_scale', _scale_err, 'scale gate skipped')
            return None
        return scale if scale < 0.92 else None

    def paste_upscale(self, fake_face, upsk_face, M, target_img, scale_factor, mask_offsets, face_landmarks=None, face_kps=None, region=None, model_mask=None, model_mask_weight=0.0, inplace=False, target_face=None, appearance=None, temporal_compositor=None, track_id=None, frame_index=None, occlusion_score=0.0, motion=0.0, extend=None, stage4=None, original_plate=None, plate_keep=None):
        # The production caller passes the immutable full-frame source. Confirm
        # it occupies the same coordinate space as the destination before using
        # it for any fail-closed pixel restoration. Direct callers may omit it.
        if original_plate is not None:
            try:
                original_plate = np.asarray(original_plate)
                if (original_plate.shape != target_img.shape
                        or original_plate.dtype != target_img.dtype):
                    raise ValueError('original plate and composite destination are not shape/dtype aligned')
                # Some direct callers can alias source and destination. Freeze
                # that source before any in-place composite writes.
                if np.may_share_memory(original_plate, target_img):
                    original_plate = original_plate.copy()
            except Exception as _plate_err:
                _swallowed('roop/procmgr_masking.py:original_plate', _plate_err,
                           'face composite skipped')
                return target_img

        def _restore_original_plate():
            return original_plate.copy() if original_plate is not None else target_img

        M_scale = M * scale_factor
        if scale_factor != 1:
            M_scale = M_scale.astype(np.float64, copy=True)
            M_scale[:, 2] += 0.5 * (float(scale_factor) - 1.0)
        IM = cv2.invertAffineTransform(M_scale)

        # ── Output face scale (DFL's output_face_scale) ────────────────────
        # Grow or shrink the pasted face about its own centre. The identity
        # swappers keep the TARGET's head size, so when the source person has a
        # visibly narrower or broader face there is otherwise no lever for it.
        # Folded into IM before any warp runs, which makes it free: the same
        # number of warps happen, one of them just has a different matrix.
        IM, face_landmarks = self._scale_paste(IM, upsk_face.shape, face_landmarks)

        blend_ratio = self._restorer_ratio(target_face)
        if stage4 is not None:
            from roop.compositor import crop_grade, warp_matte
            from roop.mask_engine import fit_mask

            alpha = stage4.alpha
            if model_mask is not None and model_mask_weight > 0:
                alpha = alpha * (1.0 - model_mask_weight * (1.0 - fit_mask(model_mask)))
            # Protection belongs to the original plate coordinates even when
            # output_face_scale moves the generated face about its center.
            crop_to_frame = cv2.invertAffineTransform(M * (alpha.shape[1] / stage4.aligned_plate.shape[1]))
            _canvas = warp_matte(alpha, crop_to_frame, target_img.shape,
                                 full_frame=self.options.show_face_area_overlay)
            if _canvas is None:
                return target_img
            img_matte, mox, moy = _canvas
            mm_matte = None
            temporal_compositor = None

            shape = upsk_face.shape[:2]
            ratio = blend_ratio
            if fake_face is not upsk_face and ratio < .999:
                base = (cv2.resize(fake_face, shape[::-1], interpolation=cv2.INTER_CUBIC)
                        if fake_face.shape[:2] != shape else fake_face)
                upsk_face = cv2.addWeighted(upsk_face, ratio, base, 1.0 - ratio, 0)
            crop_kps = (cv2.transform(np.asarray(face_kps, np.float32)[None], M_scale)[0]
                        if face_kps is not None else None)
            with _prof('stage4_color'):
                upsk_face = crop_grade(upsk_face, stage4.aligned_plate, stage4.masks,
                                       alpha, crop_kps, stage4.settings)
            fake_face = upsk_face
        elif upsk_face is not fake_face and blend_ratio < getattr(self.options, 'blend_ratio', 1.0):
            # A faded restorer is mixed in the crop: one warp instead of two. Without a fade it stays as it was.
            base = (cv2.resize(fake_face, upsk_face.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                    if fake_face.shape[:2] != upsk_face.shape[:2] else fake_face)
            upsk_face = fake_face = cv2.addWeighted(upsk_face, blend_ratio, base, 1.0 - blend_ratio, 0)
        if stage4 is None:
            img_matte = np.zeros((upsk_face.shape[0], upsk_face.shape[1]), dtype=np.uint8)

            w = img_matte.shape[1]
            h = img_matte.shape[0]
            if mask_offsets is None:
                mask_offsets = [0, 0, 0, 0, 20.0, 10.0]
            top = int(mask_offsets[0] * h)
            bottom = int(h - (mask_offsets[1] * h))
            left = int(mask_offsets[2] * w)
            right = int(w - (mask_offsets[3] * w))
            # Ellipse avoids rectangular corners that create visible box seams
            cx = (left + right) // 2
            cy = (top + bottom) // 2
            ax = max(1, (right - left) // 2)
            ay = max(1, (bottom - top) // 2)
            cv2.ellipse(img_matte, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)

            # ...and the swap model's own mask, where it emits one.
            mm_matte = self._model_mask_matte(model_mask, model_mask_weight,
                                              img_matte.shape, IM, target_img.shape)

            # The matte lives on a canvas that starts at frame position (mox, moy). On the fast path below that canvas is
            # the face's neighbourhood; otherwise it is the whole frame at (0, 0), exactly as before.
            mox = moy = 0
            _canvas = None
            if self._matte_roi_eligible(region, mm_matte, temporal_compositor, target_face):
                _canvas = self._matte_roi(img_matte, IM, target_img.shape, face_landmarks, face_kps, mask_offsets)
            if _canvas is not None:
                img_matte, mox, moy = _canvas
            else:
                img_matte = cv2.warpAffine(img_matte, IM, (target_img.shape[1], target_img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0.0)
                img_matte[:1, :] = img_matte[-1:, :] = img_matte[:, :1] = img_matte[:, -1:] = 0

                # Constrain mask to actual face outline using landmark convex hull.
                # For angled/profile faces this prevents the warped ellipse from covering
                # background regions where the swap model put grey fill pixels.
                if face_landmarks is not None:
                    lm_mask = self.create_landmark_mask(face_landmarks, target_img.shape, mask_offsets[4], kps=face_kps)
                    img_matte = np.minimum(img_matte, lm_mask)

                img_matte = self.blur_area(img_matte, mask_offsets[4])
                img_matte = img_matte.astype(np.float32) / 255

            # Stage 3 far-cheek feather (roop/profile_feather.py): past 55 deg of yaw
            # the far-side hull edge is the silhouette against the background; ramp to 0
            # before `extend` unions the swap's own nose / lips back in below.
            if target_face is not None and face_landmarks is not None and face_kps is not None:
                try:
                    from roop import profile_feather as _pf
                    _pf_scale = _pf.strength()
                    if _pf_scale > 0.0:
                        from roop.face_analyser import face_yaw_pitch
                        _pf_yaw, _ = face_yaw_pitch(target_face)
                        if _pf.yaw_gain(_pf_yaw) > 0.0:
                            _pf_w = _pf.far_cheek_weight(face_landmarks, face_kps, cv2.invertAffineTransform(IM),
                                                         upsk_face.shape[:2], _pf_yaw, _pf_scale)
                            if _pf_w is not None:
                                img_matte = _pf.apply_to_canvas(img_matte, _pf_w, IM, (mox, moy))
                                _pf.APPLIED[0] += 1
                except Exception as _pf_err:
                    _swallowed("roop/procmgr_masking.py:far_cheek", _pf_err, "far-cheek feather skipped")

            # roop.face_matte: the matte above is the TARGET's hull, feathered. On a
            # turned face the swap owns pixels beyond it (its own nose and lips) and
            # the feather runs across the features; `extend` (crop space, 0..1) is
            # what the swap must at least get there. Unioned AFTER the feather, so it
            # adds coverage and never sharpens the existing ramp; BEFORE the
            # neighbour/ownership trims below, so those still win.
            if extend is not None:
                img_matte = self._union_crop_matte(img_matte, extend, upsk_face.shape, IM, mox, moy)

        # Cut this face's matte back where another face in the frame owns the
        # pixels (see roop.face_overlap). AFTER the feather deliberately: the
        # blur is what spreads a face's swap onto its neighbour in the first
        # place, so trimming before it would just let the blur put it back.
        if region is not None:
            if _canvas is not None:
                region.trim_canvas(img_matte, mox, moy)
            else:
                region.trim_frame(img_matte)
        else:
            # Stage 7 Non-target face isolation protection: weight = 0.0 for updates.
            # Only applied when faces do NOT overlap (region is None).
            # When region is present, roop.face_overlap has already mathematically
            # partitioned pixel demarcation without blunt hull dilation.
            try:
                _frame_faces = getattr(self._tls, 'frame_faces', None)
                if _frame_faces and len(_frame_faces) > 1 and target_face is not None:
                    from roop.pipeline_manager import PipelineManager
                    _mask_shape_before_protection = img_matte.shape
                    img_matte, _ = PipelineManager.get_instance().protect_frame_non_targets(
                        frame_shape=target_img.shape,
                        detected_faces=_frame_faces,
                        target_face=target_face,
                        target_matte=img_matte,
                        window=(None if _canvas is None else
                                (mox, moy, mox + img_matte.shape[1], moy + img_matte.shape[0])),
                    )
                    if img_matte is None or img_matte.shape != _mask_shape_before_protection:
                        raise ValueError('non-target protection returned a misaligned matte')
                    if not np.isfinite(img_matte).all():
                        raise ValueError('non-target protection returned a non-finite matte')
            except Exception as _pnt_err:
                _swallowed("roop/procmgr_masking.py:non_target_protect", _pnt_err, "original plate restored")
                return _restore_original_plate()


        # Same position, same reason, for the pose visibility trim: the feather is
        # what would spread the swap back over the hair this removes.
        #
        # And a second reason that is specific to this one. `blur_area` sizes its
        # feather from the matte's EXTENT, so applying the trim before it would
        # narrow the feather everywhere the trim shrank the matte — measured 29px
        # -> 18px, a 38% tighter seam, on exactly the high-pose faces where a seam
        # shows most. Trimming afterwards leaves the feather untouched, so this
        # layer can only ever remove matte and never sharpen it.

        # The swap net's own verdict, applied in the same place and for the same
        # two reasons: the feather would spread the swap back over the hair this
        # removes, and applying it earlier would shrink the matte that blur_area
        # sizes its feather from.
        if mm_matte is not None:
            img_matte *= mm_matte

        _composite_plan = None
        _compositor = temporal_compositor
        if _compositor is None and stage4 is None and mox == 0 and moy == 0:
            _te = getattr(self, '_temporal_engine', None)
            _compositor = _te('temporal_compositing') if callable(_te) else None
        if _compositor is not None and getattr(_compositor, 'enabled', False) and mox == 0 and moy == 0:
            try:
                _local_contrast = boundary_contrast(target_img, img_matte)
                _composite_plan = _compositor.plan(
                    target_face=target_face,
                    local_contrast=_local_contrast)
                _lm = (target_face.get('landmark_2d_106')
                       if isinstance(target_face, dict)
                       else getattr(target_face, 'landmark_2d_106', None))
                img_matte = refine_alpha(
                    img_matte, _composite_plan, target=target_img, landmarks=_lm)
            except Exception as exc:
                _swallowed("roop/procmgr_masking.py:alpha_refinement", exc, "unrefined matte used")
                warn_compositing_fallback('alpha refinement', exc)
                _composite_plan = None

        # Save 2D mask before reshape — used by show_face_area_overlay
        if isinstance(target_face, dict) and target_face.get('swap_weight') is not None:
            img_matte *= np.clip(float(target_face['swap_weight']), 0.0, 1.0)
        mask_2d = img_matte.copy() if self.options.show_face_area_overlay else None

        img_matte = np.reshape(img_matte, [img_matte.shape[0], img_matte.shape[1], 1])

        # Bounded ROI blending: only warp and convert the active face region.
        # The previous path warped both the upscaled face and (when blend_ratio
        # was active) the base face over the entire target frame, even though
        # every downstream operation consumed only the non-zero matte bounds.
        # On the controlled 1280x720/144-face run this full-frame work was the
        # largest measured part of blend (~71.7 ms/call). Keep the full matte
        # warp above because overlap/refinement operates in frame coordinates,
        # then use the exact same affine with its destination translated into
        # the bounded ROI. ROOP_BLEND_ROI_WARP=0 is an A/B rollback to the
        # previous full-frame warps.
        matte_2d = img_matte if img_matte.ndim == 2 else img_matte[:, :, 0]
        nz_x, nz_y, nz_w, nz_h = cv2.boundingRect((matte_2d > 0.001).astype(np.uint8))
        if nz_w == 0:
            return target_img

        # (moy, mox) is 0 unless the matte is on the face-neighbourhood canvas; y0..x1 stay FRAME coordinates.
        y0, y1 = max(0, nz_y + moy - 2), min(target_img.shape[0], nz_y + nz_h + moy + 2)
        x0, x1 = max(0, nz_x + mox - 2), min(target_img.shape[1], nz_x + nz_w + mox + 2)

        roi_matte = img_matte[y0 - moy:y1 - moy, x0 - mox:x1 - mox]
        if roi_matte.ndim == 2:
            roi_matte = roi_matte[:, :, None]

        roi_warp = str(os.environ.get('ROOP_BLEND_ROI_WARP', '1')).strip().lower() not in (
            '0', 'false', 'no', 'off')

        # ── Stage 4: Nyquist prefilter before a DOWNSCALING warp-back ────────
        # warpAffine samples the crop without antialiasing, so a 512 px restored
        # face landing at ~150 px aliases its pores and lashes into moire and
        # crawl. Blur to the destination's Nyquist first (sigma from the warp's
        # own scale), only below 0.92x. The warp is already bicubic
        # (_paste_interp); a float source can overshoot, so the paste is clamped
        # to [0, 255] right after the warp. UltraMax by default (see
        # _warpback_prefilter_scale); everything else is bit-unchanged.
        _wb_scale = self._warpback_prefilter_scale(IM, upsk_face)
        _wb_src = upsk_face
        if _wb_scale is not None:
            from roop.processors.ultramax_realism import nyquist_prefilter_for_warpback_np
            _wb_f = upsk_face.astype(np.float32)
            _wb_src = nyquist_prefilter_for_warpback_np(_wb_f, _wb_scale)
            if _wb_src is _wb_f:            # sigma under 0.35 px (scale > ~0.77): nothing to do
                _wb_src, _wb_scale = upsk_face, None
            else:
                _count_warpback_prefilter()

        if roi_warp:
            roi_IM = IM.copy()
            roi_IM[0, 2] -= x0
            roi_IM[1, 2] -= y0
            roi_size = (x1 - x0, y1 - y0)
            # Beyond the crop the soft edge of the matte finds the picture itself. The last row of the crop, repeated,
            # was a ghost above every head that nearly touches the top of the frame.
            under = target_img[y0:y1, x0:x1]
            roi_paste = cv2.warpAffine(
                _wb_src, roi_IM, roi_size, dst=under.astype(_wb_src.dtype),
                flags=_paste_interp(),
                borderMode=cv2.BORDER_TRANSPARENT).astype(np.float32)
            if _wb_scale is not None:
                # bicubic overshoot on a float source; rounded, so the paste stays integer-valued
                # exactly as the uint8 warp made it (the blend layer below casts it to uint8)
                np.clip(roi_paste, 0.0, 255.0, out=roi_paste)
                np.rint(roi_paste, out=roi_paste)
            if upsk_face is not fake_face and blend_ratio < 0.999:
                # IM is scaled to upsk_face's resolution — bring fake_face to
                # the same size first, or the blend layer lands misaligned.
                if fake_face.shape[:2] != upsk_face.shape[:2]:
                    fake_face = cv2.resize(
                        fake_face, (upsk_face.shape[1], upsk_face.shape[0]),
                        interpolation=cv2.INTER_CUBIC)
                if _wb_scale is not None:
                    fake_face = np.clip(nyquist_prefilter_for_warpback_np(
                        fake_face.astype(np.float32), _wb_scale) + 0.5, 0, 255).astype(np.uint8)
                roi_fake = cv2.warpAffine(
                    fake_face, roi_IM, roi_size, dst=under.astype(fake_face.dtype),
                    flags=_paste_interp(),
                    borderMode=cv2.BORDER_TRANSPARENT)
                roi_paste = cv2.addWeighted(
                    roi_paste.astype(np.uint8), blend_ratio,
                    roi_fake, 1.0 - blend_ratio, 0).astype(np.float32)
        else:
            paste_face = cv2.warpAffine(
                _wb_src, IM, (target_img.shape[1], target_img.shape[0]), dst=target_img.astype(_wb_src.dtype),
                flags=_paste_interp(),
                borderMode=cv2.BORDER_TRANSPARENT)
            if _wb_scale is not None:
                paste_face = np.clip(paste_face + 0.5, 0, 255).astype(np.uint8)
            if upsk_face is not fake_face and blend_ratio < 0.999:
                if fake_face.shape[:2] != upsk_face.shape[:2]:
                    fake_face = cv2.resize(
                        fake_face, (upsk_face.shape[1], upsk_face.shape[0]),
                        interpolation=cv2.INTER_CUBIC)
                if _wb_scale is not None:
                    fake_face = np.clip(nyquist_prefilter_for_warpback_np(
                        fake_face.astype(np.float32), _wb_scale) + 0.5, 0, 255).astype(np.uint8)
                fake_face = cv2.warpAffine(
                    fake_face, IM, (target_img.shape[1], target_img.shape[0]), dst=target_img.astype(fake_face.dtype),
                    flags=_paste_interp(),
                    borderMode=cv2.BORDER_TRANSPARENT)
                paste_face = cv2.addWeighted(
                    paste_face, blend_ratio,
                    fake_face, 1.0 - blend_ratio, 0)
            roi_paste = paste_face[y0:y1, x0:x1].astype(np.float32)
        roi_target = target_img[y0:y1, x0:x1].astype(np.float32)

        # A face in motion is smeared by the camera, its swap is not. Before the grain, which must stay sharp.
        _velocity = target_face.get('_velocity') if isinstance(target_face, dict) else None
        if _velocity is not None:
            with _prof('motion_blur'):
                roi_paste = follow_motion(roi_paste, roi_target, roi_matte, _velocity, target_face['_sharpness'])

        # ── Rim-only illumination match ──────────────────────────────────────
        # A seam that survives a perfect alpha ramp is an ILLUMINATION step, not
        # a geometry one: the restorer regrades the face, so swapped skin meets
        # untouched skin at a slightly different brightness and the eye reads
        # the ramp as an edge however soft it is. Correct the paste's LOW
        # frequencies toward the plate, weighted by the ramp itself, so the
        # correction is full strength at the rim and exactly zero where alpha
        # saturates -- the identity region is bit-unchanged. Only the low band
        # moves, so no target texture is copied onto the face.
        _grain = 0.0 if stage4 is not None else grain_match.strength()
        if _grain > 0.0:
            try:
                roi_paste, _ = grain_match.match(
                    roi_paste, roi_target, roi_matte[:, :, 0], strength=_grain,
                    frame_index=frame_index, track_id=track_id, origin=(x0, y0))
            except Exception as exc:
                _swallowed("roop/procmgr_masking.py:grain_match", exc, "fallback continued")
                _warn_once('grain_match',
                           '[Grain] sensor-noise match failed; this face was composited without it: %s: %s'
                           % (type(exc).__name__, str(exc)[:160]))

        _compositing_engine = str(os.environ.get('ROOP_COMPOSITING_ENGINE', '0')).strip().lower() not in (
            '0', 'false', 'no', 'off')
        if stage4 is not None:
            from roop.compositor import camera_match, laplacian_blend

            crop_roi = crop_to_frame.copy()
            crop_roi[:, 2] -= (x0, y0)
            samples = np.stack((stage4.masks.skin, stage4.masks.neck), axis=-1).astype(np.float32)
            roi_samples = cv2.warpAffine(samples, crop_roi, (x1 - x0, y1 - y0),
                                         flags=cv2.INTER_LINEAR)
            skin = (roi_samples[..., 0] >= .999) & (roi_matte[..., 0] > .8)
            plate_roi = stage4.plate[y0:y1, x0:x1].astype(np.float32)
            with _prof('stage4_camera'):
                roi_paste = camera_match(
                    roi_paste, plate_roi, skin, roi_samples[..., 1] >= .999,
                    acuity=stage4.settings.acuity, grain=stage4.settings.grain,
                    seed=grain_match._seed(frame_index, track_id, (x0, y0)))
            with _prof('stage4_composite'):
                blended_roi = (laplacian_blend(roi_paste, roi_target, roi_matte, stage4.settings.levels)
                               if stage4.settings.mode == 'multiband' else
                               linear_blend.blend(roi_paste, roi_target, roi_matte))
        elif _composite_plan is not None:
            blended_roi = composite_multiband(
                roi_paste.astype(np.uint8), roi_target.astype(np.uint8),
                roi_matte[:, :, 0], _composite_plan).astype(np.float32)
        elif _compositing_engine:
            try:
                from roop.compositing_engine import COMPOSITING_ENGINE
                blended_roi = COMPOSITING_ENGINE.composite_roi(
                    roi_paste, roi_target, roi_matte,
                    enable_photometric=True,
                    enable_linear_blend=True,
                    enable_multiband=True,
                    enable_sharpening=True
                )
            except Exception as exc:
                _swallowed("roop/procmgr_masking.py:compositing_engine", exc, "compositing engine fallback")
                blended_roi = None
        else:
            blended_roi = None
        if blended_roi is None:
            # The default composite, mixed in LINEAR LIGHT and rounded (roop.linear_blend):
            # an sRGB code-value mix darkened every soft matte edge that meets a contrasting
            # occluder, and the truncating cast below took another 0.5 level off the same
            # band. Exact wherever the matte is 0 or 1.
            blended_roi = linear_blend.blend(roi_paste, roi_target, roi_matte)

        # A non-finite blend is a failed composite, not a pixel value. Restore
        # each affected pixel from the immutable plate at the same full-frame
        # coordinates; if no aligned plate was supplied, skip the face paste.
        try:
            _finite_composite = np.isfinite(blended_roi)
        except (TypeError, ValueError) as _finite_err:
            _swallowed('roop/procmgr_masking.py:composite_finite', _finite_err,
                       'original plate restored')
            return _restore_original_plate()
        if not _finite_composite.all():
            if original_plate is None:
                _swallowed('roop/procmgr_masking.py:composite_finite',
                           ValueError('non-finite composite pixels and no original plate'),
                           'face composite skipped')
                return target_img
            _plate_roi = original_plate[y0:y1, x0:x1]
            if _plate_roi.shape != blended_roi.shape:
                _swallowed('roop/procmgr_masking.py:composite_finite',
                           ValueError('composite ROI and original plate ROI are not aligned'),
                           'original plate restored')
                return _restore_original_plate()
            _invalid_pixels = ~_finite_composite
            if _invalid_pixels.ndim > 2:
                _invalid_pixels = np.any(_invalid_pixels, axis=tuple(range(2, _invalid_pixels.ndim)))
            blended_roi = blended_roi.copy()
            blended_roi[_invalid_pixels] = _plate_roi[_invalid_pixels]

        # ProcessMgr supplies an accumulating destination that is already
        # private from the original plate.  Re-copying that entire frame here
        # costs ~6 MB at 1080p / ~24 MB at 4K for every face.  Keep the old
        # copy-by-default contract for callers that may alias plate and frame,
        # for non-contiguous rotated views, and for the diagnostic overlay.
        # The hot path opts in only after it has established those ownership
        # conditions in process_face().
        if (inplace and not self.options.show_face_area_overlay
                and getattr(target_img.flags, 'c_contiguous', False)):
            out_img = target_img
        else:
            out_img = target_img.copy()
        if blended_roi.dtype != np.uint8:
            # Round, never truncate: `astype(uint8)` floors and darkens every partial pixel.
            blended_roi = cv2.convertScaleAbs(
                np.clip(np.nan_to_num(blended_roi, nan=0.0), 0, 255))
        # Final selection: a pixel the matte or a mask closed is the destination's own, whatever the
        # blend did. A masked object otherwise came back resampled through the crop, visibly softer.
        closed = roi_matte[:, :, 0] <= 0.0
        if plate_keep is not None and not getattr(self.options, 'show_face_masking', False):
            keep_IM = cv2.invertAffineTransform(
                np.asarray(M, np.float64) * (plate_keep.shape[1] * scale_factor / upsk_face.shape[1]))
            keep_IM[:, 2] -= (x0, y0)
            closed |= cv2.warpAffine(plate_keep, keep_IM, (x1 - x0, y1 - y0),
                                     flags=cv2.INTER_LINEAR) >= 0.999
        cv2.copyTo(target_img[y0:y1, x0:x1], closed.astype(np.uint8), blended_roi)
        out_img[y0:y1, x0:x1] = blended_roi
        sink = getattr(getattr(self, '_tls', None), 'layer_sink', None)
        if sink is not None:            # layered compositing wants this paste's matte (build_layer)
            sink.append((x0, y0, np.where(closed, 0.0, roi_matte[:, :, 0]).astype(np.float32)))

        if self.options.show_face_area_overlay:
            overlay = np.zeros_like(target_img, dtype=np.uint8)
            overlay[:, :, 1] = (mask_2d * 200).astype(np.uint8)
            overlay[:, :, 2] = np.clip((1.0 - mask_2d) * mask_2d * 4 * 255, 0, 255).astype(np.uint8)
            out_img = cv2.addWeighted(out_img, 0.6, overlay, 0.4, 0)

        return out_img


    def _restorer_ratio(self, face):
        """The user's restorer share for this face: less while the picture is blurred, and near the size limit."""
        ratio = getattr(self.options, 'blend_ratio', 1.0)
        if not isinstance(face, dict) or not tracking_config.current().enhancer_fade:
            return ratio
        gate = getattr(self, '_enhance_gate', None)
        return restorer_weight(ratio, face.get('_sharpness', 1.0)) * (1.0 if gate is None else gate.share(face))

    @staticmethod
    def _union_crop_matte(img_matte, extend, crop_shape, IM, mox, moy):
        """max(img_matte, extend warped onto img_matte's canvas at (mox, moy))."""
        ext = np.asarray(extend, dtype=np.float32)
        h, w = crop_shape[:2]
        if ext.shape[:2] != (h, w):
            ext = cv2.resize(ext, (w, h), interpolation=cv2.INTER_LINEAR)
        IMc = np.array(IM, dtype=np.float64)
        IMc[0, 2] -= mox
        IMc[1, 2] -= moy
        warped = cv2.warpAffine(ext, IMc, (img_matte.shape[1], img_matte.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0.0)
        return np.maximum(img_matte, warped, out=img_matte if img_matte.dtype == np.float32 else None)

    @classmethod
    def _crop_mask_to_frame(cls, mask8, weight, IM, frame_shape, margin_frac):
        """Turn a crop-space 0-255 keep-mask into a FRAME-space multiplier.

        Shared by the two things that trim the matte from crop space -- the pose
        visibility polygon and a swap model's own mask output -- because both need
        the identical treatment and it is easy to get subtly different.

        `margin_frac` is a dilation, as a fraction of the crop, for shapes that
        may sit slightly inside the real face. Pass 0 for a mask the model itself
        produced from this image, which needs no slack for head-shape variation.
        """
        h, w = mask8.shape[:2]
        if margin_frac > 0:
            # MORPH_RECT, not MORPH_ELLIPSE: rect dilation is separable, measured
            # 5.72ms -> 0.36ms for the 41x41 the polygon's margin needs on a 512
            # crop. Marginally more generous at the diagonals, which is the safe
            # direction for a margin whose whole job is to not clip skin.
            r = max(1, int(min(w, h) * margin_frac))
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (r * 2 + 1, r * 2 + 1))
            mask8 = cv2.dilate(mask8, k, iterations=1)
        # Soften the trim's own edge so it ramps into the matte instead of
        # stepping. The feather applied to the matte is already sized and spent by
        # the time this lands, so nothing else will smooth this boundary. A FIXED
        # small radius, not the margin: the two answer different questions — the
        # margin is slack, this is anti-aliasing.
        b = max(1, int(min(w, h) * 0.008))
        mask8 = cv2.GaussianBlur(mask8, (b * 2 + 1, b * 2 + 1), 0)

        # Fold the weight in HERE, in crop space, then warp the finished
        # multiplier. The other way round — warp, then build
        # `1 - w*(1 - m/255)` at frame size — costs 15ms of full-frame float
        # temporaries at 1080p against 0.05ms here, for the same result, because
        # the warp is linear.
        #
        # borderValue 255: outside the crop's footprint there is no verdict to
        # apply, and 255 means "keep". The matte is zero out there anyway, but a 0
        # border would mean this returns "delete everything" for the rest of the
        # frame, which is a trap for any future caller.
        keep = 255.0 - float(weight) * (255.0 - mask8.astype(np.float32))
        out = cv2.warpAffine(keep, IM, (frame_shape[1], frame_shape[0]),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
        # In place: `out / 255.0` would allocate a second full-frame float32
        # (8 MB at 1080p) purely to divide.
        return np.multiply(out, 1.0 / 255.0, out=out)

    @classmethod
    def _model_mask_matte(cls, model_mask, weight, crop_shape, IM, frame_shape):
        """Multiplier that trims the matte to where the SWAP MODEL says it put a
        face. `model_mask` is a float 0-1 map in the swap crop's own coordinates.

        This is a better answer than any geometric guess, because the net produced
        it from this image at this pose. Measured against hififace's verdict, the
        matte claims 15-27% territory the model calls not-face on a frontal head
        and 31% on a profile — and looked at, that excess is hair above the
        hairline frontally, and hair plus background behind the head on a profile.
        Hence no dilation margin: the mask is about this face, not a reference one.
        """
        if model_mask is None or not (weight > 0.0):
            return None
        try:
            m = np.asarray(model_mask, dtype=np.float32)
            if m.ndim != 2 or m.size == 0 or not np.isfinite(m).all():
                return None
            h, w = crop_shape[:2]
            if m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            mask8 = (np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8)
            return cls._crop_mask_to_frame(mask8, weight, IM, frame_shape, 0.0)
        except Exception as _degrade_error:
            _swallowed("roop/procmgr_masking.py:770", _degrade_error, "fallback continued")
            return None       # a bad mask costs the old behaviour, not a frame


    @staticmethod
    def _scale_paste(IM, crop_shape, face_landmarks):
        """Fold `output_face_scale` into the crop→frame matrix.

        IM maps crop coordinates to frame coordinates. To resize the pasted
        face about its own centre we want crop point p to land at
        ``f_c + s*(IM(p) - f_c)``, where f_c is where the crop's centre lands
        in the frame. Writing IM as ``A p + b`` that is just ``A' = sA`` and
        ``b' = s·b + (1-s)·f_c`` — one matrix, applied before the warps, so
        the matte and the face stay registered for free.

        The landmark hull is built in FRAME space and would otherwise clip a
        grown face, so it is scaled about the same centre by the same factor.

        Returns the inputs unchanged when the scale is neutral.

        Note: `restore_original_mouth` re-composites the mouth using the
        target's untouched geometry, so at large scales the restored mouth is
        registered to the original face size, not the scaled one.
        """
        try:
            scale = float(getattr(roop.globals, 'output_face_scale', 0.0) or 0.0)
        except (TypeError, ValueError):
            scale = 0.0
        s = 1.0 + scale
        if abs(s - 1.0) <= 1e-6:
            return IM, face_landmarks

        h, w = crop_shape[:2]
        centre = np.array([w / 2.0, h / 2.0, 1.0], dtype=np.float64)
        f_c = IM @ centre                      # crop centre, in frame coords

        IM = IM.copy()
        IM[:, 2] = s * IM[:, 2] + (1.0 - s) * f_c   # must use the ORIGINAL b
        IM[:, :2] = s * IM[:, :2]

        if face_landmarks is not None:
            face_landmarks = (np.asarray(face_landmarks, dtype=np.float32) - f_c) * s + f_c
        return IM, face_landmarks

    def blur_area(self, img_matte, face_mask_blend):
        """Feather the paste matte.

        Two ramp shapes, selected by `mask_edge_mode`:

          'gaussian'  (default, unchanged) erode + Gaussian, below.
          'distance'  a normalised distance transform with a sigmoid falloff,
                      `roop.temporal_smoother.soft_distance_matte`.

        WHY THE SECOND ONE EXISTS. A Gaussian applied to a BINARY region does
        not produce a ramp of constant width: at a convex corner (temple, chin
        tip) the blur of a half-plane is halved, and where the matte is locally
        thin the two sides' ramps overlap so alpha never reaches 1. One
        `face_mask_blend` setting therefore yields a visibly soft seam along the
        cheek and a hard one at the temple IN THE SAME FRAME.
        `cv2.distanceTransform` measures the true distance to the boundary, so
        the ramp is the same width everywhere regardless of curvature.

        Kept as a mode rather than a replacement: `face_mask_blend` was
        calibrated against the Gaussian's behaviour (30 -> 12 on 2026-08-22 to
        kill a halo), so switching the ramp shape under every existing config
        would silently re-tune a setting several sessions have measured.
        """
        mode = str(getattr(roop.globals, 'mask_edge_mode', 'gaussian') or 'gaussian').lower()
        if mode == 'distance' and face_mask_blend > 0:
            try:
                from roop.temporal_smoother import soft_distance_matte
                # Same extent metric the Gaussian path sizes its feather from,
                # so a face reads as the same size to both ramps.
                from roop.temporal_smoother import adaptive_margin_px
                # cv2.boundingRect, not np.where: same box, and np.where over a
                # 4K frame costs 14.6 ms against boundingRect's 0.5 -- more
                # than the distance transform it is only there to size.
                bx, by, bw, bh = cv2.boundingRect(
                    (img_matte > 127).astype(np.uint8))
                if bw > 0 and bh > 0:
                    # `face_mask_blend` keeps its meaning as a relative width:
                    # scale the adaptive 8..18 px margin by it against the 12.0
                    # shipped default, so the existing slider still widens and
                    # narrows the seam monotonically.
                    margin = (adaptive_margin_px(float(np.sqrt(bw * bh)))
                              * (float(face_mask_blend) / 12.0))
                    # as_uint8: returning float32 would cost a full-frame
                    # clip+scale+convert (20.7 ms at 4K) purely to undo itself.
                    return soft_distance_matte(img_matte, margin_px=margin,
                                               as_uint8=True)
            except Exception as exc:
                # A quality layer must not cost the frame. Announce once --
                # falling back silently is indistinguishable from the mode
                # having no effect, which is this project's most expensive
                # class of confusion.
                _swallowed("roop/procmgr_masking.py:blur_area_distance", exc, "fallback continued")
                _warn_once('mask_edge_mode=distance',
                           '[Mask] distance-transform edge failed; this face '
                           'used the Gaussian feather: %s: %s'
                           % (type(exc).__name__, str(exc)[:160]))

        # Apply minimal anti-aliasing after the affine warp.
        # `mask_roi` runs the cv2 calls on the matte's support only.
        img_matte = mask_roi.gaussian_blur(img_matte, (3, 3))
        if face_mask_blend <= 0:
            return img_matte
        _, _, mask_w, mask_h = cv2.boundingRect((img_matte > 127).astype(np.uint8))
        if mask_w == 0:
            return img_matte
        mask_size = int(np.sqrt((mask_h - 1) * (mask_w - 1)))

        # Calculate blend radius (feather size)
        blend_px = max(1, int(mask_size * face_mask_blend / 200))
        blur_size = blend_px * 2 + 1
        
        # Keep the transition mostly inside the face, but do not consume half
        # of the feather radius.  With the old `blend_px // 2` erosion a
        # profile face at the normal 30% setting lost roughly 15-20 frame
        # pixels around the nose/eye contour before the swap was composited.
        # The untouched target then showed through as a second nose, pale
        # under-eye band, or duplicate brow.  The landmark hull and the final
        # Gaussian feather still constrain the edge; a quarter-radius erosion
        # supplies the anti-halo slack without carving the swapped face apart.
        erosion_px = max(1, blend_px // 4)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erosion_px * 2 + 1, erosion_px * 2 + 1))
        img_matte = mask_roi.erode(img_matte, kernel)

        return mask_roi.feather(img_matte, blur_size)

    def create_landmark_mask(self, landmarks_2d, frame_shape, blend_amount, kps=None, origin=(0, 0)):
        """Build a binary mask from the convex hull of facial landmarks.

        ``origin`` (x, y) is the integer frame position of the canvas's top-left pixel: the hull and its dilation
        are computed from FRAME coordinates (so face size and every kernel are what they would be on the whole
        frame) and only the rasterisation is shifted into a ``frame_shape``-sized canvas. (0, 0) is the full frame.

        Works in target-frame space so the shape naturally matches the actual
        visible face area regardless of yaw/pitch — unlike the ellipse which is
        computed in canonical 512×512 face-space and can bleed past the face
        edge on profile shots.

        The hull itself is built by `landmark_hull` (shared with the overlap
        demarcation in roop.face_overlap, so both agree on where a face is);
        everything here is the rasterisation and the edge dilation.  The
        optional signed ``mask_erode_dilate_radius`` control is applied after
        the legacy blend expansion: positive values grow the contour to retain
        more skin, negative values shrink it to keep hair and foreground
        objects out of the swap.  The operation is in frame pixels, so its
        visual meaning is stable across crop sizes and is safe for 68, 106, or
        468 point landmark providers.
        """
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        hull, face_h, face_w = landmark_hull(landmarks_2d, kps)
        if origin[0] or origin[1]:
            hull = (hull - np.asarray(origin, dtype=hull.dtype)).astype(hull.dtype)
        cv2.fillConvexPoly(mask, hull, 255)

        # Dilate slightly so the hull doesn't clip skin right at the landmark
        # boundary — especially at jaw/temple edges.
        if blend_amount > 0:
            expand_px = max(1, int(np.sqrt(face_h * face_w) * blend_amount / 400))
            kernel    = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (expand_px * 2 + 1, expand_px * 2 + 1))
            mask = mask_roi.dilate(mask, kernel)

        # Explicit contour control.  Read it per frame because preview and
        # render requests can update globals without restarting the process.
        # Clamp defensively so malformed API payloads cannot allocate a huge
        # kernel on a full-resolution frame.
        try:
            signed_radius = int(np.clip(
                int(getattr(roop.globals, 'mask_erode_dilate_radius', 0) or 0),
                -64, 64))
        except (TypeError, ValueError, OverflowError):
            signed_radius = 0
        if signed_radius:
            radius = abs(signed_radius)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            mask = (mask_roi.dilate if signed_radius > 0 else mask_roi.erode)(
                mask, kernel)

        return mask

    @staticmethod
    def _mask_crop_box(target_face, orig_frame, M=None, crop_shape=None):
        """Padded, frame-clamped crop box around *target_face* for the unwarped
        (non-frontal) masking path: (x0, y0, x1, y1, cx0, cy0, cx1, cy1) where the
        first four are the padded box in frame coords and the last four are that
        box clamped to the frame.

        SIZED FROM THE ALIGNED CROP, not from a multiple of the detection box.

        The box used to be a flat 2x the bbox, and that put the face at a very
        different size from the one the OTHER mask path shows the same model.
        Measured as the interocular distance over the crop it sits in:

            pose        aligned crop   2x bbox box   ratio
            frontal        23.3%          15.1%      1.55x
            yaw 40         18.6%          11.5%      1.61x
            yaw 60         12.2%           7.5%      1.62x
            yaw 60/pitch 30 16.6%          8.1%      2.04x

        XSeg, the occluder models and the face parser are all trained on aligned
        crops where the face fills the frame. Handing one a face at 8% of the
        crop is well outside that, and this path is selected precisely for
        turned and tilted faces — so the mask came back worst exactly where it
        was being relied on, which shows up as the original leaking back through
        the middle of a swapped profile and flickering frame to frame.

        Boxing the aligned crop's own footprint instead means both paths cover
        the SAME region of the frame at the SAME face scale, and differ only in
        whether it is warped — which is all the path was ever meant to change.
        It also guarantees the box covers the whole crop, so the parts the mask
        does not reach (which default to "restore original") can no longer cut a
        straight edge across the face.

        Falls back to the bbox multiple when there is no matrix to work from.
        """
        h_frame, w_frame = orig_frame.shape[:2]

        footprint = None
        if M is not None and crop_shape is not None:
            try:
                ch, cw = int(crop_shape[0]), int(crop_shape[1])
                if ch > 1 and cw > 1:
                    IM = cv2.invertAffineTransform(np.asarray(M, dtype=np.float32))
                    corners = np.array([[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]],
                                       dtype=np.float32)
                    pts = np.hstack([corners, np.ones((4, 1), np.float32)]) @ IM.T
                    if np.isfinite(pts).all():
                        footprint = pts
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_masking.py:974", _degrade_error, "fallback continued")
                footprint = None

        if footprint is not None:
            fx0, fy0 = footprint.min(axis=0)
            fx1, fy1 = footprint.max(axis=0)
            # Square, so the model's own square resize introduces no aspect
            # distortion, and margined so an object reaching in from outside the
            # crop is still visible to the segmenter rather than cropped away at
            # the exact edge where it matters.
            span = max(float(fx1 - fx0), float(fy1 - fy0))
            if span >= 2.0:
                cx = float(fx0 + fx1) / 2.0
                cy = float(fy0 + fy1) / 2.0
                crop_size = span * (1.0 + 2.0 * _MASK_BOX_MARGIN)
            else:
                # A singular matrix collapses all four corners onto one point,
                # and invertAffineTransform reports that without raising — so
                # the span, not just finiteness, is what says the footprint is
                # usable. Fall through to the bbox instead of boxing nothing.
                footprint = None

        if footprint is None:
            xmin, ymin, xmax, ymax = target_face.bbox
            w_box = xmax - xmin
            h_box = ymax - ymin
            cx = xmin + w_box / 2.0
            cy = ymin + h_box / 2.0
            box_size = max(w_box, h_box)
            # Add 50% padding on all sides to cover face + hair + background/occluders
            crop_size = box_size * 2.0

        x0 = int(cx - crop_size / 2.0)
        y0 = int(cy - crop_size / 2.0)
        x1 = int(cx + crop_size / 2.0)
        y1 = int(cy + crop_size / 2.0)

        crop_x0 = max(0, x0)
        crop_y0 = max(0, y0)
        crop_x1 = min(w_frame, x1)
        crop_y1 = min(h_frame, y1)

        if (crop_x1 - crop_x0) < 2 or (crop_y1 - crop_y0) < 2:
            if os.environ.get('ROOP_DEBUG_MATCH'):
                print(f"[Mask] non-frontal crop is off-frame "
                      f"(bbox={[round(float(v), 1) for v in target_face.bbox]}, "
                      f"frame={w_frame}x{h_frame}) — masking in aligned-crop space instead")
            return None
        return x0, y0, x1, y1, crop_x0, crop_y0, crop_x1, crop_y1

    def process_mask(self, processor, frame:Frame, target:Frame, orig_frame:Frame=None, target_face:Face=None, M=None, tgt_pitch_deg:float=0.0, reuse_mask=None, rotation_action=None, region=None, defer_composite=False):
        """Mask `target` back toward `frame`. Returns (result, img_mask).

        `reuse_mask` skips straight to compositing with an already-computed mask.
        `defer_composite` returns the unmodified target and computed mask so the
        caller can apply a temporal mask filter before doing the final composite.
        The caller runs this TWICE per face when an enhancer is on — once for the
        swapped crop, once for the enhanced one — and every input the mask is
        derived from (`frame`, `target_face`, `M`, `orig_frame`, `tgt_pitch_deg`)
        is identical across that pair. Only `target` differs. So the second pass
        was recomputing a byte-identical mask: the engine inference plus the
        landmark hull, the mouth mask, the blurs and the non-frontal unwarp,
        which together are most of a stage measured at 23% of wall clock. The
        mask model itself is only ~2.4ms of it.
        """
        if reuse_mask is not None:
            if defer_composite:
                return target, reuse_mask
            return self._composite_mask(reuse_mask, frame, target), reuse_mask
        # SAM2 is temporally tracked: instead of running per-crop inference it warps
        # its precomputed full-frame mask into this crop via the affine M stashed in
        # TLS by process_face, indexed by the TLS frame index from swap_faces.
        p_name = getattr(processor, 'processorname', None)

        kps = None
        if target_face is not None and getattr(target_face, 'kps', None) is not None:
            if len(target_face.kps) == 5:
                kps = target_face.kps

        dense_maskers = ['mask_occluder', 'mask_xseg3', 'mask_faceparser', 'mask_xseg', 'mask_clip2seg', 'mask_realityux']

        # Phase 7 is intentionally causal and opt-in. The support is derived
        # from this track's own landmarks, while the ownership field comes
        # from face_overlap; neither can borrow another track's identity.
        _track_id = None
        if target_face is not None:
            _track_id = (target_face.get('_track_id')
                         if isinstance(target_face, dict)
                         else getattr(target_face, '_track_id', None))
            if _track_id is None:
                _track_id = (target_face.get('track_id')
                             if isinstance(target_face, dict)
                             else getattr(target_face, 'track_id', None))

        _te = getattr(self, '_temporal_engine', None)
        _occlusion_mgr = _te('temporal_occlusion') if callable(_te) else None
        _occlusion_enabled = _occlusion_mgr is not None and _occlusion_mgr.enabled
        _is_final_mask = True
        if _occlusion_enabled:
            _mask_chain = [p for p in getattr(self, 'processors', ())
                           if getattr(p, 'type', None) == 'mask']
            _is_final_mask = not _mask_chain or _mask_chain[-1] is processor
        _occlusion_tid = _track_id
        _occlusion_decision = None
        _occlusion_support = None
        _occlusion_propagated_mask = None
        _occlusion_frame_index = None
        _occlusion_confidence = 0.0
        _occlusion_motion = 0.0
        _occlusion_interaction = 0.0
        _occlusion_others = []
        if (_is_final_mask and _occlusion_enabled
                and target_face is not None and M is not None
                and rotation_action is None):
            try:
                from roop.temporal_occlusion import build_face_support
                _lm106 = getattr(target_face, 'landmark_2d_106', None)
                _occlusion_support = build_face_support(
                    landmarks=_lm106,
                    kps=kps,
                    matrix=M,
                    shape=frame.shape)
                if _occlusion_tid is not None and _occlusion_support is not None:
                    _face_conf = (target_face.get('_temporal_confidence',
                                                  target_face.get('det_score', 0.0))
                                  if isinstance(target_face, dict)
                                  else getattr(target_face, '_temporal_confidence',
                                               getattr(target_face, 'det_score', 0.0)))
                    _motion = (target_face.get('_temporal_motion', 0.0)
                               if isinstance(target_face, dict)
                               else getattr(target_face, '_temporal_motion', 0.0))
                    _interaction = (target_face.get('_temporal_interaction_score', 0.0)
                                    if isinstance(target_face, dict)
                                    else getattr(target_face, '_temporal_interaction_score', 0.0))
                    _others = (target_face.get('_temporal_other_track_ids', [])
                               if isinstance(target_face, dict)
                               else getattr(target_face, '_temporal_other_track_ids', []))
                    _frame_index = getattr(self._tls, 'frame_idx', 0)
                    _occlusion_frame_index = 0 if _frame_index is None else _frame_index
                    _occlusion_confidence = _face_conf
                    _occlusion_motion = _motion
                    _occlusion_interaction = _interaction
                    _occlusion_others = _others
                    _occlusion_decision = _occlusion_mgr.prepare(
                        _occlusion_tid, _occlusion_frame_index,
                        _occlusion_support, observation=frame,
                        confidence=_face_conf, motion=_motion,
                        interaction_score=_interaction, other_track_ids=_others)
                    if _occlusion_decision.mode == 'propagate':
                        _occlusion_propagated_mask = _occlusion_mgr.propagate(
                            _occlusion_tid, _occlusion_frame_index,
                            _occlusion_decision, confidence=_face_conf)
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_masking.py:temporal_occlusion", _degrade_error, "fallback continued")
                warn_compositing_fallback('temporal occlusion', _degrade_error)
                _occlusion_decision = None

        # ── Should this face be masked on an UNWARPED crop instead? ───────────
        # Default: no. This used to route by pose, and the reason it gave was
        # that "the standard affine-aligned crop is too distorted for a
        # frontal-trained mask model to label correctly" on a turned or tilted
        # head. That premise is false, and measurably so.
        #
        # estimate_norm forces a SimilarityTransform (use_affine = False, and
        # the alignment fit returns a similarity). A similarity is a
        # rotation, a uniform scale and a translation. It cannot shear, squash or
        # otherwise distort anything. Measured over yaw +/-90 x pitch +/-40 x
        # roll +/-30 x four crop sizes, in all three alignment modes: anisotropy
        # 1.000000000 exactly, worst shear 2.8e-14 degrees. The aligned crop is
        # the same face, rotated upright and zoomed — which is what the mask
        # models were trained on.
        #
        # So the path had no benefit to trade against its three real costs:
        #
        #   * it shows the model a smaller face. Interocular over the crop it
        #     sits in — frontal 23.3% aligned vs 15.0% boxed, yaw 60 12.2% vs
        #     7.5%, yaw 60 with 30 of pitch 16.6% vs 8.1%. Half the linear
        #     resolution, and framing these models never saw in training.
        #   * it undoes the in-plane rotation, handing a segmenter trained on
        #     upright faces a tilted one.
        #   * switching between two differently-derived masks mid-clip is itself
        #     a flicker source — NonFrontalRouter's whole existence is to damp
        #     the chatter that switching causes.
        #
        # And it engaged precisely on turned and tilted faces, which is where the
        # original leaking back through the middle of a swapped face gets
        # reported. `_mask_crop_box` now boxes the aligned crop's own footprint,
        # so the path is much better behaved if it is turned back on, but on this
        # evidence it should not be on by default.
        #
        # ROOP_NONFRONTAL_MASK: 0 (default) never take it; `auto` restore the
        # pose routing; 1 always take it for a dense masker.
        # ROOP_NONFRONTAL_MASK: 0 (default) never take it; `auto` restore the
        # pose routing; 1 always take it for a dense masker.
        _nf_mode = nonfrontal_mask_mode()
        if _nf_mode == '1':
            is_non_frontal = True
        elif _nf_mode == 'auto':
            router = getattr(self, '_nonfrontal_router', None)
            if router is not None and not _NO_HYST:
                is_non_frontal = router.verdict(
                    kps, tgt_pitch_deg, getattr(self._tls, 'frame_idx', None))
            else:
                is_non_frontal = nonfrontal_score(kps, tgt_pitch_deg) > 1.0
        else:
            is_non_frontal = False

        crop_box = None
        if crop_box is not None:
            # Run mask on the unwarped bounding-box crop so the face appears in its
            # natural (unwarped) orientation, preventing mask distortion from the
            # affine alignment that canonical crop space would introduce.
            h_frame, w_frame = orig_frame.shape[:2]
            x0, y0, x1, y1, crop_x0, crop_y0, crop_x1, crop_y1 = crop_box

            cropped = orig_frame[crop_y0:crop_y1, crop_x0:crop_x1].copy()
            
            pad_left   = crop_x0 - x0
            pad_right  = x1 - crop_x1
            pad_top    = crop_y0 - y0
            pad_bottom = y1 - crop_y1
            
            if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
                cropped = cv2.copyMakeBorder(cropped, pad_top, pad_bottom, pad_left, pad_right,
                                             cv2.BORDER_CONSTANT, value=0)
            
            # Run the mask processor on the unwarped padded crop
            if p_name == 'mask_xseg3':
                mask_crop = processor.Run(
                    cropped,
                    self.options.masking_text,
                    target_face=target_face,
                    frame_idx=getattr(self._tls, 'frame_idx', None),
                    track_id=_track_id,
                )
            else:
                # mask_realityux deliberately gets NO target_face/M here: its mouth
                # and neighbour-protection work from frame landmarks through M,
                # and M maps the ALIGNED crop, not this unwarped box. Ownership
                # (_region_owner_in_crop) and the compositor's non-target
                # protection still apply to the result below.
                mask_crop = processor.Run(cropped, self.options.masking_text)
            
            # Resize mask to padded-crop dimensions
            padded_w = x1 - x0
            padded_h = y1 - y0
            mask_resized = cv2.resize(mask_crop, (padded_w, padded_h), interpolation=cv2.INTER_LINEAR)
            
            # Extract only the valid (non-padded) region that corresponds to original frame pixels.
            valid_x0 = pad_left
            valid_y0 = pad_top
            valid_x1 = padded_w - max(0, pad_right)
            valid_y1 = padded_h - max(0, pad_bottom)
            valid_mask = mask_resized[valid_y0:valid_y1, valid_x0:valid_x1]
            
            # Guard against rounding-induced size mismatch before pasting
            expected_h = crop_y1 - crop_y0
            expected_w = crop_x1 - crop_x0
            if valid_mask.shape[0] != expected_h or valid_mask.shape[1] != expected_w:
                valid_mask = cv2.resize(valid_mask, (expected_w, expected_h), interpolation=cv2.INTER_LINEAR)
            
            # Build a full-frame mask (default 1.0 = restore original) and paste the
            # face-region result into the correct location.
            full_frame_mask = np.ones((h_frame, w_frame), dtype=np.float32)
            full_frame_mask[crop_y0:crop_y1, crop_x0:crop_x1] = valid_mask
            
            # Warp the full-frame mask into the aligned canonical crop space using M.
            # borderValue=1.0 so out-of-face regions keep the "restore original" default.
            ch, cw = frame.shape[:2]
            img_mask = cv2.warpAffine(full_frame_mask, M, (cw, ch),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
        else:
            seen = foreground_cutout.without_others(frame, target_face, M)
            asked = getattr(getattr(self, '_tls', None), 'occluder_raw', None)
            if asked is not None and asked[0] is processor and np.array_equal(asked[1], seen):
                img_mask = np.array(asked[2])       # already asked before the swap (_occluder_over)
            elif p_name == 'mask_sam2':
                img_mask = processor.get_crop_mask(
                    getattr(self._tls, 'frame_idx', None),
                    getattr(self._tls, 'cur_M', None),
                    frame.shape)
            elif p_name == 'mask_xseg3':
                img_mask = processor.Run(
                    seen,
                    self.options.masking_text,
                    target_face=target_face,
                    frame_idx=getattr(self._tls, 'frame_idx', None),
                    track_id=_track_id,
                    M=M,
                )
            elif p_name == 'mask_realityux':
                img_mask = processor.Run(
                    seen,
                    self.options.masking_text,
                    target_face=target_face,
                    frame_faces=getattr(self._tls, 'frame_faces', None),
                    M=M,
                    orig_frame=orig_frame,
                )
                if bool(getattr(roop.globals, 'enable_xseg_occlusion', False)):
                    try:
                        self._tls._last_rux_occ = (
                            id(target_face) if target_face is not None else None,
                            getattr(self._tls, 'frame_idx', None),
                            np.squeeze(np.asarray(img_mask, dtype=np.float32)).copy(),
                        )
                    except Exception as _rux_err:
                        _swallowed("roop/procmgr_masking.py:last_rux_occ", _rux_err, "skipping RUX mask snapshot")
                        self._tls._last_rux_occ = None
                else:
                    self._tls._last_rux_occ = None
            else:
                if p_name not in ('mask_occluder', 'mask_xseg3'):
                    self._tls._last_rux_occ = None
                img_mask = processor.Run(seen, self.options.masking_text)
                if p_name == 'mask_xseg' and mask_guided_filter_enabled():
                    with _prof('mask_refine'):
                        img_mask = refine_mask_edges(img_mask, frame)

        img_mask = _unknown_keeps_original(img_mask)
        if p_name in dense_maskers and p_name != 'mask_clip2seg':           # that one masks what the user wrote
            img_mask = _open_in_blur(img_mask, target_face, M, frame.shape)

        # Specific improvement for the occluder family: threshold and blur to
        # prevent ghosting (xseg_3 shares the face_occluder output convention).
        self._tls._occ_yielded_to_rux = None
        if p_name in ('mask_occluder', 'mask_xseg3'):
            if p_name == 'mask_occluder':
                binary_mask = _without_specks((img_mask > 0.35).astype(np.float32))
                k = _edge_blur_kernel(M, frame.shape, img_mask.shape)
                img_mask = (cv2.GaussianBlur(binary_mask, (k, k), 0) if k > 1
                            else binary_mask)
                # Guard against face_occluder.onnx collapsing on profile / kissing
                # faces when Mask_RealityUX already ran with DFL XSeg occlusion.
                _rux_rec = getattr(self._tls, '_last_rux_occ', None)
                if (_rux_rec is not None and target_face is not None
                        and _rux_rec[0] == id(target_face)
                        and _rux_rec[1] == getattr(self._tls, 'frame_idx', None)):
                    _rux_arr = _rux_rec[2]
                    _occ_arr = np.squeeze(np.asarray(img_mask, dtype=np.float32))
                    _rux_keep = float((_rux_arr < 0.5).sum()) / max(1, _rux_arr.size)
                    _occ_keep = float((_occ_arr < 0.5).sum()) / max(1, _occ_arr.size)
                    from roop import face_contact
                    _turned_or_contact = face_contact.unreliable(target_face)
                    if _turned_or_contact or (_rux_keep > 0.12 and _occ_keep < 0.65 * _rux_keep):
                        # Trust Mask_RealityUX's XSeg + FaceParser segmentation instead
                        # of letting face_occluder erase profile/kissing cheeks or jaws.
                        # Except where only the landmark floor said face: two models disagree there.
                        _widened = getattr(self._tls, '_floor_widened', None)
                        img_mask = (np.zeros_like(img_mask, dtype=np.float32) if _widened is None else
                                    np.minimum(np.asarray(img_mask, dtype=np.float32), cv2.resize(
                                        _widened, _occ_arr.shape[::-1]).reshape(img_mask.shape)))
                        self._tls._occ_yielded_to_rux = (
                            id(target_face),
                            getattr(self._tls, 'frame_idx', None),
                        )
            else:
                # Stage 7: Confidence-aware smoothstep refinement & photographic edge guided filtering
                # replaces hard >0.35 thresholding which caused mask popping and edge shimmer.
                try:
                    from roop.xseg3_optimizer import refine_xseg3_mask
                    _conf = 1.0
                    if target_face is not None:
                        _conf = float(target_face.get('_temporal_confidence', target_face.get('det_score', 1.0))
                                      if isinstance(target_face, dict)
                                      else getattr(target_face, '_temporal_confidence', getattr(target_face, 'det_score', 1.0)))
                    with _prof('mask_refine'):
                        img_mask = refine_xseg3_mask(
                            raw_mask_256=img_mask,
                            guide_frame=frame,
                            target_face=target_face,
                            confidence=_conf,
                            M=M,
                        )
                except Exception as _e_xseg3:
                    _swallowed("roop/procmgr_masking.py:xseg3_refine", _e_xseg3, "xseg3 refinement fallback")

        if (p_name in dense_maskers and p_name not in ('mask_occluder', 'mask_xseg3')
                and kps is not None and M is not None):
            # The floor cannot tell a tilted head from a hand, so it may only widen the swap when
            # the occluder also runs and can close what it opened.
            # Points known to be covered settle it: that small mask is right (the occluder took a finger for skin).
            self._tls._floor_widened = None
            covered = isinstance(target_face, dict) and target_face.get('_visible_anchors', 1.0) < track_lock.UNCOVERED
            if not covered and any(getattr(p, 'processorname', None) in OCCLUDER_FAMILY
                   for p in getattr(self, 'processors', None) or ()):
                _recovered = _recover_undersized_mask(img_mask, kps, M)
                if _recovered is not img_mask:
                    self._tls._floor_widened = np.squeeze(img_mask - _recovered).astype(np.float32)
                    img_mask = _recovered

        # Anti-flicker: smooth the mask edge over time, before anything reads it. sam2 tracks its own mask and
        # a rotated crop space is not comparable frame to frame.
        _ms = self._cur_mask_stab() if p_name in dense_maskers and self._stab_active else None
        if _ms is not None and kps is not None and rotation_action is None:
            try:
                with _prof('stabilize'):
                    if getattr(_ms, 'flow_warp', False):
                        flow_args = {}
                        if getattr(_ms, 'confidence_flow', False):
                            tid = self._temporal_track_id(target_face)
                            if tid is None and isinstance(target_face, dict):
                                tid = target_face.get('_stage2_track')
                            flow_args['track_id'] = (p_name, tid) if tid is not None else None
                        img_mask = _ms.apply(img_mask, kps, self._cur_stab_t(), guide=frame, **flow_args)
                    else:
                        img_mask = _ms.apply(img_mask, kps, self._cur_stab_t())
            except Exception as exc:
                _swallowed("roop/procmgr_masking.py:mask_stabilisation", exc, "unsmoothed mask used")
                warn_compositing_fallback('mask stabilisation', exc)

        if (_occlusion_mgr is not None and _occlusion_decision is not None
                and _occlusion_frame_index is not None):
            try:
                if _occlusion_decision.mode == 'propagate':
                    if _occlusion_propagated_mask is not None:
                        img_mask = _occlusion_propagated_mask
                elif _occlusion_decision.mode == 'analyze':
                    img_mask = _occlusion_mgr.observe(
                        _occlusion_tid, _occlusion_frame_index, _occlusion_support,
                        img_mask, confidence=_occlusion_confidence,
                        motion=_occlusion_motion,
                        interaction_score=_occlusion_interaction,
                        other_track_ids=_occlusion_others,
                        analysis_mode=_occlusion_decision.reason)
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_masking.py:temporal_occlusion_apply",
                           _degrade_error, "current mask used")
                warn_compositing_fallback('temporal occlusion apply', _degrade_error)

        if p_name in ('mask_occluder', 'mask_xseg3'):
            _stamp_occlusion_state(target_face, img_mask, M)

        # Enforce per-face ownership. A neighboring face becomes an explicit
        # restore region for this face's mask.
        _owner = _region_owner_in_crop(region, orig_frame, M, img_mask.shape, src_shape=frame.shape)
        if _owner is not None:
            _restore = 1.0 - _owner
            _mask_arr = np.asarray(img_mask, dtype=np.float32)
            if _mask_arr.ndim == 3 and _restore.ndim == 2:
                _restore = _restore[..., None]
            elif _mask_arr.ndim == 2 and _restore.ndim == 3:
                _restore = np.squeeze(_restore)
            img_mask = np.maximum(_mask_arr, _restore)

        if defer_composite:
            return target, img_mask
        return self._composite_mask(img_mask, frame, target), img_mask

    def _composite_mask(self, img_mask, frame: Frame, target: Frame):
        """Blend `target` back toward `frame` under `img_mask`.

        Split out from process_mask because this is the ONLY part that depends on
        `target`. Everything above computes img_mask from `frame`/`target_face`/
        `M`, which are identical for the swapped and the enhanced crop — so with
        an enhancer active the whole mask computation used to run twice per face
        for byte-identical results. img_mask is resized here rather than earlier
        precisely so one mask can serve targets of different sizes (the swapped
        crop is 256, the enhanced one 512).
        """
        if img_mask.ndim > 2:
            img_mask = np.squeeze(img_mask)
        if img_mask.shape[:2] != target.shape[:2]:
            img_mask = cv2.resize(img_mask, (target.shape[1], target.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
        # reshape is a view for the normal 2-D mask; do not allocate a 3-channel
        # copy merely to make NumPy broadcasting explicit.
        img_mask = np.reshape(img_mask, [img_mask.shape[0], img_mask.shape[1], 1])

        if frame.shape[:2] != target.shape[:2]:
            frame_resized = cv2.resize(frame, (target.shape[1], target.shape[0]))
        else:
            frame_resized = frame

        inv_mask = 1.0 - img_mask
        if self.options.show_face_masking:
            result = frame_resized.astype(np.float32)
            np.multiply(result, inv_mask, out=result)
            return np.uint8(result)

        if (frame_resized.dtype == target.dtype == np.uint8
                and target.ndim == 3 and target.shape[2] == 3 and frame_resized.shape == target.shape):
            # Linear light, rounded (roop.linear_blend): the XSeg / RealityUX / SAM 2
            # occluder edge is exactly where the sRGB code-value mix drew a dark fringe,
            # and the truncating cast darkened the same band by another 0.5 level.
            return linear_blend.blend(frame_resized, target, img_mask)

        # One destination buffer and two in-place multiplies instead of three
        # full-crop temporaries from chained broadcasting expressions.
        result = target.astype(np.float32)
        np.multiply(result, inv_mask, out=result)
        overlay = frame_resized.astype(np.float32)
        np.multiply(overlay, img_mask, out=overlay)
        result += overlay
        return cv2.convertScaleAbs(np.clip(np.nan_to_num(result, nan=0.0), 0, 255))

    def create_mouth_mask(self, face:Face, frame:Frame, mask_offsets=None):
        mouth_cutout = None
        mouth_mask_points = None
        # Initialize so the return is always safe even when landmarks is absent
        min_x, min_y, max_x, max_y = 0, 0, 0, 0
        # Scale factors for each side of the mouth bounding box (indices 6-9).
        # 1.0 = default padding; 2.0 = double padding (larger mouth region).
        if mask_offsets is not None and len(mask_offsets) >= 10:
            s_top, s_bot, s_left, s_right = mask_offsets[6], mask_offsets[7], mask_offsets[8], mask_offsets[9]
        else:
            s_top = s_bot = s_left = s_right = 1.0
        landmarks = face.landmark_2d_106
        if landmarks is not None:
            mouth_points = landmarks[52:72].astype(np.int32)
            raw_min_x, raw_min_y = np.min(mouth_points, axis=0)
            raw_max_x, raw_max_y = np.max(mouth_points, axis=0)
            mouth_w = max(1, raw_max_x - raw_min_x)
            mouth_h = max(1, raw_max_y - raw_min_y)
            pad_top    = int(mouth_h * 0.35 * s_top)
            pad_bottom = int(mouth_h * 0.50 * s_bot)
            pad_left   = int(mouth_w * 0.40 * s_left)
            pad_right  = int(mouth_w * 0.40 * s_right)
            min_x = max(0, raw_min_x - pad_left)
            min_y = max(0, raw_min_y - pad_top)
            max_x = min(frame.shape[1], raw_max_x + pad_right)
            max_y = min(frame.shape[0], raw_max_y + pad_bottom)
            mouth_cutout = frame[min_y:max_y, min_x:max_x].copy()
            # Landmark points in cutout-local coordinates for polygon masking
            mouth_mask_points = mouth_points - np.array([min_x, min_y], dtype=np.int32)
        return mouth_cutout, (min_x, min_y, max_x, max_y), mouth_mask_points

    def preserve_visible_teeth(self, frame:Frame, original:Frame, face:Face,
                               region=None, strength:float=0.90) -> Frame:
        """Put only bright, visible teeth back over the swapped face.

        The active React pipeline uses the InsightFace swap processor, while the
        older frame processor owns the 68-point inner-mouth passthrough.  That
        left the live path with no protection for a real smile: RestoreFormer
        could turn a narrow row of teeth into a dark lip line.  Restoring the
        whole mouth would also restore the target identity, so this deliberately
        copies only low-chroma bright pixels inside the target's mouth hull.

        The operation is conservative and geometry-gated.  It is a no-op when
        dense landmarks are unavailable, when the mouth is closed/tiny, when no
        plausible tooth pixels are present, or when an explicit mouth/lip-sync
        stage owns the same region.
        """
        if (os.environ.get('ROOP_PRESERVE_TEETH', '1').strip().lower()
                in ('0', 'off', 'false', 'no')):
            return frame
        if (frame is None or original is None or face is None
                or getattr(frame, 'size', 0) == 0
                or getattr(original, 'size', 0) == 0
                or frame.ndim != 3 or original.ndim != 3
                or frame.shape[:2] != original.shape[:2]):
            return frame
        try:
            landmarks = getattr(face, 'landmark_2d_106', None)
            if landmarks is None and isinstance(face, dict):
                landmarks = face.get('landmark_2d_106')
            if landmarks is None:
                return frame
            points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
            if points.shape[0] < 72 or not np.isfinite(points[52:72]).all():
                return frame

            mouth_points = points[52:72]
            min_x, min_y = np.floor(np.min(mouth_points, axis=0)).astype(int)
            max_x, max_y = np.ceil(np.max(mouth_points, axis=0)).astype(int)
            mouth_w = int(max_x - min_x)
            mouth_h = int(max_y - min_y)
            # A closed mouth has no useful interior after this conservative
            # erosion.  The aspect gate also rejects small landmark glitches.
            if mouth_w < 10 or mouth_h < max(5, int(round(mouth_w * 0.07))):
                return frame

            h, w = frame.shape[:2]
            hull = cv2.convexHull(np.round(mouth_points).astype(np.int32))
            mouth_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mouth_mask, hull, 255)

            # Remove the lip rim.  Teeth are expected in the interior, not on
            # the outer mouth contour where a lip highlight could be mistaken
            # for a tooth.
            erode_px = max(1, min(5, int(round(min(mouth_w, mouth_h) * 0.10))))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
            inner = cv2.erode(mouth_mask, kernel, iterations=1)
            inner_pixels = inner > 0
            if int(inner_pixels.sum()) < 6:
                return frame

            gray = cv2.cvtColor(original[:, :, :3], cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(original[:, :, :3], cv2.COLOR_BGR2HSV)
            values = gray[inner_pixels].astype(np.float32)
            p50 = float(np.percentile(values, 50))
            # Relative thresholding handles dark scenes while the floor keeps
            # pale skin highlights from turning into a false tooth region.
            threshold = max(110.0, p50 + 26.0)
            candidates = ((gray >= threshold) & (hsv[:, :, 1] <= 170)
                          & inner_pixels).astype(np.uint8) * 255
            candidates = cv2.morphologyEx(
                candidates, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            candidate_pixels = candidates > 0
            candidate_count = int(candidate_pixels.sum())
            interior_count = int(inner_pixels.sum())
            # Reject isolated noise and an all-white interior, the latter being
            # a sign that the landmark hull is on skin rather than an open mouth.
            if (candidate_count < 3
                    or candidate_count > max(12, int(interior_count * 0.55))):
                return frame

            alpha = cv2.GaussianBlur(
                candidates.astype(np.float32) / 255.0, (0, 0),
                sigmaX=max(0.8, min(2.0, mouth_w / 35.0)))
            alpha = np.minimum(alpha, inner.astype(np.float32) / 255.0)
            alpha *= max(0.0, min(1.0, float(strength)))

            if region is not None:
                own = region.crop(0, 0, w, h)
                if own is not None:
                    own = np.asarray(own, dtype=np.float32)
                    if own.shape[:2] != alpha.shape:
                        own = cv2.resize(own, (w, h), interpolation=cv2.INTER_LINEAR)
                    alpha *= np.clip(own, 0.0, 1.0)

            if float(alpha.max()) <= 1e-4:
                return frame
            y0, x0, y1, x1 = max(0, min_y), max(0, min_x), min(h, max_y + 1), min(w, max_x + 1)
            box = np.s_[y0:y1, x0:x1]
            out = frame.copy()
            out[box] = linear_blend.blend(original[box], frame[box], alpha[box])
            return out
        except (cv2.error, TypeError, ValueError, FloatingPointError) as _teeth_err:
            _swallowed('roop/procmgr_masking.py:preserve_visible_teeth', _teeth_err,
                       'visible teeth not restored')
            return frame

    def apply_eyes_area(self, frame, original, face, strength=1.0, feather=25.0,
                        size=1.0, rx=1.0, ry=1.0, yaw=0.0, pitch=0.0, region=None,
                        eye_strengths=None):
        """Composite the TARGET's own eyes back over the swapped result.

        The counterpart to `restore_original_mouth`, and arguably the more
        useful of the two: every identity swapper in this app works from a
        112-128px aligned crop, so the eyes — the smallest high-frequency
        detail in a face and the first thing a viewer looks at — come back
        soft, with the gaze subtly redirected toward wherever the source was
        looking. Bringing the plate's own eyes back keeps the target's gaze and
        catchlights while the rest of the face stays swapped.

        Built on the 5 arcface keypoints rather than the 106-point landmarks
        the mouth uses. kps[0]/kps[1] are the eye centres, they are present for
        EVERY detector engine in this app, and they are what the alignment
        itself is fitted to — whereas landmark_2d_106 is optional (it is absent
        unless the 106 model ran) and its index ranges differ between packs. An
        ellipse about a known centre is also the right primitive here: an eye
        is not a polygon anyone needs to trace, and VisoMaster's equivalent
        control is an ellipse for the same reason.

        Radii are expressed as fractions of the INTEROCULAR distance, so the
        region tracks the face's size on screen without a per-clip retune.
        """
        kps = getattr(face, 'kps', None)
        if kps is None or len(kps) < 2 or strength <= 0:
            return frame
        # Off-axis stand-down: taper smoothly to 0 so a turned/pitched head never gets a doubled socket.
        _ay = abs(float(yaw or 0.0))
        _ap = abs(float(pitch or 0.0))
        _fy = 1.0 if _ay <= 18.0 else max(0.0, 1.0 - (_ay - 18.0) / (38.0 - 18.0))
        _fp = 1.0 if _ap <= 30.0 else max(0.0, 1.0 - (_ap - 30.0) / (50.0 - 30.0))
        strength = float(strength) * _fy * _fp
        if strength <= 0.0:
            return frame
        try:
            eyes = np.asarray(kps, dtype=np.float32)[:2]
            d = float(np.linalg.norm(eyes[1] - eyes[0]))
            if d < 2.0:
                # Eye separation has collapsed — a true profile. There is no
                # second eye to restore and the first is a sliver; anything
                # pasted here lands on the side of the nose.
                return frame

            # An eye spans roughly 0.42x the interocular distance across and
            # 0.26x tall, measured on the project's reference head. Halved to
            # radii, then scaled by the user's factors.
            base_x = d * 0.21 * size * rx
            base_y = d * 0.13 * size * ry
            if base_x < 1 or base_y < 1:
                return frame

            h, w = frame.shape[:2]
            pad = int(max(base_x, base_y) + feather + 4)
            min_x = max(0, int(min(eyes[:, 0]) - base_x) - pad)
            max_x = min(w, int(max(eyes[:, 0]) + base_x) + pad)
            min_y = max(0, int(min(eyes[:, 1]) - base_y) - pad)
            max_y = min(h, int(max(eyes[:, 1]) + base_y) + pad)
            if max_x - min_x < 4 or max_y - min_y < 4:
                return frame

            mask = np.zeros((max_y - min_y, max_x - min_x), dtype=np.float32)
            if eye_strengths is None:
                per_eye_strengths = (1.0, 1.0)
            else:
                try:
                    per_eye_strengths = tuple(float(value) for value in eye_strengths[:2])
                    if len(per_eye_strengths) != 2:
                        per_eye_strengths = (1.0, 1.0)
                except (TypeError, ValueError):
                    per_eye_strengths = (1.0, 1.0)
            for eye_index, (ex, ey) in enumerate(eyes):
                cv2.ellipse(mask, (int(ex - min_x), int(ey - min_y)),
                            (int(base_x), int(base_y)), 0, 0, 360,
                            max(0.0, min(1.0, per_eye_strengths[eye_index])), -1)

            # Feather is given as a fraction of the eye radius, not in pixels:
            # a 15px softening is most of a distant face's eye and a hairline on
            # a close-up, so a pixel value would need retuning per shot.
            fk = int(max(base_x, base_y) * (feather / 100.0))
            fk = max(1, min(fk, 99))
            mask = cv2.GaussianBlur(mask, (fk * 2 + 1, fk * 2 + 1), 0)

            if eye_strengths is None:
                mask *= float(strength)
            else:
                mask *= max(0.0, min(1.0, float(strength)))
            # Don't restore this person's eyes over the face next to them: the
            # ellipse is a rectangle's worth of plate, and on interacting faces
            # its feather reaches the neighbour.
            if region is not None:
                own = region.crop(min_x, min_y, max_x, max_y)
                if own is not None:
                    mask *= own
            if mask.max() <= 0:
                return frame

            roi = frame[min_y:max_y, min_x:max_x]
            plate = original[min_y:max_y, min_x:max_x]
            if plate.shape != roi.shape:
                return frame
            # Match the swapped skin's colour before blending, or a restored eye
            # reads as a patch of the original grade on a regraded face — the
            # enhancer and any colour transfer have already moved the result.
            plate = self.apply_color_transfer(plate, roi)

            frame[min_y:max_y, min_x:max_x] = linear_blend.blend(plate, roi, mask)

            if self.options.show_face_area_overlay:
                blue = np.zeros_like(frame[min_y:max_y, min_x:max_x])
                blue[:, :, 0] = 255      # BGR blue, distinct from the mouth's red
                frame[min_y:max_y, min_x:max_x] = cv2.addWeighted(
                    frame[min_y:max_y, min_x:max_x], 0.5, blue, 0.5, 0)
        except Exception as e:
            _swallowed('roop/procmgr_masking.py:apply_eyes_area', e, 'eye overlay skipped')
        return frame

    def create_feathered_mask(self, shape, feather_amount=30):
        mask = np.zeros(shape[:2], dtype=np.float32)
        center = (shape[1] // 2, shape[0] // 2)
        # Use full extent so lip-adjacent pixels are fully inside the ellipse.
        # Feathering then falls off only at the bounding-box edge, not into the lips.
        axes = (max(1, shape[1] // 2), max(1, shape[0] // 2))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
        mask = cv2.GaussianBlur(mask, (feather_amount * 2 + 1, feather_amount * 2 + 1), 0)
        max_val = np.max(mask)
        return mask / max_val if max_val > 0 else mask

    def apply_mouth_area(self, frame:np.ndarray, mouth_cutout:np.ndarray, mouth_box:tuple, mouth_polygon=None, mouth_blend:float=10.0, yaw:float=0.0, pitch:float=0.0, region=None, strength:float=1.0) -> np.ndarray:
        min_x, min_y, max_x, max_y = mouth_box
        box_width = max_x - min_x
        box_height = max_y - min_y
        if mouth_cutout is None or box_width <= 0 or box_height <= 0:
            return frame
        try:
            resized_mouth_cutout = cv2.resize(mouth_cutout, (box_width, box_height))
            roi = frame[min_y:max_y, min_x:max_x]
            if roi.shape != resized_mouth_cutout.shape:
                resized_mouth_cutout = cv2.resize(resized_mouth_cutout, (roi.shape[1], roi.shape[0]))
            color_corrected_mouth = self.apply_color_transfer(resized_mouth_cutout, roi)

            if mouth_polygon is not None:
                # mouth_polygon arrives from create_mouth_mask in mouth_BOX-local
                # coordinates (the landmarks minus the box origin) — NOT in the
                # cutout's own pixel space. Those two coincide only when the
                # cutout IS the box crop, which is true for restore_original_mouth
                # and false for lip-sync, whose cutout is a slice of a generated
                # 256x256 face crop. Rescaling by the cutout's size therefore blew
                # the hull up by ~1.5-2x on a large face (leaving a third of the
                # mask inside the box) and shrank it toward the top-left on a
                # small one. The box is the space being drawn into, so the points
                # are already in the right frame of reference.
                hull = cv2.convexHull(np.asarray(mouth_polygon, dtype=np.int32))
                mask = np.zeros(resized_mouth_cutout.shape[:2], dtype=np.uint8)
                cv2.fillConvexPoly(mask, hull, 255)
                # mouth_blend (0-30) controls dilation and edge softness.
                # At 0: binary mask with only 3px anti-alias blur (hardest edge).
                # Higher values expand the mask outward and soften the transition.
                dilate_px = max(0, min(int(mouth_blend), box_width // 4))
                if dilate_px > 0:
                    dilate_kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (dilate_px * 2 + 1, dilate_px * 2 + 1))
                    mask = cv2.dilate(mask, dilate_kernel, iterations=1)
                    blur_k = dilate_px * 2 + 1
                else:
                    blur_k = 3
                mask = cv2.GaussianBlur(mask.astype(np.float32), (blur_k, blur_k), 0)
                mask /= 255.0
            else:
                feather_amount = max(1, min(30, box_width // 15, box_height // 15))
                mask = self.create_feathered_mask(resized_mouth_cutout.shape, feather_amount)

            # Same reason as the eye restore: the dilated mouth hull of one face
            # must not write over the face beside it (see roop.face_overlap).
            if region is not None:
                own = region.crop(min_x, min_y, max_x, max_y)
                if own is not None:
                    mask = mask * own

            mask *= max(0.0, min(1.0, float(strength)))

            frame[min_y:max_y, min_x:max_x] = linear_blend.blend(color_corrected_mouth, roi, mask)

            if self.options.show_face_area_overlay:
                # Draw a red overlay on the mouth restore region so it's visible
                # alongside the green face-swap overlay
                red_overlay = np.zeros_like(frame[min_y:max_y, min_x:max_x])
                red_overlay[:, :, 2] = 255  # BGR red
                frame[min_y:max_y, min_x:max_x] = cv2.addWeighted(
                    frame[min_y:max_y, min_x:max_x], 0.5, red_overlay, 0.5, 0)
        except Exception as e:
            _swallowed('roop/procmgr_masking.py:apply_mouth_area', e, 'mouth overlay skipped')
        return frame
