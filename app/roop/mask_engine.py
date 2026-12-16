"""Stage 4 mattes on a fixed 256-pixel aligned grid."""

from dataclasses import dataclass

import cv2
import numpy as np

from roop.stage4_settings import PRESERVED

SIZE = 256
REGIONS = {
    "skin": (1,), "eyebrows": (2, 3), "eyes": (4, 5), "nose": (10,),
    "upper_lip": (12,), "inner_mouth": (11,), "lower_lip": (13,),
    "hair": (17,), "glasses": (6,), "neck": (14, 15),
}

@dataclass(frozen=True)
class MaskBundle:
    xseg: np.ndarray
    semantic: np.ndarray
    boundary: np.ndarray
    skin: np.ndarray
    neck: np.ndarray
    final_alpha: np.ndarray
    labels: np.ndarray | None


def fit_mask(mask, shape=(SIZE, SIZE), interpolation=cv2.INTER_LINEAR):
    mask = np.asarray(mask, dtype=np.float32).reshape(mask.shape[:2])
    if mask.shape != shape:
        mask = cv2.resize(mask, shape[::-1], interpolation=interpolation)
    return np.clip(np.nan_to_num(mask, nan=0.0), 0.0, 1.0)


def _morph(mask, radius, expand):
    if not radius:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return (cv2.dilate if expand else cv2.erode)(mask, kernel)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lock_alpha(alpha, temporal, key):
    """Carry soft alpha where the current frame still supports the same edge."""
    flow, previous, current = temporal
    fresh = np.asarray(alpha, dtype=np.float32)
    old = previous.get(key)
    locked = fresh
    if flow is not None and old is not None and old.shape == fresh.shape:
        shape = fresh.shape[:2]
        warped = flow.warp(old, shape).reshape(fresh.shape)
        confidence = flow.weight(shape)
        if fresh.ndim == 3:
            confidence = confidence[..., None]
        weight = .9 * confidence * (np.abs(warped - fresh) < .33)
        locked = np.minimum(fresh + weight * (warped - fresh), np.minimum(1.0, fresh * 2.0))
    current[key] = locked.copy()
    return locked


def anatomy(landmarks, kps, matrix, yaw=0.0):
    """Build the landmark silhouette with the swap affine."""
    from roop.procmgr_masking import landmark_hull

    if landmarks is None or len(landmarks) < 53 or not np.isfinite(landmarks).all():
        return np.ones((SIZE, SIZE), np.float32), None
    hull, _, _ = landmark_hull(landmarks, kps)
    points = cv2.transform(hull.astype(np.float32), matrix)
    outline = np.zeros((SIZE, SIZE), np.float32)
    cv2.fillConvexPoly(outline, np.rint(points).astype(np.int32), 1.0)
    # Allow a few pixels of landmark error. XSeg still limits actual coverage.
    outline = _morph(outline, 7, True)
    return outline, None


def build_mask(visibility, labels, boundary, *, taper=None, preserve=PRESERVED,
               erode_dilate=0, border_fade=(0, 0, 0, 0), gaussian_blur=2,
               occluder_size=0, stabilize=None):
    """Positive morphology grows the boundary or, for occluder_size, XSeg holes."""
    raw_visible = fit_mask(visibility)
    visible = _morph(raw_visible, round(abs(occluder_size) * .16), occluder_size < 0)
    outline = fit_mask(boundary)
    outline = _morph(outline, round(abs(erode_dilate)), erode_dilate > 0)
    distance = cv2.distanceTransform(np.pad((outline > .5).astype(np.uint8), 1),
                                     cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    boundary_weight = smoothstep(distance / 10.0)
    if gaussian_blur > 0:
        boundary_weight = cv2.GaussianBlur(boundary_weight, (0, 0), gaussian_blur)
        boundary_weight *= outline
    if taper is not None:
        boundary_weight *= fit_mask(taper)
    row = np.arange(SIZE, dtype=np.float32)
    for width, coords in zip(border_fade, (row[:, None], row[::-1, None],
                                          row[None, :], row[None, ::-1])):
        if width > 0:
            boundary_weight *= smoothstep(coords / width)

    if labels is None:
        semantic = np.ones_like(visible)
        skin = neck = np.zeros_like(visible, dtype=bool)
    else:
        labels = np.asarray(labels, dtype=np.uint8)
        ids = [label for name in preserve for label in REGIONS[name]]
        protected = np.isin(labels, ids).astype(np.float32)
        # Area reduction retains subpixel coverage from the full parser grid.
        semantic = 1.0 - fit_mask(protected, interpolation=cv2.INTER_AREA)
        skin = fit_mask(labels == 1, interpolation=cv2.INTER_AREA) >= .999
        neck = fit_mask(np.isin(labels, REGIONS["neck"]), interpolation=cv2.INTER_AREA) >= .999
        labels = cv2.resize(labels, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)

    raw = {"xseg": visible, "semantic": semantic, "boundary": boundary_weight}
    layers = raw if stabilize is None else {
        name: 1.0 - fit_mask(stabilize(name, 1.0 - layer))
        for name, layer in raw.items()
    }
    # Current exclusions win immediately, even when flow carries old coverage.
    xseg = np.minimum(layers["xseg"], np.minimum(1.0, visible * 2.0))
    semantic = np.minimum(layers["semantic"], semantic)
    boundary = np.minimum(layers["boundary"], np.minimum(1.0, boundary_weight * 2.0))
    valid = (raw_visible >= .98) & (visible >= .98) & (xseg >= .95)
    return MaskBundle(xseg, semantic, boundary, skin & valid & (semantic >= .99),
                      neck & valid, xseg * semantic * boundary, labels)
