"""Paint over a foreground occluder in an aligned face crop before the swapper sees it.

A hand, hair or a neighbour's face inside the crop is read by the swap network as part of the face. The covered pixels
are replaced by a smooth continuation of the skin around them (push-pull: normalised convolution over an image
pyramid). This is only the network's input: the compositor still keeps the real occluder on top of the result.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def fill_crop(aligned_bgr_uint8: np.ndarray, occluder_mask01: Optional[np.ndarray],
              skin_mask01: Optional[np.ndarray] = None) -> np.ndarray:
    """`aligned_bgr_uint8` with the occluded pixels (mask > 0.5) filled from unoccluded skin.

    Without `skin_mask01` the seeds come from the middle of the crop, where an aligned face is. Returns the input
    object itself when nothing is occluded, or when nothing is left to fill from."""
    if occluder_mask01 is None:
        return aligned_bgr_uint8
    h, w = aligned_bgr_uint8.shape[:2]
    occluded = _fit(occluder_mask01, w, h) > 0.5
    if not occluded.any() or occluded.all():
        return aligned_bgr_uint8

    feather = int(min(4, max(2, round(min(h, w) / 64.0))))        # 2 px at 128, 4 px at 256 and above
    distance = cv2.distanceTransform((~occluded).astype(np.uint8), cv2.DIST_L2, 3)
    middle = np.zeros((h, w), np.uint8)
    cv2.ellipse(middle, (w // 2, h // 2), (int(w * 0.36), int(h * 0.45)), 0, 0, 360, 1, -1)
    skin = middle > 0 if skin_mask01 is None else _fit(skin_mask01, w, h) > 0.5
    # Away from the occluder's soft rim first; each next choice only when the one before has no pixel at all.
    for seeds in ((distance > feather) & skin, ~occluded & skin, (distance > feather) & (middle > 0), ~occluded):
        if seeds.any():
            break

    image = aligned_bgr_uint8.astype(np.float32)
    fill = _push_pull(image, seeds.astype(np.float32))
    cover = np.clip(1.0 - distance / (feather + 1.0), 0.0, 1.0)[..., None]
    return np.rint(image + (fill - image) * cover).clip(0, 255).astype(np.uint8)


def _fit(mask, w, h) -> np.ndarray:
    mask = np.asarray(mask, np.float32)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    return mask


def _push_pull(image: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """A full picture interpolated from the pixels where `weight` is 1."""
    levels = [(image * weight[..., None], weight)]
    while min(levels[-1][1].shape) > 2:
        colour, known = levels[-1]
        levels.append((cv2.pyrDown(colour), cv2.pyrDown(known)))
    mean = levels[0][0].sum((0, 1)) / levels[0][1].sum()
    fill = np.empty(levels[-1][0].shape, np.float32)
    fill[:] = mean
    for colour, known in reversed(levels):
        h, w = known.shape
        fill = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR)
        trust = np.clip(known * 4.0, 0.0, 1.0)[..., None]
        here = colour / np.maximum(known, 1e-6)[..., None]
        fill += (here - fill) * trust
    return cv2.GaussianBlur(fill, (0, 0), max(1.0, min(image.shape[:2]) / 128.0))
