import os
import numpy as np
import cv2
import roop.globals

from roop.sam2_runs import target_mask
from roop.typing import Frame
from roop.utilities import resolve_relative_path, conditional_download


# Segment Anything 2 (SAM2) as a TEMPORALLY-TRACKED face-mask engine. Unlike the
# per-frame engines (MobileSAM/FastSAM/XSeg/BiSeNet) which mask each crop
# independently, SAM2 follows each person through the shot, so masks flicker far
# less from frame to frame.
#
# This does NOT fit the stateless per-crop Run(crop) contract, so it works in two
# phases, orchestrated by ProcessMgr:
#   1. ProcessMgr._run_sam2_prepass: `roop.samurai_sentry` follows the people of
#      every shot (`roop.sam2_runs` says whom and where) and fills
#      self.precomputed, {frame_idx (0-based within trim): {person: TrackedFace}}.
#      The network is loaded for that pass and freed after it.
#   2. get_crop_mask(): during the (still multi-threaded) swap, ProcessMgr warps
#      the targets' mask into the aligned-crop space via the same affine M used to
#      make the crop. Read-only, so the swap stays parallel.
#
# Video-only: on stills there is nothing to track, so it no-ops (full-crop swap).
_CKPTS = {
    'tiny':      ('sam2.1_hiera_tiny.pt',      'configs/sam2.1/sam2.1_hiera_t.yaml',
                  'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt'),
    'small':     ('sam2.1_hiera_small.pt',     'configs/sam2.1/sam2.1_hiera_s.yaml',
                  'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt'),
    'base_plus': ('sam2.1_hiera_base_plus.pt', 'configs/sam2.1/sam2.1_hiera_b+.yaml',
                  'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt'),
    'large':     ('sam2.1_hiera_large.pt',     'configs/sam2.1/sam2.1_hiera_l.yaml',
                  'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt'),
}


def checkpoint(size):
    """(path of the weights, config) for `size`; downloads the weights once and checks them."""
    fname, cfg, url = _CKPTS[size]
    model_dir = resolve_relative_path('../models/sam2')
    conditional_download(model_dir, [url])
    return os.path.join(model_dir, fname), cfg


def load_predictor(size, input_size=1024):
    """The SAM 2.1 video predictor for `size`, from app/models/sam2, taking square pictures of `input_size`."""
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    path, cfg = checkpoint(size)
    extra = []
    if input_size != 1024:
        cells = f'[{input_size // 16},{input_size // 16}]'
        extra = [f'++model.image_size={input_size}'] + [
            f'++model.memory_attention.layer.{kind}_attention.feat_sizes={cells}' for kind in ('self', 'cross')]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictor = build_sam2_video_predictor(cfg, path, device=device,
                                           hydra_overrides_extra=extra)
    print(f'[SAM2] loaded {size} on {device}, {input_size}x{input_size}')
    return predictor


class Mask_SAM2():
    plugin_options: dict = None

    processorname = 'mask_sam2'
    type = 'mask'

    def __init__(self):
        self.size = 'tiny'
        self._orig_hw = None
        self.precomputed = None

    def Initialize(self, plugin_options: dict):
        self.plugin_options = plugin_options
        size = getattr(roop.globals, 'sam2_model_size', 'tiny') or 'tiny'
        self.size = size if size in _CKPTS else 'tiny'
        checkpoint(self.size)                    # say now, not after Stage 2, that the weights are missing

    def get_crop_mask(self, frame_idx, M, crop_shape):
        """Return the roop-convention mask (1.0 = keep ORIGINAL) for the aligned
        crop, by upscaling the cached full-frame mask to the original size and
        warping it into crop space via M. Falls back to all-zeros (swap the whole
        crop, i.e. no extra masking) when no target was tracked on this frame, e.g.
        stills."""
        ch, cw = crop_shape[:2]
        people = self.precomputed.get(int(frame_idx)) if self.precomputed and frame_idx is not None else None
        full = target_mask(people) if people else None
        if full is None or M is None or self._orig_hw is None:
            return np.zeros((ch, cw), np.float32)
        H, W = self._orig_hw
        full = full.astype(np.uint8)
        if full.shape[:2] != (H, W):
            full = cv2.resize(full, (W, H), interpolation=cv2.INTER_LINEAR)
        # M maps ORIGINAL-frame coords → crop coords (same matrix align_crop used).
        crop = cv2.warpAffine(full.astype(np.float32), M, (cw, ch), flags=cv2.INTER_LINEAR)
        face = (crop > 0.5).astype(np.float32)
        face = cv2.GaussianBlur(face, (0, 0), sigmaX=3)
        face = np.clip(face, 0.0, 1.0)
        return (1.0 - face).astype(np.float32)

    def Run(self, img1, keywords: str) -> Frame:
        # Not used in the SAM2 path (ProcessMgr calls get_crop_mask instead). Safe
        # no-op so a stray call masks nothing rather than blanking the swap.
        return np.zeros(img1.shape[:2], np.float32)

    def Release(self):
        self.precomputed = None
        self._orig_hw = None
