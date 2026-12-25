"""Always-on foreground-occlusion masking and flow-warped temporal smoothing.

Two things live here, and they are separate on purpose.

OCCLUSION PARSING
-----------------
The occlusion model itself is NOT new code: `Mask_Occluder` already wraps
FaceFusion's `face_occluder.onnx` at 256x256, with this project's provider
policy, download mirror and optional session pool. What was missing is that it
was only reachable as *the* mask engine (or as the opt-in second engine), so on
the shipped default (`mask_engine: RealityUX`, `mask_engine_2: None`) nothing in
the chain was trained to find a hand, a mug or a microphone in front of a face.

So this module does not re-implement inference. It decides, once per run, that
the occluder joins the processor chain, and `ProcessMgr.initialize` applies it.

WHY APPENDING IS THE SUBTRACTION.  Every mask processor blends the swapped crop
back toward the untouched plate wherever its mask says "not face":

    result_1 = plate * m1 + swap * (1 - m1)
    result_2 = plate * m2 + result_1 * (1 - m2)
             = plate * (m2 + m1 * (1 - m2)) + swap * (1 - m1) * (1 - m2)

so with `keep = 1 - m` the chain computes

    keep_blend = keep_face * (1 - m_occlusion)

which is the requested Mask_blend = Mask_face x (1 - Mask_occlusion), exactly.
Running the engines in sequence is the same arithmetic as fusing their masks,
and it reuses the composition path already covered by `test_mask_engine_pair.py`.

TEMPORAL SMOOTHING
------------------
No mask engine here carries any memory of the previous frame: each one
recomputes the occlusion boundary from scratch, so an edge that grazes a moving
hand lands a pixel or two differently every frame and the boundary chatters.

`MaskStabilizer` (setting `stabilize_mask`) already damps that, but it is a One
Euro filter on the mask in aligned-crop space with no notion of what MOVED.
Around an occluder that is the wrong model: the crop cancels the HEAD's motion,
not the hand's, so a filter with no motion compensation must choose between
lagging the occluder's edge and not smoothing it at all.

This adds the missing half -- warp the previous mask into the current frame
along dense optical flow, then blend:

    Mask_t = 0.8 * Mask_t + 0.2 * Warp(Mask_{t-1}, flow)

AUDIT 2026-09-25: `TemporalMaskSmoother` below is NOT constructed anywhere on
the render path (nor is face_swapper.py's copy, whose caller is the legacy
frame/ processor). Until then this paragraph described a filter no render ran.
Its flow machinery (`_observation`, `_dense_flow`, `_warp`) now runs inside
`one_euro.MaskStabilizer` behind the setting `mask_flow_warp`, which is where
the live mask anti-flicker already was.

READ THE CONTIGUITY GUARD BEFORE TRUSTING ANY "temporal" CLAIM HERE.
`ProcessMgr.read_frames_thread` dispatches frames strict round-robin
(`_thr = num_frame % num_threads`), so at N workers NO worker sees two adjacent
frames -- the trap that made UltraMax's anchor cache warp a face from up to
0.67 s away over the current one. A per-track EMA that ignored this would blend
a mask from N frames back and call it anti-flicker.

So the blend is applied ONLY when the stored state is frame_index - 1 for this
track. In the parallel-stabilization path blocks ARE contiguous per worker and
it applies; under plain round-robin dispatch it mostly declines, and says so.
`summary_line()` reports applied/declined counts at the end of every run,
because "a feature that reports success while not running" is the defect class
this project keeps finding, and a silent no-op is indistinguishable from a
working filter in the rendered output.
"""
from roop.degrade import swallowed as _swallowed

import os
import threading

import cv2
import numpy as np

# The mask engines that already look for occluding objects. If the user picked
# one of these, injecting the occluder again would run the same class of model
# twice for the same answer.
OCCLUDER_FAMILY = ('mask_occluder', 'mask_xseg3')

# What gets injected when nothing in the chain looks for occluders.
OCCLUSION_ENGINE = 'mask_occluder'


def _env_flag(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in ('0', 'off', 'false', 'no')


def _env_float(name, default, lo, hi):
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, value))


def occlusion_mask_enabled(globals_module=None):
    """Is foreground-occlusion masking on for this run?

    Order: the ROOP_OCCLUSION_MASK env override, then `roop.globals`, then the
    shipped default (on). The env override exists so an A/B can turn it off
    without editing config.yaml -- `tests/config_sync.py` pushes every config
    key onto globals, so a harness that only set the global would have it
    overwritten on the next sync.
    """
    raw = os.environ.get('ROOP_OCCLUSION_MASK')
    if raw is not None:
        return str(raw).strip().lower() not in ('0', 'off', 'false', 'no')
    if globals_module is None:
        import roop.globals as globals_module
    value = getattr(globals_module, 'enable_occlusion_mask', True)
    return True if value is None else bool(value)


def inject_occlusion_engine(processors, enabled=None, globals_module=None):
    """Return (processors, note) with the occluder appended when warranted.

    `processors` is `ProcessOptions.processors` -- an ordered dict whose order
    IS execution order. The occluder goes last so it runs after the configured
    face mask, which is what makes the composition the product documented above.

    Returns the SAME object when nothing changed, so a caller can test identity
    to know whether anything was injected.
    """
    if enabled is None:
        enabled = occlusion_mask_enabled(globals_module)
    if not enabled or not isinstance(processors, dict):
        return processors, ''
    if 'faceswap' not in processors:
        # A mask-only chain (the preview mask editor) has no swap to protect.
        return processors, ''
    if any(key in OCCLUDER_FAMILY for key in processors):
        return processors, ''
    existing = [key for key in processors if key.startswith('mask_')]
    updated = dict(processors)
    updated[OCCLUSION_ENGINE] = {}
    return updated, ("occlusion masking on: appended '%s' (256x256 ONNX) after %s"
                     % (OCCLUSION_ENGINE, existing or 'no face mask'))


def foreground_occluder_mask(engine_mask=None, face_region=None, others=None):
    """float32 0..1: what lies over the face, for `occluder_fill.fill_crop` and `layer_composite`; None = nothing.

    `engine_mask`: a mask engine's output on the crop (1 = keep the original). It is also 1 on the background, so it
    counts only inside `face_region` (0..1, where the face would be; default: the middle of the crop).
    `others`: `foreground_cutout.occ_fg_mask`, people in front, counted wherever they are."""
    out = None
    if engine_mask is not None:
        engine = np.asarray(engine_mask, np.float32)
        engine = engine[..., 0] if engine.ndim == 3 else engine
        h, w = engine.shape
        if face_region is None:
            face_region = np.zeros((h, w), np.float32)
            cv2.ellipse(face_region, (w // 2, h // 2), (int(w * 0.36), int(h * 0.45)), 0, 0, 360, 1.0, -1)
        out = np.clip(engine, 0.0, 1.0) * np.clip(face_region, 0.0, 1.0)
    if others is not None:
        others = np.asarray(others, np.float32)
        if out is not None and others.shape != out.shape:
            others = cv2.resize(others, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = others if out is None else np.maximum(out, others)
    return out if out is not None and (out > 0.5).any() else None


class TemporalMaskSmoother:
    """Flow-warped temporal mask smoother utilities reused by `one_euro.MaskStabilizer`."""

    FLOW_SIZE = 128
    RESET_RESIDUAL = 0.25

    def __init__(self, enabled=True, flow_size=None, reset_residual=None, alpha=0.8):
        self.enabled = bool(enabled)
        self.flow_size = int(flow_size or self.FLOW_SIZE)
        self.reset_residual = float(self.RESET_RESIDUAL if reset_residual is None else reset_residual)
        self.alpha = min(1.0, max(0.0, float(alpha)))
        self._tls = threading.local()
        self._applied = 0
        self._declined = 0
        self._reset = 0

    def _flow_engine(self):
        """One DIS instance per thread (DISOpticalFlow is not thread-safe)."""
        engine = getattr(self._tls, 'dis', None)
        if engine is None:
            try:
                engine = cv2.DISOpticalFlow_create(
                    cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            except (AttributeError, cv2.error):
                engine = False
            self._tls.dis = engine
        return engine or None

    @staticmethod
    def _observation(crop, size):
        """Convert a BGR or grayscale crop to a uint8 `(size, size)` grayscale frame."""
        if crop is None or crop.size == 0:
            return None
        s = int(size)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        if gray.shape[:2] != (s, s):
            gray = cv2.resize(gray, (s, s), interpolation=cv2.INTER_LINEAR)
        if gray.dtype != np.uint8:
            maxv = float(np.max(gray)) if gray.size else 0.0
            if maxv <= 1.5:
                gray = gray * 255.0
            gray = np.clip(gray, 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(gray)

    def _dense_flow(self, cur_small, prev_small):
        """Backward optical flow: per pixel of `cur_small`, displacement to `prev_small`."""
        engine = self._flow_engine()
        if engine is not None:
            return engine.calc(cur_small, prev_small, None)
        return cv2.calcOpticalFlowFarneback(
            cur_small, prev_small, None, 0.5, 2, 13, 2, 5, 1.1, 0)

    @staticmethod
    def _warp(image, flow, shape):
        """Backward-warp `image` into the current frame using `flow` scaled to `shape`."""
        h, w = int(shape[0]), int(shape[1])
        fh, fw = flow.shape[:2]
        if (fh, fw) != (h, w):
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR).copy()
            flow[..., 0] *= float(w) / float(fw)
            flow[..., 1] *= float(h) / float(fh)
        grid_x, grid_y = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32),
        )
        map_x = grid_x + flow[..., 0].astype(np.float32)
        map_y = grid_y + flow[..., 1].astype(np.float32)
        return cv2.remap(
            image, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def summary_line(self):
        total = self._applied + self._declined + self._reset
        if not self.enabled or total == 0:
            return None
        return (f"[MaskFlow] applied {self._applied}/{total}, "
                f"declined {self._declined}, reset {self._reset}")


