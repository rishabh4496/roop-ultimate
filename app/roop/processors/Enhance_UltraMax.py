"""UltraMax — CodeFormer's restoration on a lean host path.

WHAT THIS IS, STATED HONESTLY. UltraMax runs `codeformer.fp16.onnx` — the same
weights as `Codeformer (fp16)`. It is not a different network and it does not
claim to be. What it changes is everything AROUND the network, and that is where
its win lives. Measured per face on an RTX 4070 / TensorRT, 512 crop:

    the network itself, fresh io_binding per call        24.98 ms
    the network itself, io_binding reused                23.50 ms
    Enhance_CodeFormer.Run() end to end                  36.33 ms
      its host pre-processing                             3.86 ms
      its host post-processing                            5.63 ms
    the OLD UltraMax refinement filter, on top of that   10.13 ms

So the old build cost ~46.5 ms/face against CodeFormer's 36.3 — the 13% slowdown
measured on 2026-08-23 — and 10.1 ms of it bought an unsharp mask that the user
reported as "too sharp, blurry on the eyes". Both halves of that are fixed here.

1. LEAN HOST PATH (the speed).
   - Pre-processing is a single 256-entry LUT gather straight into the model's
     dtype (2.29 ms), instead of astype -> /255 -> -0.5 -> /0.5 -> transpose ->
     astype, which is five full passes over 786k floats (3.86 ms).
   - Post-processing is one contiguous copy plus one saturating C++ scale
     (1.66 ms), instead of cast -> isfinite -> transpose -> clip -> rescale ->
     cvtColor -> multiply -> round -> cast (5.63 ms).
   - Each pool slot owns its io_binding for the life of the run instead of
     allocating one per call (1.5 ms), the way Enhance_RestoreFormerPPlus does.
   Net: ~27 ms of network + host against CodeFormer's 36.3 ms, same weights,
   same fidelity, comparable output.

   None of that is magic and none of it is exclusive: porting the same pre/post
   into Enhance_CodeFormer would close most of the gap. It is kept here rather
   than pushed there because Enhance_CodeFormer.Run() is the reference
   implementation several saved benchmarks are calibrated against.

2. TEXTURE RESTORE — MEASURED AND TURNED OFF (default gain 0).

   Read this before re-enabling it. Graded on rendered frames of s1.mp4, paired
   over 102 frames, against the ORIGINAL footage's own skin (cheeks and forehead
   placed from the plate's landmarks, so the measurement window cannot move with
   the treatment):

       skin texture vs the plate   156.8% -> 156.7%   paired t -0.7   (nothing)
       temporal flicker            8.3664 -> 8.3752   paired t +4.6   (worse)
       identity margin             0.4151 -> 0.4166   paired t +2.0   (a hair)

   It costs 2.49 ms/face — 8% of this processor's budget — to move texture by an
   amount indistinguishable from zero. So it is off, and turning it off makes
   UltraMax bit-identical to `Codeformer (fp16)` and FASTER still: 28.71 ms
   against 35.18, i.e. 1.23x rather than 1.127x.

   THE PREMISE WAS ALSO WRONG, and that is the part worth keeping. The filter
   was built to close a "skin gap" — an earlier measurement said the swapped
   face carried only 36% of the footage's skin texture. That number came from a
   mask defined as "the flattest 45% of the RENDERED frame", which selects the
   pixels each treatment touched LEAST and so cancels the very effect it is
   measuring. With the window anchored geometrically instead, the swapped face
   carries **~155% of the plate's** skin micro-texture: it is OVER-textured, not
   under-textured, which is consistent with the user's "too sharp" report and
   leaves nothing for a restore to restore. `tests/sweep_detail_transfer.py`
   carries the same finding for the merger's detail-transfer stage.

   REMOVED 2026-10-13 (`_restore_texture`, its GPU twin, `ROOP_ULTRAMAX_TEXTURE`
   and `ROOP_ULTRAMAX_TEXTURE_SIGMA`; last present in commit d995920). The three
   mask definitions that disagreed by 34% / 155% / 500% on the same footage are
   the lesson worth keeping, which is why this section stays.

   What it did: re-injected the high-frequency luminance the restorer erased,
   taken from the restorer's OWN input, only where the restorer drew flat skin
   (a structure gate left iris rims, lash lines, lid creases and lip margins
   exactly as the codebook drew them). It replaced an older multi-scale unsharp
   + CLAHE whose medium band turned an infraorbital crease into a second lower
   eyelid — the "blurry eyes" report.

   NOTE FOR ANYONE REMEASURING: do not grade a texture operator with Laplacian
   variance. That instrument counts added edge energy, and it has already
   endorsed one build here (UltraMax v1, "4.39x GPEN-256") that the user
   reported as plastic, and a second (the filter above) reported as over-sharp.
   Grade it on the footage.

3. DUAL-STREAM FREQUENCY SPLIT — MEASURED AND REMOVED (2026-10-13; last present
   in commit d995920, `ROOP_ULTRAMAX_DUAL*`, `_init_detail_stream`).
   The idea: CodeFormer's low band for geometry, GPEN-512's high band for pores
   and lashes, split by a guided filter (`roop.processors.frequency_split`,
   which other modules still use). Measured 2026-09-04, 40 aligned crops of
   s1.mp4, RTX 4070 / TensorRT:

       arm                        ms/face   edge/plate   chroma drift
       Codeformer (fp16)             41.0        1.291           2.04
       UltraMax single               40.1        1.315           0.54
       GPEN Realistic                30.7        1.262           0.52
       dual luma  gain 1.00         125.6        1.199           0.50
       dual luma  gain 1.25         125.0        1.337           0.54
       dual bgr   gain 1.00         150.0        1.213           1.63

   3.1x the cost, SOFTER than CodeFormer at gain 1.00 and level with it at 1.25:
   the premise (GPEN-512 carries ~25% more high frequency) was measured on a
   swapper crop and did not reproduce on aligned plate crops. It also put a
   second resident 512 graph beside realswap's two nets and RealityUX, the
   residency that took a render from 10.50 to 6.60 fps by paging. It defaulted
   OFF and nothing reached it, so it went.

4. PALE SKIN — fixed 2026-08-24 by borrowing GPEN Realistic's colour path.

   Reported by the user as UltraMax's skin looking pale where GPEN Realistic
   and GPEN 256 Pro do not. It is real, it is entirely colour, and the reason
   those two do not have it is that they already drop the network's chrominance
   and keep the swapper's. Measured against the crop the restorer was handed,
   5 frames of s1.mp4, face-centre window (tests/diag_ultramax_cost_and_colour.py):

       enhancer          chroma drift   dLAB-a   dLAB-b     dL   saturation
       UltraMax (was)            2.51    -0.96    +0.35   +2.22       x0.958
       GPEN Realistic            0.31    -0.11    -0.08   +4.06       x0.966
       GPEN 256 Pro              0.38    -0.07    -0.00   +1.54       x1.011

   Less red, brighter, less saturated — that IS pale, and it is CodeFormer's
   own bias rather than anything this file added. `luma_only_recolour` keeps
   the network's luminance and puts the crop's chrominance back under it, for
   0.27 ms and with no effect on detail whatsoever, because a luminance-only
   edit preserves every high-frequency variation the network drew.

   NOTE this makes UltraMax no longer bit-identical to `Codeformer (fp16)`.
   That equality was a property worth stating while the only difference was a
   filter measured to do nothing; it is not worth keeping a reported defect for.
   `ROOP_ULTRAMAX_CHROMA=1` restores CodeFormer's own colour exactly, and
   `tests/bench_ultramax_vs_codeformer.py` sets it to assert the equality still
   holds through the lean host path.

5. SPEED — where it actually goes, and what does NOT help.

   Measured per face, 256 crop in, RTX 4070 / TensorRT, idle GPU
   (tests/diag_ultramax_cost_and_colour.py):

       resize 256->512 (CUBIC)     0.31 ms    0.9%
       pre, LUT gather             2.10 ms    6.3%
       INFER (the network)        25.46 ms   76.0%
       post, CHW->HWC f32          1.54 ms    4.6%
       finite + convertScaleAbs    1.11 ms    3.3%
       looks_collapsed             3.80 ms   11.3%   <- fixed, see below
       sized() back to 256         0.07 ms    0.2%
       Run() total                33.51 ms

   `looks_collapsed` cost more than the rest of the host path put together, on
   a guard that fires approximately never: it made two float32 copies of a
   512x512x3 image per face. `cv2.meanStdDev` plus the parallel-axis theorem is
   EXACT and 11.5x cheaper (3.75 -> 0.33 ms, verified to agree on 100 pairs
   including degenerate ones). It applies equally to GPEN Realistic, GPEN 256
   Pro and GFPGAN, which share it. After:

       looks_collapsed             0.33 ms    1.1%   (was 3.80 / 11.3%)
       Run() total                30.03 ms           (was 33.51, -10.4%)

   AND THE STAGE IS NOW AT THE NETWORK'S OWN FLOOR. Under the production shape
   -- 10 worker threads, pool 2 -- the same harness that measured the pool
   curve reads 24.95 and 24.91 ms/call wall across two runs, against 38.4
   faces/s (26.02 ms) before. 40.1 faces/s is 24.9 ms/face, and the network
   alone is 25.5: there is no host time left to find, only the network.

   NOT CLAIMED: a render-clock number. This is a STAGE measurement, and this
   pipeline has produced three stage-level wins in a row that measured neutral
   end to end (stabilizer rounds, temporal detection, det_size). Removing host
   time from a GPU-bound pipeline usually does not move the clock. Anyone
   quoting a wall-clock figure for this needs a counterbalanced A/B first.

   TWO THINGS MEASURED AND REJECTED, so they are not re-attempted:

     - A DEEPER TENSORRT POOL DOES NOT HELP. The live ROOP_PROFILE reads
       enhance = 61.94 ms/call against this 33.5, and the obvious reading is
       that 10 worker threads are queueing on a 2-deep pool. They are, and
       widening it makes things WORSE, because the queue is not the constraint —
       one context already saturates the card. 10 threads, 240 faces
       (tests/diag_ultramax_pool_scaling.py):

           contexts 1: 40.0 faces/s   +1136 MB VRAM
           contexts 2: 38.4 faces/s   +1519 MB
           contexts 3: 37.4 faces/s   +1927 MB
           contexts 4: 36.6 faces/s   +2704 MB
           contexts 6: 36.0 faces/s   +3748 MB

       Monotonically down. 40 faces/s is 25 ms/face, i.e. exactly the network's
       own time — the GPU is the floor and extra contexts buy only VRAM and
       scheduling overhead. This is the same lesson as the stabilizer rounds and
       temporal detection: the pipeline is GPU-BOUND, and a stage's share of
       summed thread time is not a speedup budget.

     - The pre and post host paths have no meaningful slack left. Four
       alternative spellings of the pre gather (gather-then-transpose,
       cv2.split + gather, cv2.split + cv2.LUT) all measured within 5% of the
       current one or worse, and the fastest post variant (flat f32 cast plus
       per-plane convertScaleAbs, bit-identical) saves 0.17 ms of 1.88. Neither
       is worth the churn. NOTE the post path must be benched on FLOAT16 — this
       graph's output is fp16, and an f32 test array makes cv2.merge look like a
       win it is not.

   So the enhance stage's 25.5 ms/face of GPU work is the network, and there is
   no padding here to reclaim the way there was in the detector's 640 canvas.

     - A NATIVE TENSORRT ENGINE IS NOT THE ESCAPE EITHER (2026-09-28). ORT's
       TensorRT EP already runs these graphs whole: GPU-resident, warm,
       GPEN-256 3.47 ms ORT vs 6.81 native, RestoreFormer++ 20.44 vs 21.11,
       CodeFormer fp16 22.37 ms through ORT (its native build needs the scalar
       `w` input given a shape; not pursued after the other two). End to end on
       s7.mp4 (600 frames, hyperswap + DFL XSeg, threads 20) UltraMax costs
       +25.7 ms/frame against no enhancer -- about the network's own time.

Knobs, for re-measuring rather than for shipping a different default:
    ROOP_ULTRAMAX_CHROMA          0 = the swapper's colour (default),
                                  1 = CodeFormer's own (the old pale output)
"""
from roop.degrade import swallowed as _swallowed

import os
import sys
import threading

import cv2
import numpy as np
import onnxruntime

import roop.globals
from roop.typing import Face, FaceSet, Frame
from roop.processors.enhance_common import (looks_collapsed, sized, exclusive,
                                            looks_collapsed_tensor)
from roop.utilities import resolve_relative_path
from roop import session_pool
from roop.processors import graph_tune
from roop.processors.ultramax_cuda_slot import UltraMaxSlotPool
from roop.processors.ultramax_realism import (apply_ultramax_realism_numpy,
                                              apply_ultramax_realism_torch,
                                              clear_ultramax_realism_cache,
                                              estimate_target_face_px)
from roop.precision_policy import providers_for

try:
    import torch
    import torch.nn.functional as _F
    _TORCH_CUDA = torch.cuda.is_available()
except (ImportError, AttributeError):
    _TORCH_CUDA = False


def _env_float(name, default):
    try:
        v = os.environ.get(name)
        return default if v is None or v == '' else float(v)
    except (TypeError, ValueError):
        return default


# Cards below this hold ONE context -- this is a resident 512 graph sharing the
# card with realswap's two nets, RealityUX and the detector/detmask pools.
_POOL_SINGLE_CONTEXT_BELOW_GB = 15.5


def _structural_pool_size(requested):
    """How many CodeFormer-512 contexts to build for the structural stream.

    `tests/diag_ultramax_pool_scaling.py`, RTX 4070, 10 threads, 240 real
    crops, TensorRT -- a deeper pool is monotonically WORSE:

        contexts   faces/s   VRAM
        1          40.0      +1136 MB
        2          38.4      +1519 MB
        4          36.6      +2704 MB

    40 faces/s is 25 ms/face, which is the network's own time. The card is
    already the floor, so extra contexts buy nothing but memory pressure and
    scheduling overhead -- and this stage shares a 12GB card with realswap's
    two nets, RealityUX and the detector/detmask pools, where over-committing
    does not degrade gracefully: the driver pages contexts over PCIe and the
    render wedges while reporting ~100% GPU utilisation.

    Returns at least 1, never 0: a size-1 SessionPool is still a pool, and
    `_gpu_guard` waives the global TensorRT lock only for a processor that owns
    one. Dropping to no pool would hand the most expensive stage in a render
    back to a one-thread-at-a-time lock -- a much larger regression than the
    one being avoided here.

    ROOP_ULTRAMAX_POOL overrides, for re-measuring the table above.
    """
    n = max(1, int(requested or 1))
    try:
        gb = session_pool._detect_vram_gb()
    except Exception as _degrade_error:
        _swallowed("roop/processors/Enhance_UltraMax.py:262", _degrade_error, "fallback continued")
        gb = 0
    if 0 < gb < _POOL_SINGLE_CONTEXT_BELOW_GB:
        n = 1
    try:
        forced = int(os.environ.get('ROOP_ULTRAMAX_POOL', '') or 0)
    except ValueError:
        forced = 0
    return max(1, forced) if forced else n


class Enhance_UltraMax:
    processorname = 'ultramax'
    _w_dtype = np.float64   # the fidelity input's dtype (float32 on the codeformer_w32 copy)
    # Every session call goes through `exclusive()`, so no context of
    # this processor's is ever entered twice at once -- the only guarantee
    # ProcessMgr's enhance-stage lock provides. Declaring it lets that
    # stage skip the lock, so this class's HOST work stops serialising
    # against every other worker thread. See enhance_common.exclusive.
    self_excluding = True
    type = 'enhance'
    # Same prior as Enhance_CodeFormer, because it is the same weights: FFHQ
    # aligned 512. ProcessMgr re-warps the swap crop into this space when
    # `enhancer_align` is on. See Enhance_CodeFormer.model_template for the
    # per-swapper mismatch table.
    model_template = 'ffhq_512'

    _SIZE = 512

    # How much of CODEFORMER'S OWN colour to keep. 0 = none of it: the network
    # supplies luminance and the swapper's crop supplies chrominance, which is
    # what both GPEN processors already do and what stops the skin reading pale.
    # See the "PALE SKIN" section of the module docstring for the measurement.
    # A knob defaulting to the old behaviour is the old behaviour for everyone,
    # so this defaults to the fix and exists for re-measuring.
    _CHROMA = 0.0

    # UltraMax receives the already-composited RealSwap crop.  Re-restoring the
    # periocular pixels makes CodeFormer's newly drawn lid/iris edge compete
    # with RealSwap's hififace eyelash band, which is the visible double-eye
    # halo reported on close faces.  Keep that registered input structure and
    # let UltraMax work on cheeks, nose, lips and skin instead.  The mask is
    # deliberately the same outer eye geometry as RealSwap's band, with a
    # feathered edge so it cannot create a second boundary of its own.
    # The source crop remains the geometry base throughout the complete eye
    # band.  UltraMax may donate only detail whose gradient agrees with that
    # base; directly mixing its eye pixels brings back the double-eye halo.
    _PROTECT_EYE_OUTER_X = 0.44
    _PROTECT_EYE_OUTER_Y = 0.30
    _PROTECT_EYE_CORE_X = 0.13
    _PROTECT_EYE_CORE_Y = 0.060
    _PROTECT_EYE_LIFT = 0.03
    _PROTECT_EYE_FEATHER = 0.08
    # Keep the swapped crop as the geometry anchor, but let the actual
    # UltraMax output contribute enough aligned aperture detail to remain
    # visibly enhanced. The previous 0.42 core mix / 0.50 outer detail gain
    # made the eye band look like an unenhanced RealSwap crop.
    _PROTECT_EYE_SHARPEN = 0.70
    _PROTECT_EYE_DETAIL_GAIN = 0.85
    _PROTECT_EYE_CORE_DETAIL_GAIN = 1.50
    _PROTECT_EYE_CORE_MIX = 0.68
    _EYE_BALANCE_TRIGGER = 1.12
    _EYE_BALANCE_MAX = 0.55
    _STRUCTURE_SHARPEN = 0.18
    # ── EYE GEOMETRY (fixed 2026-12-10) ─────────────────────────────────────
    # The eye masks used to be drawn at the FFHQ-512 TEMPLATE's eye points. With
    # `enhancer_align: false` (the shipped default) the crop UltraMax receives is the
    # SWAPPER's crop, not an FFHQ one: hyperswap/inswapper's arcface crop has its eyes
    # at y~206 of 512 against FFHQ's 240 and a 12% larger face; realswap's
    # arcface_112_v2 crop a 28% larger one. So the protection ellipses sat ~33 px low,
    # on the lower lids and cheeks, and missed the upper lids. They are now placed on
    # the face's OWN eye landmarks, mapped through the frame->crop matrix ProcessMgr
    # hands over (`_aligned_M`), and sized by the face's scale in this crop against an
    # FFHQ fit of the same landmarks -- which also follows a turned or pitched head,
    # where real eyes leave the template points. The template stays the fallback when
    # a face carries no landmarks / matrix (tests, stills, benches).
    #
    # Masks are assembled from one cached, pre-blurred PATCH per ellipse size, placed
    # by integer translation and unioned with max(): identical to drawing both
    # ellipses on one canvas and blurring it wherever the two feathers do not overlap
    # (every frontal face); on an extreme yaw where they do, max() is the soft union.
    _MASK_CACHE_MAX = 16
    _PATCH_CACHE_MAX = 256      # small ellipse patches (tens of KB); one per face size
    _eye_mask_cache = {}
    _rebalance_mask_cache = {}
    _eye_mask_cpu_cache = {}
    _rebalance_mask_cpu_cache = {}
    _patch_cache = {}
    _patch_gpu_cache = {}
    _template_geom_cache = {}
    _gaussian_1d_cache = {}
    _warned_gpu_post = False

    _warned_colour = False
    _warned_lowband = False

    @classmethod
    def _structure_sharpen(cls):
        """Unsharp gain applied to CodeFormer's output. `ROOP_ULTRAMAX_STRUCTURE_SHARPEN` re-measures it (default 0.18)."""
        return _env_float('ROOP_ULTRAMAX_STRUCTURE_SHARPEN', cls._STRUCTURE_SHARPEN)

    # ── LOW BAND FROM THE SWAP ───────────────────────────────────────────────
    # The restorer's output used to replace the swap's low band (shading, tone, the face's
    # large-scale shape) as well as its fine detail. A codebook prior re-draws those low
    # frequencies every frame, so the face shape and shading wobbled between frames and drifted
    # from the swapped identity. `roop.enhance_blend` had measured the cure on Restore Ultra
    # (2026-09-25, 72 real calls: swap low band + w x restorer detail raised identity by +0.039
    # and brought skin texture from 1.58x the plate's to 1.09x); UltraMax never got it.
    #
    # MEASURED 2026-10-12 on Taras.mp4 (420 frames of the lead, live config, realswap +
    # RealityUX, TensorRT, pinned capture, sequential-path A/B). Temporal acceleration of the
    # face in excess of the plate's own (lower = steadier), face-core texture vs the plate:
    #
    #     no enhancer                         1.52   1.3x
    #     UltraMax, full restorer (old)       4.57   6.4x
    #     detail weight 1.0                   2.99   4.9x
    #     detail weight 0.75  (default)       2.09   3.2x
    #     detail weight 0.50                  1.36   1.9x
    #
    # i.e. two thirds of the shimmer the lead showed was the restorer's re-drawn low band, and
    # this removes ~54% of the total at 0.75 for ~0.5 ms/face of host work, in ANY frame order.
    # Rejected on the same footage: CodeFormer fidelity w 0.55 -> 0.8 (4.57 -> 4.68: the control
    # works but moves the output ~0.005), a whole-face gradient-agreement gate on the detail band
    # (4.57 -> 3.98 at full strength), and the HF-texture carry (-8% at best, and under
    # round-robin workers it only runs on ~7% of faces).  Switching the eye operators OFF made it
    # worse (5.59): they anchor the eyes to the swapped crop for the same reason.
    #
    # Settings `ultramax_detail_weight` (0..1) and `ultramax_swap_lowband` (False = the old
    # full-restorer paste); `ROOP_ULTRAMAX_DETAIL_WEIGHT` overrides both for an A/B
    # ('off' = old behaviour, or a number).
    _DETAIL_WEIGHT = 0.75

    @classmethod
    def _detail_weight(cls):
        """Weight of the restorer's high band over the swap's low band, or None for the legacy paste."""
        raw = os.environ.get('ROOP_ULTRAMAX_DETAIL_WEIGHT')
        if raw is not None and raw.strip() != '':
            if raw.strip().lower() in ('off', 'legacy', 'none', 'false', 'no'):
                return None
            try:
                return min(1.5, max(0.0, float(raw)))
            except ValueError:
                pass
        if not bool(getattr(roop.globals, 'ultramax_swap_lowband', True)):
            return None
        try:
            return min(1.5, max(0.0, float(getattr(roop.globals, 'ultramax_detail_weight',
                                                    cls._DETAIL_WEIGHT))))
        except (TypeError, ValueError):
            return cls._DETAIL_WEIGHT

    @classmethod
    def _lowband_blend_gpu(cls, restored, source, weight):
        """`enhance_blend.frequency_blend` on HWC float tensors: blur(swap) + w * (restored - blur(restored))."""
        if weight is None or restored.shape != source.shape or restored.ndim != 3:
            return restored
        try:
            from roop import enhance_blend
            sigma = enhance_blend.SPLIT_SIGMA_512 * (restored.shape[1] / 512.0)
            return (cls._blur_gpu(source, sigma) + weight
                    * (restored - cls._blur_gpu(restored, sigma))).clamp(0, 255)
        except (RuntimeError, TypeError, ValueError) as exc:
            # Say so once: a recombination that silently no-ops leaves a plausible image and a setting that
            # reads as applied.
            if not Enhance_UltraMax._warned_lowband:
                Enhance_UltraMax._warned_lowband = True
                print(f"[UltraMax] low-band recombination failed ({type(exc).__name__}: {exc}); "
                      f"full restorer output used", flush=True)
            return restored

    @staticmethod
    def _eye_ops_enabled():
        """Eye protection + rebalance. `ROOP_ULTRAMAX_EYE_OPS=0` turns both off, for A/B only (default on)."""
        from roop.env import env_bool
        return env_bool('ROOP_ULTRAMAX_EYE_OPS', True)

    def __init__(self):
        self.plugin_options = None
        self.devicename = None
        self.session = None
        self.io_binding = None
        self.pool = None          # SessionPool of (session, io_binding) slots
        # Every inference goes through one UltraMaxCudaSlot per session (ultramax_cuda_slot.py):
        # fixed-address Torch buffers bound once, so a CUDA graph replays the right addresses.
        # Sized to the session pool in _initialize; emptied by Release.
        self._ultramax_slot_pool = UltraMaxSlotPool()
        self.graphed = False      # always False since 2026-12-10: no UltraMax CUDA graph (see _initialize)
        self.model_inputs = None
        self.model_outputs = None
        self.in_dtype = np.float32
        self._lut = None
        self._faces = 0
        self._lowband = 0
        # ``False`` means this ORT build/provider rejected binding its output
        # directly into a PyTorch CUDA allocation; avoid retrying per face.
        self._cuda_iob_available = None
        # The CUDA device ORT and Torch share (graph_tune.plan_for / roop.globals.cuda_device_id).
        # Was hard-coded 0 at every Torch allocation and ORT binding.
        self._dev_index = None
        self._gpu_post_faces = 0
        self._realism_faces = 0          # faces the realism pass ran on (both chains)
        self._realism_swap_target = 0    # ... of them with the swapped crop as target (no plate)
        self._lock = threading.Lock()
        # Serialises Initialize / Release (engine compilation + context creation).
        self._init_lock = threading.RLock()
        # Guards the SINGLE shared (session, io_binding) used when there is no
        # pool -- binding state is not thread-safe. Distinct from _lock, which
        # only counts faces.
        self._session_lock = threading.Lock()

    # ── lifecycle ────────────────────────────────────────────────────────────
    def Initialize(self, plugin_options: dict):
        # TensorRT compiles the engine inside the first session build and the canary's first inference, which takes minutes on a
        # cold cache: two threads must not both build it, so initialise and release serialise on one re-entrant lock (Release is
        # called from here on a device change).
        with self._init_lock:
            self._initialize(plugin_options)

    def _initialize(self, plugin_options: dict):
        if self.plugin_options is not None:
            if self.plugin_options.get("devicename") != plugin_options.get("devicename"):
                self.Release()
        self.plugin_options = plugin_options
        self.devicename = plugin_options["devicename"].replace('mps', 'cpu')

        if self.session is not None:
            return

        model_path = resolve_relative_path('../models/CodeFormer/codeformer.fp16.onnx')
        # This export trips ORT's SimplifiedLayerNormFusion at ORT_ENABLE_ALL and
        # the session then fails to build at all — but only on the CPU provider,
        # so it would look like an enhancer that works right up until someone
        # falls back to CPU. EXTENDED builds everywhere. Same reasoning as
        # Enhance_CodeFormer; keep the two in step.
        from roop.utilities import get_onnx_session_options
        opts = get_onnx_session_options(optimization_level=onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED)
        session_providers, _precision = providers_for(
            'ultramax', roop.globals.execution_providers, model_path)

        # The same export with the fidelity weight `w` as float32 (codeformer_w32): TensorRT then
        # takes `w` itself instead of a float64 cast run outside the engine, and a CUDA graph sees
        # each new value. Same file name in a `w32` folder, so every stem-keyed policy still applies.
        from roop.processors import codeformer_w32
        session_path = codeformer_w32.model_for(model_path)

        def _session(chain):
            from roop.strict_session import create_strictly_accelerated_session
            return create_strictly_accelerated_session(
                session_path, providers=chain, sess_options=opts,
                tag='enhancer:ultramax')

        def _bind(sess):
            # One io_binding per slot, held for the life of the run. A binding is
            # not shareable across threads, and rebuilding it per call measured
            # 1.5 ms of the 25 ms budget. The OUTPUT binding never changes, so it
            # is set once here; only the two inputs are rebound per call.
            iob = sess.io_binding()
            iob.bind_output(sess.get_outputs()[0].name, self.devicename)
            return (sess, iob)

        from roop.backend_manager import build_session_with_fallback
        def _build_raw(chain):
            return _bind(_session(chain))

        (self.session, self.io_binding), session_providers = build_session_with_fallback(
            _build_raw, session_providers, tag='enhancer:ultramax')
        def _build(_i=0):
            return _bind(_session(session_providers))
        # Startup canary (roop/aux_canary.py): two fixed noisy-skin inputs through the live engine and a one-off reference
        # (the same graph on the CPU EP), SSIM floor from docs/perf/aux_canary_enhancer_calibration.json, verdict cached by
        # engine hash. Non-finite output fails it outright. On failure the enhancer is rebuilt on TensorRT FP32, then CUDA/CPU.
        # Skipped (verdict None) off TensorRT, i.e. on the 3060. Nothing here is a speed change: a passing verdict is one
        # dict lookup after the first start.
        from roop import aux_canary
        _guarded, session_providers, _verdict = aux_canary.guard(
            'codeformer.fp16', self.session, session_path, session_providers, _session)
        if _guarded is not self.session:
            self.session, self.io_binding = _bind(_guarded)
        self.model_inputs = self.session.get_inputs()
        self.model_outputs = self.session.get_outputs()
        self.in_dtype = (np.float16 if 'float16' in self.model_inputs[0].type
                         else np.float32)
        self._w_dtype = codeformer_w32.fidelity_dtype(self.session)

        # NO CUDA GRAPH for UltraMax (2026-12-10). Its sessions run through UltraMaxCudaSlot from
        # whichever render worker leases them, and ORT records a graph per CALLING THREAD in
        # cudaStreamCaptureModeGlobal: the first call on each new worker records, and while it
        # does every other thread's CUDA call fails ("operation not permitted when stream is
        # capturing"). Measured: 600-frame s7.mp4 render, threads 20, 2 of 2 graphed slot arms
        # aborted ~95 frames in (UltraMax TRT enqueue failed, ORT CUDA error 900, the swapper
        # session fell to CPU -> ProviderAssertionError); the old pinned-thread route 0 of 2.
        # The graph's gain (+4% one thread, +10.5% at 4, ~4% of a render job) is given up, so
        # graph_tune is not consulted. The slot is built with enable_cuda_graph=False.
        self.graphed = False
        try:
            self._dev_index = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
        except (TypeError, ValueError):
            self._dev_index = 0
        if str(self.devicename or '').startswith('cuda') and graph_tune.gpu_capable(session_providers):
            print('[UltraMax] CUDA graph off: the slot route runs from render workers, and a '
                  'per-thread graph capture aborts other threads (CUDA_EXECUTION_POLICY.md)',
                  flush=True)

        # uint8 -> the model's own dtype, normalised to [-1, 1], in one gather.
        self._lut = ((np.arange(256, dtype=np.float32) / 127.5) - 1.0).astype(self.in_dtype)

        # Optional TensorRT multi-context pool. Without it `_gpu_guard` hands the
        # enhance stage the GLOBAL GPU lock (it only exempts a processor that
        # owns a pool), which makes the single most expensive stage in a render a
        # one-thread-at-a-time queue. Measured VRAM for this net: 530 MB per
        # extra context. `pool_size` caps it, because on a 12GB card realswap's
        # two nets, RealityUX and the detector pools are already resident and a
        # fourth context collapses the render to 0.2 fps.
        if session_pool.pooling_enabled():
            n = session_pool.pool_size(
                model_key='enhancer:ultramax', input_shape=(1, 3, 512, 512))
            cap = plugin_options.get('pool_size')
            if cap:
                n = max(1, min(int(n), int(cap)))
            n = _structural_pool_size(n)
            extras = []
            try:
                extras = [_build(i + 1) for i in range(n - 1)]
                primary = (self.session, self.io_binding)
                self.pool = session_pool.SessionPool(
                    lambda i, _e=([primary] + extras): _e[i], n,
                    model_key='enhancer:ultramax', input_shape=(1, 3, 512, 512))
            except Exception as e:
                extras.clear()
                self.pool = None
                print(f"[UltraMax] multi-context pool unavailable ({e}); "
                      f"falling back to one session behind the GPU lock")
        # One slot per leased session: never fewer slots than sessions, or a slot in use
        # would be evicted (closed) by another worker's lease.
        sessions = self.pool.size if (self.pool is not None and hasattr(self.pool, 'size')) else 1
        self._ultramax_slot_pool = UltraMaxSlotPool(max_slots=max(4, int(sessions)))

    def _slot(self, sess):
        """This session's UltraMaxCudaSlot (built on its first lease). Call inside the lease."""
        S = self._SIZE
        stream = self._session_user_stream(sess)
        return self._ultramax_slot_pool.get_or_create(
            sess, self._device_index(), (1, 3, S, S), (1, 3, S, S),
            use_user_stream=stream is not None, cuda_stream=stream,
            enable_cuda_graph=bool(self.graphed))

    def _session_user_stream(self, sess):
        """The ORT session's own ``user_compute_stream`` as a Torch stream, or None.

        When a session was BUILT with a user compute stream, the slot can order the caller's
        stream against it (wait_stream / record_stream) instead of host-synchronising every
        call. Session creation is not changed here (CUDA_EXECUTION_POLICY): no session in this
        app sets one today (`has_user_compute_stream` is '0' in every provider dump), so this
        returns None and the slot runs its explicit-sync path. Read once per session.
        """
        key = id(sess)
        cache = self.__dict__.setdefault('_user_stream_cache', {})
        if key in cache:
            return cache[key]
        stream = None
        if _TORCH_CUDA:
            try:
                opts = sess.get_provider_options() or {}
            except (AttributeError, TypeError, RuntimeError):
                opts = {}
            if not isinstance(opts, dict):
                opts = {}
            for prov in ('TensorrtExecutionProvider', 'CUDAExecutionProvider'):
                o = opts.get(prov) or {}
                if not isinstance(o, dict) or str(o.get('has_user_compute_stream', '0')) != '1':
                    continue
                try:
                    ptr = int(str(o.get('user_compute_stream', '0')), 0)
                except ValueError:
                    ptr = 0
                if ptr:
                    stream = torch.cuda.ExternalStream(ptr, device=self._torch_device())
                    break
        cache[key] = stream
        return stream

    @staticmethod
    def _fidelity():
        """CodeFormer's fidelity weight `w`, finite and in [0, 1] (0.5 when unset or unreadable).

        Read straight from roop.globals it reached the network unchecked: a NaN or a
        string from a hand-edited config became a NaN face or an exception per face.
        """
        try:
            v = float(getattr(roop.globals, 'codeformer_fidelity', 0.5))
        except (TypeError, ValueError):
            return 0.5
        if not np.isfinite(v):
            return 0.5
        return min(1.0, max(0.0, v))

    def _device_index(self):
        if self._dev_index is not None:
            return int(self._dev_index)
        try:
            return int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _torch_device(self):
        return torch.device('cuda', self._device_index())

    def Release(self):
        with self._init_lock:
            self._release()

    def _release(self):
        _td = sys.modules.get('roop.tile_diffusion')     # never imported while the Ultra refiner stays off
        if _td is not None:
            _td.release_ultra_refiner()
        line = self.cost_summary()
        if line:
            print(line, flush=True)

        # Slots first: each holds its session and fixed CUDA buffers, so a session the
        # pool releases would otherwise stay alive through its slot.
        self._ultramax_slot_pool.close_all()
        # Keyed by id(session): a released session's id can be reused by the next build.
        self.__dict__.pop('_user_stream_cache', None)
        # Pool next: it holds the extra sessions AND a reference to the primary
        # pair, so dropping the primary while the pool still owns it would leave
        # live TensorRT contexts with no owner to free them.
        if self.pool is not None:
            self.pool.release()
            self.pool = None
        self.io_binding = None
        self.session = None
        self.model_inputs = None
        self.model_outputs = None
        self._lut = None
        self._drop_device_caches()
        # This thread's realism kernels / masks (the cache is thread-local and bounded).
        clear_ultramax_realism_cache()

    @classmethod
    def _drop_device_caches(cls):
        """Free every class-level CUDA tensor (mask canvases, patches, conv taps).

        They are rebuilt on demand, and they are class-level, so without this they
        outlived `release_resources()`: the cancel sign-off measured 40.7 MB still
        allocated after a stop (its bound is 16). Entries a worker stream may still
        be reading are safe to drop: every reader recorded its stream (`_mark_use`).
        """
        for cache in (cls._eye_mask_cache, cls._rebalance_mask_cache, cls._patch_gpu_cache,
                      cls._gaussian_1d_cache, cls._kernel_cache):
            cache.clear()

    @classmethod
    def _blur_gpu(cls, image, sigma, radius=None):
        """Gaussian blur for HWC CUDA images without an OpenCV round-trip.

        The kernel WIDTH matters as much as the sigma. `cv2.GaussianBlur` with
        ksize=(0, 0) picks `ksize = cvRound(sigma*4*2 + 1) | 1` for float input;
        spelling the radius as `round(3*sigma)` truncates the tail earlier at
        every sigma this class uses (radius 2 against OpenCV's 3 at sigma 0.8,
        6 against 8 at sigma 2.0) and moved the two paths apart. Pass `radius`
        explicitly where the CPU operator passed an explicit ksize instead of
        letting OpenCV derive one.
        """
        sigma = max(0.1, float(sigma))
        key = (str(image.device), sigma, radius)
        cached = cls._gaussian_1d_cache.get(key)
        if cached is None:
            if radius is None:
                radius = (int(round(sigma * 4 * 2 + 1)) | 1) // 2
            radius = max(1, int(radius))
            # Built on the HOST and uploaded: a pageable copy has completed when
            # `.to()` returns, so a worker on another stream that finds this entry
            # can never read taps that a device kernel has not finished writing.
            axis = np.arange(-radius, radius + 1, dtype=np.float64)
            kernel = np.exp(-0.5 * (axis / sigma) ** 2)
            kernel = torch.from_numpy((kernel / kernel.sum()).astype(np.float32)).to(image.device)
            cached = (kernel, radius)
            cls._gaussian_1d_cache[key] = cached
        kernel_1d, radius = cached
        nchw = image.permute(2, 0, 1).unsqueeze(0)
        channels = nchw.shape[1]
        horizontal = kernel_1d.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        vertical = kernel_1d.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        # The CPU implementation is separable too.  Doing the two 1-D passes
        # avoids the pathological 21x21 single-channel convolution selected
        # for the feather mask on CUDA while retaining the same Gaussian.
        tmp = _F.conv2d(_F.pad(nchw, (radius, radius, 0, 0), mode='reflect'),
                        horizontal, groups=channels)
        return _F.conv2d(_F.pad(tmp, (0, 0, radius, radius), mode='reflect'),
                         vertical, groups=channels)[0].permute(1, 2, 0)

    # ── eye geometry (see the EYE GEOMETRY note at the class constants) ────────
    @classmethod
    def _template_geometry(cls):
        """``(eye_centres (2, 2) float32, sep)`` of the TEMPLATE in the 512 crop, or None."""
        key = (cls.model_template, cls._SIZE)
        if key in cls._template_geom_cache:
            return cls._template_geom_cache[key]
        geom = None
        try:
            from roop.face_util import swap_template_points
            pts = np.asarray(swap_template_points(cls._SIZE, cls.model_template), dtype=np.float32)
            if pts.shape[0] >= 2:
                sep = float(np.linalg.norm(pts[1] - pts[0]))
                if np.isfinite(sep) and sep >= 2.0:
                    geom = (np.ascontiguousarray(pts[:2]), sep)
        except (ImportError, KeyError, TypeError, ValueError) as exc:
            _swallowed('roop/processors/Enhance_UltraMax.py:template_geometry', exc, 'no eye operators')
        cls._template_geom_cache[key] = geom
        return geom

    @classmethod
    def _face_geometry(cls, target_face, input_size):
        """THIS face's eye centres in the 512 crop and its eye scale, or None.

        Centres: the face's own two eye keypoints (FRAME pixels) through the
        frame->crop matrix ProcessMgr sets for this call (`_aligned_M`, which maps into
        the `input_size` crop Run() was handed), scaled to 512. Scale: the template's
        eye separation times how much larger this face is in this crop than in an
        FFHQ-512 fit of the same five landmarks (the ratio of the two similarity
        scales) -- so a turned head keeps its eye size instead of shrinking with the
        foreshortened separation. None when anything is missing, non-finite or
        implausible (scale outside 0.5-2x, a centre off the crop by more than a
        quarter), and the template geometry is used instead.
        """
        if target_face is None:
            return None
        try:
            kps = getattr(target_face, 'kps', None)
            M = getattr(target_face, '_aligned_M', None)
            if kps is None or M is None or not input_size:
                return None
            kps = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
            M = np.asarray(M, dtype=np.float64)
            if kps.shape[0] < 5 or M.shape != (2, 3):
                return None
            kps = kps[:5]
            if not (np.isfinite(kps).all() and np.isfinite(M).all()):
                return None
            tmpl = cls._template_geometry()
            if tmpl is None:
                return None
            S = float(cls._SIZE)
            k = S / float(input_size)
            eyes = (kps[:2] @ M[:, :2].T + M[:, 2]) * k
            s_crop = np.sqrt(abs(np.linalg.det(M[:, :2]))) * k
            from roop.face_util import estimate_norm
            M_t = np.asarray(estimate_norm(kps, cls._SIZE, mode=cls.model_template), dtype=np.float64)
            s_tmpl = np.sqrt(abs(np.linalg.det(M_t[:, :2])))
            if not (np.isfinite(s_crop) and np.isfinite(s_tmpl)) or s_tmpl <= 1e-9:
                return None
            ratio = s_crop / s_tmpl
            if not (0.5 <= ratio <= 2.0) or not np.isfinite(eyes).all():
                return None
            if eyes.min() < -0.25 * S or eyes.max() > 1.25 * S:
                return None
            return (eyes.astype(np.float32), float(tmpl[1] * ratio))
        except Exception as exc:  # a malformed face must never cost the frame its restore
            _swallowed('roop/processors/Enhance_UltraMax.py:face_geometry', exc, 'template eye geometry')
            return None

    @classmethod
    def _geometry(cls, geom):
        return geom if geom is not None else cls._template_geometry()

    @classmethod
    def _eye_centres(cls, geom):
        eyes, sep = geom
        lift = cls._PROTECT_EYE_LIFT * sep
        return tuple((int(round(float(e[0]))), int(round(float(e[1] - lift)))) for e in eyes[:2])

    @classmethod
    def _cache_put(cls, cache, key, value):
        if len(cache) >= cls._MASK_CACHE_MAX:
            # Template keys are re-inserted on their next use; landmark keys rarely repeat.
            cache.clear()
        cache[key] = value
        return value

    @classmethod
    def _patch(cls, rx, ry, blur):
        """One ellipse, pre-feathered, on a patch wide enough that the blur sees only zeros
        beyond it: ``(feathered float32, filled-ellipse float32, centre (x, y))``.

        ``blur``: ``('k', k)`` = ``GaussianBlur((k, k), 0)``; ``('s', sigma)`` =
        ``GaussianBlur((0, 0), sigma)`` (float input: OpenCV's ksize is
        ``cvRound(sigma*8 + 1) | 1``).
        """
        key = (int(rx), int(ry), blur)
        cached = cls._patch_cache.get(key)
        if cached is not None:
            return cached
        if blur[0] == 'k':
            radius = int(blur[1]) // 2
        else:
            radius = (int(round(float(blur[1]) * 8 + 1)) | 1) // 2
        pad = radius + 2
        h, w = 2 * (int(ry) + pad) + 1, 2 * (int(rx) + pad) + 1
        centre = (int(rx) + pad, int(ry) + pad)
        filled = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(filled, centre, (int(rx), int(ry)), 0, 0, 360, 1.0, -1)
        if blur[0] == 'k':
            feathered = cv2.GaussianBlur(filled, (int(blur[1]), int(blur[1])), 0)
        else:
            feathered = cv2.GaussianBlur(filled, (0, 0), float(blur[1]))
        return cls._cache_put(cls._patch_cache, key, (feathered, filled, centre))

    @staticmethod
    def _patch_window(canvas_hw, patch_hw, patch_centre, centre):
        """Canvas and patch slices for a patch whose ``patch_centre`` lands on ``centre``."""
        H, W = canvas_hw
        h, w = patch_hw
        x0, y0 = centre[0] - patch_centre[0], centre[1] - patch_centre[1]
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        return ((slice(cy0, cy1), slice(cx0, cx1)),
                (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0)))

    @classmethod
    def _place_max(cls, canvas, patch, patch_centre, centre):
        win = cls._patch_window(canvas.shape[:2], patch.shape[:2], patch_centre, centre)
        if win is None:
            return
        (cy, cx), (py, px) = win
        if isinstance(canvas, np.ndarray):
            np.maximum(canvas[cy, cx], patch[py, px], out=canvas[cy, cx])
        else:
            region = canvas[cy, cx]
            region.copy_(torch.maximum(region, patch[py, px]))

    @classmethod
    def _eye_params(cls, sep):
        k = max(1, int(round(cls._PROTECT_EYE_FEATHER * sep)))
        if k % 2 == 0:
            k += 1
        return (max(1, int(round(cls._PROTECT_EYE_OUTER_X * sep))),
                max(1, int(round(cls._PROTECT_EYE_OUTER_Y * sep))),
                max(1, int(round(cls._PROTECT_EYE_CORE_X * sep))),
                max(1, int(round(cls._PROTECT_EYE_CORE_Y * sep))), k)

    @classmethod
    def _rebalance_params(cls, sep):
        # The sigma sits on a 1/32 px grid so faces of nearly the same size share one
        # cached patch (a fresh sigma per face was a fresh blocking upload per face).
        # Template value: 4.4065 -> 4.40625, a 0.007% change.
        return (max(1, int(round(0.28 * sep))), max(1, int(round(0.15 * sep))),
                round(max(1.0, 0.035 * sep) * 32.0) / 32.0)

    @classmethod
    def _eye_masks_cpu(cls, shape, geom=None):
        """Feathered outer/core eye masks on CPU for ``geom`` (template when None), cached."""
        geom = cls._geometry(geom)
        if geom is None:
            return None, None
        ox, oy, cx_, cy_, k = cls._eye_params(geom[1])
        centres = cls._eye_centres(geom)
        cache_key = (int(shape[0]), int(shape[1]), centres, ox, oy, cx_, cy_, k)
        cached = cls._eye_mask_cpu_cache.get(cache_key)
        if cached is not None:
            return cached
        po, _, pco = cls._patch(ox, oy, ('k', k))
        pc, _, pcc = cls._patch(cx_, cy_, ('k', k))
        outer_np = np.zeros((int(shape[0]), int(shape[1])), dtype=np.float32)
        core_np = np.zeros_like(outer_np)
        for centre in centres:
            cls._place_max(outer_np, po, pco, centre)
            cls._place_max(core_np, pc, pcc, centre)
        return cls._cache_put(cls._eye_mask_cpu_cache, cache_key, (outer_np, core_np))

    @classmethod
    def _rebalance_masks_cpu(cls, shape, geom=None):
        """Per-eye selection and feathered masks for the rebalance pass on CPU, cached."""
        geom = cls._geometry(geom)
        if geom is None:
            return None, None
        rx, ry, sigma = cls._rebalance_params(geom[1])
        centres = cls._eye_centres(geom)
        cache_key = (int(shape[0]), int(shape[1]), centres, rx, ry, sigma)
        cached = cls._rebalance_mask_cpu_cache.get(cache_key)
        if cached is not None:
            return cached
        feathered, filled, pc = cls._patch(rx, ry, ('s', sigma))
        selects, masks = [], []
        for centre in centres:
            sel = np.zeros((int(shape[0]), int(shape[1])), dtype=np.float32)
            fea = np.zeros_like(sel)
            cls._place_max(sel, filled, pc, centre)
            cls._place_max(fea, feathered, pc, centre)
            selects.append(sel > 0.5)
            masks.append(fea)
        return cls._cache_put(cls._rebalance_mask_cpu_cache, cache_key, (selects, masks))

    _SOBEL_X = ((1., 0., -1.), (2., 0., -2.), (1., 0., -1.))
    _LUMA_W = (0.114, 0.587, 0.299)          # BGR weights of the luminance transfer
    _kernel_cache = {}

    @classmethod
    def _kernel_gpu(cls, like, values):
        """A 1x1x3x3 conv kernel on ``like``'s device, uploaded ONCE.

        `like.new_tensor(values)` is a pageable host->device copy, and a blocking copy
        synchronises the stream -- on every call, inside the eye operators, i.e. on
        every face, on the legacy default stream every worker shares.
        """
        key = (str(like.device), values)
        k = cls._kernel_cache.get(key)
        if k is None:
            k = torch.tensor(values, dtype=torch.float32, device=like.device)
            if k.numel() == 9:
                k = k.view(1, 1, 3, 3)
            cls._kernel_cache[key] = k
        return k if k.dtype == like.dtype else k.to(like.dtype)

    @classmethod
    def _gpu_cache_get(cls, cache, key):
        """A cached device mask, ordered after the kernels that built it.

        The masks are assembled with asynchronous kernels on the BUILDING worker's
        stream and then read by any worker. Each entry carries an event recorded
        after its build; a reader's stream waits on it (no host sync) so a hit can
        never read a half-written mask, whatever stream either thread is on.
        """
        hit = cache.get(key)
        if hit is None:
            return None
        value, event = hit
        if event is not None:
            torch.cuda.current_stream().wait_event(event)
        cls._mark_use(value)
        return value

    @staticmethod
    def _mark_use(value):
        """Tell the caching allocator THIS stream reads ``value`` (a tensor or a tuple of them).

        Cached device tensors are built on one worker's stream and read on others; when an
        entry is evicted its memory must not be handed out again until every reader's
        queued kernels are done. `record_stream` is exactly that contract.
        """
        items = value if isinstance(value, (tuple, list)) else (value,)
        for t in items:
            if torch is not None and isinstance(t, torch.Tensor) and t.is_cuda:
                t.record_stream(torch.cuda.current_stream(t.device))

    @classmethod
    def _gpu_cache_put(cls, cache, key, value, device):
        event = None
        try:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
        except (RuntimeError, AttributeError, TypeError):
            event = None
        cls._cache_put(cache, key, (value, event))
        return value

    @classmethod
    def _patch_gpu(cls, device, rx, ry, blur):
        """`_patch` resident on ``device`` (uploaded once per size): (feathered, filled, centre)."""
        key = (str(device), int(rx), int(ry), blur)
        cached = cls._patch_gpu_cache.get(key)
        if cached is not None:
            cls._mark_use(cached[:2])
            return cached
        feathered, filled, centre = cls._patch(rx, ry, blur)
        if len(cls._patch_gpu_cache) >= cls._PATCH_CACHE_MAX:
            cls._patch_gpu_cache.clear()        # safe: every reader marked its use
        # Pageable uploads: complete when `.to()` returns, so no event is needed.
        value = (torch.from_numpy(feathered).to(device), torch.from_numpy(filled).to(device), centre)
        cls._patch_gpu_cache[key] = value
        return value

    @classmethod
    def _eye_masks_gpu(cls, image, geom=None):
        """Feathered outer/core eye masks on the image's GPU, from the same patches as the CPU."""
        geom = cls._geometry(geom)
        if geom is None:
            return None, None
        ox, oy, cx_, cy_, k = cls._eye_params(geom[1])
        centres = cls._eye_centres(geom)
        H, W = int(image.shape[0]), int(image.shape[1])
        cache_key = (str(image.device), H, W, centres, ox, oy, cx_, cy_, k)
        cached = cls._gpu_cache_get(cls._eye_mask_cache, cache_key)
        if cached is not None:
            return cached
        po, _, pco = cls._patch_gpu(image.device, ox, oy, ('k', k))
        pc, _, pcc = cls._patch_gpu(image.device, cx_, cy_, ('k', k))
        outer = torch.zeros((H, W), dtype=torch.float32, device=image.device)
        core = torch.zeros_like(outer)
        for centre in centres:
            cls._place_max(outer, po, pco, centre)
            cls._place_max(core, pc, pcc, centre)
        # Cached for landmark geometry too: the crop is aligned on these same landmarks,
        # so a face's integer eye centres repeat frame after frame. Eviction is safe
        # across worker streams because every hit records its stream (`_mark_use`).
        value = (outer.clamp_(0, 1), core.clamp_(0, 1))
        return cls._gpu_cache_put(cls._eye_mask_cache, cache_key, value, image.device)

    @classmethod
    def _protect_swapped_eyes_gpu(cls, restored, source, geom=None):
        """CUDA equivalent of `_protect_swapped_eyes` for HWC float tensors."""
        outer, core = cls._eye_masks_gpu(restored, geom)
        if outer is None:
            return restored
        src_blur = cls._blur_gpu(source, 0.8)
        src_sharp = (source + cls._PROTECT_EYE_SHARPEN * (source - src_blur)).clamp(0, 255)
        # `cv2.cvtColor(..., BGR2GRAY)` returns uint8, so the CPU operator's
        # Sobel reads a QUANTISED luminance. Rounding here keeps the gradient
        # gates -- which are thresholded at 1, 2 and 8 grey levels -- reading
        # the same signal on both paths.
        # `cv2.cvtColor(..., BGR2GRAY)` is FIXED-POINT integer arithmetic:
        # (B*3735 + G*19235 + R*9798 + 16384) >> 15, on uint8, yielding uint8.
        # A rounded float dot product with (0.114, 0.587, 0.299) is close but
        # not equal, and the gradient gates below threshold at 1, 2 and 8 grey
        # levels, so a one-level disagreement is not cosmetic there.
        def _cv_gray(t):
            v = (t[:, :, 0] * 3735.0 + t[:, :, 1] * 19235.0
                 + t[:, :, 2] * 9798.0 + 16384.0)
            return torch.floor(v / 32768.0).clamp(0, 255).unsqueeze(-1)
        src_gray = _cv_gray(source)
        out_gray = _cv_gray(restored)
        sobel_x = cls._kernel_gpu(restored, cls._SOBEL_X)
        sobel_y = sobel_x.transpose(2, 3)
        def grad(gray):
            n = gray.permute(2, 0, 1).unsqueeze(0)
            p = _F.pad(n, (1, 1, 1, 1), mode='reflect')
            return _F.conv2d(p, sobel_x)[0, 0], _F.conv2d(p, sobel_y)[0, 0]
        sx, sy = grad(src_gray)
        rx, ry = grad(out_gray)
        src_mag = torch.sqrt(sx.square() + sy.square())
        out_mag = torch.sqrt(rx.square() + ry.square())
        agreement = ((sx * rx + sy * ry) / (src_mag * out_mag + 1e-4) - 0.35).div(0.65).clamp(0, 1)
        detail_gate = outer * ((src_mag - 8.0) / 36.0).clamp(0, 1) * agreement
        core_gate = core * ((src_mag - 2.0) / 18.0).clamp(0, 1) * agreement
        restored_detail = restored - cls._blur_gpu(restored, 0.8)
        base = restored * (1.0 - outer.unsqueeze(-1)) + src_sharp * outer.unsqueeze(-1)
        presence = ((src_mag - 1.0) / 12.0).clamp(0, 1)
        colour_agreement = torch.exp(-(restored - source).abs().mean(dim=2) / 28.0)
        core_mix = (cls._PROTECT_EYE_CORE_MIX * core * presence
                    * colour_agreement).unsqueeze(-1)
        # TWO successive mixes, matching the CPU operator exactly -- first
        # toward the raw restored crop, then toward its sharpened form. This is
        # not redundant and it is not a transcription slip: applying the mask
        # once with `core_sharp` gives a materially different result wherever
        # the mask is partial (at m=0.5, `0.5*base + 0.5*S` against the CPU's
        # `0.25*base + 0.25*R + 0.5*S`). Collapsing it measured max 65/255
        # against the CPU path on random input, which is a visibly different
        # eye, and the parity test's mean-based tolerance did not catch it.
        core_sharp = (restored + 0.55 * (restored - cls._blur_gpu(restored, 0.65))).clamp(0, 255)
        base = base * (1.0 - core_mix) + restored * core_mix
        base = base * (1.0 - core_mix) + core_sharp * core_mix
        detail = cls._PROTECT_EYE_DETAIL_GAIN * detail_gate + cls._PROTECT_EYE_CORE_DETAIL_GAIN * core_gate
        return (base + detail.unsqueeze(-1) * restored_detail).clamp(0, 255)

    @classmethod
    def _protect_swapped_eyes(cls, restored, source, geom=None):
        """Preserve RealSwap's eye/eyelash structure after UltraMax restore.

        Both arrays are in the same 512 crop space; ``geom`` places the eyes
        (`_face_geometry`; the FFHQ template when None).  A soft union of the
        two eye ellipses restore the swapped crop as the geometry base.  A
        gradient-agreement gate transfers only aligned high-frequency detail
        from UltraMax; it never directly blends competing generated eye edges.
        The source is the swapped crop, not the original plate, so identity
        and gaze remain those of the swap.
        """
        if restored.shape != source.shape or restored.ndim != 3:
            return restored
        try:
            outer, core = cls._eye_masks_cpu(restored.shape[:2], geom)
            if outer is None:
                return restored
            # Keep the swapped crop's geometry, but do not simply paste its
            # low-resolution pixels back: that was halo-safe yet visibly soft.
            # A small source-only high-pass lift restores lash/catchlight
            # crispness without importing CodeFormer's competing eye edges.
            src_f = source.astype(np.float32)
            src_blur = cv2.GaussianBlur(src_f, (0, 0), 0.8)
            src_sharp = np.clip(src_f + cls._PROTECT_EYE_SHARPEN * (src_f - src_blur),
                                0.0, 255.0)
            # The source is the entire eye-band geometry base.  Recover only
            # UltraMax's detail where its local edge points in the same
            # direction as the source edge.  A second lid/iris has a displaced
            # or opposing gradient, so its high-pass content is rejected.
            src_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32)
            out_gray = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY).astype(np.float32)
            sx = cv2.Sobel(src_gray, cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(src_gray, cv2.CV_32F, 0, 1, ksize=3)
            rx = cv2.Sobel(out_gray, cv2.CV_32F, 1, 0, ksize=3)
            ry = cv2.Sobel(out_gray, cv2.CV_32F, 0, 1, ksize=3)
            src_mag = cv2.magnitude(sx, sy)
            out_mag = cv2.magnitude(rx, ry)
            dot = sx * rx + sy * ry
            agreement = dot / (src_mag * out_mag + 1e-4)
            np.clip((agreement - 0.35) / 0.65, 0.0, 1.0, out=agreement)
            edge = np.clip((src_mag - 8.0) / 36.0, 0.0, 1.0)
            detail_gate = outer * edge * agreement
            # The cornea/conjunctiva live inside the aperture, not on the lid
            # boundary.  Allow a stronger aligned high-pass transfer there so
            # UltraMax can restore crisp catchlights and scleral texture while
            # the surrounding generated eyelid/iris contour stays rejected.
            core_edge = np.clip((src_mag - 2.0) / 18.0, 0.0, 1.0)
            core_gate = core * core_edge * agreement
            restored_f = restored.astype(np.float32)
            restored_detail = restored_f - cv2.GaussianBlur(restored_f, (0, 0), 0.8)
            base = restored_f * (1.0 - outer[:, :, None]) + src_sharp * outer[:, :, None]
            # A small central-aperture mix restores UltraMax's cornea and
            # conjunctiva structure.  The core is deliberately much smaller
            # than the protected band, so it cannot carry a second lid/brow
            # boundary; all surrounding geometry remains source-anchored.
            # Require a real source-side aperture signal before allowing the
            # direct mix.  Flat/shifted generated contours therefore cannot
            # leak through the core mask and form a second eye.
            core_presence = np.clip((src_mag - 1.0) / 12.0, 0.0, 1.0)
            # Do not mix pixels where UltraMax disagrees strongly with the
            # swapped crop's tone; those are the usual source of a ghost iris
            # or a bright/dark duplicate eye after paste-back.
            colour_delta = np.mean(np.abs(restored_f - src_f), axis=2)
            colour_agreement = np.exp(-colour_delta / 28.0)
            core_mix = (cls._PROTECT_EYE_CORE_MIX * core * core_presence
                        * colour_agreement)[:, :, None]
            base = base * (1.0 - core_mix) + restored_f * core_mix
            # UltraMax can leave the corneal aperture low-contrast even when
            # its pixels are geometrically correct.  Apply a restrained,
            # aperture-only unsharp lift to existing restored detail; unlike a
            # pasted eye edge this cannot invent a second lid or brow contour.
            core_sharp = np.clip(
                restored_f + 0.55 * (restored_f - cv2.GaussianBlur(restored_f, (0, 0), 0.65)),
                0.0, 255.0)
            base = base * (1.0 - core_mix) + core_sharp * core_mix
            detail = (cls._PROTECT_EYE_DETAIL_GAIN * detail_gate
                      + cls._PROTECT_EYE_CORE_DETAIL_GAIN * core_gate)
            return np.rint(base + detail[:, :, None] * restored_detail).clip(0, 255).astype(np.uint8)
        except (cv2.error, TypeError, ValueError, ImportError):
            return restored

    @classmethod
    def _rebalance_masks_gpu(cls, image, geom=None):
        """Stacked per-eye selection (float 0/1) and feathered masks on the image's GPU.

        Built from the same cached patches as `_rebalance_masks_cpu`, so both paths
        read identical masks: ``(selects (2, H, W), feathers (2, H, W))``.
        """
        geom = cls._geometry(geom)
        if geom is None:
            return None, None
        rx, ry, sigma = cls._rebalance_params(geom[1])
        centres = cls._eye_centres(geom)
        H, W = int(image.shape[0]), int(image.shape[1])
        key = (str(image.device), H, W, centres, rx, ry, sigma)
        cached = cls._gpu_cache_get(cls._rebalance_mask_cache, key)
        if cached is not None:
            return cached
        feathered, filled, pc = cls._patch_gpu(image.device, rx, ry, ('s', sigma))
        sel = torch.zeros((len(centres), H, W), dtype=torch.float32, device=image.device)
        fea = torch.zeros_like(sel)
        for i, centre in enumerate(centres):
            cls._place_max(sel[i], filled, pc, centre)
            cls._place_max(fea[i], feathered, pc, centre)
        sel = (sel > 0.5).to(torch.float32)
        return cls._gpu_cache_put(cls._rebalance_mask_cache, key, (sel, fea), image.device)

    # cv2.Laplacian(ksize=3) is the Sobel second-derivative sum, NOT the 4-neighbour
    # kernel: [[2, 0, 2], [0, -8, 0], [2, 0, 2]]. The CUDA twin used [[0,1,0],[1,-4,1],[0,1,0]]
    # until 2026-12-10, so the two paths scored eye sharpness differently and could
    # disagree on whether -- and how hard -- to lift an eye.
    _LAPLACIAN_K3 = ((2., 0., 2.), (0., -8., 0.), (2., 0., 2.))

    @classmethod
    def _rebalance_eye_detail_gpu(cls, image, geom=None):
        """CUDA equivalent of `_rebalance_eye_detail` for an HWC float tensor.

        No host synchronisation: the two aperture scores, the decision to fire and
        the gain stay on the device (it used to read each score with `.item()` and
        select pixels with boolean indexing -- three stalls per face). When the
        operator does not fire the gain is 0 and the image comes back unchanged.
        """
        if image.ndim != 3 or image.shape[0] != cls._SIZE or image.shape[1] != cls._SIZE:
            return image
        try:
            selects, feathers = cls._rebalance_masks_gpu(image, geom)
            if selects is None or selects.shape[0] < 2:
                return image
            gray = (image[:, :, 0] * 3735.0 + image[:, :, 1] * 19235.0
                    + image[:, :, 2] * 9798.0 + 16384.0)
            gray = torch.floor(gray / 32768.0).clamp(0, 255)
            lap_k = cls._kernel_gpu(image, cls._LAPLACIAN_K3)
            padded = _F.pad(gray.view(1, 1, *gray.shape), (1, 1, 1, 1), mode='reflect')
            lap = torch.abs(_F.conv2d(padded, lap_k))[0, 0]
            counts = selects.sum(dim=(1, 2))
            scores = (selects * lap.unsqueeze(0)).sum(dim=(1, 2)) / counts.clamp_min(1.0)
            scores = torch.where(counts > 0, scores, torch.zeros_like(scores))
            # Values via min()/max(), the index via argmin(): `scores[lo]` with a 0-d CUDA
            # index tensor is an implicit `.item()`, i.e. a host sync.
            lo = torch.argmin(scores)
            s_lo, s_hi = scores.min(), scores.max()
            fire = (s_lo > 0.0) & (s_hi > s_lo * cls._EYE_BALANCE_TRIGGER)
            gain = ((s_hi - s_lo) / s_hi.clamp_min(1e-12)).clamp(0.0, cls._EYE_BALANCE_MAX)
            gain = torch.where(fire, gain, torch.zeros_like(gain))
            blur = cls._blur_gpu(image, 0.75)
            m = (feathers.index_select(0, lo.view(1))[0] * gain).unsqueeze(-1)
            return torch.clamp(image + m * (image - blur), 0.0, 255.0)
        except (RuntimeError, TypeError, ValueError, ImportError):
            return image

    @classmethod
    def _rebalance_eye_detail(cls, image, geom=None):
        """Lift only the softer eye when the two apertures are imbalanced.

        RealSwap can produce one eye with materially less local contrast than
        the other (especially on a near-lateral pose).  A symmetric sharpen
        amplifies halos, so compare the two eye apertures (``geom``; the template
        when None) and sharpen the weaker one only, using a low-gain feathered mask.
        """
        if image.ndim != 3 or image.shape[0] != cls._SIZE or image.shape[1] != cls._SIZE:
            return image
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            selects, masks = cls._rebalance_masks_cpu(gray.shape, geom)
            if selects is None:
                return image
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
            scores = []
            for sel in selects:
                values = lap[sel]
                scores.append(float(values.mean()) if values.size else 0.0)
            lo = int(np.argmin(scores))
            hi = int(np.argmax(scores))
            if scores[lo] <= 0.0 or scores[hi] <= scores[lo] * cls._EYE_BALANCE_TRIGGER:
                return image
            gain = min(cls._EYE_BALANCE_MAX,
                       max(0.0, (scores[hi] - scores[lo]) / scores[hi]))
            if gain <= 0.0:
                return image
            base = image.astype(np.float32)
            blur = cv2.GaussianBlur(base, (0, 0), 0.75)
            m = (masks[lo] * gain)[:, :, None]
            # Rounded, not truncated: `astype(uint8)` floors, a -0.5 level bias on every lifted pixel.
            return np.rint(np.clip(base + m * (base - blur), 0.0, 255.0)).astype(np.uint8)
        except (cv2.error, TypeError, ValueError, ImportError):
            return image

    # ── run ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _luma_transfer_gpu(restored, source, chroma=0.0):
        """The restorer's LUMINANCE on the source crop's CHROMINANCE, gamut-safe.

        `enhance_common.luma_only_recolour(_tensor)` adds the luminance difference to
        all three channels and clips each one: on a near-white specular or a
        near-black shadow ONE channel saturates first, so the pixel misses its target
        luminance and its hue bends (deep shadows went blue / green, highlights lost
        their tint unevenly). Here the output is the target luminance plus the
        source's chroma offsets scaled by the largest k <= 1 that keeps every channel
        in [0, 255]: identical (k = 1) to the old result wherever nothing would clip,
        and otherwise the same luminance with saturation reduced instead of hue
        bent. Every division is guarded; the offsets sum to zero under the luma
        weights, so the output luminance is exactly the restorer's.

        UltraMax-only on purpose: the shared helper keeps its result for GPEN
        Realistic and GPEN 256 Pro.
        """
        # Few, fat ops on purpose: this runs per face from ~20 workers, and each torch op
        # costs ~10-30 us of GIL-held dispatch -- more than its GPU time at 512 x 512.
        w = Enhance_UltraMax._kernel_gpu(restored, Enhance_UltraMax._LUMA_W).view(3, 1)
        y = (restored @ w).clamp_(0.0, 255.0)               # H x W x 1
        c = source - source @ w                             # chroma offsets, sum to 0 under w
        # Largest k <= 1 keeping y + k*c in [0, 255] per channel. A clamped denominator
        # stands in for "only channels that move that way": a channel with c ~ 0 gives a
        # huge ratio that never wins the min (and k*c is ~0 there anyway).
        eps = 1e-4
        k_hi = ((255.0 - y) / c.clamp_min(eps)).amin(dim=-1, keepdim=True)
        k_lo = (y / (-c).clamp_min(eps)).amin(dim=-1, keepdim=True)
        k = torch.minimum(k_hi, k_lo).clamp_(0.0, 1.0)
        out = torch.addcmul(y, k, c)
        if chroma > 0.0:
            out = torch.lerp(out, restored, chroma)
        return out.clamp_(0.0, 255.0)

    @staticmethod
    def _luma_transfer_cpu(restored, source, chroma=0.0):
        """`_luma_transfer_gpu` for uint8 HWC BGR arrays (the non-CUDA path); rounded uint8."""
        r = restored.astype(np.float32)
        s = source.astype(np.float32)
        wts = np.array([0.114, 0.587, 0.299], dtype=np.float32)
        y_r = r @ wts
        y_s = s @ wts
        c = s - y_s[:, :, None]
        y = np.clip(y_r, 0.0, 255.0)[:, :, None]
        eps = 1e-4
        k_hi = np.where(c > eps, (255.0 - y) / np.where(c > eps, c, 1.0), np.inf)
        k_lo = np.where(c < -eps, y / np.where(c < -eps, -c, 1.0), np.inf)
        k = np.clip(np.minimum(k_hi.min(axis=-1), k_lo.min(axis=-1)), 0.0, 1.0)[:, :, None]
        out = y + k * c
        if chroma > 0.0:
            out = (1.0 - chroma) * out + chroma * r
        return np.rint(np.clip(out, 0.0, 255.0)).astype(np.uint8)

    def _post_gpu(self, raw, source, geom):
        """Every UltraMax post-op on CUDA tensors, with no host synchronisation.

        ``raw``: the network output, CHW RGB in [-1, 1], any float dtype, on the
        device. ``source``: the 512 crop, HWC BGR float32 [0, 255]. Returns the
        restored HWC BGR float32 [0, 255] and a bool tensor ``(non_finite,
        collapsed)`` that `_finish_gpu` reads once, after the final download --
        instead of the three `.item()` stalls this used to take before any post-op.
        Both the device route and the host route run exactly this chain, so the
        two no longer differ (the host route used to round to uint8 after the
        colour transfer and TRUNCATE after the sharpen, then re-upload).
        """
        restored = raw.flip(0).permute(1, 2, 0).to(torch.float32)
        non_finite = ~torch.isfinite(restored).all()
        # torch.clamp keeps NaN, so a NaN would ride the blurs into every
        # neighbour; zero it here -- the face is rejected by the flag regardless.
        restored = torch.nan_to_num(restored, nan=0.0, posinf=1.0, neginf=-1.0)
        restored = restored.clamp(-1.0, 1.0).add(1.0).mul(127.5)
        flags = torch.stack((non_finite, looks_collapsed_tensor(restored, source)))
        chroma = _env_float('ROOP_ULTRAMAX_CHROMA', self._CHROMA)
        if chroma != 1.0:
            restored = self._luma_transfer_gpu(restored, source, chroma)
        _ss = self._structure_sharpen()
        if _ss > 0.0:
            restored = (restored + _ss * (restored - self._blur_gpu(restored, 0.8))).clamp(0, 255)
        _dw = self._detail_weight()
        if _dw is not None and chroma != 1.0:
            _lb = self._lowband_blend_gpu(restored, source, _dw)
            if _lb is not restored:
                with self._lock:
                    self._lowband += 1
            restored = _lb
        if chroma != 1.0 and self._eye_ops_enabled():
            # Both operators, in the host path's order, on THIS face's eyes.
            restored = self._protect_swapped_eyes_gpu(restored, source, geom)
            restored = self._rebalance_eye_detail_gpu(restored, geom)
        return restored, flags

    # ── REALISM PASS (UltraMax Stage 3 brief, 2026-12-10) ────────────────────
    # `ultramax_realism.apply_ultramax_realism_*` (the brief's module, verbatim) runs LAST on the
    # finished post chain: local illumination / chroma toward the PLATE, pores from UltraMax's own
    # mid band, sensor grain from the plate's smooth skin, eye / catchlight protection. Both chains
    # (CUDA tensors, and NumPy for DirectML / ROCm / MPS / CPU) call it; the network output and the
    # collapse / non-finite flags are untouched (they are read before it).
    #
    # Inputs, as this processor holds them:
    # - enhanced face: HWC **BGR**, [0, 255] (float32 tensor on CUDA, uint8 on the CPU chain). Stage
    #   2 handed over CHW RGB in [-1, 1]; `_post_gpu` already flips and rescales it, so this is
    #   /255 and `bgr_io=True` in, x255 out.
    # - target: the PLATE crop (`target_face.aligned_img`, ProcessMgr's frame->crop warp of the
    #   original frame, same geometry as this call's crop) resized to 512. `src512` is the SWAPPED
    #   crop and has no plate grain; it is used only when the plate crop is missing or a different
    #   shape (counted in `_realism_swap_target`).
    # - valid_skin_mask: None. No occlusion / parser mask exists yet when the enhancer runs (the
    #   mask stage follows it), so the module uses its own face ellipse.
    # - landmarks: this face's 5 keypoints through `_aligned_M`, scaled to 512 (None -> template).
    # - target_face_px: `estimate_target_face_px(M scaled to the 512 crop, 512)`.
    # Controls: `roop.globals.ultramax_texture_detail` / `_grain_match` / `_local_color` /
    # `_eye_protect` by getattr with the brief's defaults until Stage 5 exposes them.
    # `ROOP_ULTRAMAX_REALISM=0` skips the pass (A/B lever). Off in the diagnostic chroma=1 mode, like
    # the low-band and eye operators.
    _REALISM_DEFAULTS = (('texture_detail', 0.42), ('grain_match', 0.30),
                         ('local_color', True), ('eye_protect', 0.65))
    _warned_realism = False

    def _realism_context(self, target_face, input_size):
        """Everything the realism pass needs for this face, or None when it is off."""
        from roop.env import env_bool
        if not env_bool('ROOP_ULTRAMAX_REALISM', True):
            return None
        if _env_float('ROOP_ULTRAMAX_CHROMA', self._CHROMA) == 1.0:
            return None
        controls = {}
        for name, default in self._REALISM_DEFAULTS:
            env_key = 'ROOP_ULTRAMAX_' + name.upper()
            raw_env = os.environ.get(env_key, '').strip()
            if isinstance(default, bool):
                if raw_env:
                    controls[name] = env_bool(env_key, default)
                else:
                    value = getattr(roop.globals, 'ultramax_' + name, default)
                    if isinstance(value, str):
                        controls[name] = value.strip().lower() in ('1', 'true', 'yes', 'on')
                    else:
                        controls[name] = bool(value)
                continue
            value = raw_env if raw_env else getattr(roop.globals, 'ultramax_' + name, default)
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = default
            controls[name] = max(0.0, min(1.0, value)) if np.isfinite(value) else default
        S = self._SIZE
        plate = lm5 = None
        face_px = 320.0      # the module's own default when the matrix is unknown
        try:
            ai = getattr(target_face, 'aligned_img', None) if target_face is not None else None
            if (isinstance(ai, np.ndarray) and ai.ndim == 3 and ai.shape[2] == 3
                    and ai.dtype == np.uint8 and ai.shape[0] == ai.shape[1] == input_size):
                plate = (ai if ai.shape[0] == S else
                         cv2.resize(ai, (S, S), interpolation=cv2.INTER_CUBIC))
                plate = np.ascontiguousarray(plate)
            M = getattr(target_face, '_aligned_M', None) if target_face is not None else None
            if M is not None and input_size:
                M512 = np.asarray(M, dtype=np.float64) * (S / float(input_size))
                if M512.shape == (2, 3) and np.isfinite(M512).all():
                    face_px = estimate_target_face_px(M512, S)
                    kps = getattr(target_face, 'kps', None)
                    if kps is not None:
                        kps = np.asarray(kps, dtype=np.float64).reshape(-1, 2)
                        if kps.shape[0] >= 5:
                            pts = kps[:5] @ M512[:, :2].T + M512[:, 2]
                            if (np.isfinite(pts).all() and pts.min() >= -0.25 * S
                                    and pts.max() <= 1.25 * S):
                                lm5 = pts.astype(np.float32)
        except Exception as exc:  # a malformed face must never cost the frame its restore
            _swallowed('roop/processors/Enhance_UltraMax.py:realism_context', exc, 'template realism inputs')
        return dict(controls, plate=plate, landmarks_5=lm5, target_face_px=float(face_px))

    def _realism_count(self, ctx):
        with self._lock:
            self._realism_faces += 1
            if ctx['plate'] is None:
                self._realism_swap_target += 1

    @staticmethod
    def _realism_warn_once(exc):
        if not Enhance_UltraMax._warned_realism:
            Enhance_UltraMax._warned_realism = True
            print(f"[UltraMax] realism pass failed ({type(exc).__name__}: {exc}); "
                  f"face kept without it", flush=True)

    def _realism_gpu(self, restored, source, ctx):
        """The realism pass on `_post_gpu`'s HWC BGR float32 [0, 255] tensor; same layout back."""
        if ctx is None:
            return restored
        try:
            dev = restored.device
            plate = ctx['plate']
            # non_blocking: a pageable upload is staged before the call returns, and this keeps
            # the worker stream free of a host wait in the middle of the post chain.
            tgt = (source if plate is None else
                   torch.from_numpy(plate).to(dev, non_blocking=True).to(torch.float32))
            inv = 1.0 / 255.0
            out = apply_ultramax_realism_torch(
                restored.permute(2, 0, 1).unsqueeze(0).mul(inv),
                tgt.permute(2, 0, 1).unsqueeze(0).mul(inv),
                valid_skin_mask=None,
                landmarks_5=ctx['landmarks_5'],
                target_face_px=ctx['target_face_px'],
                texture_detail=ctx['texture_detail'],
                grain_match=ctx['grain_match'],
                local_color=ctx['local_color'],
                eye_protect=ctx['eye_protect'],
                bgr_io=True,
            )
            # Out-of-place: `out` is an inference tensor and the chain after this is not.
            restored = out[0].permute(1, 2, 0).mul(255.0)
            self._realism_count(ctx)
        except Exception as exc:
            _swallowed('roop/processors/Enhance_UltraMax.py:realism_gpu', exc, 'realism pass skipped')
            self._realism_warn_once(exc)
        return restored

    def _realism_cpu(self, restored, src512, ctx):
        """The realism pass on the CPU chain's uint8 HWC BGR face; rounded uint8 back."""
        if ctx is None:
            return restored
        try:
            tgt = src512 if ctx['plate'] is None else ctx['plate']
            out = apply_ultramax_realism_numpy(
                restored.astype(np.float32) * (1.0 / 255.0),
                tgt.astype(np.float32) * (1.0 / 255.0),
                valid_skin_mask=None,
                landmarks_5=ctx['landmarks_5'],
                target_face_px=ctx['target_face_px'],
                texture_detail=ctx['texture_detail'],
                grain_match=ctx['grain_match'],
                local_color=ctx['local_color'],
                eye_protect=ctx['eye_protect'],
                bgr_io=True,
            )
            restored = np.rint(np.clip(out * 255.0, 0.0, 255.0)).astype(np.uint8)
            self._realism_count(ctx)
        except Exception as exc:
            _swallowed('roop/processors/Enhance_UltraMax.py:realism_cpu', exc, 'realism pass skipped')
            self._realism_warn_once(exc)
        return restored

    def _finish_gpu(self, restored, flags, input_size, original_frame):
        """The one device->host boundary. ``((frame, scale), True)`` for a restored face,
        ``(sized(original_frame), False)`` when the flags reject it."""
        scale = 1
        if restored.shape[1] < input_size:
            restored = _F.interpolate(restored.permute(2, 0, 1).unsqueeze(0),
                                      size=(input_size, input_size), mode='bicubic',
                                      align_corners=False)[0].permute(1, 2, 0)
        else:
            scale = max(1, int(restored.shape[1] / input_size))
        # Clamp BEFORE the cast: bicubic overshoots [0, 255], and `.to(uint8)` does not
        # saturate an out-of-range float -- it wraps (256 -> 0), a black speckle on every
        # bright edge of a crop larger than 512.
        host = restored.clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()
        non_finite, collapsed = (bool(v) for v in flags.cpu().tolist())
        if non_finite:
            print('[UltraMax] non-finite output - using unenhanced frame (FP16 overflow?)')
            return sized(original_frame, input_size), False
        if collapsed:
            print('[UltraMax] output collapsed (flat) - using unenhanced frame')
            return sized(original_frame, input_size), False
        return (host, scale), True

    @staticmethod
    def _stage7(restored, src512, target_face, tag):
        try:
            from roop.pipeline_manager import PipelineManager
            orig_crop = getattr(target_face, 'aligned_img', None)
            if orig_crop is None:
                orig_crop = src512
            restored, _ = PipelineManager.get_instance().process_enhancer_crop(
                enhanced_crop=restored,
                original_crop=orig_crop,
                target_face=target_face,
            )
        except Exception as _st7_err:
            _swallowed(f"roop/processors/Enhance_UltraMax.py:stage7_{tag}", _st7_err, "stage7 fallback")
        # Ultra Photoreal (Offline), opt-in (off by default); a no-op without a model. Off: nothing imported, no VRAM.
        if getattr(roop.globals, 'ultra_diffusion_refiner', False) and hasattr(target_face, 'get'):
            try:
                from roop import tile_diffusion
                refiner = tile_diffusion.get_ultra_refiner()
                if not refiner.failed:          # no model / no VRAM: build no conditioning either
                    base = src512 if src512.shape == restored.shape else cv2.resize(src512, restored.shape[1::-1])
                    cond = tile_diffusion.ultra_conditioning(base, getattr(target_face, 'aligned_img', None),
                                                             target_face)
                    restored = refiner.refine(
                        restored, cond, float(getattr(roop.globals, 'tile_diffusion_strength', 0.65)))
            except Exception as _ultra_err:
                _swallowed(f"roop/processors/Enhance_UltraMax.py:ultra_{tag}", _ultra_err, "face not refined")
        return restored

    _STREAM_TLS = threading.local()

    def _worker_stream(self):
        """This worker's own non-blocking CUDA stream on this processor's device, as a context.

        Every GPU op of a face -- the upload, the post chain, the final download -- is
        queued here, so the one host wait per face (`_finish_gpu`'s `.cpu()`) waits for
        THIS face's kernels only. On the legacy default stream, which every worker and
        every other GPU stage share, that wait also drained whatever 19 other workers
        had queued (measured: the GPU post chain ran 3.5% slower end to end there than
        the CPU chain it replaced). `Mask_FaceParser` uses the same pattern.
        `ROOP_ULTRAMAX_WORKER_STREAM=0` runs on the current stream instead (A/B lever).
        """
        import contextlib
        from roop.env import env_bool
        if not env_bool('ROOP_ULTRAMAX_WORKER_STREAM', True):
            return contextlib.nullcontext()
        dev = self._device_index()
        tls = Enhance_UltraMax._STREAM_TLS
        streams = getattr(tls, 'streams', None)
        if streams is None:
            streams = tls.streams = {}
        stream = streams.get(dev)
        if stream is None:
            stream = streams[dev] = torch.cuda.Stream(device=dev)
        stack = contextlib.ExitStack()
        stack.enter_context(torch.cuda.device(dev))
        stack.enter_context(torch.cuda.stream(stream))
        return stack

    def _run_cuda_postprocess(self, src512, input_size, original_frame, geom=None, realism=None):
        """The device route on this worker's own stream (see `_worker_stream`)."""
        if (self._cuda_iob_available is False or not
                (_TORCH_CUDA and getattr(self, 'devicename', '') == 'cuda')):
            return None
        try:
            scope = self._worker_stream()
        except Exception as exc:
            _swallowed('roop/processors/Enhance_UltraMax.py:worker_stream', exc, 'current stream')
            import contextlib
            scope = contextlib.nullcontext()
        with scope:
            return self._run_cuda_postprocess_on_stream(src512, input_size, original_frame, geom,
                                                        realism=realism)

    def _run_cuda_postprocess_on_stream(self, src512, input_size, original_frame, geom=None,
                                        realism=None):
        """Run the network with its output kept on the GPU, then `_post_gpu` / `_finish_gpu`.

        Returns ``(frame, scale)`` -- the restored face, or the unenhanced crop when the
        output was non-finite or collapsed -- or ``None`` when this route is unavailable
        (no CUDA, the escape hatch, or a TensorRT session that would need an external
        Torch binding); the host route in `Run` then takes the face.

        ROUTE (2026-12-10, UltraMax Stage 2 brief, owner decision). Every session,
        TensorRT or CUDA EP, runs through its own UltraMaxCudaSlot
        (`ultramax_cuda_slot.py`): fixed Torch input / weight / output buffers bound
        once, the result copied into a fresh FP32 tensor before the slot lock is
        released. This replaced the graphed `FixedIOSlot` on a pinned thread, the
        zero-copy ring and the plain external binding; it knowingly departs from
        CUDA_EXECUTION_POLICY (a Torch pointer for this dynamic output). The sessions
        are NOT graphed: a graphed session run from worker threads aborted renders
        (see `_initialize`). The parity and the A/B are recorded in the policy.

        HISTORY, AND WHY THIS IS NOT CLAIMED AS A RENDER-CLOCK WIN: isolated, the
        device route was 3.14x faster per face than the host one (92.92 -> 29.56 ms,
        RTX 4070 / TensorRT, 40 warm calls); end to end, 600 frames of
        double/d1.mp4, threads 10, counterbalanced, it read +0.2% (null control
        2.6% spread), because the host work was already parallel and was never the
        wall-clock limiter. It is kept because it is correct and strictly cheaper.
        """
        if (self._cuda_iob_available is False or not
                (_TORCH_CUDA and getattr(self, 'devicename', '') == 'cuda')):
            return None
        # Escape hatch, and the lever an A/B needs to measure this at all.
        if os.environ.get('ROOP_ULTRAMAX_CUDA_POST', '1').strip().lower() in (
                '0', 'off', 'false', 'no'):
            self._cuda_iob_available = False
            return None
        try:
            dtype = torch.float16 if self.in_dtype == np.float16 else torch.float32
            source = torch.from_numpy(src512).to(self._torch_device(), dtype=torch.float32,
                                                 non_blocking=False)
            fval = self._fidelity()
            # The slot copies this into its fixed input buffer; layout is handled by copy_.
            x = (source.permute(2, 0, 1).flip(0).unsqueeze(0)
                 .div(127.5).sub(1.0).to(dtype))
            output = None
            with exclusive(self.pool, self._session_lock,
                           (self.session, self.io_binding)) as (sess, _iob):
                slot = self._slot(sess)
                if slot.is_cuda:
                    output = slot.infer_cuda(x, fval)
            if output is None:
                # No CUDA runtime, or a device/shape the copy declined. The host
                # path is the supported fallback, not an error -- but this latches
                # for the rest of the session, so say so.
                _swallowed('roop/processors/Enhance_UltraMax.py:cuda_post_latch',
                           RuntimeError('ORT CUDA output was not copied to Torch'),
                           'CUDA post-process is off for this session; compatibility host path')
                self._cuda_iob_available = False
                return None
            restored, flags = self._post_gpu(output[0], source, geom)
            restored = self._realism_gpu(restored, source, realism)
            result, ok = self._finish_gpu(restored, flags, input_size, original_frame)
            self._cuda_iob_available = True
            if ok:
                with self._lock:
                    self._faces += 1
            return result, ok
        except Exception as _degrade_error:
            _swallowed("roop/processors/Enhance_UltraMax.py:cuda_post", _degrade_error, "fallback continued")
            self._cuda_iob_available = False
            return None

    def Run(self, source_faceset: FaceSet, target_face: Face, temp_frame: Frame) -> Frame:
        if temp_frame is None or getattr(temp_frame, 'size', 0) == 0:
            return temp_frame, 1

        input_size = temp_frame.shape[1]
        S = self._SIZE

        # The 512 source is needed twice — as the network's input and as the
        # colour / eye-protection / low-band reference — so it is built once.
        if temp_frame.shape[0] != S or temp_frame.shape[1] != S:
            src512 = cv2.resize(temp_frame, (S, S), interpolation=cv2.INTER_CUBIC)
        else:
            src512 = temp_frame
        # Where THIS face's eyes are in the crop (None -> the template).
        geom = self._face_geometry(target_face, input_size)
        realism = self._realism_context(target_face, input_size)

        cuda_result = self._run_cuda_postprocess(src512, input_size, temp_frame, geom,
                                                 realism=realism)
        if cuda_result is not None:
            (res_frame, scale), ok = cuda_result
            if ok:
                res_frame = self._stage7(res_frame, src512, target_face, 'cuda')
            return res_frame, scale

        # One gather: uint8 BGR HWC -> model dtype RGB CHW in [-1, 1]. Fancy
        # indexing returns a fresh C-contiguous array, so the [None] that follows
        # is a free view and no extra copy is made.
        x = self._lut[src512.transpose(2, 0, 1)[::-1]][None]
        fval = self._fidelity()

        # An independent context per worker when pooled, else this processor's
        # own lock over its single session -- either way exclusive, and no wider
        # than the model call. DirectML / ROCm / MPS / CPU sessions, and a CUDA
        # session whose device route declined the face, take the slot's host feed.
        with exclusive(self.pool, self._session_lock,
                       (self.session, self.io_binding)) as (sess, _iob):
            raw = self._slot(sess).infer_numpy(x, fval)[0]

        # With CUDA, the host route's post-ops run as the device route's chain:
        # ONE upload of the network output (its own dtype, fp16 = 1.5 MB) and of the
        # uint8 crop, ONE download of the finished face. This used to post-process on
        # the CPU (colour transfer, a 5.6 ms sharpen), upload BOTH crops, low-band +
        # eyes on the GPU, and download -- a GPU -> CPU -> GPU -> CPU round trip.
        if _TORCH_CUDA and getattr(self, 'devicename', '') == 'cuda':
            try:
                dev = self._torch_device()
                with self._worker_stream():
                    raw_t = torch.from_numpy(np.ascontiguousarray(raw)).to(dev)
                    src_t = torch.from_numpy(np.ascontiguousarray(src512)).to(dev).to(torch.float32)
                    restored_t, flags = self._post_gpu(raw_t, src_t, geom)
                    restored_t = self._realism_gpu(restored_t, src_t, realism)
                    result, ok = self._finish_gpu(restored_t, flags, input_size, temp_frame)
                if not ok:
                    return result
                restored, scale = result
                with self._lock:
                    self._faces += 1
                    self._gpu_post_faces += 1
                return self._stage7(restored, src512, target_face, 'host_gpu'), scale
            except Exception as exc:
                if not Enhance_UltraMax._warned_gpu_post:
                    Enhance_UltraMax._warned_gpu_post = True
                    print(f"[UltraMax] GPU post-process failed ({type(exc).__name__}: {exc}); "
                          f"CPU post-process used", flush=True)
                _swallowed('roop/processors/Enhance_UltraMax.py:host_gpu_post', exc, 'CPU post-process')

        # ── CPU post-process (no CUDA: DirectML / ROCm / MPS / CPU) ─────────
        # CHW RGB -> HWC BGR, contiguous and float32, in one copy.
        hwc = np.ascontiguousarray(raw[::-1].transpose(1, 2, 0), dtype=np.float32)

        # np.clip does NOT remove NaN and uint8(NaN) is 0, so one overflowed
        # value paints a pixel black and a saturated graph paints the whole FACE
        # black, silently — and this is a half-precision graph. A single sum
        # propagates both NaN and +-inf for a fraction of isfinite().all()'s
        # cost and allocates nothing. See enhance_common.is_usable.
        if not np.isfinite(hwc.sum()):
            print("[UltraMax] non-finite output — using unenhanced frame "
                  "(FP16 overflow?)")
            return sized(temp_frame, input_size)

        # maximum() first so convertScaleAbs' abs() is a no-op on the low end;
        # its saturate_cast handles the high end. Two passes, both in C++.
        np.maximum(hwc, -1.0, out=hwc)
        restored = cv2.convertScaleAbs(hwc, alpha=127.5, beta=127.5)

        # On the uint8 result: the failure that survives the cast is a precision
        # COLLAPSE — finite values, dynamic range gone — which is how GFPGAN's
        # FP16 engine failed, and this is a half-precision graph too.
        if looks_collapsed(restored, src512):
            print("[UltraMax] output collapsed (flat) — using unenhanced frame")
            return sized(temp_frame, input_size)

        # ── PALE SKIN ───────────────────────────────────────────────────
        # CodeFormer's own chrominance is dropped in favour of the crop's (the
        # "PALE SKIN" section of the module docstring), gamut-safe so a highlight
        # or a deep shadow keeps its hue (`_luma_transfer_gpu`).
        chroma = _env_float('ROOP_ULTRAMAX_CHROMA', self._CHROMA)
        if chroma != 1.0:
            try:
                restored = self._luma_transfer_cpu(restored, src512, chroma)
            except (cv2.error, ValueError) as e:
                # Say so once. A colour fix that silently no-ops leaves a plausible
                # image carrying the exact pale cast it exists to remove.
                if not Enhance_UltraMax._warned_colour:
                    Enhance_UltraMax._warned_colour = True
                    print(f"[UltraMax] colour fix skipped: {e}", flush=True)

        # A restrained structural edge response before the periocular pass; an
        # unsharp lift, not a second generated face. Rounded, not truncated.
        _ss = self._structure_sharpen()
        if _ss > 0.0:
            base = restored.astype(np.float32)
            blur = cv2.GaussianBlur(base, (0, 0), 0.8)
            restored = np.rint(np.clip(base + _ss * (base - blur),
                                       0.0, 255.0)).astype(np.uint8)

        # The diagnostic chroma=1 mode is intentionally faithful to the raw
        # CodeFormer output for precision comparisons; do not apply the visual
        # low-band / eye operators in that mode.
        _dw = self._detail_weight()
        if _dw is not None and chroma != 1.0:
            try:
                from roop import enhance_blend
                restored = enhance_blend.frequency_blend(src512, restored, weight=_dw)
                with self._lock:
                    self._lowband += 1
            except Exception as exc:
                if not Enhance_UltraMax._warned_lowband:
                    Enhance_UltraMax._warned_lowband = True
                    print(f"[UltraMax] low-band recombination failed ({type(exc).__name__}: {exc}); "
                          f"full restorer output used", flush=True)
        if chroma != 1.0 and self._eye_ops_enabled():
            restored = self._protect_swapped_eyes(restored, src512, geom)
            restored = self._rebalance_eye_detail(restored, geom)
        restored = self._realism_cpu(restored, src512, realism)

        with self._lock:
            self._faces += 1
        restored = self._stage7(restored, src512, target_face, 'cpu')
        return sized(restored, input_size)

    # ── reporting ────────────────────────────────────────────────────────────
    def cost_summary(self):
        with self._lock:
            f, lowband, gpu_post = self._faces, self._lowband, self._gpu_post_faces
            realism, realism_swap = self._realism_faces, self._realism_swap_target
        if not f:
            return None
        c = _env_float('ROOP_ULTRAMAX_CHROMA', self._CHROMA)
        colour = ("swapper chrominance" if c <= 0.0
                  else f"chrominance {c:g} toward CodeFormer's own")
        if self._cuda_iob_available:
            path = ('CUDA slot device route' + (', CUDA graph' if self.graphed else '')
                    + ', CUDA tensor post-process')
        else:
            path = 'compatibility host path'
        if gpu_post:
            path += f', GPU post-ops on {gpu_post} of them'
        _dw = self._detail_weight()
        gate = (f"; swap low band + {_dw:g} x restorer detail on {lowband}" if _dw is not None
                else "; full restorer output (legacy, low band not anchored to the swap)")
        gate += (f"; realism pass on {realism}"
                 + (f" ({realism_swap} against the swapped crop, no plate)" if realism_swap else ""))
        return (f"[UltraMax] {f} faces restored (codeformer.fp16, {path}, "
                f"{colour}){gate}")
