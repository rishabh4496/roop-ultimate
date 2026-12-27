"""Per-render VRAM governor: budget the job, then step it down to fit.

WHAT IT DOES. Before a full render builds any session, `admit()` reads free
VRAM (NVML first: it sees every process on the card; torch as the fallback),
estimates what THIS job will allocate -- swapper, detector, masks and enhancer
at their input sizes and context counts, the cross-frame swap batch, and the
NVDEC decode surfaces at the video's resolution -- and compares the
two against the user's safety margin (`vram_safety_margin_gb`, default 1.5).
When the projected headroom is below the margin it steps the job down, cheapest
change first:

    1. the cross-frame swap batch cap, 8 -> 4 -> 2 -> 1   (throughput only)
    2. TensorRT pool widths, one pool one context at a time, whichever frees the
       most first                                          (throughput only)

GPEN 1024 / 2048 used to be the third step. It changes the look, and the look is the user's choice: the render
keeps the size that was picked and says that memory is short, naming the smaller sizes to choose from.

The plan is held to a ceiling of CEILING_FRACTION (90%) of the card, whatever the
user's margin slider says: the projected peak must leave max(margin, 10% of total)
free. Nothing here changes a model or a precision.

Each step is printed as a `[VramGovernor]` line; the plan's `batch_cap` is read
by `ProcessMgr._make_swap_batcher`. Preview never goes through admission, so it
is never governed.

WHAT IT DOES NOT DO. It does not refuse a render -- `render_guard` does that,
against a floor of its own. Pool widths are decided here, from the measured free
memory, and ENFORCED by `session_pool.TensorRTResourceManager` (`set_budget_caps`),
which still admits each pool against live free VRAM on its own.

NOT TO BE CONFUSED WITH `optimized_processor.VramGovernor`, which governs the
vectorized pipeline -- reached only from benchmark_comparison.py and
verify_trt_fps.py, never from a render.

WHY IT LEARNS. The per-model numbers come from `session_pool._resource_spec`,
which that module itself calls "intentionally modest" scheduling budgets, not
measurements. So a sampler thread records the real device-memory peak over the
render, and `finish()` stores peak/estimate per settings signature in
`vram_calibration.json`. The next render with that signature scales its
estimate by the learned ratio. Every render prints both numbers, so a
wrong prior is visible on the first run rather than trusted silently.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import threading
import time
import weakref
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

from roop.degrade import swallowed as _swallowed

DEFAULT_MARGIN_GB = 1.5
MARGIN_RANGE_GB = (0.5, 4.0)
# The projected peak must stay at or below this fraction of the card.
CEILING_FRACTION = 0.90
# Above this fraction of the card a Windows driver spills to shared system memory.
CRITICAL_FRACTION = 0.95
# Hard ceiling on a 12GB-class card. `vram_ceiling_gb` / ROOP_VRAM_CEILING_GB set one for any card; a ceiling only
# ever lowers what CEILING_FRACTION and CRITICAL_FRACTION allow.
CEILING_12GB_CLASS_GB = 11.5
# Pool name (the key session_pool caps under) -> the JobSpec field holding its width.
_POOL_FIELDS = (('enhancer', 'enhancer_contexts'), ('swap', 'swap_contexts'),
                ('detmask', 'detmask_contexts'))
BATCH_STEPS = (8, 4, 2, 1)
# A learned ratio outside this band means the sample was polluted (another
# process allocated mid-render, or the render died early); clamp rather than
# let one bad render steer every later one.
_RATIO_BAND = (0.5, 3.0)
_EMA = 0.5
_CALIBRATION_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'vram_calibration.json')
# CUDA context + cuDNN/cuBLAS handles + ORT arena slack for the process, which
# no per-model spec carries. Charged once.
_PROCESS_OVERHEAD_MB = 400.0
# session_pool's specs are sized as SCHEDULING budgets for pool admission and
# overstate a whole pipeline: summed raw for the RTX 3060's unpooled
# configuration they give ~3.1GB of models against 2346MB MEASURED for the whole
# process (Settings: "the pooled config needs 4100MB against 2346MB"). The
# prior is scaled onto that measurement.
#
# The direction of the error is chosen, not incidental: an underestimate leaves
# the governor inert (exactly the behaviour before it existed) and the learned
# ratio corrects it after one render; an overestimate would silently cut the
# batch -- or the enhancer's resolution -- on a card that had room.
_PRIOR_SCALE = 0.6
# NVDEC decode surfaces (NV12, 1.5 B/px) held on the device by the pipe reader.
_NVDEC_SURFACES = 16

# Enhancer name -> (resource-spec key, network input side). GPEN sizes are
# resolved from the plan, so they are not listed here.
_ENHANCER_INPUT = {
    'GFPGAN': ('enhancer:gfpgan', 512),
    'Codeformer': ('enhancer:codeformer', 512),
    'Codeformer (fp16)': ('enhancer:codeformer', 512),
    'UltraMax': ('enhancer:ultramax', 512),
    'VQFR v2': ('enhancer:vqfr', 512),
    'Restoreformer++': ('enhancer:restoreformer', 512),
    'Restore Ultra': ('enhancer:restoreformer', 512),
    'GPEN': ('enhancer:gpen', 512),
    'GPEN Ultimate': ('enhancer:gpen', 512),
    'GPEN 256': ('enhancer:gpen', 256),
    'GPEN 256 Pro': ('enhancer:gpen', 256),
    'GPEN 256 Ultra': ('enhancer:gpen', 256),
    'GPEN Realistic': ('enhancer:gpen', 512),
    'DMDNet': ('enhancer:dmdnet', 512),
}
_GPEN_SIZED = {'GPEN 1024': 1024, 'GPEN 2048': 2048}
_SWAP_INPUT = {'inswapper': 128, 'reswapper_128': 128}
# Lip-sync model -> its network input side (Wav2Lip's mouth crop, MuseTalk's VAE latent grid at 256 px).
_LIPSYNC_INPUT = {'wav2lip': 96, 'musetalk': 256}


def clamp_margin_gb(value: Any) -> float:
    try:
        margin = float(value)
    except (TypeError, ValueError):
        return DEFAULT_MARGIN_GB
    if margin != margin:  # NaN
        return DEFAULT_MARGIN_GB
    return max(MARGIN_RANGE_GB[0], min(MARGIN_RANGE_GB[1], margin))


def hard_cap_mb(total_mb: float) -> float:
    """The configured ceiling in MiB, else 11.5GB on a 12GB-class card, else no limit."""
    import roop.globals as g
    try:
        gb = float(os.environ.get('ROOP_VRAM_CEILING_GB') or getattr(g, 'vram_ceiling_gb', None) or 0.0)
    except (TypeError, ValueError):
        gb = 0.0
    if math.isfinite(gb) and gb > 0:
        return gb * 1024.0
    return CEILING_12GB_CLASS_GB * 1024.0 if tier_label(total_mb) == '12GB' else math.inf


def ceiling_mb(total_mb: float) -> float:
    """The highest peak a render may be planned to."""
    return min(CEILING_FRACTION * total_mb, hard_cap_mb(total_mb))


def gpen_size_for(enhancer: Any) -> Optional[int]:
    """The GPEN resolution an enhancer name asks for, or None if not sized."""
    return _GPEN_SIZED.get(str(enhancer or ''))


# ── measurement ────────────────────────────────────────────────────────────

def _nvml_device(device_id: int):
    import pynvml
    pynvml.nvmlInit()
    from roop.gpu_identity import nvml_handle  # NVML ignores CUDA_VISIBLE_DEVICES
    return pynvml, nvml_handle(pynvml, int(device_id))


def query_vram_mb(device_id: int = 0) -> Optional[Tuple[float, float, float]]:
    """(free, used, total) device memory in MiB, or None when there is no GPU.

    NVML first: it reports the whole device, other processes included, which is
    what an OOM is decided against. `torch.cuda.mem_get_info` is also
    device-wide but initialises a CUDA context as a side effect, so it is only
    the fallback.
    """
    try:
        nvml, handle = _nvml_device(device_id)
        info = nvml.nvmlDeviceGetMemoryInfo(handle)
        mib = 1024.0 ** 2
        return info.free / mib, info.used / mib, info.total / mib
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:query_vram_mb", _degrade_error,
                   "NVML unavailable, trying torch")
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(int(device_id))
            mib = 1024.0 ** 2
            return free / mib, (total - free) / mib, total / mib
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:query_vram_mb", _degrade_error,
                   "no CUDA device")
    return None


# ── models that come and go inside a stage ─────────────────────────────────

_transient: Dict[str, float] = {}


def admit_transient(name: str, mb: float, device_id: int = 0) -> bool:
    """May a model of about `mb` load now, on top of what is loaded, and stay under CRITICAL_FRACTION of the card?

    The render plan covers the models of the swap stage. This is for one that is loaded and freed before it."""
    reading = query_vram_mb(device_id)
    if reading is not None and reading[1] + mb > min(CRITICAL_FRACTION * reading[2], hard_cap_mb(reading[2])):
        _say("[VramGovernor] %s needs about %.0f MB and only %.0f MB is free; not loaded." % (name, mb, reading[0]))
        return False
    _transient[name] = float(mb)
    return True


def release_transient(name: str) -> None:
    _transient.pop(name, None)


def free_transient(name: str) -> None:
    """`release_transient` after the caller dropped its last reference: collect it and hand the memory back now."""
    release_transient(name)
    gc.collect()
    torch = sys.modules.get('torch')                 # never imported just to free nothing
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── the job and its budget ─────────────────────────────────────────────────

@dataclass
class JobSpec:
    width: int = 1920
    height: int = 1080
    faces: int = 1
    enhancer: str = 'None'
    swap_model: str = 'realswap'
    mask_engines: Tuple[str, ...] = ()
    threads: int = 8
    batch_cap: int = 8
    swap_contexts: int = 1
    detmask_contexts: int = 1
    enhancer_contexts: int = 1
    nvdec: bool = True
    detector_size: int = 640
    # Stage 17: the lip-sync model that will be resident ('wav2lip' | 'musetalk'), '' when AUDIO_DRIVEN_SYNC is not in use.
    lipsync: str = ''
    # Stage 5B: the second restorer slot ('None' = none) and whether the LivePortrait expression restorer runs
    # (its models load only then: ProcessMgr builds it on the first face that needs it).
    restorer_2: str = 'None'
    expression: bool = False
    # NVDEC decode surfaces: nominal NV12 is 1.5 B/px; 10-bit (P010) is 3.0 B/px,
    # and driver pitch alignment can allocate more bytes per surface than width * height.
    nvdec_bytes_per_px: float = 1.5

    def signature(self, gpen_size: Optional[int] = None) -> str:
        """What the learned ratio is keyed by. Batch and GPEN size are left out
        on purpose: they are what the planner varies, so a ratio learned at one
        batch must apply to the others or it could never be used."""
        enh = self.enhancer if gpen_size_for(self.enhancer) is None else 'GPEN-sized'
        masks = '+'.join(sorted(m for m in self.mask_engines if m))
        parts = (self.swap_model, enh, masks or '-', self.swap_contexts,
                 self.detmask_contexts, self.enhancer_contexts,
                 _resolution_class(self.width, self.height))
        # Stage 17: appended ONLY when lip-sync is resident, so every key learned before it existed still matches.
        if self.lipsync:
            parts += ('lipsync:' + str(self.lipsync),)
        # Stage 5B: appended only when present, for the same reason.
        if str(self.restorer_2 or 'None') != 'None':
            parts += ('restorer2:' + str(self.restorer_2),)
        if self.expression:
            parts += ('expression',)
        return '|'.join(str(v) for v in parts)


def tier_label(total_mb: float) -> str:
    """The card class the plan was made for: '6GB' | '8GB' | '12GB' | '16GB' | '24GB+'.

    A label for the log, not a switch: the plan itself is computed from MEASURED free memory
    (`plan_job`), which is what makes a 12 GB card with a browser open plan like a smaller one."""
    gb = float(total_mb or 0.0) / 1024.0
    if gb < 7.0:
        return '6GB'
    if gb < 10.0:
        return '8GB'
    if gb < 14.0:
        return '12GB'
    if gb < 20.0:
        return '16GB'
    return '24GB+'


def _resolution_class(width: int, height: int) -> str:
    pixels = int(width) * int(height)
    if pixels <= 1280 * 720:
        return '720p'
    if pixels <= 1920 * 1080:
        return '1080p'
    if pixels <= 2560 * 1440:
        return '1440p'
    return '4k'


def _slot_mb(key: str, side: int, batch: int = 1) -> float:
    from roop.session_pool import _resource_spec
    spec = _resource_spec(key)
    return float(spec.slot_mb((batch, 3, int(side), int(side)), batch))


def _realityux_loads_parser(total_mb: Optional[float]) -> bool:
    """Whether RealityUX loads BiSeNet alongside XSeg (mirrors Mask_RealityUX._small_card_parser_enabled)."""
    override = str(os.environ.get('ROOP_SMALL_CARD_REALITYUX_PARSER', 'auto')).strip().lower()
    if override in ('1', 'true', 'yes', 'on'):
        return True
    if override in ('0', 'false', 'no', 'off'):
        return False
    return total_mb is None or float(total_mb) >= 7.0 * 1024.0


def _mask_budget_mb(mask_name: str, total_mb: Optional[float] = None) -> float:
    """Estimated per-context VRAM for one mask plugin entry.

    RealityUX is a composite plugin: it loads Mask_XSeg (256x256) and, on cards
    with >= 7 GB VRAM, Mask_FaceParser / BiSeNet (512x512). Charging it as one
    256 px mask undercounted it by ~730 MiB at 2 contexts on a 12 GB card.
    """
    low = str(mask_name or '').strip().lower()
    if low in ('mask_realityux', 'realityux'):
        mb = _slot_mb('mask:xseg', 256)
        if _realityux_loads_parser(total_mb):
            mb += _slot_mb('mask:bisenet', 512)
        return mb
    if low in ('mask_faceparser', 'mask_bisenet'):
        return _slot_mb('mask:bisenet', 512)
    return _slot_mb('mask:' + str(mask_name), 256)


def estimate_budget_mb(job: JobSpec, batch_cap: int, gpen_size: Optional[int],
                       total_mb: Optional[float] = None) -> Dict[str, float]:
    """Per-component VRAM estimate in MiB, before the learned correction.

    Only the NVDEC term depends on the video's resolution: every network runs
    on a fixed-size crop or a fixed detector input, so a 4K clip costs the
    models no more than a 720p one.
    """
    parts: Dict[str, float] = {}
    swap_side = _SWAP_INPUT.get(str(job.swap_model), 256)
    # Faces in flight at the swap: the batcher coalesces crops from worker
    # threads, so a batch can never exceed threads x faces-per-frame.
    in_flight = max(1, min(int(batch_cap), int(job.threads) * max(1, int(job.faces))))
    swap_nets = 2 if str(job.swap_model) == 'realswap' else 1   # hyperswap + hififace band
    parts['swapper'] = (swap_nets * _slot_mb('swap:' + str(job.swap_model), swap_side, in_flight)
                        * max(1, int(job.swap_contexts)))
    parts['detector'] = _slot_mb('detector', job.detector_size) * max(1, int(job.detmask_contexts))
    masks = [m for m in job.mask_engines if m and m != 'None']
    parts['masks'] = sum(_mask_budget_mb(m, total_mb) for m in masks) * max(1, int(job.detmask_contexts))
    if gpen_size:
        parts['enhancer'] = _slot_mb('enhancer:gpen', gpen_size) * max(1, int(job.enhancer_contexts))
    elif str(job.enhancer) in _ENHANCER_INPUT:
        key, side = _ENHANCER_INPUT[str(job.enhancer)]
        parts['enhancer'] = _slot_mb(key, side) * max(1, int(job.enhancer_contexts))
    if str(job.restorer_2 or 'None') in _ENHANCER_INPUT:
        key, side = _ENHANCER_INPUT[str(job.restorer_2)]
        parts['restorer_2'] = _slot_mb(key, side) * max(1, int(job.enhancer_contexts))
    if job.expression:
        # LivePortrait: appearance + motion + warping (+ the eye MLP / landmarker on demand) per instance,
        # sized with session_pool's expression family at its 256 input, times the instances the render will
        # build (session_pool.expression_pool_size: ROOP_EXPR_POOL, else 2 on a >= 11.5 GB card, else 1).
        parts['expression'] = _slot_mb('expression:liveportrait', 256) * _expression_instances()
    if str(job.lipsync or '') in _LIPSYNC_INPUT:
        # One resident lip-sync model, driven from a single mouth crop per frame; not multiplied by the pool widths.
        parts['lipsync'] = _slot_mb('lipsync:' + str(job.lipsync), _LIPSYNC_INPUT[str(job.lipsync)])
    parts = {k: v * _PRIOR_SCALE for k, v in parts.items()}
    parts['process'] = _PROCESS_OVERHEAD_MB
    if job.nvdec:
        bpp = float(job.nvdec_bytes_per_px)
        if not math.isfinite(bpp) or bpp <= 0.0:
            raise ValueError(
                f"nvdec_bytes_per_px must be a finite positive number, got {job.nvdec_bytes_per_px!r}"
            )
        parts['nvdec'] = job.width * job.height * bpp * _NVDEC_SURFACES / (1024.0 ** 2)
    return parts


# ── the plan ───────────────────────────────────────────────────────────────

@dataclass
class VramPlan:
    free_mb: float
    total_mb: float
    margin_mb: float
    budget_mb: float
    headroom_mb: float
    batch_cap: int
    gpen_size: Optional[int]
    requested_batch_cap: int
    requested_gpen_size: Optional[int]
    ratio: float
    signature: str
    components: Dict[str, float] = field(default_factory=dict)
    actions: List[str] = field(default_factory=list)
    fits: bool = True
    # Pool widths this plan allows, only for the pools it LOWERED ({} = none).
    pool_caps: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def plan_job(job: JobSpec, free_mb: float, total_mb: float,
             margin_gb: float = DEFAULT_MARGIN_GB, ratio: float = 1.0) -> VramPlan:
    """Pure: the smallest step-down that leaves `margin_gb` free, if any does.

    "Leaves free" is the larger of the margin and the ceiling's own 10% of the card,
    so a small slider setting cannot plan a peak past CEILING_FRACTION."""
    free_mb = float(free_mb)
    total_mb = float(total_mb)
    if not math.isfinite(free_mb) or not math.isfinite(total_mb):
        raise ValueError(
            f"free_mb and total_mb must be finite numbers, got free_mb={free_mb!r}, total_mb={total_mb!r}"
        )
    margin_mb = max(clamp_margin_gb(margin_gb) * 1024.0,
                    total_mb - ceiling_mb(total_mb))
    ratio = max(_RATIO_BAND[0], min(_RATIO_BAND[1], float(ratio or 1.0)))
    requested_gpen = gpen_size_for(job.enhancer)
    batch = max(1, int(job.batch_cap))
    gpen = requested_gpen
    actions: List[str] = []

    current = job

    def total(b, g, j=None):
        parts = estimate_budget_mb(current if j is None else j, b, g, total_mb=total_mb)
        return sum(parts.values()) * ratio, parts

    budget, parts = total(batch, gpen)
    # Step 1: the batch. Only down the fixed ladder, and only below the request.
    while free_mb - budget < margin_mb and batch > 1:
        lower = next((s for s in BATCH_STEPS if s < batch), 1)
        actions.append(f"swap batch {batch} -> {lower}")
        batch = lower
        budget, parts = total(batch, gpen)
    # Step 2: pool widths, one context of one pool at a time, never a model or a
    # precision. Whichever pool frees the most memory goes first, so the plan
    # never has all of them at the full width while any of them still has a spare
    # context to give; a pool whose models are not in this job frees nothing and
    # is left alone.
    while free_mb - budget < margin_mb:
        best = None
        for key, field_name in _POOL_FIELDS:
            width = int(getattr(current, field_name))
            if width < 2:
                continue
            lowered = replace(current, **{field_name: width - 1})
            lowered_budget, _ = total(batch, gpen, lowered)
            if lowered_budget < budget and (best is None or lowered_budget < best[0]):
                best = (lowered_budget, key, field_name, width, lowered)
        if best is None:
            break
        _, key, field_name, width, current = best
        actions.append(f"{key} pool {width} -> {width - 1}")
        budget, parts = total(batch, gpen)
    return VramPlan(
        free_mb=round(free_mb, 1), total_mb=round(total_mb, 1),
        margin_mb=round(margin_mb, 1), budget_mb=round(budget, 1),
        headroom_mb=round(free_mb - budget, 1), batch_cap=batch, gpen_size=gpen,
        requested_batch_cap=max(1, int(job.batch_cap)),
        requested_gpen_size=requested_gpen, ratio=round(ratio, 3),
        signature=job.signature(), components={k: round(v * ratio, 1) for k, v in parts.items()},
        actions=actions, fits=(free_mb - budget) >= margin_mb,
        pool_caps={key: int(getattr(current, field_name))
                   for key, field_name in _POOL_FIELDS
                   if int(getattr(current, field_name)) < int(getattr(job, field_name))})


# ── calibration store ──────────────────────────────────────────────────────

_store_lock = threading.Lock()


def _signature_family(signature: str) -> Optional[Tuple[str, ...]]:
    """A signature with its three context counts (fields 3-5) removed, or None."""
    parts = str(signature).split('|')
    return tuple(parts[:3] + parts[6:]) if len(parts) >= 7 else None


def load_ratio(signature: str, path: str = _CALIBRATION_FILE) -> float:
    """The learned peak/estimate ratio for `signature`.

    A pool-width step-down plans a signature no render has run yet (its context
    counts differ), and a ratio of 1.0 would call the narrower plan cheaper than
    the wider one measured -- the ratio is 1.5-1.8 on the 4070 -- so the plan could
    "fit" on the strength of a prior known to be low. With no exact row the
    LARGEST ratio of the same configuration at other widths is used instead.
    """
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle) or {}
        row = data.get(signature)
        if row is not None:
            return float(row.get('ratio', 1.0))
        family = _signature_family(signature)
        if family is not None:
            kin = [float(r.get('ratio', 1.0)) for sig, r in data.items()
                   if _signature_family(sig) == family and isinstance(r, dict)]
            if kin:
                return max(kin)
        return 1.0
    except FileNotFoundError:
        return 1.0
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:load_ratio", _degrade_error, "ratio 1.0")
        return 1.0


def record_peak(signature: str, estimate_mb: float, peak_mb: float,
                path: str = _CALIBRATION_FILE) -> Optional[float]:
    """Fold one render's peak/estimate into the stored ratio (EMA)."""
    if estimate_mb <= 0 or peak_mb <= 0:
        return None
    observed = max(_RATIO_BAND[0], min(_RATIO_BAND[1], peak_mb / estimate_mb))
    with _store_lock:
        try:
            with open(path, 'r', encoding='utf-8') as handle:
                data = json.load(handle) or {}
        except FileNotFoundError:
            data = {}
        except Exception as _degrade_error:
            _swallowed("roop/vram_governor.py:record_peak", _degrade_error, "starting fresh")
            data = {}
        row = data.get(signature) or {}
        prior = row.get('ratio')
        ratio = observed if prior is None else (_EMA * observed + (1 - _EMA) * float(prior))
        data[signature] = {'ratio': round(ratio, 4), 'samples': int(row.get('samples', 0)) + 1,
                           'last_peak_mb': round(peak_mb, 1),
                           'last_estimate_mb': round(estimate_mb, 1),
                           'updated': time.strftime('%Y-%m-%dT%H:%M:%S')}
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, 'w', encoding='utf-8') as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
        os.replace(tmp, path)
    return ratio


# ── the render-time session ────────────────────────────────────────────────

class _PeakSampler:
    """Device-used peak over the render, relative to the admission baseline."""

    def __init__(self, device_id: int, baseline_used_mb: float, period: float = 0.5):
        self.device_id = device_id
        self.baseline = baseline_used_mb
        self.period = period
        self.peak_used = baseline_used_mb
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='vram-governor-peak',
                                        daemon=True)

    def _run(self):
        while not self._stop.is_set():
            sample = query_vram_mb(self.device_id)
            if sample:
                self.peak_used = max(self.peak_used, sample[1])
                warn_if_vram_critical(sample[1], sample[2], 'the render')
            self._stop.wait(self.period)

    def start(self):
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return max(0.0, self.peak_used - self.baseline)


_critical_lock = threading.Lock()
_critical_warned = False


def _say(text: str) -> None:
    """print() that cannot land in the middle of the render's progress bar.

    The 95% warning is raised from the sampler thread, i.e. while the bar is being
    redrawn on the current line; a bare print() was measured to append it to the bar.
    """
    try:
        from roop.procmgr_runtime import bar_write
        bar_write(text)
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:_say", _degrade_error, "plain print")
        print(text, flush=True)


def warn_if_vram_critical(used_mb: float, total_mb: float, where: str = '',
                          platform: Optional[str] = None) -> bool:
    """Once per process, on Windows, when device VRAM use reaches CRITICAL_FRACTION.

    Past ~95% the WDDM driver starts spilling device allocations into shared system
    memory over PCIe. The render does not fail, it crawls: Stage 0 ran 13 scenarios in
    one process, the card filled from 5.0 GB to 12.1 GB (98.8%) and the same stage fell
    from 11.6 fps to 0.3-0.6 fps at 93-95% GPU "utilisation" -- which reads as a hang.
    The driver setting below turns that into an allocation failure at the point of the
    over-commit instead. Returns True when it printed.
    """
    global _critical_warned
    if (platform or sys.platform) != 'win32' or not total_mb or total_mb <= 0:
        return False
    if used_mb < CRITICAL_FRACTION * total_mb:
        return False
    with _critical_lock:
        if _critical_warned:
            return False
        _critical_warned = True
    _say(f"[VramGovernor] WARNING: GPU memory is {100.0 * used_mb / total_mb:.0f}% used "
          f"({used_mb:.0f} of {total_mb:.0f} MiB){' at ' + where if where else ''}. Past ~95% "
          f"the Windows driver spills to shared system memory over PCIe and throughput "
          f"collapses (measured on a 12 GB card: 11.6 fps down to 0.3-0.6 fps while GPU "
          f"utilisation read 93-95%), which looks like a hang. To make an over-commit fail "
          f"fast instead: NVIDIA Control Panel > Manage 3D Settings > Program Settings > "
          f"add {sys.executable} > 'CUDA - Sysmem Fallback Policy' > "
          f"'Prefer No Sysmem Fallback'. Or free VRAM: close other GPU applications, or "
          f"lower ROOP_TRT_POOL / ROOP_DETMASK_POOL.")
    return True


def _reset_critical_warning() -> None:
    """Tests only: let the once-per-process warning fire again."""
    global _critical_warned
    with _critical_lock:
        _critical_warned = False


_active_lock = threading.Lock()
_active: Optional[Tuple[VramPlan, _PeakSampler, float]] = None


# ── runtime rungs (the part of the governor that acts DURING a render) ─────────────────────────────────────
#
# `admit()` plans once, before any session exists. `runtime_scheduler.UnifiedRuntimeScheduler` watches the
# card while frames flow and, past RUNTIME_FRACTION used, reduces in-flight frames; when that is already 1
# it has nothing left to give, so the next rung is the cross-frame swap batch (8 -> 4 -> 2 -> 1), which is
# the largest transient allocation a render still controls. The look never changes: this is the same
# "throughput only" ladder `plan_job` walks, applied live. Every action is printed as `[VRAM-GOVERNOR]`.

# Used fraction of the card at or above which the runtime governor acts, whatever the margin ratio says.
RUNTIME_FRACTION = 0.90

_batcher_lock = threading.Lock()
_batchers: "weakref.WeakSet[Any]" = weakref.WeakSet()


def register_batcher(batcher: Any) -> None:
    """Hand the live `SwapBatcher` to the runtime rungs. Held weakly: a stopped batcher just drops out."""
    with _batcher_lock:
        _batchers.add(batcher)


def clear_batchers() -> None:
    """Forget every registered batcher: a render ended (or is starting), and a stopped batcher that has
    not been collected yet must not be lowered by the next render's pressure."""
    with _batcher_lock:
        _batchers.clear()


def _live_batchers() -> List[Any]:
    with _batcher_lock:
        return [b for b in list(_batchers) if hasattr(b, 'set_max_batch')]


def runtime_step_down() -> Optional[str]:
    """Lower every live swap batcher one rung of BATCH_STEPS. The action text, or None when none can drop.

    A batch already running finishes at its size; the next one is smaller (`SwapBatcher.set_max_batch`)."""
    changed: List[Tuple[int, int]] = []
    for batcher in _live_batchers():
        current = int(batcher.max_batch)
        lower = next((s for s in BATCH_STEPS if s < current), None)
        if lower is None or lower >= current:
            continue
        changed.append((current, int(batcher.set_max_batch(lower))))
    if not changed:
        return None
    before, after = changed[0]
    return f"swap batch {before} -> {after}"


def runtime_restore() -> Optional[str]:
    """Raise every lowered swap batcher one rung back toward the size it was warmed up for."""
    changed: List[Tuple[int, int]] = []
    for batcher in _live_batchers():
        current, ceiling = int(batcher.max_batch), int(getattr(batcher, '_ceiling', batcher.max_batch))
        higher = next((s for s in reversed(BATCH_STEPS) if s > current), None)
        target = min(ceiling, higher) if higher is not None else ceiling
        if target > current:
            changed.append((current, int(batcher.set_max_batch(target))))
    if not changed:
        return None
    before, after = changed[0]
    return f"swap batch {before} -> {after}"


def announce(action: str, *, used_mb: Optional[float] = None, total_mb: Optional[float] = None,
             detail: str = '') -> str:
    """Print one `[VRAM-GOVERNOR]` line (through the progress bar's writer) and return it."""
    where = ''
    if used_mb is not None and total_mb:
        where = f" at {100.0 * used_mb / total_mb:.0f}% VRAM ({used_mb:.0f} of {total_mb:.0f} MiB)"
    line = f"[VRAM-GOVERNOR] {action}{where}" + (f" - {detail}" if detail else '')
    _say(line)
    return line


def current_plan() -> Optional[VramPlan]:
    """The plan of the render in flight, or None (preview, CPU, no render)."""
    active = _active
    return active[0] if active else None


def governed_batch_cap(requested: int) -> int:
    plan = current_plan()
    if plan is None:
        return requested
    return max(1, min(int(requested), int(plan.batch_cap)))


def governed_memory_limits(width: int = 1920, height: int = 1080) -> Any:
    """Return the active dynamic runtime memory limits computed by VramRuntimeSelector."""
    from roop.vram_ram_manager import GLOBAL_MEMORY_SELECTOR
    return GLOBAL_MEMORY_SELECTOR.select_limits(width=width, height=height)


def governed_worker_count(requested: int) -> int:
    """Clamp requested worker thread count to memory safety limits."""
    try:
        limits = governed_memory_limits()
        return max(1, min(int(requested), int(limits.worker_count)))
    except Exception as exc:
        _swallowed("roop/vram_governor.py:governed_worker_count", exc)
        return max(1, int(requested))


def governed_buffer_depth(requested: int) -> int:
    """Clamp requested per-stage queue buffer depth to memory safety limits."""
    try:
        limits = governed_memory_limits()
        return max(1, min(int(requested), int(limits.buffer_depth)))
    except Exception as exc:
        _swallowed("roop/vram_governor.py:governed_buffer_depth", exc)
        return max(1, int(requested))


def governed_face_concurrency(requested: int) -> int:
    """Clamp simultaneous in-flight face crops to avoid VRAM exhaustion."""
    try:
        limits = governed_memory_limits()
        return max(1, min(int(requested), int(limits.face_crop_concurrency)))
    except Exception as exc:
        _swallowed("roop/vram_governor.py:governed_face_concurrency", exc)
        return max(1, int(requested))


def governed_enhancer_concurrency(requested: int) -> int:
    """Clamp simultaneous enhancer context invocations."""
    try:
        limits = governed_memory_limits()
        return max(1, min(int(requested), int(limits.enhancer_concurrency)))
    except Exception as exc:
        _swallowed("roop/vram_governor.py:governed_enhancer_concurrency", exc)
        return max(1, int(requested))


def admit(job: JobSpec, margin_gb: float, device_id: int = 0) -> Optional[VramPlan]:
    """Plan the render and start the peak sampler. None when there is no GPU."""
    global _active
    clear_batchers()                  # the previous render's batcher is not this render's to lower
    reading = query_vram_mb(device_id)
    if reading is None:
        return None
    free_mb, used_mb, total_mb = reading
    ratio = load_ratio(job.signature())
    plan = plan_job(job, free_mb, total_mb, margin_gb, ratio)
    sampler = _PeakSampler(device_id, used_mb)
    with _active_lock:
        _active = (plan, sampler, used_mb)
    try:
        from roop import session_pool
        session_pool.resource_manager().set_budget_caps(plan.pool_caps)
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:admit_caps", _degrade_error,
                   "pool widths follow their own sizing rules")
    warn_if_vram_critical(used_mb, total_mb, 'render start')
    sampler.start()
    parts = ' '.join(f"{k}={v:.0f}" for k, v in plan.components.items())
    print(f"[VramGovernor] {plan.free_mb:.0f}MB free of {plan.total_mb:.0f}MB, "
          f"job estimate {plan.budget_mb:.0f}MB (x{plan.ratio} learned) [{parts}], "
          f"margin {plan.margin_mb:.0f}MB -> headroom {plan.headroom_mb:.0f}MB; "
          f"batch cap {plan.batch_cap}"
          + (f", GPEN {plan.gpen_size}" if plan.gpen_size else ''), flush=True)
    import roop.globals as _g
    workspace_mb = getattr(_g, 'trt_workspace_mb', None)
    print(f"[VRAM-GOVERNOR] {tier_label(total_mb)} card: swap batch cap {plan.batch_cap}"
          + (f", TRT workspace {workspace_mb:.0f} MB per session" if workspace_mb else '')
          + f"; runtime guard at {RUNTIME_FRACTION:.0%} used", flush=True)
    for action in plan.actions:
        print(f"[VramGovernor] step-down: {action}", flush=True)
    if plan.pool_caps:
        print(f"[VramGovernor] pool widths capped at "
              f"{', '.join(f'{k}={v}' for k, v in sorted(plan.pool_caps.items()))} "
              f"(measured {plan.free_mb:.0f}MB free of {plan.total_mb:.0f}MB; "
              f"ceiling {CEILING_FRACTION:.0%} of the card)", flush=True)
    if not plan.fits:
        print("[VramGovernor] WARNING: still short of the margin after every "
              "step-down; the render continues on the smallest plan."
              + (f" GPEN {plan.gpen_size} is kept because a smaller one changes the look: choose GPEN "
                 f"{'1024 or 512' if plan.gpen_size > 1024 else '512'} if this render is slow or runs out of memory."
                 if plan.gpen_size and plan.gpen_size > 512 else ''), flush=True)
    return plan


def finish() -> Optional[Dict[str, float]]:
    """Stop sampling, fold the measured peak into calibration, clear the plan."""
    global _active
    clear_batchers()
    if _transient:
        _say("[VramGovernor] WARNING: still loaded at the end of the render: %s" % ", ".join(sorted(_transient)))
        _transient.clear()
    with _active_lock:
        active, _active = _active, None
    try:
        from roop import session_pool
        session_pool.resource_manager().set_budget_caps(None)
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:finish_caps", _degrade_error, "caps left set")
    if not active:
        return None
    plan, sampler, _baseline = active
    peak = sampler.stop()
    raw_estimate = plan.budget_mb / max(plan.ratio, 1e-6)
    ratio = None
    try:
        # A render that allocated almost nothing died before the models loaded;
        # it says nothing about the estimate.
        if peak > 256.0:
            ratio = record_peak(plan.signature, raw_estimate, peak)
    except Exception as _degrade_error:
        _swallowed("roop/vram_governor.py:finish", _degrade_error, "calibration not saved")
    print(f"[VramGovernor] measured peak {peak:.0f}MB vs estimate {plan.budget_mb:.0f}MB"
          + (f"; learned ratio now x{ratio:.2f} for this configuration" if ratio else ''),
          flush=True)
    return {'peak_mb': round(peak, 1), 'estimate_mb': plan.budget_mb,
            'ratio': round(ratio, 4) if ratio else None}


# ── building the job from the render's own state ────────────────────────────

def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, '') or default)
    except ValueError:
        return default


def job_from_render(files, masking_engine, swap_model, facesets, total_vram_gb: float) -> JobSpec:
    """Describe a render from the arguments `batch_process_regular` received."""
    import roop.globals as g
    # The largest target in the batch decides the frame term; 1080p when none
    # can be read (an image list, a missing file).
    width, height, seen = 1920, 1080, False
    for entry in files or ():
        path = getattr(entry, 'filename', None)
        if not path:
            continue
        try:
            import cv2
            cap = cv2.VideoCapture(path)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w > 0 and h > 0 and (not seen or w * h > width * height):
                width, height, seen = w, h, True
        except Exception as _degrade_error:
            _swallowed("roop/vram_governor.py:job_from_render", _degrade_error, "assuming 1080p")
    engines = masking_engine if isinstance(masking_engine, (list, tuple)) else [masking_engine]
    small = total_vram_gb < 7.0
    # Context counts follow session_pool's tiers: an explicit ROOP_* pool wins,
    # otherwise one context under 7GB and two above. A 0 means "single context".
    swap_ctx = max(1, _int_env('ROOP_TRT_POOL', 1 if small else 2))
    detmask_ctx = max(1, _int_env('ROOP_DETMASK_POOL', 1 if small else 2))
    threads = max(1, int(getattr(g, 'execution_threads', 8) or 8))
    batch = _int_env('ROOP_BATCH_SWAP_MAX', 4 if small else 8)
    try:
        det = int(str(getattr(g, 'face_detector_size', '640')).split('x')[0])
    except ValueError:
        det = 640
    enhancer_name = str(getattr(g, 'selected_enhancer', 'None') or 'None')
    # VQFR v2 runs mixed TensorRT + CUDA EP fallback subgraphs with four outputs;
    # keep its planned context count at 1 on < 15.5 GB cards to match session_pool.
    vqfr_single = enhancer_name.lower().startswith('vqfr') and total_vram_gb < 15.5
    return JobSpec(
        width=width, height=height, faces=max(1, len(facesets or ()) or 1),
        enhancer=enhancer_name,
        swap_model=str(swap_model or 'realswap'),
        mask_engines=tuple(str(e) for e in engines if e),
        threads=threads, batch_cap=max(1, min(batch, threads)),
        swap_contexts=swap_ctx, detmask_contexts=detmask_ctx,
        enhancer_contexts=1 if (small or vqfr_single) else 2,
        nvdec=os.environ.get('ROOP_NVDEC', '1') != '0',
        detector_size=det,
        lipsync=(str(getattr(g, 'lipsync_model', 'wav2lip') or 'wav2lip').lower()
                 if getattr(g, 'lipsync_enabled', False) else ''),
        restorer_2=str(getattr(g, 'restorer_2', 'None') or 'None'),
        expression=_expression_runs(g))


def _expression_instances() -> int:
    try:
        from roop.session_pool import expression_pool_size
        return max(1, int(expression_pool_size()))
    except Exception as exc:
        _swallowed("roop/vram_governor.py:expression_instances", exc, "budgeting two instances")
        return 2


def _expression_runs(g) -> bool:
    """Whether this render will load LivePortrait (the same gate ProcessMgr and the thread planner use)."""
    try:
        from settings import expression_stage_active
        return bool(expression_stage_active(lambda k, d=None: getattr(g, k, d)))
    except Exception as exc:
        _swallowed("roop/vram_governor.py:expression_runs", exc, "expression not budgeted")
        return False
