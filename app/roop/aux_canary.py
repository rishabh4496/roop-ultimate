"""Startup canary for the small TensorRT models: XSeg, w600k_r50, 2d106det, 1k3d68. Verdicts are cached by ENGINE HASH.

WHY THIS EXISTS

roop/swap_canary.py closed one hole: a TensorRT engine that builds, warms up, reports the TensorRT provider, runs at full
speed and computes the wrong thing. predictor.verify_and_warmup cannot see it, the return code cannot, the test suite
cannot. The same hole is open for every other model that rides TensorRT, and these four are the ones whose output is read
as ground truth downstream: XSeg is the mask the compositor keeps, w600k_r50 is the embedding the identity gate compares,
and 1k3d68 / 2d106det are the landmarks `_refine_kps_from_68` writes back into `face.kps` before the swap net is aligned.

HOW IT WORKS

Two fixed synthetic inputs (the swap canary's "skin" and "noise" images, scaled the way each model's own pre-processing
scales a crop) go through the live session and through a transient CUDA FP32 session of the same ONNX (TF32 off, so the
reference is a real FP32 one). The outputs are compared with a metric chosen for what the model's consumer does with it:

    mask        mean |sigmoid_a - sigmoid_b| on the raw output and IoU at 0.5   (what the keep-mask is built from)
    embedding   cosine of the 512-d vectors                              (what the identity gate thresholds)
    landmarks   mean / max distance in 192-crop px after the same decode `Landmark.get` does

The floors are not the fidelity gates. Those are tests/trt_precision_fidelity.py's job and a good FP16 engine misses them
on a few percent of faces. These floors catch the swap-canary failure class - a wrong picture, a collapsed or non-finite
output - and sit between the worst real-face value of a GOOD mixed engine and the value of an engine answering for a
different face (docs/perf/aux_canary_calibration.md).

CACHED BY ENGINE HASH

The reference session costs a second of CUDA init and a transient arena, and the verdict only changes when the engine does.
So the verdict is stored under a key made of the ONNX digest, the build options that shape an engine, and the content hash
of every cached engine file in the session's engine cache directory whose name carries the model's ONNX graph name (ORT
names an engine `TensorrtExecutionProvider_TRTKernel_graph_<graph name>_<hash>_...`; several models share a graph name such
as `main_graph`, so the match is a superset, and a rebuild of ANY engine in it re-checks - spurious, never unsafe). A wiped
cache, a driver / TensorRT / ORT upgrade (they change the cache directory), a changed option, a different GPU or a
rebuilt engine all produce a new key; nothing is trusted across them. Verdicts live in models/runtime_profiles/
aux_canary.json (gitignored). Delete it to force a re-check. A check that could not run is NOT cached.

SCOPE: a session that is not on TensorRT is skipped (CUDA/CPU run the graph's own dtypes), which includes the 3060, where
TensorRT is not admitted. FP32 TensorRT engines ARE checked - the cache makes that free after the first start, and tactic
selection can go wrong at any precision. ROOP_AUX_CANARY=0 disables it.

ENHANCERS. The same machinery guards the face restorers (RestoreFormer++ under Restore Ultra, GPEN-512 / 256): kind "image", SSIM of
the output against a one-off FP32 reference built on the CPU where the CUDA EP cannot run the graph, floor 0.98 as in
swap_canary.py. A restorer whose engine builds, runs at full speed and emits a smeared or grey face passes every other check.

ON FAILURE `guard` rebuilds the model on a TensorRT FP32 engine and re-checks that, then on CUDA/CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roop.degrade import swallowed as _swallowed
from roop.env import env_bool
from roop.swap_canary import CanaryResult, _image, non_trt_providers, trt_fp16_active

CANARY_ENV = "ROOP_AUX_CANARY"
CANARY_DEFAULT = True
#: Bump when the canary's INPUTS or DECODERS change (floors are already part of every verdict's key).
VERSION = 1
STORE_NAME = "aux_canary.json"

_CASES = (("skin", 0), ("noise", 0))


@dataclass(frozen=True)
class Spec:
    kind: str                       # 'mask' | 'embedding' | 'landmarks' | 'image' | 'labels' | 'detector'
    floors: Tuple[Tuple[str, float], ...]       # (metric, bound); 'cosine' and 'iou' are lower bounds, the rest upper
    points: int = 0                 # landmarks: how many trailing points the decoder keeps
    dim: int = 0                    # landmarks: values per point in the raw output (2 or 3)
    in_lo: float = 0.0              # image: the model's input range ...
    in_hi: float = 1.0              # ... (restorers take [-1, 1])
    ref_cpu: bool = False           # build the reference on the CPU EP: the CUDA EP cannot run this graph (RF++)
    cases: Tuple[Tuple[str, int], ...] = ()     # canary inputs; () = the two defaults below
    aux_inputs: Tuple[float, ...] = ()          # values of the model's extra scalar inputs 1..n (CodeFormer's fidelity `w`)
    ref_extended: bool = False                  # build the reference at ORT_ENABLE_EXTENDED (the fp16 CodeFormer export trips a fusion at ALL)
    # 'labels' / 'detector' (2026-12-06): the model's own input scaling, x = (pixel_0_255 - mean) / std per channel, and the
    # side used for a dynamic spatial axis (a detector's 640). Not part of a verdict key unless set, so older keys stay valid.
    mean: Tuple[float, ...] = ()
    std: Tuple[float, ...] = ()
    size: int = 0


#: Floors calibrated 2026-10-10 on 500 real faces plus a wrong-face control: docs/perf/aux_canary_calibration.md.
SPECS: Dict[str, Spec] = {
    # 'cosine' on every spec is the cosine similarity of the flattened raw output against the FP32 reference (Stage 2, 2026-10-18).
    # xseg / 2d106det / 1k3d68 run FP32 (PRECISION_OVERRIDES), where a healthy engine scores >= 0.9999, so 0.998 is a tripwire for a
    # mixed/FP16 engine that has slipped back in (xseg mixed has IoU min 0.81); it sits beside the calibrated IoU / pixel floors.
    "xseg": Spec("mask", (("soft_mean_abs", 0.08), ("iou", 0.60), ("cosine", 0.998))),
    "w600k_r50": Spec("embedding", (("cosine", 0.99),)),
    "2d106det": Spec("landmarks", (("mean_px", 1.5), ("max_px", 5.0), ("cosine", 0.998)), points=106, dim=2),
    "1k3d68": Spec("landmarks", (("mean_px", 4.0), ("max_px", 12.0), ("cosine", 0.998)), points=68, dim=3),
    # A face restorer (single NCHW image in, image out, both in [-1, 1]): SSIM of the output against a one-off FP32 reference
    # (swap_canary.py's metric; its swapper floor is 0.98 with good >= 0.9958 and corrupt <= 0.8653). Here the floor is 0.96:
    # noisier inputs amplify FP16 noise (good engine 0.9863 at noise 0.15, 0.994 at 0.08), and the failures to catch sit far lower.
    # The default canary images are NOT usable here: RestoreFormer++ answers them with a near-flat picture, so a grey output
    # scores 0.97 and a smeared one 0.9998 against it. Skin plus gaussian noise gives an output with real structure: grey 0.004,
    # smeared (sigma 5) 0.91, a good engine >= 0.994 (docs/perf/aux_canary_enhancer_calibration.md).
    #
    # DELIBERATELY NOT COVERED: GPEN-256 / GPEN-512. Their shipped TensorRT mixed engines sit at SSIM 0.84 / 0.85 mean (min 0.79 /
    # 0.80) from FP32 on real faces while CPU, CUDA and TensorRT FP32 agree to 0.99998 - FP16 is the look the 4070 is tuned for
    # (the 3060 runs them FP32 and is tuned separately), so a 0.98 floor would "fail" every good engine and rebuild it FP32.
    # cosine >= 0.995 (Stage 2): measured 2026-10-18 on the 4070, mixed engine vs CPU FP32, 2 canary inputs + 6 real faces: cosine
    # min 0.99972 / mean 0.99994 (the FP32 TensorRT engine: 0.999999). A weak metric on its own - a grey output scores 0 but a blurred
    # one 0.99+ - which is why SSIM stays the discriminating floor and this is the second, brief-mandated one.
    "restoreformer_plus_plus": Spec("image", (("ssim", 0.96), ("cosine", 0.995)), in_lo=-1.0, in_hi=1.0, ref_cpu=True,
                                    cases=(("skin+n0.04", 1), ("skin+n0.08", 2))),
    # UltraMax = codeformer.fp16.onnx (also Enhance_CodeFormer's fp16 tier): x is fp16 NCHW in [-1, 1], `w` the fidelity scalar
    # (float64, what Run() binds; 0.5 is the shipped default). Reference = the same graph on the CPU EP at ORT_ENABLE_EXTENDED
    # (ALL trips SimplifiedLayerNormFusion on the CPU; the CUDA EP's HEURISTIC conv algo cannot run it at all - cudnn_algo.py).
    # Floor 0.96, measured 2026-10-13 on the 4070 (docs/perf/aux_canary_enhancer_calibration.json): the shipped TensorRT mixed
    # engine vs that reference scores min 0.9798 / mean 0.9938 on 32 real crops and 0.9847 / 0.9880 on the two canary inputs;
    # on THOSE inputs a smeared output (sigma 5) scores 0.918, another case's output 0.910, a grey output 0.005 (0.089 worst on
    # real crops), non-finite fails outright. The synthetic side leaves 0.025 below the good engine and 0.042 above smear.
    # cosine >= 0.995 (Stage 2): measured 2026-10-18, shipped TensorRT engine vs CPU FP32 on the same 8 inputs: min 0.99963 / mean 0.99986.
    "codeformer.fp16": Spec("image", (("ssim", 0.96), ("cosine", 0.995)), in_lo=-1.0, in_hi=1.0, ref_cpu=True, ref_extended=True,
                            aux_inputs=(0.5,), cases=(("skin+n0.04", 1), ("skin+n0.08", 2))),
    # GPEN (GPEN Realistic's 512 and 256 files). The brief asked for cosine >= 0.995 with an FP32 fallback below it. NOT applicable:
    # measured 2026-10-18 on the 4070, the shipped TensorRT mixed engine vs CPU FP32 on 2 canary inputs + 6 real faces scores cosine
    # min 0.9939 / mean 0.9964 (512) and min 0.9922 / mean 0.9955 (256), i.e. a HEALTHY engine fails 0.995 on 3/8 and 6/8 inputs and the
    # guard would rebuild the look the 4070 is tuned for as FP32 (same finding as the 2026-10-10 SSIM study: 0.85-0.89 mean).
    # So this floor is a COLLAPSE detector, not a drift detector: 0.97 sits 0.022 under the worst healthy engine and clear above
    # the wrong-picture controls (output for another face <= 0.84, shifted 24 px <= 0.92, grey 0.0, NaN fails outright). It does NOT see a
    # blur: a sigma-5 smear scores 0.991-0.995 against FP32, indistinguishable from healthy.
    # VQFR v2 at the fidelity Run() feeds. The guard is not optional here: on the RTX 4070 the TensorRT FP32 engine returns a
    # wrong, finite, high-contrast picture (SSIM <= 0.06 on real faces) that `looks_collapsed` cannot see; mixed is 0.986 to 1.
    "vqfrv2": Spec("image", (("ssim", 0.96), ("cosine", 0.995)), in_lo=-1.0, in_hi=1.0, ref_cpu=True, aux_inputs=(1.0,),
                   cases=(("skin+n0.04", 1), ("skin+n0.08", 2))),
    "gpen-bfr-512": Spec("image", (("cosine", 0.97),), in_lo=-1.0, in_hi=1.0, ref_cpu=True,
                         cases=(("skin+n0.04", 1), ("skin+n0.08", 2))),
    "gpen_bfr_256": Spec("image", (("cosine", 0.97),), in_lo=-1.0, in_hi=1.0, ref_cpu=True,
                         cases=(("skin+n0.04", 1), ("skin+n0.08", 2))),
    # ── 2026-12-06: the models that ran TensorRT mixed with no per-GPU check ──────────────────────────────────────────
    # Calibrated on the RTX 4070 (tools/calibrate_aux_canary_2026_12_06.py, docs/perf/trt_precision_2026-12-06/): the app's
    # mixed engine and its FP32 engine vs the reference on these canary inputs, and two broken-output controls - the output
    # for the OTHER input (a wrong picture) and all zeros (collapse). Worst healthy mixed / best control / floor:
    #   xseg_3:        iou 0.913 / 0.514 / 0.80;  cosine 0.994 / 0.804 / 0.98;  soft_mean_abs 0.032 / 0.159 / 0.08
    #   face_occluder: iou 0.990 / 0.337 / 0.90;  cosine 0.9999 / 0.700 / 0.99; soft_mean_abs 0.004 / 0.219 / 0.05
    #   resnet18 (face parser, 19-class logits): cosine 1.0000 / 0.902 / 0.99. Its argmax agreement does NOT separate on
    #     these inputs (healthy 0.9999, wrong picture 0.9985: one class covers the synthetic face), so 'agree' 0.98 only
    #     catches a gross label flip and cosine is the discriminating floor.
    #   codeformerv0.1 (CodeFormer, its float32-w copy, w = 0.5): ssim 0.979 / 0.910 / 0.96; cosine 0.9995 / 0.997 / 0.995
    #     (the same floors as codeformer.fp16; SSIM separates, cosine is the brief's second floor).
    #   det_10g, retinaface_10g, retinaface_r50 (every output: scores, boxes, keypoints): cosine 0.9991 / 0.618 / 0.99;
    #     max_rel (worst |error| / the output's range) 0.056 / 0.538 / 0.2
    #   yoloface_8n: cosine 1.0000 / 0.9931 / 0.999 (box columns dominate its one output, so a wrong picture still scores
    #     0.993); max_rel 0.007 / 0.531 / 0.2.
    # On real faces and frames (bench_trt_precision_matrix.py) the same mixed engines kept every face, boxes within 2 px.
    # The check runs on synthetic inputs: it catches a collapsed or diverging engine, not a 1-px drift.
    "xseg_3": Spec("mask", (("soft_mean_abs", 0.08), ("iou", 0.80), ("cosine", 0.98))),
    "face_occluder": Spec("mask", (("soft_mean_abs", 0.05), ("iou", 0.90), ("cosine", 0.99))),
    "resnet18": Spec("labels", (("agree", 0.98), ("cosine", 0.99)),
                     mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375)),
    "codeformerv0.1": Spec("image", (("ssim", 0.96), ("cosine", 0.995)), in_lo=-1.0, in_hi=1.0, ref_cpu=True,
                           aux_inputs=(0.5,), cases=(("skin+n0.04", 1), ("skin+n0.08", 2))),
    "det_10g": Spec("detector", (("cosine", 0.99), ("max_rel", 0.2)), mean=(127.5,) * 3, std=(128.0,) * 3, size=640),
    "retinaface_10g": Spec("detector", (("cosine", 0.99), ("max_rel", 0.2)), mean=(127.5,) * 3, std=(128.0,) * 3, size=640),
    "retinaface_r50": Spec("detector", (("cosine", 0.99), ("max_rel", 0.2)), mean=(104.0, 117.0, 123.0), std=(1.0,) * 3,
                           size=640),
    "yoloface_8n": Spec("detector", (("cosine", 0.999), ("max_rel", 0.2)), mean=(0.0,) * 3, std=(255.0,) * 3, size=640),
}
_LOWER_BOUNDS = frozenset(("cosine", "iou", "ssim", "agree"))


def enabled() -> bool:
    return env_bool(CANARY_ENV, CANARY_DEFAULT)


def stem_of(model_file: Optional[str]) -> str:
    return os.path.splitext(os.path.basename(str(model_file or "")))[0].lower()


# ── inputs and metrics ──────────────────────────────────────────────────────────────────────────────────────────────
def _cases(stem: str) -> Tuple[Tuple[str, int], ...]:
    return SPECS[stem].cases or _CASES


def _synth(kind: str, seed: int, h: int, w: int) -> np.ndarray:
    """A canary image: swap_canary's, or 'skin+nA' = the skin image with gaussian noise of amplitude A (CHW float32 in [0, 1])."""
    if kind.startswith("skin+n"):
        base = _image("skin", seed, h, w)
        noise = np.random.RandomState(100 + seed).randn(*base.shape).astype(np.float32) * float(kind[len("skin+n"):])
        return np.ascontiguousarray(np.clip(base + noise, 0.0, 1.0), dtype=np.float32)
    return _image(kind, seed, h, w)


_ONNX_DTYPES = {"tensor(float16)": np.float16, "tensor(float)": np.float32, "tensor(double)": np.float64}


def _input_dtype(meta) -> type:
    """The numpy dtype an input declares (CodeFormer's fp16 graph takes fp16 pixels and a float64 `w`); float32 if unstated."""
    return _ONNX_DTYPES.get(str(getattr(meta, "type", "tensor(float)")), np.float32)


def _shape_hw(session, default: int = 0) -> Tuple[int, int]:
    shape = session.get_inputs()[0].shape
    dims = [d if isinstance(d, int) and d > 0 else None for d in shape]
    if len(dims) == 4 and dims[3] == 3:             # NHWC (XSeg)
        return dims[1] or default or 256, dims[2] or default or 256
    return dims[2] or default or 192, dims[3] or default or 192


def build_feeds(stem: str, session) -> Optional[List[Dict[str, np.ndarray]]]:
    """The canary feeds for *session*, scaled the way the model's own pre-processing scales a crop."""
    spec = SPECS.get(stem)
    inputs = session.get_inputs() if spec is not None else []
    if spec is None or len(inputs) != 1 + len(spec.aux_inputs):
        return None
    name = inputs[0].name
    h, w = _shape_hw(session, spec.size)
    feeds = []
    for kind, seed in _cases(stem):
        chw = _synth(kind, seed, h, w)                          # CHW float32 in [0, 1]
        if spec.kind == "mask":                                 # Mask_XSeg.Run: NHWC, /255
            x = np.transpose(chw, (1, 2, 0))[None]
        elif spec.kind == "image":                              # a restorer: NCHW in [in_lo, in_hi]
            x = (chw * (spec.in_hi - spec.in_lo) + spec.in_lo)[None]
        elif spec.kind in ("labels", "detector"):               # NCHW, (pixel - mean) / std per channel
            mean = np.asarray(spec.mean or (0.0, 0.0, 0.0), np.float32).reshape(3, 1, 1)
            std = np.asarray(spec.std or (1.0, 1.0, 1.0), np.float32).reshape(3, 1, 1)
            x = ((chw * 255.0 - mean) / std)[None]
        elif spec.kind == "embedding":                          # ArcFaceONNX: (x - 127.5) / 127.5, NCHW
            x = ((chw * 255.0 - 127.5) / 127.5)[None]
        else:                                                   # Landmark: mean 0, std 1 on 0..255, NCHW
            x = (chw * 255.0)[None]
        feed = {name: np.ascontiguousarray(x, dtype=_input_dtype(inputs[0]))}
        for meta, value in zip(inputs[1:], spec.aux_inputs):    # shape (1,), the dtype the graph declares: what Run() binds
            feed[meta.name] = np.array(value if meta.name == "fidelity_ratio" else [value], dtype=_input_dtype(meta))    # VQFR: ()
        feeds.append(feed)
    return feeds


def _decode_points(spec: Spec, raw: np.ndarray, crop: int) -> np.ndarray:
    """Landmark.get's decode, stopping before the inverse affine: crop-space xy of the kept points."""
    pred = np.asarray(raw, np.float64).reshape(-1)
    pred = pred.reshape(-1, spec.dim)[-spec.points:, :2]
    return (pred + 1.0) * (crop // 2)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    x, y = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def _compare_detector(spec: Spec, candidate, reference) -> Dict[str, float]:
    """Every output of a detector (scores, boxes, keypoints per stride): the worst cosine, and the worst error relative to
    each reference output's own range. Non-finite or mis-shaped output fails every floor."""
    cands, refs = list(candidate), list(reference)
    bad = {k: (-1.0 if k in _LOWER_BOUNDS else float("inf")) for k, _ in spec.floors}
    if len(cands) != len(refs):
        return dict(bad, nan_inf_free=0.0)
    worst_cos, worst_rel = 1.0, 0.0
    for a, b in zip(cands, refs):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            return dict(bad, nan_inf_free=0.0)
        worst_cos = min(worst_cos, _cosine(a, b))
        span = float(np.ptp(b)) or 1.0
        worst_rel = max(worst_rel, float(np.abs(a - b).max()) / span)
    return {"cosine": worst_cos, "max_rel": worst_rel, "nan_inf_free": 1.0}


def compare(stem: str, candidate, reference, crop: int = 192) -> Dict[str, float]:
    """The metrics SPECS[stem].floors read. Non-finite candidate output scores as failing on every metric.

    A 'detector' spec takes the LISTS of every output; every other kind takes the first output."""
    spec = SPECS[stem]
    if spec.kind == "detector":
        return _compare_detector(spec, candidate, reference)
    a = np.asarray(candidate, np.float64)
    b = np.asarray(reference, np.float64)
    bad = float("inf")
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        res = {k: (-1.0 if k in _LOWER_BOUNDS else bad) for k, _ in spec.floors}
        res["nan_inf_free"] = 0.0
        return res

    diff = a - b
    mse = float(np.mean(diff ** 2))
    ptp = float(np.ptp(b))
    dr = ptp if ptp > 0 else 1.0
    psnr = float("inf") if mse <= 1e-15 else float(10.0 * np.log10((dr ** 2) / mse))
    cos_val = _cosine(a, b)

    if spec.kind == "image":
        from roop.swap_canary import _compare
        return {
            "ssim": float(_compare(a.astype(np.float32), b.astype(np.float32))),
            "cosine": cos_val,
            "psnr": round(float(psnr), 2),
            "nan_inf_free": 1.0,
        }
    if spec.kind == "mask":
        ma, mb = a > 0.5, b > 0.5
        union = np.logical_or(ma, mb).sum()
        return {
            "soft_mean_abs": float(np.abs(a - b).mean()),
            "iou": 1.0 if union == 0 else float(np.logical_and(ma, mb).sum() / union),
            "cosine": cos_val,
            "psnr": round(float(psnr), 2),
            "nan_inf_free": 1.0,
        }
    if spec.kind == "labels":                               # (1, C, H, W) class logits: per-pixel argmax agreement
        return {
            "agree": float((a.argmax(1) == b.argmax(1)).mean()),
            "cosine": cos_val,
            "psnr": round(float(psnr), 2),
            "nan_inf_free": 1.0,
        }
    if spec.kind == "embedding":
        return {
            "cosine": cos_val,
            "psnr": round(float(psnr), 2),
            "nan_inf_free": 1.0,
        }
    d = np.linalg.norm(_decode_points(spec, a, crop) - _decode_points(spec, b, crop), axis=1)
    return {
        "mean_px": float(d.mean()),
        "max_px": float(d.max()),
        "cosine": cos_val,
        "psnr": round(float(psnr), 2),
        "nan_inf_free": 1.0,
    }


def verify_strict_canary_assertions(
    metrics: Dict[str, float], psnr_min: float = 48.0, cosine_min: float = 0.9995
) -> bool:
    """Strict verification asserting no NaN/Inf, PSNR > 48 dB, and Cosine > 0.9995."""
    if metrics.get("nan_inf_free", 1.0) < 1.0:
        return False
    cosine = metrics.get("cosine")
    if cosine is not None and cosine < cosine_min:
        return False
    psnr = metrics.get("psnr")
    if psnr is not None and not np.isinf(psnr) and psnr < psnr_min:
        return False
    return True


def judge(stem: str, metrics: Dict[str, float]) -> bool:
    for metric, bound in SPECS[stem].floors:
        v = metrics.get(metric)
        if v is None or not np.isfinite(v):
            return False
        if (v < bound) if metric in _LOWER_BOUNDS else (v > bound):
            return False
    return True


# ── identity: engine hash + verdict store ───────────────────────────────────────────────────────────────────────────
_LOCK = threading.RLock()
_MEMO: Dict[str, Any] = {}              # in-process: file stamp -> hash, verdict key -> CanaryResult
_ENGINE_PREFIX = "TensorrtExecutionProvider_TRTKernel_graph_"


def _store_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "runtime_profiles", STORE_NAME)


def _load_store() -> dict:
    try:
        with open(_store_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict) and data.get("version") == VERSION:
            return data
    except (OSError, ValueError):
        pass
    return {"version": VERSION, "verdicts": {}, "hashes": {}}


def _save_store(data: dict) -> None:
    path = _store_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError as exc:                                  # an unwritable store costs a re-check, never a failure
        _swallowed("roop/aux_canary.py:_save_store", exc, "verdict not persisted")


def _file_hash(path: str, store: dict) -> str:
    """blake2b of a file's content, memoised on (path, size, mtime) so each engine is read once per change."""
    st = os.stat(path)
    stamp = "%s|%d|%d" % (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    hit = _MEMO.get(stamp) or store["hashes"].get(stamp)
    if hit:
        _MEMO[stamp] = hit
        return hit
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    store["hashes"][stamp] = _MEMO[stamp] = h.hexdigest()
    return _MEMO[stamp]


def engine_hashes(cache_dir: Optional[str], graph_name: str, store: Optional[dict] = None,
                  cache_prefix: Optional[str] = None) -> List[str]:
    """Content hashes of the cached engines that could be this session's. [] when there is no engine cache.

    ``cache_prefix`` is the session's ``trt_engine_cache_prefix``: ORT then names the engine ``<prefix>_<hash>_...``
    instead of ``TensorrtExecutionProvider_TRTKernel_graph_<graph>_...`` (strict_session sets one from the model's
    content for every model handed over as bytes)."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return []
    store = store if store is not None else _load_store()
    prefix = (str(cache_prefix) + "_") if cache_prefix else (_ENGINE_PREFIX + graph_name + "_")
    out = []
    for name in sorted(os.listdir(cache_dir)):
        if name.startswith(prefix) and name.endswith(".engine"):
            out.append(_file_hash(os.path.join(cache_dir, name), store))
    return out


def _trt_options(session) -> dict:
    return (session.get_provider_options() or {}).get("TensorrtExecutionProvider") or {}


_KEY_OPTIONS = ("trt_fp16_enable", "trt_layer_norm_fp32_fallback", "trt_build_heuristics_enable",
                "trt_builder_optimization_level", "trt_max_workspace_size", "trt_profile_min_shapes",
                "trt_profile_opt_shapes", "trt_profile_max_shapes", "trt_bf16_enable")


def runtime_stamp() -> dict:
    """The TensorRT version and GPU compute capability this process builds and runs engines with.

    Both are already baked into an engine file's bytes, so the engine hash covers them; they are named in the verdict identity
    anyway so that a stale cache path reused across a TensorRT upgrade or a different GPU can never inherit a verdict, and so the
    stored record says what it was measured on.
    """
    stamp = _MEMO.get("runtime_stamp")
    if stamp is None:
        trt = "unknown"
        try:
            import importlib.metadata as md
            for dist in ("tensorrt", "tensorrt_cu12", "tensorrt-cu12", "tensorrt_libs", "tensorrt-cu12-libs"):
                try:
                    trt = md.version(dist)
                    break
                except md.PackageNotFoundError:
                    continue
        except Exception as exc:
            _swallowed("roop/aux_canary.py:runtime_stamp", exc, "TensorRT version unknown")
        sm = "unknown"
        try:
            import sys
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                sm = "sm%d%d" % torch.cuda.get_device_capability(0)
        except Exception as exc:
            _swallowed("roop/aux_canary.py:runtime_stamp", exc, "compute capability unknown")
        stamp = _MEMO["runtime_stamp"] = {"trt": trt, "sm": sm}
    return dict(stamp)


def verdict_key(stem: str, session, model_file: str, store: dict) -> Optional[Tuple[str, dict]]:
    """(key, identity) for this live engine, or None when it cannot be identified (no engine cache to hash)."""
    native = getattr(session, "engine_path", None)
    if native:          # a natively built engine (trt_native_runner.NativeSession): one file, hashed whole
        opts, cache_dir = {"native": "1"}, "native"
        engines = [_file_hash(native, store)]
    else:
        opts = _trt_options(session)
        cache_dir = opts.get("trt_engine_cache_path")
        try:
            graph = session.get_modelmeta().graph_name
        except Exception as exc:
            _swallowed("roop/aux_canary.py:verdict_key", exc, "no engine identity; verdict not cached")
            return None
        engines = engine_hashes(cache_dir, graph, store, opts.get("trt_engine_cache_prefix"))
        if not engines:
            return None
    from roop.precision_policy import _model_digest
    try:
        from core.trt_precision_surgeon import surgeon_version_salt
        surgeon_salt = surgeon_version_salt()
    except (ImportError, AttributeError, ModuleNotFoundError):
        try:
            from app.core.trt_precision_surgeon import surgeon_version_salt
            surgeon_salt = surgeon_version_salt()
        except (ImportError, AttributeError, ModuleNotFoundError):
            surgeon_salt = "v1"

    spec = SPECS[stem]          # the floors are part of the identity: edit one and every verdict made under the old one is a miss
    identity = {"v": VERSION, "stem": stem, "spec": [spec.kind, [list(f) for f in spec.floors], spec.points, spec.dim,
                                                       spec.in_lo, spec.in_hi, [list(c) for c in spec.cases]],
                "model": _model_digest(model_file),
                "surgeon_salt": surgeon_salt,
                **({"aux": [list(spec.aux_inputs), spec.ref_extended]} if spec.aux_inputs or spec.ref_extended else {}),
                **({"scale": [list(spec.mean), list(spec.std), spec.size, spec.ref_cpu]}
                   if spec.mean or spec.std or spec.size else {}),
                "engines": engines, "cache": os.path.basename(str(cache_dir)),
                "runtime": runtime_stamp(),
                "options": {k: str(opts.get(k)) for k in _KEY_OPTIONS}}
    raw = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:32], identity


# ── the check ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _reference_session(model_file: str, cpu: bool = False, extended: bool = False):
    from roop.model_integrity import require_admitted_model_file
    model_file = require_admitted_model_file(model_file)
    import onnxruntime
    from roop.utilities import get_onnx_session_options
    if cpu:         # the CUDA EP cannot create this graph's session (it silently lands on the CPU anyway): go there directly
        level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED if extended else None
        return onnxruntime.InferenceSession(model_file, get_onnx_session_options(optimization_level=level),
                                            providers=["CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        return None
    device = 0
    try:
        import roop.globals
        device = int(getattr(roop.globals, "cuda_device_id", 0) or 0)
    except Exception as exc:
        _swallowed("roop/aux_canary.py:_reference_session", exc, "reference on device 0")
    return onnxruntime.InferenceSession(
        model_file, get_onnx_session_options(),
        providers=[("CUDAExecutionProvider", {"use_tf32": "0", "device_id": str(device)}), "CPUExecutionProvider"])


def _make_reference(stem: str, model_file: str):
    spec = SPECS[stem]
    if spec.ref_extended:       # the keyword only when set, so a patched two-argument `_reference_session` keeps working
        return _reference_session(model_file, spec.ref_cpu, extended=True)
    return _reference_session(model_file, spec.ref_cpu)


def _first_output(session):
    """Only the model's real output: RestoreFormer++'s shipped graph has 14 leftover export outputs production never reads.
    VQFR v2 is the one export whose picture is not first."""
    try:
        names = [o.name for o in session.get_outputs()]
        return ["main_dec" if "main_dec" in names else names[0]]
    except Exception as exc:    # a session without a usable output list is fetched whole
        _swallowed("roop/aux_canary.py:_first_output", exc, "fetching every output")
        return None


def on_tensorrt(session) -> bool:
    try:
        return bool(session.get_providers()) and session.get_providers()[0] in (
            "TensorrtExecutionProvider", "TensorrtNativeEngine")
    except Exception as exc:
        _swallowed("roop/aux_canary.py:on_tensorrt", exc, "treated as not on TensorRT")
        return False


def check_session(stem: str, session, model_file: str,
                  reference_factory: Optional[Callable[[], Any]] = None) -> CanaryResult:
    """Verdict for the live *session*: cached by engine hash, otherwise computed against a transient FP32 reference.

    Never raises. A check that cannot run is returned as skipped (passed=None) and is not cached.
    Announced on the pipeline status channel (STAGE_RUNNING_CANARY) while it runs: a first-time
    check builds a reference engine and can take minutes with no frame counter to show for it.
    """
    from roop import pipeline_status
    from roop.trt_build_guard import around_trt_build
    from roop.trt_health import measure_primary
    with pipeline_status.stage(pipeline_status.STAGE_RUNNING_CANARY, model=stem,
                               precision=pipeline_status.session_precision(session)), \
            around_trt_build("canary:" + stem), measure_primary():
        return _check_session(stem, session, model_file, reference_factory)


def _check_session(stem: str, session, model_file: str,
                   reference_factory: Optional[Callable[[], Any]] = None) -> CanaryResult:
    tag = "aux:%s" % stem
    if not enabled():
        return CanaryResult(tag, None, "disabled by %s=0" % CANARY_ENV)
    if stem not in SPECS:
        return CanaryResult(tag, None, "no canary spec for %s" % stem)
    if not on_tensorrt(session):
        return CanaryResult(tag, None, "session is not on TensorRT; nothing can drift")
    started = time.perf_counter()
    try:
        with _LOCK:
            store = _load_store()
            ident = verdict_key(stem, session, model_file, store)
            if ident is None and _trt_options(session).get("trt_engine_cache_path"):
                # Cold start: ORT builds the engine on the first inference, so there is nothing to hash yet. Run one
                # canary feed to build it, then identify it - otherwise the first start would never be cached.
                warm = build_feeds(stem, session)
                if warm is not None:
                    session.run(_first_output(session), warm[0])
                    ident = verdict_key(stem, session, model_file, store)
            key = ident[0] if ident else None
            if key is not None:
                hit = _MEMO.get("verdict:" + key)
                if hit is not None:
                    reason = hit.reason if "cached" in hit.reason else hit.reason + " [cached in memory]"
                    return CanaryResult(tag, hit.passed, reason, hit.min_ssim, dict(hit.per_case or {}), 0.0)
                rec = store["verdicts"].get(key)
                if rec is not None:
                    res = CanaryResult(tag, rec["passed"], rec["reason"] + " [cached by engine hash]", rec.get("min_ssim"),
                                       dict(rec.get("metrics") or {}), 0.0)
                    _MEMO["verdict:" + key] = res
                    return res
            feeds = build_feeds(stem, session)
            if feeds is None:
                return CanaryResult(tag, None, "inputs are not the single image this canary understands")
            crop = _shape_hw(session, SPECS[stem].size)[0]
            every = SPECS[stem].kind == "detector"
            ref = (reference_factory or (lambda: _make_reference(stem, model_file)))()
            if ref is None:
                return CanaryResult(tag, None, "no CUDA reference available")
            try:
                per_case: Dict[str, float] = {}
                ok = True
                worst: Dict[str, float] = {}
                for (kind, seed), feed in zip(_cases(stem), feeds):
                    if every:
                        got = session.run(None, feed)
                        want = ref.run(None, feed)
                    else:
                        got = session.run(_first_output(session), feed)[0]
                        want = ref.run(_first_output(ref), feed)[0]
                    m = compare(stem, got, want, crop)
                    ok = ok and judge(stem, m)
                    for metric, v in m.items():
                        per_case["%s%d:%s" % (kind, seed, metric)] = round(float(v), 6)
                        w = worst.get(metric)
                        worst[metric] = v if w is None else (min(w, v) if metric in _LOWER_BOUNDS else max(w, v))
            finally:
                del ref
            floors = ", ".join("%s %s %g" % (k, ">=" if k in _LOWER_BOUNDS else "<=", b) for k, b in SPECS[stem].floors)
            reason = ("engine output matches the FP32 reference (%s)" % floors if ok else
                      "engine output diverges from the FP32 reference (floors: %s; worst %s)" % (
                          floors, {k: round(v, 5) for k, v in worst.items()}))
            res = CanaryResult(tag, ok, reason, None, per_case, time.perf_counter() - started)
            if key is not None:
                _MEMO["verdict:" + key] = res
                store["verdicts"][key] = {"passed": ok, "reason": reason, "metrics": per_case, "stem": stem,
                                          "engines": ident[1]["engines"], "when": time.strftime("%Y-%m-%d %H:%M:%S")}
                _save_store(store)
            return res
    except Exception as exc:
        _swallowed("roop/aux_canary.py:check_session", exc, "canary skipped")
        return CanaryResult(tag, None, "canary could not run (%s: %s)" % (type(exc).__name__, exc),
                            seconds=time.perf_counter() - started)


# ── "already passed": answer from the store without building a session ─────────────────────────────────────────────
def _trt_chain_options(providers: Sequence[Any]) -> Optional[dict]:
    for p in providers or ():
        if isinstance(p, (tuple, list)) and len(p) == 2 and str(p[0]) == "TensorrtExecutionProvider":
            return {str(k): str(v) for k, v in dict(p[1] or {}).items()}
        if str(p) == "TensorrtExecutionProvider":
            return {}
    return None


def _chain_alias(stem: str, model_file: str, providers: Sequence[Any], store: dict) -> Optional[str]:
    """A key for (model, the chain it is built with, the engine files now on disk), or None when it cannot be formed
    (no TensorRT in the chain, no engine cache, or this model's graph name not yet learnt from a real session)."""
    opts = _trt_chain_options(providers)
    if opts is None or not opts.get("trt_engine_cache_path"):
        return None
    from roop.precision_policy import _model_digest
    digest = _model_digest(model_file)
    graph = store.get("graphs", {}).get(digest)
    if not graph:
        return None
    engines = engine_hashes(opts["trt_engine_cache_path"], graph, store, opts.get("trt_engine_cache_prefix"))
    if not engines:
        return None
    spec = SPECS[stem]
    ident = {"v": VERSION, "stem": stem, "model": digest, "graph": graph, "engines": engines, "chain": opts,
             "spec": repr(spec), "runtime": runtime_stamp()}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:32]


def _remember_pass(stem: str, session, model_file: str, providers: Sequence[Any]) -> None:
    """After a passing check of *session* built on *providers*: remember that this chain + these engine files passed, so a
    later start can skip building a session only to re-check it (cached_pass)."""
    try:
        with _LOCK:
            store = _load_store()
            graph = session.get_modelmeta().graph_name
            from roop.precision_policy import _model_digest
            digest = _model_digest(model_file)
            changed = store.setdefault("graphs", {}).get(digest) != graph
            store["graphs"][digest] = graph
            alias = _chain_alias(stem, model_file, providers, store)
            if alias is not None and alias not in store.setdefault("passed_chains", {}):
                store["passed_chains"][alias] = time.strftime("%Y-%m-%d %H:%M:%S")
                changed = True
            if changed:
                _save_store(store)
    except Exception as exc:
        _swallowed("roop/aux_canary.py:_remember_pass", exc, "the next start re-checks with a session")


def cached_pass(stem: str, model_file: str, providers: Sequence[Any]) -> bool:
    """True only when this exact chain, model and set of engine files already passed the check on this machine. Anything
    else (never checked, a failed verdict, a rebuilt engine, a changed option, TensorRT or GPU) is False: build and check."""
    if not enabled() or stem not in SPECS:
        return False
    try:
        with _LOCK:
            store = _load_store()
            alias = _chain_alias(stem, model_file, providers, store)
            return alias is not None and alias in store.get("passed_chains", {})
    except Exception as exc:
        _swallowed("roop/aux_canary.py:cached_pass", exc, "checking with a session")
        return False


def _record_downgrade(stem: str, requested: str, active: str, reason: str) -> None:
    """Put a canary-driven step down in the runtime state's PROVIDER section (it was only printed before)."""
    try:
        from roop.backend_manager import record_provider_degradation
        record_provider_degradation(requested, active, reason[:400], "canary", model=stem)
    except Exception as exc:
        _swallowed("roop/aux_canary.py:_record_downgrade", exc, "downgrade printed but not recorded")


def guard(stem: str, session, model_file: str, providers: Sequence[Any],
          build: Callable[[Sequence[Any]], Any]) -> Tuple[Any, List[Any], CanaryResult]:
    """Check *session*; on a failed verdict rebuild via *build(chain)* on TensorRT FP32, then on CUDA/CPU.

    Returns (session, providers actually used, the verdict that decided). A skipped check keeps the session untouched.
    """
    from roop.trt_health import guard_session
    session = guard_session(session, model_file, providers, stem)
    first = check_session(stem, session, model_file)
    tag = first.tag
    if not first.ran:
        if enabled() and stem in SPECS and on_tensorrt(session):
            print("[AuxCanary] %s: skipped - %s" % (stem, first.reason), flush=True)
        return session, list(providers), first
    if first.passed:
        print("[AuxCanary] %s: OK - %s%s" % (stem, first.reason.split(" (")[0],
              "" if "cached" in first.reason else " (%.1fs)" % first.seconds), flush=True)
        _remember_pass(stem, session, model_file, providers)
        return session, list(providers), first
    print("[AuxCanary] %s: FAILED - %s" % (stem, first.reason), flush=True)
    chain = list(providers)
    from roop.precision_policy import _force_fp32, canonical_model_key, get_policy
    if trt_fp16_active(chain) and get_policy(stem, model_file).fp32 != "unsafe":
        try:
            # the canonical key names the FP32 cache directory providers_for(..., requested='fp32') already uses
            fp32 = _force_fp32(chain, canonical_model_key(stem, model_file))
            rebuilt = build(fp32)
            again = check_session(stem, rebuilt, model_file)
            # The mixed engine is known bad, so an FP32 engine whose own check could not run is not trusted either.
            if again.passed or not on_tensorrt(rebuilt):
                print("[AuxCanary] %s: running on the TensorRT FP32 engine instead" % stem, flush=True)
                _record_downgrade(stem, "tensorrt-fp16", "tensorrt-fp32", first.reason)
                return guard_session(rebuilt, model_file, fp32, stem), fp32, again
            print("[AuxCanary] %s: the TensorRT FP32 engine did not pass either - %s" % (stem, again.reason), flush=True)
        except Exception as exc:
            _swallowed("roop/aux_canary.py:guard", exc, "TensorRT FP32 rebuild failed; using CUDA/CPU")
    plain = non_trt_providers(chain) or ["CPUExecutionProvider"]
    print("[AuxCanary] %s: falling back to %s" % (stem, plain[0] if isinstance(plain[0], str) else plain[0][0]), flush=True)
    _record_downgrade(stem, "tensorrt", plain[0] if isinstance(plain[0], str) else plain[0][0], first.reason)
    return build(plain), plain, CanaryResult(tag, False, "fell back to CUDA/CPU after a failed TensorRT engine")


def guarded_build(stem: str, model_file: str, providers: Sequence[Any],
                  build: Callable[[Sequence[Any]], Any]) -> Tuple[Any, List[Any]]:
    """Build the first session on *providers*, check it, and return (session, the chain every further session must use).

    For a processor that builds more sessions from one chain (a pool, a CUDA-graph twin): when the mixed engine fails its
    check, the returned chain is the TensorRT FP32 (or CUDA/CPU) one that passed, so the extra sessions follow it. Off
    TensorRT, without a spec, or with the check disabled it is ``build(providers)`` and ``providers`` unchanged.
    """
    session = build(providers)
    session, used, _verdict = guard(stem, session, model_file, providers, build)
    return session, list(used)


__all__ = ["CANARY_ENV", "SPECS", "VERSION", "build_feeds", "check_session", "compare", "enabled", "engine_hashes",
           "cached_pass", "guard", "guarded_build", "judge", "stem_of", "verdict_key", "verify_strict_canary_assertions"]
