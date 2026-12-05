"""TensorRT mixed vs FP32, model by model, through the app's own processors on real faces and frames.

For every TensorRT model in the options (enhancers, masks, detectors and the recogniser; not the
swappers, which have their own canary and ROOP_SWAP_FP32) this builds the app object twice in one
process: arm M with ``ROOP_TRT_MODEL_PRECISION=<stem>:mixed`` and arm F with ``<stem>:fp32``. CUDA
graphs are pinned off in both arms so only the precision differs. It then compares the outputs
(enhancers: SSIM / mean abs on the face; masks: IoU at 0.5 / mean abs; detectors: face count, box
and keypoint pixels, embedding cosine) and times both arms interleaved on one thread.

    app/env/Scripts/python.exe tools/bench_trt_precision_matrix.py --out matrix.json
    app/env/Scripts/python.exe tools/bench_trt_precision_matrix.py --only "GPEN 512,occluder"

The first run builds every FP32 engine it has never built (minutes per large model).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

ENV = "ROOP_TRT_MODEL_PRECISION"

# label, kind, stems, module, class, Initialize options
UNITS = [
    ("GPEN 512", "enhancer", ["gpen-bfr-512"], "Enhance_GPEN", "Enhance_GPEN", {"size": 512}),
    ("GPEN 256", "enhancer", ["gpen_bfr_256"], "Enhance_GPEN", "Enhance_GPEN", {"size": 256}),
    ("Codeformer", "enhancer", ["codeformerv0.1"], "Enhance_CodeFormer", "Enhance_CodeFormer", {"fp16": False}),
    ("Codeformer (fp16)", "enhancer", ["codeformer.fp16"], "Enhance_CodeFormer", "Enhance_CodeFormer", {"fp16": True}),
    ("UltraMax", "enhancer", ["codeformer.fp16"], "Enhance_UltraMax", "Enhance_UltraMax", {}),
    ("Restoreformer++", "enhancer", ["restoreformer_plus_plus"], "Enhance_RestoreFormerPPlus",
     "Enhance_RestoreFormerPPlus", {}),
    ("xseg", "mask", ["xseg"], "Mask_XSeg", "Mask_XSeg", {}),
    ("xseg3", "mask", ["xseg_3"], "Mask_XSeg3", "Mask_XSeg3", {}),
    ("occluder", "mask", ["face_occluder"], "Mask_Occluder", "Mask_Occluder", {}),
    ("faceparser", "mask", ["resnet18"], "Mask_FaceParser", "Mask_FaceParser", {}),
    ("scrfd + recogniser", "detector", ["det_10g", "w600k_r50"], "scrfd", None, {}),
    ("retinaface", "detector", ["retinaface_10g"], "retinaface", None, {}),
    ("retinaface_r50", "detector", ["retinaface_r50"], "retinaface_r50", None, {}),
    ("yoloface", "detector", ["yoloface_8n"], "yoloface", None, {}),
]


class _Face:
    def __init__(self, img):
        self.aligned_img = img


def _ssim_u8(a, b):
    """Mean SSIM of two uint8 BGR images (grey, 11 px Gaussian window, L = 255)."""
    import cv2
    import numpy as np
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    sa = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a ** 2
    sb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b ** 2
    sab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))
    return float(m.mean())


def _pinned(stems, precision, fn):
    old = {k: os.environ.get(k) for k in (ENV, "ROOP_ENHANCER_GRAPH", "ROOP_MODEL_GRAPH", "ROOP_DETECTOR_GRAPH")}
    os.environ[ENV] = ";".join(f"{s}:{precision}" for s in stems)
    os.environ["ROOP_ENHANCER_GRAPH"] = "0"
    os.environ["ROOP_MODEL_GRAPH"] = "0"
    os.environ["ROOP_DETECTOR_GRAPH"] = "0"
    try:
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _interleaved(run_a, run_b, rounds, calls):
    ta, tb = [], []
    for r in range(rounds):
        order = ((run_a, ta), (run_b, tb)) if r % 2 == 0 else ((run_b, tb), (run_a, ta))
        for run, acc in order:
            run(2)
            t0 = time.perf_counter()
            run(calls)
            acc.append((time.perf_counter() - t0) / calls * 1e3)
    return statistics.median(ta), statistics.median(tb), ta, tb


def _lead_providers(obj):
    """Lead provider of every ORT session held by the object (one level deep), for the record."""
    import onnxruntime as ort
    found = []
    seen = set()

    def visit(v, depth):
        if id(v) in seen or depth > 2:
            return
        seen.add(id(v))
        if isinstance(v, ort.InferenceSession):
            try:
                found.append(v.get_providers()[0])
            except Exception:
                pass
            return
        if isinstance(v, dict):
            for x in list(v.values())[:20]:
                visit(x, depth + 1)
        elif hasattr(v, "__dict__") and not isinstance(v, type):
            for x in list(vars(v).values())[:60]:
                visit(x, depth + 1)
    visit(obj, 0)
    return sorted(set(found))


def unit_enhancer(label, stems, mod, cls, opts, crops, args):
    import importlib
    import numpy as np
    klass = getattr(importlib.import_module(f"roop.processors.{mod}"), cls)

    def make():
        p = klass()
        p.Initialize(dict(opts, devicename="cuda"))
        return p
    m = _pinned(stems, "mixed", make)
    f = _pinned(stems, "fp32", make)

    def run(p, c):
        r = p.Run(None, _Face(c), c)
        return r[0] if isinstance(r, tuple) else r
    ssims, mads, maxd = [], [], 0
    for c in crops:
        a, b = run(m, c), run(f, c)
        ssims.append(_ssim_u8(a, b))
        d = np.abs(a.astype(np.int16) - b.astype(np.int16))
        mads.append(float(d.mean()))
        maxd = max(maxd, int(d.max()))
    k = [0]

    def runner(p):
        def go(n):
            for _ in range(n):
                run(p, crops[k[0] % len(crops)])
                k[0] += 1
        return go
    pm, pf, am, af = _interleaved(runner(m), runner(f), args.rounds, args.calls)
    row = {"ssim_min": round(min(ssims), 4), "ssim_mean": round(statistics.mean(ssims), 4),
           "mean_abs": round(statistics.mean(mads), 3), "max_abs": maxd,
           "providers_mixed": _lead_providers(m), "providers_fp32": _lead_providers(f)}
    for p in (m, f):
        try:
            p.Release()
        except Exception:
            pass
    return row, pm, pf, am, af


def unit_mask(label, stems, mod, cls, opts, crops, args):
    import importlib
    import numpy as np
    klass = getattr(importlib.import_module(f"roop.processors.{mod}"), cls)

    def make():
        p = klass()
        p.Initialize({"devicename": "cuda"})
        return p
    m = _pinned(stems, "mixed", make)
    f = _pinned(stems, "fp32", make)
    ious, mads = [], []
    for c in crops:
        a = np.asarray(m.Run(c, ""), np.float32)
        b = np.asarray(f.Run(c, ""), np.float32)
        scale = 255.0 if max(a.max(), b.max()) > 1.5 else 1.0
        a, b = a / scale, b / scale
        ma, mb = a > 0.5, b > 0.5
        union = np.logical_or(ma, mb).sum()
        ious.append(1.0 if union == 0 else float(np.logical_and(ma, mb).sum() / union))
        mads.append(float(np.abs(a - b).mean()))
    k = [0]

    def runner(p):
        def go(n):
            for _ in range(n):
                p.Run(crops[k[0] % len(crops)], "")
                k[0] += 1
        return go
    pm, pf, am, af = _interleaved(runner(m), runner(f), args.rounds, args.calls)
    row = {"iou_min": round(min(ious), 4), "iou_mean": round(statistics.mean(ious), 4),
           "mean_abs": round(statistics.mean(mads), 5),
           "providers_mixed": _lead_providers(m), "providers_fp32": _lead_providers(f)}
    for p in (m, f):
        try:
            p.Release()
        except Exception:
            pass
    return row, pm, pf, am, af


def unit_detector(label, stems, engine, frames, args):
    import numpy as np
    import ab_swap_detect_graph_run as sd
    m = _pinned(stems, "mixed", lambda: sd._build_detector(engine))
    f = _pinned(stems, "fp32", lambda: sd._build_detector(engine))
    fm, ff = m[1], f[1]
    count_m = count_f = 0
    box_px, kps_px, emb_cos = 0.0, 0.0, 1.0
    mismatched = 0
    for fr in frames:
        a, b = fm(fr), ff(fr)
        count_m += len(a[0])
        count_f += len(b[0])
        if len(a[0]) != len(b[0]):
            mismatched += 1
            continue
        if len(a[0]):
            box_px = max(box_px, float(np.abs(np.asarray(a[0], np.float32)[:, :4]
                                              - np.asarray(b[0], np.float32)[:, :4]).max()))
            if len(a) > 1 and np.asarray(a[1]).size and np.asarray(b[1]).size:
                kps_px = max(kps_px, float(np.abs(np.asarray(a[1], np.float32)
                                                  - np.asarray(b[1], np.float32)).max()))
            if len(a) > 3 and np.asarray(a[3]).size:
                ea, eb = np.asarray(a[3], np.float32), np.asarray(b[3], np.float32)
                cos = (ea * eb).sum(1) / (np.linalg.norm(ea, axis=1) * np.linalg.norm(eb, axis=1) + 1e-12)
                emb_cos = min(emb_cos, float(cos.min()))
    k = [0]

    def runner(fn):
        def go(n):
            for _ in range(n):
                fn(frames[k[0] % len(frames)])
                k[0] += 1
        return go
    pm, pf, am, af = _interleaved(runner(fm), runner(ff), args.rounds, max(8, args.calls // 2))
    row = {"faces_mixed": count_m, "faces_fp32": count_f, "frames_count_differs": mismatched,
           "box_px_max": round(box_px, 3), "kps_px_max": round(kps_px, 3),
           "embedding_cos_min": round(emb_cos, 5) if "w600k_r50" in stems else None,
           "providers_mixed": _lead_providers(m[0]), "providers_fp32": _lead_providers(f[0])}
    return row, pm, pf, am, af


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--calls", type=int, default=24)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline("tensorrt", "hyperswap", None, None, sync_config=True)
    import cv2
    import bench_restorer_batch as brb
    import ab_swap_detect_graph_run as sd
    crops = brb.collect_crops(16, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    crops512 = [cv2.resize(c, (512, 512), interpolation=cv2.INTER_CUBIC) for c in crops]
    frames = sd._frames(24)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    for label, kind, stems, mod, cls, opts in UNITS:
        if only and label not in only:
            continue
        print(f"\n[prec] ===== {label} ({kind}, {', '.join(stems)}) =====", flush=True)
        t0 = time.perf_counter()
        try:
            if kind == "enhancer":
                row, pm, pf, am, af = unit_enhancer(label, stems, mod, cls, opts, crops512, args)
            elif kind == "mask":
                row, pm, pf, am, af = unit_mask(label, stems, mod, cls, opts, crops, args)
            else:
                row, pm, pf, am, af = unit_detector(label, stems, mod, frames, args)
            row.update(mixed_ms=round(pm, 3), fp32_ms=round(pf, 3),
                       fp32_vs_mixed=round(pf / pm - 1, 4),
                       mixed_all=[round(v, 3) for v in am], fp32_all=[round(v, 3) for v in af])
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row = {"failed": f"{type(exc).__name__}: {exc}"[:400]}
        row = {"unit": label, "kind": kind, "stems": stems, "seconds": round(time.perf_counter() - t0, 1), **row}
        print("[prec]", json.dumps({k: v for k, v in row.items() if not k.endswith("_all")}, default=str), flush=True)
        rows.append(row)
        gc.collect()
        if args.out:
            Path(args.out).write_text(json.dumps({"rows": rows}, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
