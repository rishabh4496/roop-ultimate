"""Measure Stage 3 model VRAM footprints one model at a time, through the app's own init.

Run only when the GPU is free (do not run alongside a live render):

    app/env/Scripts/python.exe app/tools/measure_stage3_vram.py

Each target runs in its own subprocess so ORT arenas, TRT workspaces, and the
PyTorch caching allocator do not carry over between models. Every target goes
through ``tests/angle_bench.init_pipeline`` so TensorRT DLLs and provider
options match the app (never a bare onnxruntime process).

Prints NVML used/free/total and Torch allocated/reserved MiB:
  - before build
  - after build
  - after first inference (for hyperswap: batch 7)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "tests"))

TARGETS = (
    "hyperswap_b7",
    "vqfr_1",
    "vqfr_2",
    "realityux_1",
    "realityux_2",
    "face_occluder",
    "xseg",
)


def _snapshot() -> dict:
    """Device-wide NVML VRAM + Torch allocator snapshot in MiB."""
    out = {"nvml_used_mb": None, "nvml_free_mb": None, "nvml_total_mb": None,
           "torch_alloc_mb": None, "torch_reserved_mb": None}
    mib = 1024.0 ** 2
    try:
        import pynvml
        pynvml.nvmlInit()
        from roop.gpu_identity import nvml_handle
        h = nvml_handle(pynvml, 0)
        info = pynvml.nvmlDeviceGetMemoryInfo(h)
        out["nvml_used_mb"] = round(info.used / mib, 1)
        out["nvml_free_mb"] = round(info.free / mib, 1)
        out["nvml_total_mb"] = round(info.total / mib, 1)
    except Exception as exc:
        out["nvml_error"] = repr(exc)
    try:
        import torch
        if torch.cuda.is_available():
            out["torch_alloc_mb"] = round(torch.cuda.memory_allocated(0) / mib, 1)
            out["torch_reserved_mb"] = round(torch.cuda.memory_reserved(0) / mib, 1)
    except Exception as exc:
        out["torch_error"] = repr(exc)
    return out


def _fmt_snap(label: str, s: dict) -> str:
    return (f"  {label:16s} nvml={s['nvml_used_mb']}/{s['nvml_total_mb']} MiB "
            f"(free {s['nvml_free_mb']}) | torch alloc={s['torch_alloc_mb']} "
            f"resv={s['torch_reserved_mb']} MiB")


def _worker(target: str, provider: str) -> dict:
    import numpy as np
    if target in ("vqfr_1", "realityux_1"):
        os.environ["ROOP_TRT_POOL"] = "1"
        os.environ["ROOP_DETMASK_POOL"] = "1"
    elif target == "vqfr_2":
        os.environ["ROOP_TRT_POOL"] = "2"
    elif target == "realityux_2":
        os.environ["ROOP_DETMASK_POOL"] = "2"
    elif target == "hyperswap_b7":
        os.environ["ROOP_BATCH_SWAP"] = "1"
        os.environ["ROOP_BATCH_SWAP_XFRAME"] = "1"
        os.environ["ROOP_BATCH_SWAP_MAX"] = "7"
        os.environ["ROOP_TRT_POOL"] = "1"
    else:
        os.environ["ROOP_DETMASK_POOL"] = "1"

    from angle_bench import init_pipeline
    import roop.globals as g
    init_pipeline(provider, "hyperswap", "None", "None", sync_config=False)
    g.is_preview = False
    dev = "cuda" if any("CUDA" in str(p) or "Tensorrt" in str(p)
                        for p in (g.execution_providers or ())) else "cpu"

    before = _snapshot()
    t0 = time.perf_counter()
    proc = None
    pool_width = 1
    try:
        if target == "hyperswap_b7":
            from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace
            proc = FaceSwapInsightFace()
            proc.Initialize({"devicename": dev, "swap_model": "hyperswap"})
            pool_width = proc.pool.size if getattr(proc, "pool", None) is not None else 1
            after_build = _snapshot()
            rng = np.random.default_rng(0)
            emb = rng.standard_normal(512).astype(np.float32)
            emb /= np.linalg.norm(emb) + 1e-8
            src = {"normed_embedding": emb, "embedding": emb}
            blobs = [rng.uniform(-1.0, 1.0, (1, 3, 256, 256)).astype(np.float32)
                     for _ in range(7)]
            proc.RunBatchMulti([(src, None, b) for b in blobs])
            after_infer = _snapshot()
        elif target in ("vqfr_1", "vqfr_2"):
            from roop.processors.Enhance_VQFR import Enhance_VQFR
            proc = Enhance_VQFR()
            want = 1 if target == "vqfr_1" else 2
            proc.Initialize({"devicename": dev, "pool_size": want})
            pool_width = proc.pool.size if getattr(proc, "pool", None) is not None else 1
            after_build = _snapshot()
            crop = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
            for _ in range(pool_width):
                proc.Run(None, None, crop)
            after_infer = _snapshot()
        elif target in ("realityux_1", "realityux_2"):
            from roop.processors.Mask_RealityUX import Mask_RealityUX
            proc = Mask_RealityUX()
            proc.Initialize({"devicename": dev})
            px = proc._xseg.pool.size if getattr(proc._xseg, "pool", None) is not None else 1
            pb = proc._parser.pool.size if getattr(proc._parser, "pool", None) is not None else 1
            pool_width = {"xseg": px, "bisenet": pb}
            after_build = _snapshot()
            crop = np.random.default_rng(2).integers(0, 256, (512, 512, 3), dtype=np.uint8)
            for _ in range(max(px, pb)):
                proc.Run(crop, "")
            after_infer = _snapshot()
        elif target == "face_occluder":
            from roop.processors.Mask_Occluder import Mask_Occluder
            proc = Mask_Occluder()
            proc.Initialize({"devicename": dev})
            pool_width = proc.pool.size if getattr(proc, "pool", None) is not None else 1
            after_build = _snapshot()
            crop = np.random.default_rng(3).integers(0, 256, (256, 256, 3), dtype=np.uint8)
            proc.Run(crop, "")
            after_infer = _snapshot()
        elif target == "xseg":
            from roop.processors.Mask_XSeg import Mask_XSeg
            proc = Mask_XSeg()
            proc.Initialize({"devicename": dev})
            pool_width = proc.pool.size if getattr(proc, "pool", None) is not None else 1
            after_build = _snapshot()
            crop = np.random.default_rng(4).integers(0, 256, (256, 256, 3), dtype=np.uint8)
            proc.Run(crop, "")
            after_infer = _snapshot()
        else:
            raise ValueError(f"unknown target: {target}")
    finally:
        if proc is not None and hasattr(proc, "Release"):
            proc.Release()

    def delta(a, b):
        if a["nvml_used_mb"] is None or b["nvml_used_mb"] is None:
            return None
        return round(b["nvml_used_mb"] - a["nvml_used_mb"], 1)

    return {
        "target": target,
        "provider": provider,
        "pool_width": pool_width,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "before": before,
        "after_build": after_build,
        "after_first_infer": after_infer,
        "delta_build_mb": delta(before, after_build),
        "delta_infer_mb": delta(after_build, after_infer),
        "delta_total_mb": delta(before, after_infer),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", default="tensorrt")
    ap.add_argument("--only", default="", help=f"Comma-separated subset of {','.join(TARGETS)}")
    ap.add_argument("--worker", default="", help=argparse.SUPPRESS)
    ap.add_argument("--min-free-gb", type=float, default=6.0)
    ap.add_argument("--force", action="store_true", help="Run even if free VRAM is below --min-free-gb")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON results")
    args = ap.parse_args()

    if args.worker:
        res = _worker(args.worker, args.provider)
        print("RESULT_JSON=" + json.dumps(res), flush=True)
        return 0

    snap = _snapshot()
    free_gb = (snap["nvml_free_mb"] or 0.0) / 1024.0
    if snap["nvml_free_mb"] is not None and free_gb < args.min_free_gb and not args.force:
        print(f"[measure_stage3_vram] Only {free_gb:.2f} GB free (< {args.min_free_gb:.2f} GB). "
              f"Wait until the GPU is idle or pass --force.", file=sys.stderr)
        return 2

    selected = [t.strip() for t in args.only.split(",") if t.strip()] if args.only else list(TARGETS)
    unknown = [t for t in selected if t not in TARGETS]
    if unknown:
        print(f"Unknown targets: {unknown}; valid: {TARGETS}", file=sys.stderr)
        return 2

    results = []
    print(f"Stage 3 VRAM probe (provider={args.provider}, targets={selected})", flush=True)
    for target in selected:
        print(f"\n=== {target} ===", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", target, "--provider", args.provider]
        proc = subprocess.run(cmd, cwd=APP, capture_output=True, text=True)
        marker = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON="):
                marker = json.loads(line[len("RESULT_JSON="):])
        if proc.returncode != 0 or marker is None:
            print(f"  FAILED (rc={proc.returncode})", flush=True)
            tail = (proc.stderr or proc.stdout)[-800:]
            print(tail, flush=True)
            results.append({"target": target, "error": f"rc={proc.returncode}"})
            continue
        results.append(marker)
        print(f"  pool_width={marker['pool_width']} elapsed={marker['elapsed_s']}s", flush=True)
        print(_fmt_snap("before", marker["before"]), flush=True)
        print(_fmt_snap("after_build", marker["after_build"]), flush=True)
        print(_fmt_snap("after_infer", marker["after_first_infer"]), flush=True)
        print(f"  deltas: build={marker['delta_build_mb']} MiB | "
              f"first_infer={marker['delta_infer_mb']} MiB | "
              f"total={marker['delta_total_mb']} MiB", flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nWrote {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
