"""GPEN-256 network variants: which one removes GPU work, at what fidelity cost?

Network alone, GPU-resident IOBinding (no host copies), real FFHQ-aligned faces. Every arm's
output is compared with CUDA FP32 (the reference): cosine over the whole tensor, SSIM of the
uint8 face, max abs difference in [-1, 1] units. PRECISION_POLICY.md's GPEN gate is a
collapse floor at cosine >= 0.97; the shipped TensorRT "mixed" engine (the 4070's regime)
scores ~0.992, which is the bar an FP16 arm here is held to.

Arms (``--arms``, comma list):
    cuda_fp32         ORT CUDA EP, the shipped model (the RTX 3060 path today)
    cuda_fp16         ORT CUDA EP, FP16 weights + FP32 I/O (onnxconverter_common, keep_io_types)
    cuda_fp16_nhwc    the same with prefer_nhwc=1
    cuda_fp32_graph   CUDA EP with enable_cuda_graph=1
    cuda_fp32_exh     cudnn_conv_algo_search=EXHAUSTIVE (cuda_fp32_default: DEFAULT)
    cuda_fp16_graph   FP16 weights + enable_cuda_graph=1
    trt               the shipped TensorRT provider options (mixed precision on the 4070)
    trt_o5            TensorRT builder optimisation level 5
    trt_graph         TensorRT trt_cuda_graph_enable=1

Usage (repo root, app stopped)::

    app\\env\\Scripts\\python.exe tools/bench_gpen256_network.py --arms cuda_fp32,cuda_fp16 --out r.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="cuda_fp32,cuda_fp16,cuda_fp16_nhwc,trt,trt_o5")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=3, help="interleaved timing rounds")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    import angle_bench as ab
    want_trt = any(a.startswith("trt") for a in arms)
    g = ab.init_pipeline("tensorrt" if want_trt else "cuda", "hyperswap", None, None,
                         sync_config=True)

    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import bench_restorer_batch as brb
    from roop.benchmark.regression import ssim as ssim_fn
    from roop.precision_policy import providers_for

    model = str(APP / "models" / "gpen_bfr_256.onnx")
    crops = brb.collect_crops(32, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    crops = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in crops]
    lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0
    xs = [np.ascontiguousarray(lut[c.transpose(2, 0, 1)[::-1]][None]) for c in crops]
    work = APP / "output" / "gpen256_net_engines"     # persistent: a level-5 build is ~6 min
    work.mkdir(parents=True, exist_ok=True)

    shipped = providers_for("gpen_256", g.execution_providers, model)[0]
    cuda_opts = None
    trt_entry = None
    for p in shipped:
        if isinstance(p, (tuple, list)) and "CUDA" in p[0]:
            cuda_opts = dict(p[1])
        if isinstance(p, (tuple, list)) and "Tensorrt" in p[0]:
            trt_entry = (p[0], dict(p[1]))
    if cuda_opts is None:
        cuda_opts = {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}

    fp16_path = None
    if any("fp16" in a for a in arms):
        # FP16 weights + FP32 I/O, ONNX Runtime's own converter (onnxconverter_common's leaves an FP16
        # initializer feeding an FP32 Add on this graph and the model fails to load). Measured SLOWER than
        # FP32 on the CUDA EP (9.34 vs 8.58 ms, RTX 4070) at the FP16 look, so it is a bench arm only.
        from onnxruntime.transformers.float16 import convert_float_to_float16
        fp16_path = str(work / "gpen_bfr_256.fp16w.onnx")
        if not os.path.isfile(fp16_path):
            onnx.save(convert_float_to_float16(onnx.load(model), keep_io_types=True), fp16_path)

    def build(arm):
        path = fp16_path if "fp16" in arm else model
        so = ort.SessionOptions()
        if arm.startswith("cuda"):
            o = dict(cuda_opts)
            if "nhwc" in arm:
                o["prefer_nhwc"] = 1
            if "graph" in arm:
                o["enable_cuda_graph"] = 1
            if "exh" in arm.split("_"):
                o["cudnn_conv_algo_search"] = "EXHAUSTIVE"
            if "default" in arm.split("_"):
                o["cudnn_conv_algo_search"] = "DEFAULT"
            provs = [("CUDAExecutionProvider", o)]
        else:
            # trt[_token...]: o<N> builder level, noheur (build heuristics off), fp32
            # (trt_fp16_enable off), graph (trt_cuda_graph_enable), fresh (own cache,
            # implied by any token). Bare "trt" = the shipped cache, what the app runs.
            name, o = trt_entry
            o = dict(o)
            tokens = arm.split("_")[1:]
            if tokens:
                cache = work / arm
                cache.mkdir(exist_ok=True)
                o["trt_engine_cache_path"] = str(cache)
                o["trt_timing_cache_path"] = str(cache)
            for t in tokens:
                if t.startswith("o") and t[1:].isdigit():
                    o["trt_builder_optimization_level"] = int(t[1:])
                elif t == "noheur":
                    o["trt_build_heuristics_enable"] = False
                elif t == "fp32":
                    o["trt_fp16_enable"] = False
                elif t == "graph":
                    o["trt_cuda_graph_enable"] = True
            provs = [(name, o), ("CUDAExecutionProvider", dict(cuda_opts))]
        t0 = time.perf_counter()
        s = ort.InferenceSession(path, so, providers=provs)
        active = s.get_providers()[0]
        if arm.startswith("trt") and "Tensorrt" not in active:
            raise SystemExit(f"{arm}: not on TensorRT ({active})")
        xt = torch.empty((1, 3, 256, 256), dtype=torch.float32, device="cuda")
        yt = torch.empty((1, 3, 256, 256), dtype=torch.float32, device="cuda")
        io = s.io_binding()
        io.bind_input(s.get_inputs()[0].name, "cuda", 0, np.float32, (1, 3, 256, 256), xt.data_ptr())
        io.bind_output(s.get_outputs()[0].name, "cuda", 0, np.float32, (1, 3, 256, 256), yt.data_ptr())
        xt.copy_(torch.from_numpy(xs[0]))
        s.run_with_iobinding(io)
        torch.cuda.synchronize()
        return {"s": s, "io": io, "xt": xt, "yt": yt, "build_s": time.perf_counter() - t0,
                "active": active}

    def outputs(b):
        out = []
        for x in xs:
            b["xt"].copy_(torch.from_numpy(x))
            b["s"].run_with_iobinding(b["io"])
            torch.cuda.synchronize()
            out.append(b["yt"].cpu().numpy()[0].copy())
        return out

    def timed(b, n):
        for _ in range(10):
            b["s"].run_with_iobinding(b["io"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            b["s"].run_with_iobinding(b["io"])
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    def u8(y):
        return np.clip((y[::-1].transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype(np.uint8)

    built = {}
    ref = None
    if "cuda_fp32" not in arms:
        b = build("cuda_fp32")
        ref = outputs(b)
        del b
    for a in arms:
        built[a] = build(a)
        if a == "cuda_fp32":
            ref = outputs(built[a])
    result = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    times = {a: [] for a in arms}
    for r in range(args.rounds):
        order = arms if r % 2 == 0 else arms[::-1]
        for a in order:
            times[a].append(timed(built[a], args.iters))
    for a in arms:
        outs = outputs(built[a])
        cos = [float(np.dot(o.ravel(), q.ravel()) / (np.linalg.norm(o) * np.linalg.norm(q)))
               for o, q in zip(outs, ref)]
        ss = [ssim_fn(u8(o), u8(q)) for o, q in zip(outs, ref)]
        mad = [float(np.abs(o - q).max()) for o, q in zip(outs, ref)]
        finite = all(np.isfinite(o).all() for o in outs)
        result["arms"][a] = {
            "active": built[a]["active"], "build_s": round(built[a]["build_s"], 2),
            "ms_per_face_rounds": [round(t, 3) for t in times[a]],
            "ms_per_face": round(statistics.median(times[a]), 3),
            "cosine_min": round(min(cos), 5), "cosine_mean": round(float(np.mean(cos)), 5),
            "ssim_min": round(min(ss), 4), "ssim_mean": round(float(np.mean(ss)), 4),
            "max_abs_diff": round(max(mad), 4), "finite": finite,
        }
        print(a, result["arms"][a], flush=True)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
