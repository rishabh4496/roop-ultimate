"""Does a CUDA graph pay for each face enhancer's network? Network alone, production providers.

For every enhancer network this builds two sessions with the provider options the app uses today
(``providers_for`` / ``fp32_trt_providers`` with the enhancer's own key). One session is plain and
the other has CUDA graph capture on. Both bind every input and output to fixed device buffers, so
the only difference between the arms is the graph. They run on the same real faces in
interleaved rounds. Reported per network: ms per call for each arm, the gain, and the largest
difference of the graphed first output from the plain one.

    app/env/Scripts/python.exe tools/bench_enhancer_graph.py --provider tensorrt --out trt.json
    app/env/Scripts/python.exe tools/bench_enhancer_graph.py --provider cuda --out cuda.json

``--provider cuda`` is the RTX 3060's route (TensorRT is not admitted below 7 GB). Networks whose
model file is missing are skipped and reported as such.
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

# name, provider key, model (under app/models), input size, input dtype, how providers are chosen
NETWORKS = [
    ("gpen_256", "gpen_256", "gpen_bfr_256.onnx", 256, "float32", "policy"),
    ("gpen_512", "gpen_512", "GPEN-BFR-512.onnx", 512, "float32", "policy"),
    ("gpen_1024", "gpen", "gpen_bfr_1024.onnx", 1024, "float32", "fp32trt"),
    ("gpen_2048", "gpen", "gpen_bfr_2048.onnx", 2048, "float32", "fp32trt"),
    ("gfpgan", "gfpgan", "GFPGANv1.4.onnx", 512, "float32", "fp32trt"),
    ("codeformer", "codeformer", "CodeFormer/CodeFormerv0.1.onnx", 512, "float32", "policy"),
    ("codeformer_fp16", "codeformer_fp16", "CodeFormer/codeformer.fp16.onnx", 512, "float16", "policy"),
    ("ultramax", "ultramax", "CodeFormer/codeformer.fp16.onnx", 512, "float16", "policy"),
    ("restoreformer_pp", "restoreformer_pp", "restoreformer_plus_plus.onnx", 512, "float32", "policy"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", default="tensorrt", choices=("tensorrt", "cuda"))
    ap.add_argument("--only", default="", help="comma list of network names")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline(args.provider, "hyperswap", None, None, sync_config=True)
    import cv2
    import numpy as np
    import onnxruntime as ort
    import roop.globals
    import bench_restorer_batch as brb
    from roop.precision_policy import providers_for
    from roop.processors.enhance_common import fp32_trt_providers
    from roop.processors.graph_tune import graph_providers
    from roop.utilities import get_onnx_session_options

    crops = brb.collect_crops(16, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    results = []
    for name, key, rel, size, dtype, how in NETWORKS:
        if only and name not in only:
            continue
        model = str(APP / "models" / rel)
        if not os.path.isfile(model):
            print(f"[graph] {name}: model missing ({rel}), skipped", flush=True)
            results.append({"network": name, "skipped": "model missing"})
            continue
        eps = list(roop.globals.execution_providers)
        if how == "fp32trt":
            chain = fp32_trt_providers(eps, key)
        else:
            chain, _prec = providers_for(key, eps, model)
        xs = []
        for c in crops:
            im = cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR)
            xs.append(np.ascontiguousarray(lut[im.transpose(2, 0, 1)[::-1]][None]).astype(dtype))

        def feeds(sess, x):
            f = {}
            for i in sess.get_inputs():
                f[i.name] = x if len(f) == 0 else np.array(0.7, dtype=np.float64)
            return f

        # The app's own session options: the CodeFormer FP16 export needs EXTENDED (ALL inserts a
        # cast the CPU fallback cannot resolve), as Enhance_CodeFormer / Enhance_UltraMax set it.
        level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED if dtype == "float16" else None
        so = get_onnx_session_options(optimization_level=level)
        try:
            t0 = time.perf_counter()
            plain = ort.InferenceSession(model, so, providers=chain)
            plain.disable_fallback()          # a silent CPU fallback would time the CPU
            build_s = time.perf_counter() - t0
            lead = plain.get_providers()[0]
            ref = plain.run(None, feeds(plain, xs[0]))
        except Exception as exc:
            print(f"[graph] {name}: the plain session itself failed: {exc}"[:400], flush=True)
            results.append({"network": name, "plain_failed": str(exc)[:300]})
            gc.collect()
            continue
        shapes = {o.name: (list(r.shape), r.dtype) for o, r in zip(plain.get_outputs(), ref)}
        try:
            graph = ort.InferenceSession(model, so, providers=graph_providers(chain))
            graph.disable_fallback()
        except Exception as exc:      # report, do not hide: a network that cannot be captured
            print(f"[graph] {name}: graphed session failed to build: {exc}", flush=True)
            results.append({"network": name, "provider": lead, "graph_failed": str(exc)[:300]})
            del plain
            gc.collect()
            continue

        def slot(sess):
            iob = sess.io_binding()
            ins, outs = {}, []
            for nm, a in feeds(sess, xs[0]).items():
                v = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(a), "cuda", 0)
                iob.bind_ortvalue_input(nm, v)
                ins[nm] = v
            for o in sess.get_outputs():
                shp, dt = shapes[o.name]
                v = ort.OrtValue.ortvalue_from_shape_and_type(shp, dt, "cuda", 0)
                iob.bind_ortvalue_output(o.name, v)
                outs.append(v)
            first = sess.get_inputs()[0].name

            def run(x, sess=sess, iob=iob, ins=ins, outs=outs, first=first):
                ins[first].update_inplace(x)
                sess.run_with_iobinding(iob)
                return outs[0]
            return run

        try:
            rp, rg = slot(plain), slot(graph)
            for _ in range(3):
                rp(xs[0])
                rg(xs[0])
            diff = 0.0
            finite = True
            for x in xs:                      # several inputs through ONE captured graph
                a = rp(x).numpy().astype(np.float32)
                b = rg(x).numpy().astype(np.float32)
                finite &= bool(np.isfinite(b).all())
                diff = max(diff, float(np.abs(a - b).max()))

            def timed(run):
                t = time.perf_counter()
                for k in range(args.iters):
                    run(xs[k % len(xs)])
                return (time.perf_counter() - t) / args.iters * 1e3
            pm, gm = [], []
            for r in range(args.rounds):
                order = ((rp, pm), (rg, gm)) if r % 2 == 0 else ((rg, gm), (rp, pm))
                for run, acc in order:
                    acc.append(timed(run))
            p, g = statistics.median(pm), statistics.median(gm)
            row = {"network": name, "provider": lead, "build_s": round(build_s, 1),
                   "plain_ms": round(p, 3), "graph_ms": round(g, 3), "gain": round(1 - g / p, 4),
                   "max_abs_diff": diff, "finite": finite,
                   "plain_all": [round(v, 3) for v in pm], "graph_all": [round(v, 3) for v in gm]}
        except Exception as exc:
            row = {"network": name, "provider": lead, "graph_failed": f"{type(exc).__name__}: {exc}"[:300]}
        print("[graph]", json.dumps(row), flush=True)
        results.append(row)
        del plain, graph
        gc.collect()

    text = json.dumps({"provider": args.provider, "rows": results}, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
