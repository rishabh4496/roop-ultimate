"""Would a CUDA graph pay for the swap, mask and detector networks? Network alone, app providers.

The same measurement as tools/bench_enhancer_graph.py, for any model in the app/models folder.
For each one it builds two sessions with the app's provider options: one plain, one with CUDA
graph capture on. Every input and output is bound to a fixed device buffer, and dynamic
dimensions are fixed (batch 1, the size given in MODELS). Both run the same random inputs,
interleaved. Reported per model: ms per call per arm, the gain, and the largest difference
between the graphed and plain first outputs.

    app/env/Scripts/python.exe tools/bench_model_graph.py --provider tensorrt --out trt.json
    app/env/Scripts/python.exe tools/bench_model_graph.py --provider cuda --group swap

A number here is an upper bound on what wiring a graph into that processor can win: it leaves
out the processor's own host work around the call.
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

# group, label, model under app/models, provider route, size for dynamic spatial dims
MODELS = [
    ("swap", "inswapper", "inswapper_128.onnx", "swap", 128),
    ("swap", "hyperswap_1a", "hyperswap_1a_256.onnx", "swap", 256),
    ("swap", "hyperswap_1b", "hyperswap_1b_256.onnx", "swap", 256),
    ("swap", "hyperswap_1c", "hyperswap_1c_256.onnx", "swap", 256),
    ("swap", "hififace", "hififace_unofficial_256.onnx", "swap", 256),
    ("mask", "xseg", "xseg.onnx", "policy", 256),
    ("mask", "xseg_3", "xseg_3.onnx", "policy", 256),
    ("mask", "occluder", "face_occluder.onnx", "policy", 256),
    ("mask", "faceparser_resnet18", "resnet18.onnx", "policy", 512),
    ("detect", "retinaface_r50", "retinaface_r50.onnx", "policy", 640),
    ("detect", "retinaface_10g", "retinaface_10g.onnx", "policy", 640),
    ("detect", "scrfd_10g", "scrfd_10g_gnkps.onnx", "policy", 640),
    ("detect", "det_10g", "buffalo_l/det_10g.onnx", "policy", 640),
    ("detect", "yoloface_8n", "yoloface_8n.onnx", "policy", 640),
    ("detect", "yunet", "face_detection_yunet_2023mar.onnx", "policy", 640),
    ("landmark", "2d106det", "buffalo_l/2d106det.onnx", "policy", 192),
    ("recog", "w600k_r50", "buffalo_l/w600k_r50.onnx", "policy", 112),
]

_NP = {"tensor(float)": "float32", "tensor(float16)": "float16", "tensor(double)": "float64",
       "tensor(int64)": "int64", "tensor(int32)": "int32"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", default="tensorrt", choices=("tensorrt", "cuda"))
    ap.add_argument("--group", default="", help="swap, mask, detect, landmark, recog")
    ap.add_argument("--only", default="")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline(args.provider, "hyperswap", None, None, sync_config=True)
    import numpy as np
    import onnxruntime as ort
    import roop.globals
    from roop.precision_policy import providers_for
    from roop.processors.FaceSwapInsightFace import _swap_providers
    from roop.processors.graph_tune import graph_providers
    from roop.utilities import get_onnx_session_options

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rng = np.random.default_rng(7)
    rows = []
    for group, label, rel, route, size in MODELS:
        if (args.group and group != args.group) or (only and label not in only):
            continue
        model = str(APP / "models" / rel)
        if not os.path.isfile(model):
            rows.append({"model": label, "skipped": "model missing"})
            print(f"[graph] {label}: model missing", flush=True)
            continue
        eps = list(roop.globals.execution_providers)
        chain = (_swap_providers(eps, label, model) if route == "swap"
                 else providers_for(label, eps, model)[0])
        so = get_onnx_session_options()
        row = {"group": group, "model": label}
        try:
            plain = ort.InferenceSession(model, so, providers=chain)
            plain.disable_fallback()
            row["provider"] = plain.get_providers()[0]
            feeds = {}
            for i in plain.get_inputs():
                shape = []
                for k, d in enumerate(i.shape):
                    if isinstance(d, int) and d > 0:
                        shape.append(d)
                    elif k == 0:
                        shape.append(1)
                    else:
                        shape.append(size if k >= 2 else 3)
                dt = _NP.get(i.type, "float32")
                feeds[i.name] = rng.standard_normal(shape).astype(dt) if "float" in dt else np.zeros(shape, dt)
            row["inputs"] = {n: list(v.shape) for n, v in feeds.items()}
            ref = plain.run(None, feeds)
            shapes = {o.name: (list(r.shape), r.dtype) for o, r in zip(plain.get_outputs(), ref)}
            graph = ort.InferenceSession(model, so, providers=graph_providers(chain))
            graph.disable_fallback()

            def slot(sess):
                iob = sess.io_binding()
                outs = []
                for n, a in feeds.items():
                    iob.bind_ortvalue_input(n, ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(a), "cuda", 0))
                for o in sess.get_outputs():
                    shp, dt = shapes[o.name]
                    v = ort.OrtValue.ortvalue_from_shape_and_type(shp, dt, "cuda", 0)
                    iob.bind_ortvalue_output(o.name, v)
                    outs.append(v)

                def run(sess=sess, iob=iob, outs=outs):
                    sess.run_with_iobinding(iob)
                    return outs[0]
                return run

            rp, rg = slot(plain), slot(graph)
            for _ in range(3):
                rp()
                rg()
            a, b = rp().numpy().astype(np.float32), rg().numpy().astype(np.float32)
            row["max_abs_diff"] = float(np.abs(a - b).max())

            def timed(run):
                t = time.perf_counter()
                for _ in range(args.iters):
                    run()
                return (time.perf_counter() - t) / args.iters * 1e3
            pm, gm = [], []
            for r in range(args.rounds):
                order = ((rp, pm), (rg, gm)) if r % 2 == 0 else ((rg, gm), (rp, pm))
                for run, acc in order:
                    acc.append(timed(run))
            p, g = statistics.median(pm), statistics.median(gm)
            row.update(plain_ms=round(p, 3), graph_ms=round(g, 3), gain=round(1 - g / p, 4))
            del plain, graph
        except Exception as exc:
            row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
        print("[graph]", json.dumps(row), flush=True)
        rows.append(row)
        gc.collect()
    if args.out:
        Path(args.out).write_text(json.dumps({"provider": args.provider, "rows": rows}, indent=1),
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
