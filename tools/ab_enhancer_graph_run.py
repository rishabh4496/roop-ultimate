"""Every ONNX face enhancer, graph auto-tune vs graph pinned off: real processors, real faces.

For each enhancer this redirects the tune cache to an empty folder, so the first Initialize
measures as on a machine that has never run it. It then builds the enhancer twice in one
process: A with ``ROOP_ENHANCER_GRAPH=0`` and B with the auto-tune. Both run on the same 16 real
face crops and are compared pixel by pixel. Their ``Run()`` time is interleaved, on one thread and
on N threads. The real tune cache in app/models/runtime_profiles is not touched.

    app/env/Scripts/python.exe tools/ab_enhancer_graph_run.py --provider tensorrt --out trt.json
    app/env/Scripts/python.exe tools/ab_enhancer_graph_run.py --provider cuda --out cuda.json

``--provider cuda`` is the RTX 3060's route. ``--only "GFPGAN,UltraMax"`` limits the list.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

# label, module, class, Initialize options
ENHANCERS = [
    ("GPEN 256", "Enhance_GPEN", "Enhance_GPEN", {"size": 256}),
    ("GPEN 256 Pro", "Enhance_GPEN256Pro", "Enhance_GPEN256Pro", {}),
    ("GPEN Realistic", "Enhance_GPENRealistic", "Enhance_GPENRealistic", {}),
    ("GPEN", "Enhance_GPEN", "Enhance_GPEN", {"size": 512}),
    ("GPEN Ultimate", "Enhance_GPENUltimate", "Enhance_GPENUltimate", {}),
    ("GFPGAN", "Enhance_GFPGAN", "Enhance_GFPGAN", {}),
    ("Codeformer", "Enhance_CodeFormer", "Enhance_CodeFormer", {"fp16": False}),
    ("Codeformer (fp16)", "Enhance_CodeFormer", "Enhance_CodeFormer", {"fp16": True}),
    ("UltraMax", "Enhance_UltraMax", "Enhance_UltraMax", {}),
    ("Restoreformer++", "Enhance_RestoreFormerPPlus", "Enhance_RestoreFormerPPlus", {}),
    ("Restore Ultra", "Enhance_RestoreUltra", "Enhance_RestoreUltra", {}),
]


class _Face:
    def __init__(self, img):
        self.aligned_img = img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", default="tensorrt", choices=("tensorrt", "cuda"))
    ap.add_argument("--only", default="")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--faces", type=int, default=24, help="timed Run() calls per arm per round")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline(args.provider, "hyperswap", None, None, sync_config=True)
    import importlib
    import cv2
    import numpy as np
    import bench_restorer_batch as brb
    from roop.processors import graph_tune

    tmp = tempfile.mkdtemp(prefix="enh_graph_tune_")
    graph_tune._cache_file = lambda name, ident: os.path.join(tmp, f"{name}_graph_{ident}.json")
    crops = brb.collect_crops(16, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    crops = [cv2.resize(c, (512, 512), interpolation=cv2.INTER_CUBIC) for c in crops]
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []

    for label, mod, cls, opts in ENHANCERS:
        if only and label not in only:
            continue
        print(f"\n[ab] ===== {label} =====", flush=True)
        klass = getattr(importlib.import_module(f"roop.processors.{mod}"), cls)
        graph_tune.reset()

        def make(pin):
            if pin is not None:
                os.environ[graph_tune.ENV] = pin
            try:
                p = klass()
                p.Initialize(dict(opts, devicename="cuda"))
                return p
            finally:
                os.environ.pop(graph_tune.ENV, None)

        try:
            a = make("0")
            b = make(None)
        except Exception as exc:
            print(f"[ab] {label}: Initialize failed: {type(exc).__name__}: {exc}", flush=True)
            rows.append({"enhancer": label, "init_failed": f"{type(exc).__name__}: {exc}"[:300]})
            gc.collect()
            continue
        graphed = bool(getattr(b, "graphed", False))
        tune = dict(graph_tune.tune_log[-1]) if graph_tune.tune_log else {}
        tune.pop("outputs", None)

        def run(p, c):
            r = p.Run(None, _Face(c), c)
            return r[0] if isinstance(r, tuple) else r

        try:
            diffs = [int(np.abs(run(a, c).astype(np.int16) - run(b, c).astype(np.int16)).max())
                     for c in crops]

            def single(p):
                for i in range(3):
                    run(p, crops[i])
                t0 = time.perf_counter()
                for i in range(args.faces):
                    run(p, crops[i % len(crops)])
                return (time.perf_counter() - t0) / args.faces * 1e3

            def multi(p):
                per = max(2, args.faces // args.threads)
                bar = threading.Barrier(args.threads + 1)

                def w(k):
                    bar.wait()
                    for i in range(per):
                        run(p, crops[(k * 3 + i) % len(crops)])
                ths = [threading.Thread(target=w, args=(k,)) for k in range(args.threads)]
                for t in ths:
                    t.start()
                bar.wait()
                t0 = time.perf_counter()
                for t in ths:
                    t.join()
                return per * args.threads / (time.perf_counter() - t0)

            res = {"A_ms": [], "B_ms": [], "A_fps": [], "B_fps": []}
            for r in range(args.rounds):
                order = (("A", a), ("B", b)) if r % 2 == 0 else (("B", b), ("A", a))
                for name, p in order:
                    res[f"{name}_ms"].append(single(p))
                for name, p in order:
                    res[f"{name}_fps"].append(multi(p))
            row = {"enhancer": label, "graphed": graphed, "tune": tune,
                   "max_pixel_diff": max(diffs)}
            for k, v in res.items():
                row[k] = round(statistics.median(v), 3)
                row[k + "_all"] = [round(x, 3) for x in v]
            row["single_gain"] = round(1 - row["B_ms"] / row["A_ms"], 4)
            row["threads_gain"] = round(row["B_fps"] / row["A_fps"] - 1, 4)
        except Exception as exc:
            row = {"enhancer": label, "graphed": graphed, "tune": tune,
                   "run_failed": f"{type(exc).__name__}: {exc}"[:300]}
        print("[ab]", json.dumps({k: v for k, v in row.items() if not k.endswith("_all")}), flush=True)
        rows.append(row)
        for p in (a, b):
            try:
                p.Release()
            except Exception as exc:
                print(f"[ab] {label}: Release failed: {exc}", flush=True)
        del a, b
        gc.collect()

    text = json.dumps({"provider": args.provider, "rows": rows}, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
