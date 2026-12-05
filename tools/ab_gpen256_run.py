"""Same-process interleaved A/B of the whole GPEN-256 ``Run()``: the configuration that shipped vs the current one.

    A (shipped until 2026-12-05): FP16 "mixed" engine, builder level 3, no CUDA graph
        (ROOP_TRT_MODEL_PRECISION=gpen_bfr_256:global, ROOP_TRT_MODEL_BUILD=gpen_bfr_256:l=3,
         ROOP_GPEN256_GRAPH=0 while it is built)
    B (current defaults): FP32, level 5, CUDA graph when the auto-tune keeps it

Both processors live in one process and are timed in alternating blocks, single-threaded and with
N worker threads, so desktop load and clock drift hit both arms alike. ``--processor pro`` runs
GPEN 256 Pro instead of GPEN 256.

    app\\env\\Scripts\\python.exe tools/ab_gpen256_run.py --provider tensorrt [--processor pro]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

SHIPPED_ENV = {"ROOP_TRT_MODEL_PRECISION": "gpen_bfr_256:global",
               "ROOP_TRT_MODEL_BUILD": "gpen_bfr_256:l=3",
               "ROOP_GPEN256_GRAPH": "0"}


class _Face:
    def __init__(self, img):
        self.aligned_img = img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", default="tensorrt")
    ap.add_argument("--processor", default="gpen", choices=("gpen", "pro"))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--calls", type=int, default=150)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline(args.provider, "hyperswap", None, None, sync_config=True)
    import cv2
    import numpy as np
    import bench_restorer_batch as brb
    from roop.processors.Enhance_GPEN import Enhance_GPEN
    from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro

    crops = brb.collect_crops(32, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    crops = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in crops]

    def make():
        if args.processor == "pro":
            p = Enhance_GPEN256Pro()
            p.Initialize({"devicename": "cuda"})
            sess = p.session
        else:
            p = Enhance_GPEN()
            p.Initialize({"devicename": "cuda", "size": 256})
            sess = p.model_gpen
        return p, sess

    saved = {k: os.environ.get(k) for k in SHIPPED_ENV}
    os.environ.update(SHIPPED_ENV)
    try:
        a, sa = make()
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    b, sb = make()
    info = {"A": {"provider": sa.get_providers()[0], "graphed": bool(getattr(a, "graphed", False))},
            "B": {"provider": sb.get_providers()[0], "graphed": bool(getattr(b, "graphed", False))}}
    print("arms", info, flush=True)

    def run(p, c):
        return p.Run(None, _Face(c), c)[0]

    # Output check: B against A on the same faces (the precision change makes them differ by design).
    diffs = [float(np.abs(run(a, c).astype(np.int16) - run(b, c).astype(np.int16)).mean()) for c in crops[:8]]

    def single(p):
        for i in range(10):
            run(p, crops[i % 32])
        t0 = time.perf_counter()
        for i in range(args.calls):
            run(p, crops[i % 32])
        return (time.perf_counter() - t0) / args.calls * 1e3

    def multi(p):
        per = args.calls * 2 // args.threads
        bar = threading.Barrier(args.threads + 1)

        def w(k):
            bar.wait()
            for i in range(per):
                run(p, crops[(k * 5 + i) % 32])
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
    out = {"processor": args.processor, "arms": info,
           "mean_abs_diff_B_vs_A_u8": round(float(np.mean(diffs)), 3)}
    for k, v in res.items():
        out[k] = round(statistics.median(v), 3)
        out[k + "_all"] = [round(x, 3) for x in v]
    out["single_thread_gain"] = round(1 - out["B_ms"] / out["A_ms"], 4)
    out["threads_gain"] = round(out["B_fps"] / out["A_fps"] - 1, 4)
    text = json.dumps(out, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
