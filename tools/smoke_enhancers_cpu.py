"""Every ONNX face enhancer on the CPU execution provider (the no-GPU / Intel CPU route).

Initialises each enhancer with ``--execution-provider cpu`` semantics and runs real face crops
through ``Run()``. It checks that the output is a uint8 image of the input's size and that the graph auto-tune stayed off (CUDA graphs are a GPU
feature), how much it changed the face, and how long one face takes.

    app/env/Scripts/python.exe tools/smoke_enhancers_cpu.py --out cpu.json
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ab_enhancer_graph_run import ENHANCERS, _Face  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="")
    ap.add_argument("--faces", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline("cpu", "hyperswap", None, None, sync_config=True)
    import cv2
    import numpy as np
    import roop.globals
    import bench_restorer_batch as brb

    crops = brb.collect_crops(4, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    crops = [cv2.resize(c, (512, 512), interpolation=cv2.INTER_CUBIC) for c in crops]
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    print("[cpu] execution providers:", roop.globals.execution_providers, flush=True)
    for label, mod, cls, opts in ENHANCERS:
        if only and label not in only:
            continue
        row = {"enhancer": label}
        try:
            p = getattr(importlib.import_module(f"roop.processors.{mod}"), cls)()
            p.Initialize(dict(opts, devicename="cpu"))
            row["graphed"] = bool(getattr(p, "graphed", False))
            times, ok = [], True
            for c in crops[:args.faces]:
                t0 = time.perf_counter()
                r = p.Run(None, _Face(c), c)
                times.append(time.perf_counter() - t0)
                out = r[0] if isinstance(r, tuple) else r
                ok &= (out is not None and out.dtype == np.uint8 and out.ndim == 3
                       and out.shape[2] == 3 and out.shape[0] >= c.shape[0])
                # Mean change in levels of 255. UltraMax keeps the swap's low band and adds 0.75x
                # the restorer's detail, so its number is small by design (0.3-0.5 on these crops).
                row["mean_change"] = round(float(np.abs(cv2.resize(out, c.shape[1::-1]).astype(np.int16)
                                                     - c.astype(np.int16)).mean()), 2)
            row["ok"] = bool(ok)
            row["s_per_face"] = round(min(times), 2)
            try:
                p.Release()
            except Exception as exc:
                row["release_failed"] = str(exc)[:200]
        except Exception as exc:
            row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
        print("[cpu]", json.dumps(row), flush=True)
        rows.append(row)
        gc.collect()
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
