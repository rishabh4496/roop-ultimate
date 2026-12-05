"""Simulate a machine that has never run the GPEN-256 auto-tune.

The tune cache is redirected to an empty folder and the in-memory memo cleared, so the first
Initialize measures from scratch, exactly as on a new card. --provider cuda takes the RTX 3060 path
(CUDA EP, no TensorRT). For each enhancer: plain (graph pinned off) vs auto, same faces.
Checks: the tune runs, its verdict is written, the auto output equals the plain output, the
second start reads the file instead of measuring, and the per-face time. The real tune cache in
app/models/runtime_profiles is not touched.

    app/env/Scripts/python.exe tools/sim_gpen256_new_device.py cuda        # the RTX 3060 route
    app/env/Scripts/python.exe tools/sim_gpen256_new_device.py tensorrt    # the RTX 4060 / 4070 route
"""
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(APP)

provider = sys.argv[1] if len(sys.argv) > 1 else "cuda"

import angle_bench as ab  # noqa: E402
ab.init_pipeline(provider, "hyperswap", None, None, sync_config=True)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import bench_restorer_batch as brb  # noqa: E402
from roop.processors import graph_tune as rt  # noqa: E402
from roop.processors.Enhance_GPEN import Enhance_GPEN  # noqa: E402
from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro  # noqa: E402

tmp = tempfile.mkdtemp(prefix="gpen_tune_")
rt._cache_file = lambda name, ident: os.path.join(tmp, f"{name}_graph_{ident}.json")
rt.reset()


class _Face:
    def __init__(self, img):
        self.aligned_img = img


crops = brb.collect_crops(32, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
crops = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in crops]


def make(kind):
    if kind == "pro":
        p = Enhance_GPEN256Pro()
        p.Initialize({"devicename": "cuda"})
        return p, p.session
    p = Enhance_GPEN()
    p.Initialize({"devicename": "cuda", "size": 256})
    return p, p.model_gpen


def per_face_ms(p, n=200):
    for i in range(10):
        p.Run(None, _Face(crops[i % 32]), crops[i % 32])
    t0 = time.perf_counter()
    for i in range(n):
        p.Run(None, _Face(crops[i % 32]), crops[i % 32])
    return (time.perf_counter() - t0) / n * 1e3


for kind in ("gpen", "pro"):
    print(f"\n===== {kind}: first start on a 'new' machine (empty tune cache) =====", flush=True)
    os.environ["ROOP_GPEN256_GRAPH"] = "0"
    plain, sp = make(kind)
    os.environ.pop("ROOP_GPEN256_GRAPH")
    files_before = set(os.listdir(tmp))
    auto, sa = make(kind)
    files_after = set(os.listdir(tmp))
    print(f"[sim] providers plain={sp.get_providers()[0]} auto={sa.get_providers()[0]}  "
          f"graphed={auto.graphed}  tune-files new={sorted(files_after - files_before)}", flush=True)
    diffs = [int(np.abs(plain.Run(None, _Face(c), c)[0].astype(np.int16)
                        - auto.Run(None, _Face(c), c)[0].astype(np.int16)).max()) for c in crops]
    print(f"[sim] max pixel difference auto vs plain over 32 faces: {max(diffs)} (of 255)", flush=True)
    a_ms, b_ms = [], []
    for r in range(4):
        order = ((plain, a_ms), (auto, b_ms)) if r % 2 == 0 else ((auto, b_ms), (plain, a_ms))
        for p, acc in order:
            acc.append(per_face_ms(p))
    a, b = float(np.median(a_ms)), float(np.median(b_ms))
    print(f"[sim] per face: plain {a:.2f} ms  auto {b:.2f} ms  ({(1 - b / a) * 100:+.1f}% faster)", flush=True)
    print(f"[sim] tune log: {rt.tune_log[-1] if rt.tune_log else None}", flush=True)

print("\n===== second start: a new process reads the saved verdict =====", flush=True)
rt.reset()
called = []
orig = rt.measure
rt.measure = lambda *a, **k: called.append(1) or orig(*a, **k)
again, _ = make("gpen")
print(f"[sim] graphed={again.graphed}  measured again={bool(called)}", flush=True)
