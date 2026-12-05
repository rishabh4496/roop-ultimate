"""TensorRT options for CodeFormer, UltraMax's network and RestoreFormer++: network alone, app providers.

Arms per network (each its own engine, built on first use and cached like the app's):

* ``orig``      the shipped export, the app's provider options today;
* ``w32``       the CodeFormer export with ``w`` as float32 (``codeformer_w32``), same options;
* ``w32_graph`` the same, under a CUDA graph;
* ``l5``        builder optimisation level 5 (``ROOP_TRT_MODEL_BUILD=<stem>:l=5``) on the w32 / RF++ file;
* ``l5_graph``  the same, under a CUDA graph.

Every arm runs the same 12 real 512 face crops through fixed device buffers, interleaved. Reported:
ms per call, the largest difference from ``orig`` and from a CUDA-EP FP32 reference (plus SSIM
against that reference), and, for the graphed arms, whether a changed fidelity weight reaches the
output (graph vs plain at w = 0.9).

    app/env/Scripts/python.exe tools/bench_codeformer_rf_trt.py --only codeformer_fp16 --out x.json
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

NETS = [  # name, policy key, model, input dtype, has w
    ("codeformer", "codeformer", "CodeFormer/CodeFormerv0.1.onnx", "float32", True),
    ("codeformer_fp16", "codeformer_fp16", "CodeFormer/codeformer.fp16.onnx", "float16", True),
    ("restoreformer_pp", "restoreformer_pp", "restoreformer_plus_plus.onnx", "float32", False),
]


def _ssim(a, b):
    import cv2
    import numpy as np
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 2) ** 2, (0.03 * 2) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    sa = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a ** 2
    sb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b ** 2
    sab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="")
    ap.add_argument("--arms", default="orig,w32,w32_graph,l5,l5_graph")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline("tensorrt", "hyperswap", None, None, sync_config=True)
    import cv2
    import numpy as np
    import onnxruntime as ort
    import roop.globals
    import bench_restorer_batch as brb
    from roop.precision_policy import providers_for
    from roop.processors import codeformer_w32, graph_tune
    from roop.utilities import get_onnx_session_options

    crops = brb.collect_crops(12, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    rows = []
    for name, key, rel, dt, has_w in NETS:
        if only and name not in only:
            continue
        orig_path = str(APP / "models" / rel)
        w32_path = codeformer_w32.model_for(orig_path) if has_w else orig_path
        stem = os.path.splitext(os.path.basename(orig_path))[0].lower()
        level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED if dt == "float16" else None
        so = get_onnx_session_options(optimization_level=level)
        xs = [np.ascontiguousarray(lut[cv2.resize(c, (512, 512)).transpose(2, 0, 1)[::-1]][None]).astype(dt)
              for c in crops]
        row = {"network": name, "w32_model": w32_path != orig_path}

        def feeds_for(sess, x, w=0.5):
            f = {sess.get_inputs()[0].name: x}
            if has_w:
                f[sess.get_inputs()[1].name] = np.array(w, dtype=codeformer_w32.fidelity_dtype(sess))
            return f

        # CUDA FP32 reference on the ORIGINAL export
        ref_sess = ort.InferenceSession(orig_path, so, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"})])
        refs = [ref_sess.run(None, feeds_for(ref_sess, x.astype(np.float32 if dt == "float32" else np.float16)))[0].astype(np.float32) for x in xs]
        del ref_sess

        built = {}
        for arm in arms:
            path = orig_path if arm == "orig" else w32_path
            if arm.startswith("w32") and not has_w:
                continue
            env_key = "ROOP_TRT_MODEL_BUILD"
            old = os.environ.get(env_key)
            if arm.startswith("l5"):
                os.environ[env_key] = f"{stem}:l=5"
            try:
                chain, _ = providers_for(key, list(roop.globals.execution_providers), orig_path)
            finally:
                if arm.startswith("l5"):
                    if old is None:
                        os.environ.pop(env_key, None)
                    else:
                        os.environ[env_key] = old
            if arm.endswith("graph"):
                chain = graph_tune.graph_providers(chain)
            t0 = time.perf_counter()
            try:
                s = ort.InferenceSession(path, so, providers=chain)
                s.disable_fallback()
                f0 = feeds_for(s, xs[0])
                outs = graph_tune.probe_outputs(s, f0) if not arm.endswith("graph") else None
                if outs is None:
                    probe = ort.InferenceSession(path, so, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"})])
                    outs = graph_tune.probe_outputs(probe, feeds_for(probe, xs[0]))
                    del probe
                slot = graph_tune.FixedIOSlot(s, f0, outs, 0)
                for _ in range(3):
                    slot.run_many(f0)
                built[arm] = (s, slot)
                row[f"{arm}_build_s"] = round(time.perf_counter() - t0, 1)
                row[f"{arm}_provider"] = s.get_providers()[0]
            except Exception as exc:
                row[f"{arm}_failed"] = f"{type(exc).__name__}: {exc}"[:300]
                print(f"[cf] {name} {arm} failed: {exc}"[:400], flush=True)
        # outputs and fidelity-follow
        outs_by_arm = {}
        for arm, (s, slot) in built.items():
            outs_by_arm[arm] = [slot.run(x).astype(np.float32) for x in xs]
            diffs = [float(np.abs(o - r).max()) for o, r in zip(outs_by_arm[arm], refs)]
            row[f"{arm}_vs_ref_max"] = round(max(diffs), 4)
            row[f"{arm}_vs_ref_ssim_min"] = round(min(_ssim(o[0].transpose(1, 2, 0), r[0].transpose(1, 2, 0))
                                                    for o, r in zip(outs_by_arm[arm], refs)), 5)
        if "orig" in outs_by_arm:
            for arm in outs_by_arm:
                row[f"{arm}_vs_orig_max"] = round(max(float(np.abs(a - b).max()) for a, b in
                                                      zip(outs_by_arm[arm], outs_by_arm["orig"])), 4)
        if has_w:
            for arm in [a for a in built if a.endswith("graph")]:
                plain = arm[:-6]
                if plain not in built:
                    continue
                d = 0.0
                for k in (built[arm][1], built[plain][1]):
                    k.set(k.session.get_inputs()[1].name, np.array(0.9))
                for x in xs[:4]:
                    d = max(d, float(np.abs(built[arm][1].run(x).astype(np.float32)
                                            - built[plain][1].run(x).astype(np.float32)).max()))
                for k in (built[arm][1], built[plain][1]):
                    k.set(k.session.get_inputs()[1].name, np.array(0.5))
                row[f"{arm}_follows_w_maxdiff_at_0.9"] = round(d, 5)
        # timing
        times = {a: [] for a in built}
        order = list(built)
        for r in range(args.rounds):
            for arm in (order if r % 2 == 0 else order[::-1]):
                slot = built[arm][1]
                for x in xs[:2]:
                    slot.run(x)
                t0 = time.perf_counter()
                for k in range(args.calls):
                    slot.run(xs[k % len(xs)])
                times[arm].append((time.perf_counter() - t0) / args.calls * 1e3)
        for arm, v in times.items():
            row[f"{arm}_ms"] = round(statistics.median(v), 3)
        print("[cf]", json.dumps(row), flush=True)
        rows.append(row)
        del built, outs_by_arm
        gc.collect()
    if args.out:
        Path(args.out).write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
