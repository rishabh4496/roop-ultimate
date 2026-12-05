"""Where does a GPEN-256 face go, and which knob moves it?  (GPEN 256 / GPEN 256 Pro probe.)

Three questions, each answered on the user's own provider policy (run with the app stopped):

  split     one thread, production ``Enhance_GPEN`` (size 256): host pre, H2D+network+D2H, host post,
            for a 256 crop (realswap / hyperswap default) and a 512 crop (pixel boost).
  batch     the network alone, GPU-resident IOBinding, batch 1/2/4/8 on a batch-relaxed copy of
            gpen_bfr_256.onnx: does per-face time fall with B on this small network?
  contexts  N worker threads calling the production ``Run()`` through 1, 2 or 4 sessions:
            faces/s of the whole processor, which is what a render sees.

Usage (repo root)::

    app\\env\\Scripts\\python.exe tools/bench_gpen256.py --provider tensorrt --out a.json
    app\\env\\Scripts\\python.exe tools/bench_gpen256.py --provider cuda --out b.json

Crops are real FFHQ-aligned faces (``bench_restorer_batch.collect_crops``), cached to
``app/output/gpen256_bench_crops.npz``.
"""
from __future__ import annotations

import argparse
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


def _ms(samples):
    return round(statistics.median(samples) * 1e3, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", default="tensorrt")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--threads", default="1,4,8,16")
    ap.add_argument("--contexts", default="1,2,4")
    ap.add_argument("--faces", type=int, default=600, help="faces per throughput arm")
    ap.add_argument("--skip", default="", help="comma list of sections to skip (split,batch,contexts)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))

    import angle_bench as ab
    g = ab.init_pipeline(args.provider, "hyperswap", None, None, sync_config=True)

    import cv2
    import numpy as np
    import torch
    import bench_restorer_batch as brb
    from roop.processors.Enhance_GPEN import Enhance_GPEN

    crops512 = brb.collect_crops(32, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
    crops256 = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in crops512]
    result = {"gpu": torch.cuda.get_device_name(0), "provider": args.provider,
              "providers": [p if isinstance(p, str) else p[0] for p in g.execution_providers]}

    os.environ["ROOP_TRT_POOL"] = "0"          # production object with ONE session first
    proc = Enhance_GPEN()
    proc.Initialize({"devicename": "cuda", "size": 256})
    result["active_provider"] = proc.model_gpen.get_providers()[0]
    result["graphed"] = bool(getattr(proc, "graphed", False))
    if args.provider == "tensorrt" and "Tensorrt" not in result["active_provider"]:
        raise SystemExit(f"asked for TensorRT, got {result['active_provider']}")

    # ── split ────────────────────────────────────────────────────────────
    if "split" not in skip:
        sz = 256
        lut = proc._lut
        sess, iob = proc.model_gpen, proc.io_bindings[sz]
        for label, crops in (("crop256", crops256), ("crop512", crops512)):
            for c in crops[:8]:
                proc.Run(None, None, c)
            pre, net, post, total = [], [], [], []
            for i in range(args.iters):
                c = crops[i % len(crops)]
                t0 = time.perf_counter()
                src = c if c.shape[0] == sz else cv2.resize(c, (sz, sz), interpolation=cv2.INTER_CUBIC)
                x = lut[src.transpose(2, 0, 1)[::-1]][None]
                t1 = time.perf_counter()
                if hasattr(iob, "run"):          # gpen256_runtime.FixedIOSlot
                    outs = [iob.run(x)]
                else:
                    iob.bind_cpu_input(proc.name, x)
                    sess.run_with_iobinding(iob)
                    outs = iob.copy_outputs_to_cpu()
                t2 = time.perf_counter()
                hwc = np.ascontiguousarray(outs[0][0][::-1].transpose(1, 2, 0), dtype=np.float32)
                np.maximum(hwc, -1.0, out=hwc)
                res = cv2.convertScaleAbs(hwc, alpha=127.5, beta=127.5)
                from roop.processors.enhance_common import sized
                sized(res, c.shape[1])
                t3 = time.perf_counter()
                pre.append(t1 - t0); net.append(t2 - t1); post.append(t3 - t2); total.append(t3 - t0)
            # whole Run() as shipped
            run = []
            for i in range(args.iters):
                c = crops[i % len(crops)]
                t0 = time.perf_counter()
                proc.Run(None, None, c)
                run.append(time.perf_counter() - t0)
            result[f"split_{label}"] = {"pre_ms": _ms(pre), "h2d_net_d2h_ms": _ms(net),
                                        "post_ms": _ms(post), "sum_ms": _ms(total),
                                        "run_ms": _ms(run)}
            print(label, result[f"split_{label}"], flush=True)

    # ── GPEN 256 Pro split ───────────────────────────────────────────────
    if "prosplit" not in skip:
        from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro
        from roop.processors.enhance_common import looks_collapsed, sized as _sized
        from roop import enhance_blend
        pro = Enhance_GPEN256Pro()
        pro.Initialize({"devicename": "cuda"})
        result["pro_active_provider"] = pro.session.get_providers()[0]

        class _Face:          # what ProcessMgr hands Run(): the plate crop rides on the face
            def __init__(self, img):
                self.aligned_img = img

        for label, crops in (("crop256", crops256), ("crop512", crops512)):
            for c in crops[:8]:
                pro.Run(None, _Face(c), c)
            steps = {k: [] for k in ("pre", "net", "cast_guard", "colour", "freq_blend",
                                     "filter", "sized", "sum")}
            for i in range(args.iters):
                c = crops[i % len(crops)]
                t = [time.perf_counter()]
                S = pro.size
                src = c if c.shape[0] == S else cv2.resize(c, (S, S), interpolation=cv2.INTER_CUBIC)
                x = pro._lut[src.transpose(2, 0, 1)[::-1]][None]
                t.append(time.perf_counter())
                if hasattr(pro.io_binding, "run"):
                    outs = [pro.io_binding.run(x)]
                else:
                    pro.io_binding.bind_cpu_input(pro.in_name, x)
                    pro.session.run_with_iobinding(pro.io_binding)
                    outs = pro.io_binding.copy_outputs_to_cpu()
                t.append(time.perf_counter())
                hwc = np.ascontiguousarray(outs[0][0][::-1].transpose(1, 2, 0), dtype=np.float32)
                np.isfinite(hwc.sum())
                np.maximum(hwc, -1.0, out=hwc)
                r = cv2.convertScaleAbs(hwc, alpha=127.5, beta=127.5)
                looks_collapsed(r, src)
                t.append(time.perf_counter())
                cf = pro._keep_source_colour(r, src)
                t.append(time.perf_counter())
                cf = enhance_blend.frequency_blend(src, cf, weight=0.80, sigma=1.0)
                t.append(time.perf_counter())
                out = pro._enhance_textures_and_sharpness(cf, c, c.shape[1], plate=c)
                t.append(time.perf_counter())
                _sized(out, c.shape[1])
                t.append(time.perf_counter())
                for k, (a, b) in zip(list(steps)[:-1], zip(t, t[1:])):
                    steps[k].append(b - a)
                steps["sum"].append(t[-1] - t[0])
            run = []
            for i in range(args.iters):
                c = crops[i % len(crops)]
                t0 = time.perf_counter()
                pro.Run(None, _Face(c), c)
                run.append(time.perf_counter() - t0)
            row = {f"{k}_ms": _ms(v) for k, v in steps.items()}
            row["run_ms"] = _ms(run)
            result[f"prosplit_{label}"] = row
            print("pro", label, row, flush=True)
        pro.Release()

    # ── batch ────────────────────────────────────────────────────────────
    if "batch" not in skip:
        import onnx
        import onnxruntime as ort
        from roop.precision_policy import providers_for
        from roop.processors.FaceSwapInsightFace import _relax_batch_dim
        model_path = str(APP / "models" / "gpen_bfr_256.onnx")
        work = Path(tempfile.mkdtemp(prefix="gpen256_batch_"))
        dyn = work / "gpen256_dynamic.onnx"
        m = onnx.load(model_path)
        _relax_batch_dim(m)
        del m.graph.value_info[:]
        onnx.save(m, str(dyn))
        provs = providers_for("gpen_256", g.execution_providers, str(dyn))[0]
        s = ort.InferenceSession(str(dyn), ort.SessionOptions(), providers=provs)
        result["batch_provider"] = s.get_providers()[0]
        x_all = np.stack([proc._lut[c.transpose(2, 0, 1)[::-1]] for c in crops256]).astype(np.float32)
        in_name, out_name = s.get_inputs()[0].name, s.get_outputs()[0].name
        b1_ref = None
        for b in (1, 2, 4, 8):
            xt = torch.from_numpy(x_all[:b]).cuda().contiguous()
            yt = torch.empty((b, 3, 256, 256), dtype=torch.float32, device="cuda")
            io = s.io_binding()
            io.bind_input(in_name, "cuda", 0, np.float32, tuple(xt.shape), xt.data_ptr())
            io.bind_output(out_name, "cuda", 0, np.float32, tuple(yt.shape), yt.data_ptr())
            for _ in range(10):
                s.run_with_iobinding(io)
            torch.cuda.synchronize()
            n = max(20, args.iters // b)
            t0 = time.perf_counter()
            for _ in range(n):
                s.run_with_iobinding(io)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n
            y = yt.cpu().numpy()
            if b == 1:
                b1_ref = y[0]
            diff = float(np.abs(y[0] - b1_ref).max())
            result[f"batch_b{b}"] = {"ms_per_call": round(dt * 1e3, 3),
                                     "ms_per_face": round(dt * 1e3 / b, 3),
                                     "face0_max_abs_diff_vs_b1": diff}
            print(f"batch b{b}", result[f"batch_b{b}"], flush=True)
        del s

    # ── contexts ─────────────────────────────────────────────────────────
    if "contexts" not in skip:
        from roop import session_pool
        crops = crops256
        for nctx in [int(v) for v in args.contexts.split(",")]:
            proc.Release()
            session_pool._pool_cache.clear()
            os.environ["ROOP_TRT_POOL"] = str(nctx if nctx > 1 else 0)
            os.environ["ROOP_VRAM_GB"] = "24"     # lift the VRAM tier cap: the arm sets the count
            p = Enhance_GPEN()
            p.Initialize({"devicename": "cuda", "size": 256, "pool_size": nctx})
            got = p.pool.size if getattr(p, "pool", None) is not None else 1
            for nthr in [int(v) for v in args.threads.split(",")]:
                per = args.faces // nthr
                barrier = threading.Barrier(nthr + 1)

                def work(k):
                    barrier.wait()
                    for i in range(per):
                        p.Run(None, None, crops[(k * 7 + i) % len(crops)])

                for i in range(16):
                    p.Run(None, None, crops[i % len(crops)])
                ths = [threading.Thread(target=work, args=(k,)) for k in range(nthr)]
                for t in ths:
                    t.start()
                barrier.wait()
                t0 = time.perf_counter()
                for t in ths:
                    t.join()
                dt = time.perf_counter() - t0
                key = f"ctx{nctx}_thr{nthr}"
                result[key] = {"contexts_built": got, "faces_per_s": round(per * nthr / dt, 1)}
                print(key, result[key], flush=True)
            p.Release()
        os.environ.pop("ROOP_VRAM_GB", None)

    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
