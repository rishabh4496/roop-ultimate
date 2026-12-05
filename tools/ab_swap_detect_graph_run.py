"""In-app A/B of the CUDA-graph auto-tune for the face swapper, the ORT face detectors and the masks.

Each arm is the app's own object, built the way the app builds it. Arm A has the graph pinned
off (``ROOP_MODEL_GRAPH=0``); arm B uses the auto-tune, which starts from an empty verdict
cache in a temporary folder, so every network is measured from scratch.

* ``--part swap``: ``FaceSwapInsightFace`` per swap model, with ``ROOP_BATCH_SWAP=0``. That is
  the single-face path, which is what every card under 10 GB runs (a batch-dynamic session is
  never graphed). Both arms get the same inputs through ``_infer``, the call that ``Run``,
  ``RunBatch`` and RealSwap share: real 512 face crops resized and normalised for the model,
  plus fixed unit-norm identities. Reported: the largest output difference, ms per call
  single-threaded, and calls/s with ``--threads`` workers on the processor's own session pool.
* ``--part detect``: buffalo_l's ``FaceAnalysis`` (the default ``scrfd`` engine: detector,
  2d106 landmarks, recognition), the RetinaFace 10g / r50 pools and YOLOFace. Each arm runs
  the same full video frames at 640. Reported: the largest box / keypoint / landmark difference,
  face counts, and ms per frame single-threaded and with ``--threads`` instances.
* ``--part mask``: XSeg, XSeg-3, the occluder and the BiSeNet face parser, each processor's
  ``Run`` on the same real face crops. Reported: the largest mask difference and ms per crop
  single-threaded and with ``--threads`` workers on the processor's own pool.

    app/env/Scripts/python.exe tools/ab_swap_detect_graph_run.py --part swap --provider tensorrt --out swap.json
    app/env/Scripts/python.exe tools/ab_swap_detect_graph_run.py --part detect --provider cuda --only yoloface

Run one part per process: the second arm's sessions should not compete with a previous
model's for VRAM.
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

os.environ.setdefault("ROOP_BATCH_SWAP", "0")   # read at import by FaceSwapInsightFace
os.environ.setdefault("ROOP_DETECTOR_GRAPH", "1")  # detector graphs are opt-in in the app

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(APP), str(APP / "tests"), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

SWAP_MODELS = ["inswapper", "hyperswap_1a", "hyperswap_1b", "hyperswap_1c", "hififace"]
DETECTORS = ["scrfd", "retinaface", "retinaface_r50", "yoloface"]
MASKS = [("xseg", "Mask_XSeg", "Mask_XSeg"), ("xseg3", "Mask_XSeg3", "Mask_XSeg3"),
         ("occluder", "Mask_Occluder", "Mask_Occluder"), ("faceparser", "Mask_FaceParser", "Mask_FaceParser")]
FRAME_CLIPS = ("single/s3.mp4", "double/d4.mp4", "double/d1.mp4", "Love.mp4")


def _pinned_off(fn):
    os.environ["ROOP_MODEL_GRAPH"] = "0"
    try:
        return fn()
    finally:
        os.environ.pop("ROOP_MODEL_GRAPH", None)


def _interleaved(run_a, run_b, rounds, calls):
    ta, tb = [], []
    for r in range(rounds):
        order = ((run_a, ta), (run_b, tb)) if r % 2 == 0 else ((run_b, tb), (run_a, ta))
        for run, acc in order:
            run(2)
            t0 = time.perf_counter()
            run(calls)
            acc.append((time.perf_counter() - t0) / calls * 1e3)
    return statistics.median(ta), statistics.median(tb)


def _threaded(work, threads, seconds=3.0):
    """Calls per second with ``threads`` workers; ``work(i)`` runs one call on worker i."""
    stop = time.perf_counter() + seconds
    counts = [0] * threads

    def loop(i):
        while time.perf_counter() < stop:
            work(i)
            counts[i] += 1
    ts = [threading.Thread(target=loop, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return sum(counts) / seconds


def _diff(a_list, b_list):
    import numpy as np
    d = 0.0
    for a, b in zip(a_list, b_list):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        if a.shape != b.shape:
            return float("inf")
        if a.size:
            d = max(d, float(np.abs(a - b).max()))
    return d


def part_swap(args, crops):
    import cv2
    import numpy as np
    from roop.processors import graph_tune
    from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    rng = np.random.default_rng(3)
    for model in SWAP_MODELS:
        if only and model not in only:
            continue
        row = {"swap_model": model}
        try:
            opts = {"devicename": "cuda", "swap_model": model}
            a = FaceSwapInsightFace()
            _pinned_off(lambda: a.Initialize(dict(opts)))
            b = FaceSwapInsightFace()
            b.Initialize(dict(opts))
            row["graphed"] = bool(b._graph_slots)
            row["tune"] = graph_tune.tune_log[-1] if graph_tune.tune_log else None
            row["provider"] = a.model_swap_insightface.get_providers()[0]
            size = int(b.model_output_size)
            mean = np.asarray(b.model_mean, np.float32).reshape(1, 3, 1, 1)
            std = np.asarray(b.model_standard_deviation, np.float32).reshape(1, 3, 1, 1)
            feeds = []
            ins = {i.name: i for i in a.model_swap_insightface.get_inputs()}
            for c in crops:
                im = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                blob = ((im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0) - mean) / std
                f = {a.image_input_name: np.ascontiguousarray(blob, np.float32)}
                emb_in = ins[a.embed_input_name]
                if len(emb_in.shape) == 2:
                    v = rng.standard_normal((1, int(emb_in.shape[1]))).astype(np.float32)
                    f[a.embed_input_name] = v / np.linalg.norm(v)
                else:
                    f[a.embed_input_name] = np.ascontiguousarray(blob, np.float32)
                feeds.append(f)
            row["max_abs_diff"] = max(_diff(a._infer(f), b._infer(f)) for f in feeds)
            k = [0]

            def runner(p):
                def run(n):
                    for _ in range(n):
                        p._infer(feeds[k[0] % len(feeds)])
                        k[0] += 1
                return run
            pa, pb = _interleaved(runner(a), runner(b), args.rounds, args.calls)
            row.update(A_ms=round(pa, 3), B_ms=round(pb, 3), single_gain=round(1 - pb / pa, 4))
            if args.threads > 1:
                ra = _threaded(lambda i: a._infer(feeds[i % len(feeds)]), args.threads)
                rb = _threaded(lambda i: b._infer(feeds[i % len(feeds)]), args.threads)
                ra2 = _threaded(lambda i: a._infer(feeds[i % len(feeds)]), args.threads)
                rb2 = _threaded(lambda i: b._infer(feeds[i % len(feeds)]), args.threads)
                ra, rb = (ra + ra2) / 2, (rb + rb2) / 2
                row.update(A_calls_s=round(ra, 1), B_calls_s=round(rb, 1),
                           threads_gain=round(rb / ra - 1, 4), threads=args.threads)
            a.Release()
            b.Release()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
        print("[ab]", json.dumps(row, default=str), flush=True)
        rows.append(row)
        gc.collect()
    return rows


def _frames(n):
    import cv2
    import numpy as np
    import fixtures
    out = []
    per = -(-n // len(FRAME_CLIPS))
    for rel in FRAME_CLIPS:
        path = fixtures.clip(rel)
        if not path:
            continue
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for frac in np.linspace(0.05, 0.95, per):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frac * total))
            ok, fr = cap.read()
            if ok:
                out.append(fr)
        cap.release()
    return out[:n]


def _build_detector(engine):
    """(object, detect(frame) -> list of arrays, graphed?) for one engine, built like the app."""
    import numpy as np
    import roop.globals as g
    providers = g.execution_providers
    if engine == "scrfd":
        from roop import face_util
        g.detector_engine = "scrfd"
        fa = face_util._build_face_analyser()
        fa.det_model.input_size = (640, 640)

        def det(frame, fa=fa):
            faces = fa.get(frame)
            faces = sorted(faces, key=lambda f: (float(f.bbox[0]), float(f.bbox[1])))
            return [np.array([f.bbox for f in faces]).reshape(-1, 4),
                    np.array([f.kps for f in faces]).reshape(-1, 5, 2),
                    np.array([getattr(f, "landmark_2d_106", np.zeros((106, 2))) for f in faces]).reshape(-1, 106, 2),
                    np.array([f.normed_embedding for f in faces]).reshape(-1, 512)]
        graphed = [t for t, m in fa.models.items() if type(getattr(m, "session", None)).__name__ == "GraphedSession"]
        return fa, det, graphed
    if engine in ("retinaface", "retinaface_r50"):
        from roop import retinaface
        mt = "r50" if engine == "retinaface_r50" else "10g"
        file = "retinaface_r50.onnx" if mt == "r50" else "retinaface_10g.onnx"
        d = retinaface._build_one(mt, str(APP / "models" / file), providers, file)
        d.det_thresh = 0.5
        if hasattr(d, "nms_thresh"):
            d.nms_thresh = 0.4

        def det(frame, d=d):
            b, k = d.detect(frame, input_size=(640, 640), max_num=0)
            return [b, k if k is not None else np.zeros((0, 5, 2))]
        return d, det, type(d.session).__name__ == "GraphedSession"
    if engine == "yoloface":
        from roop.yoloface import YoloFaceDetector
        d = YoloFaceDetector(providers)

        def det(frame, d=d):
            b, k = d.detect(frame, 640, 0.5)
            return [b, k]
        return d, det, type(d.session).__name__ == "GraphedSession"
    raise ValueError(engine)


def part_detect(args, frames):
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    for engine in DETECTORS:
        if only and engine not in only:
            continue
        row = {"detector": engine}
        try:
            from roop.processors import graph_tune
            n0 = len(graph_tune.tune_log)
            A = [_pinned_off(lambda: _build_detector(engine)) for _ in range(max(1, args.threads))]
            B = [_build_detector(engine) for _ in range(max(1, args.threads))]
            row["graphed"] = B[0][2]
            row["tune"] = graph_tune.tune_log[n0:]
            fa, fb = A[0][1], B[0][1]
            diffs, counts = [], []
            for fr in frames:
                ra, rb = fa(fr), fb(fr)
                counts.append((len(ra[0]), len(rb[0])))
                diffs.append(_diff(ra, rb))
            row["max_abs_diff"] = max(diffs)
            row["faces_A"] = sum(c[0] for c in counts)
            row["faces_B"] = sum(c[1] for c in counts)
            k = [0]

            def runner(fn):
                def run(n):
                    for _ in range(n):
                        fn(frames[k[0] % len(frames)])
                        k[0] += 1
                return run
            pa, pb = _interleaved(runner(fa), runner(fb), args.rounds, max(8, args.calls // 2))
            row.update(A_ms=round(pa, 3), B_ms=round(pb, 3), single_gain=round(1 - pb / pa, 4))
            if args.threads > 1:
                rates = {"A": [], "B": []}
                for _ in range(2):
                    for arm, objs in (("A", A), ("B", B)):
                        rates[arm].append(_threaded(lambda i, o=objs: o[i][1](frames[i % len(frames)]),
                                                    args.threads))
                ra, rb = statistics.mean(rates["A"]), statistics.mean(rates["B"])
                row.update(A_frames_s=round(ra, 1), B_frames_s=round(rb, 1),
                           threads_gain=round(rb / ra - 1, 4), threads=args.threads)
            del A, B
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
        print("[ab]", json.dumps(row, default=str), flush=True)
        rows.append(row)
        gc.collect()
    return rows


def part_mask(args, crops):
    import importlib
    from roop.processors import graph_tune
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    for key, mod, cls in MASKS:
        if only and key not in only:
            continue
        row = {"mask": key}
        try:
            klass = getattr(importlib.import_module(f"roop.processors.{mod}"), cls)
            n0 = len(graph_tune.tune_log)
            a = klass()
            _pinned_off(lambda: a.Initialize({"devicename": "cuda"}))
            b = klass()
            b.Initialize({"devicename": "cuda"})
            row["tune"] = graph_tune.tune_log[n0:]
            sess = next(v for v in vars(b).values()
                        if type(v).__name__ in ("GraphedSession", "InferenceSession"))
            row["graphed"] = type(sess).__name__ == "GraphedSession" and sess.graphed
            row["max_abs_diff"] = max(_diff([a.Run(c, "")], [b.Run(c, "")]) for c in crops)
            k = [0]

            def runner(p):
                def run(n):
                    for _ in range(n):
                        p.Run(crops[k[0] % len(crops)], "")
                        k[0] += 1
                return run
            pa, pb = _interleaved(runner(a), runner(b), args.rounds, args.calls)
            row.update(A_ms=round(pa, 3), B_ms=round(pb, 3), single_gain=round(1 - pb / pa, 4))
            if args.threads > 1:
                rates = {"A": [], "B": []}
                for _ in range(2):
                    for arm, p in (("A", a), ("B", b)):
                        rates[arm].append(_threaded(lambda i, p=p: p.Run(crops[i % len(crops)], ""),
                                                    args.threads))
                ra, rb = statistics.mean(rates["A"]), statistics.mean(rates["B"])
                row.update(A_calls_s=round(ra, 1), B_calls_s=round(rb, 1),
                           threads_gain=round(rb / ra - 1, 4), threads=args.threads)
            a.Release()
            b.Release()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
        print("[ab]", json.dumps(row, default=str), flush=True)
        rows.append(row)
        gc.collect()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", required=True, choices=("swap", "detect", "mask"))
    ap.add_argument("--provider", default="tensorrt", choices=("tensorrt", "cuda"))
    ap.add_argument("--only", default="")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--calls", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import angle_bench as ab
    ab.init_pipeline(args.provider, "hyperswap", None, None, sync_config=True)
    from roop.processors import graph_tune
    tmp = tempfile.mkdtemp(prefix="graph_ab_")
    graph_tune._cache_file = lambda name, ident: os.path.join(tmp, f"{name}_graph_{ident}.json")
    graph_tune.reset()
    if args.part in ("swap", "mask"):
        import bench_restorer_batch as brb
        crops = brb.collect_crops(16, cache=str(APP / "output" / "gpen256_bench_crops.npz"))
        rows = part_swap(args, crops) if args.part == "swap" else part_mask(args, crops)
    else:
        rows = part_detect(args, _frames(24))
    if args.out:
        Path(args.out).write_text(json.dumps({"provider": args.provider, "part": args.part,
                                              "rows": rows}, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
