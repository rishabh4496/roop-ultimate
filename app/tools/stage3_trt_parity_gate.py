"""Stage 3 verification gate: FP32 ONNX reference vs the production TensorRT swapper on 20 real crops.

    app/env/Scripts/python.exe tools/stage3_trt_parity_gate.py --models hyperswap,hififace,inswapper --out DIR

Crops are harvested from the clips in MEDIA_DIR (default G:/pinokio/roop-keep): 4 frontal (|yaw| < 15), 4 at
35-55 deg, 4 at 60-85 deg, 4 low-light and 4 bright-highlight. Low-light / highlight crops are the darkest /
most-clipped REAL crops found; when a clip set has none dark or bright enough, the darkest / brightest frontal
crop is tone-mapped and the crop is labelled ``synthetic`` in the report, never passed off as real.

Arms, per model:
  reference   the model FILE on the CUDA EP with TF32 off (FP32 maths), batch 1
  production  FaceSwapInsightFace exactly as a render builds it (`_infer`: pool / IO binding / graph slot,
              TensorRT at the configured trt_precision, the canary and the runtime guard)
  native      (--native) native TensorRT FP16 engines from roop.trt_quant, built twice with the same builder:
              `native_islands` with the FP32 islands (trt_graph_surgery: normalisation, decomposed AdaIN variance,
              GridSample, output head) under PREFER_PRECISION_CONSTRAINTS, and `native_plain` without them, so
              the islands are the only difference. Built into <out>/native_engines, never the app's engine dir.

Every arm is also timed: median ms per call over the crops, one thread, after a warm-up pass.
--crops-cache FILE stores the selected crops (npz) and reuses them, so arms run in separate processes see
the same 20 crops without re-harvesting.

Per crop: MAE and max abs difference of the 8-bit output (what normalize_swap_frame hands the paste), NaN/Inf
count, and the same for the model's mask output when it has one. Gate: every crop MAE < 2.0/255 and zero
non-finite values. Two crops are re-run on the CPU EP to show the reference itself is FP32-faithful.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "tests"))

GATE_MAE = 2.0
BINS = (("frontal", 0, 15), ("yaw45", 35, 55), ("yaw70", 60, 85))


def harvest(media_dir, per_bin=4, stride=6, max_frames=400, size=512):
    """Candidate face crops (aligned to arcface_128 at `size`) with yaw / luminance stats, from real clips."""
    from roop.face_util import get_all_faces, align_crop
    from roop.head_pose import head_pose_from_kps
    clips = sorted(glob.glob(os.path.join(media_dir, "angle.mp4"))) + \
        sorted(glob.glob(os.path.join(media_dir, "single", "*.mp4"))) + \
        sorted(glob.glob(os.path.join(media_dir, "scene", "*.mp4"))) + \
        sorted(glob.glob(os.path.join(media_dir, "double", "*.mp4")))
    cands = []
    for clip in clips:
        cap = cv2.VideoCapture(clip)
        n = 0
        idx = 0
        while n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride:
                continue
            n += 1
            for f in get_all_faces(frame) or []:
                kps = getattr(f, "kps", None)
                if kps is None:
                    continue
                w = float(f.bbox[2] - f.bbox[0])
                if w < 90:
                    continue
                pose = head_pose_from_kps(kps)
                if pose is None:
                    continue
                crop, _ = align_crop(frame, kps, size, "arcface")
                y = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                core = y[size // 4: 3 * size // 4, size // 4: 3 * size // 4]
                cands.append(dict(clip=os.path.relpath(clip, media_dir), frame=idx, yaw=float(pose.yaw),
                                  pitch=float(pose.pitch), luma=float(core.mean()),
                                  clipped=float((core >= 250).mean()), kps=np.asarray(kps).tolist(),
                                  crop=crop))
        cap.release()
    return cands


def select(cands, per_bin=4):
    chosen, used = [], set()

    def take(pool, label, n, key, reverse=False):
        by_clip = {}
        for c in sorted(pool, key=key, reverse=reverse):
            k = (c["clip"], c["frame"])
            if k in used:
                continue
            by_clip.setdefault(c["clip"], []).append(c)
        # round-robin across clips so 4 crops are not 4 neighbouring frames of one clip
        out = []
        while len(out) < n and any(by_clip.values()):
            for clip in list(by_clip):
                if by_clip[clip] and len(out) < n:
                    c = by_clip[clip].pop(0)
                    out.append(c)
                    used.add((c["clip"], c["frame"]))
        for c in out:
            chosen.append(dict(c, label=label, synthetic=False))
        return out

    for label, lo, hi in BINS:
        pool = [c for c in cands if lo <= abs(c["yaw"]) < hi]
        mid = (lo + hi) / 2
        got = take(pool, label, per_bin, key=lambda c: abs(abs(c["yaw"]) - mid))
        if len(got) < per_bin:
            print(f"[gate] only {len(got)} real crops in {label}")
    frontal = [c for c in cands if abs(c["yaw"]) < 25]
    dark = [c for c in frontal if c["luma"] < 60]
    got = take(dark, "lowlight", per_bin, key=lambda c: c["luma"])
    for c in sorted(frontal, key=lambda c: c["luma"])[: per_bin - len(got)]:
        crop = (np.clip((c["crop"].astype(np.float32) / 255.0) ** 2.2 * 0.35, 0, 1) * 255).round().astype(np.uint8)
        chosen.append(dict(c, crop=crop, label="lowlight", synthetic=True))
    bright = [c for c in frontal if c["clipped"] > 0.02]
    got = take(bright, "highlight", per_bin, key=lambda c: c["clipped"], reverse=True)
    for c in sorted(frontal, key=lambda c: -c["luma"])[: per_bin - len(got)]:
        crop = np.clip(c["crop"].astype(np.float32) * 1.7 + 25, 0, 255).round().astype(np.uint8)
        chosen.append(dict(c, crop=crop, label="highlight", synthetic=True))
    return chosen


def to_u8(out_chw, denorm):
    x = np.asarray(out_chw, np.float64)
    if denorm:
        x = (x + 1.0) / 2.0
    return np.clip((x * 255.0).round(), 0, 255)


def compare(ref, test, denorm):
    nonfinite = int((~np.isfinite(np.asarray(test, np.float64))).sum())
    a, b = to_u8(ref, denorm), to_u8(np.nan_to_num(np.asarray(test, np.float64)), denorm)
    d = np.abs(a - b)
    return dict(mae=float(d.mean()), max=float(d.max()), p99=float(np.percentile(d, 99)), nonfinite=nonfinite)


def mask_compare(ref, test):
    if ref is None or test is None:
        return None
    a = np.clip(np.asarray(ref, np.float64), 0, 1) * 255
    t = np.asarray(test, np.float64)
    b = np.clip(np.nan_to_num(t), 0, 1) * 255
    d = np.abs(a - b)
    return dict(mae=float(d.mean()), max=float(d.max()), nonfinite=int((~np.isfinite(t)).sum()))


def run_model(key, crops, source_face, args):
    import onnxruntime as ort
    import roop.globals
    from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace, SWAP_MODELS
    from roop.procmgr_tiling import to_blob
    from roop.face_util import align_crop
    spec = SWAP_MODELS[key]
    size = int(spec["output_size"])
    t0 = time.time()
    p = FaceSwapInsightFace()
    p.Initialize({"devicename": "cuda", "swap_model": key})
    load_s = time.time() - t0
    prov = p.model_swap_insightface.get_providers()
    trt_opts = (p.model_swap_insightface.get_provider_options() or {}).get("TensorrtExecutionProvider", {})
    canary = getattr(p, "swap_canary", None)
    latent = p._compute_source_input(source_face)
    model_path = os.path.join(APP, "models", spec["file"])
    from roop.model_integrity import require_admitted_model_file

    admitted_model_path = require_admitted_model_file(model_path)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ref = ort.InferenceSession(admitted_model_path, so, providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}),
                                                          "CPUExecutionProvider"])
    cpu = ort.InferenceSession(admitted_model_path, so, providers=["CPUExecutionProvider"]) if args.cpu_check else None
    natives = {}
    native_info = {}
    if args.native:
        from roop import trt_quant
        os.environ["ROOP_QUANT_ENGINE_DIR"] = os.path.join(args.out, "native_engines")
        for arm, guard in (("native_islands", True), ("native_plain", False)):
            try:
                os.environ["ROOP_QUANT_ENGINE_DIR"] = os.path.join(args.out, "native_engines", arm)
                t_b = time.time()
                engine, _tier, why = trt_quant.ensure_engine(admitted_model_path, tier="fp16", precision_guard=guard)
                summary = trt_quant.engine_precision_summary(engine, source_path=admitted_model_path)
                natives[arm] = trt_quant.NativeTRTRunner(engine, source_path=admitted_model_path)
                native_info[arm] = dict(engine=str(engine), build_s=round(time.time() - t_b, 1),
                                        rebuilt=why, layer_precisions=summary)
                print(f"[gate] {arm} {key}: {'rebuilt: ' + ', '.join(why) if why else 'cached'} "
                      f"in {time.time() - t_b:.0f}s; layers {summary}", flush=True)
            except Exception as exc:
                native_info[arm] = dict(error=f"{type(exc).__name__}: {exc}")
                print(f"[gate] {arm} unavailable for {key}: {type(exc).__name__}: {exc}", flush=True)
    img_name = p.image_input_name
    emb_name = p.embed_input_name
    from roop.face_util import swap_template_points
    src_pts = swap_template_points(512, "arcface").astype(np.float32)
    feeds = []
    for c in crops:
        # The stored crop is the 512 px arcface_128 view of the frame; re-aligned to this model's size and
        # template. Reference and production see the same blob, which is all a parity check needs.
        crop, _ = align_crop(c["crop"], src_pts, size, p.model_template)
        feeds.append({img_name: to_blob(crop, p.model_mean, p.model_standard_deviation), emb_name: latent})
    arms = {"production": lambda f: p._infer(dict(f))}
    for arm, runner in natives.items():
        arms[arm] = (lambda r: (lambda f: r.run(f)))(runner)
    timing = {}
    outs = {}
    for arm, fn in arms.items():
        try:
            for f in feeds[:3]:
                fn(f)                                         # warm-up
            ms, res = [], []
            for f in feeds:
                t_c = time.perf_counter()
                res.append(fn(f))
                ms.append((time.perf_counter() - t_c) * 1000.0)
            for f in feeds:                                   # two more timed passes, outputs not kept
                for _ in range(2):
                    t_c = time.perf_counter()
                    fn(f)
                    ms.append((time.perf_counter() - t_c) * 1000.0)
            outs[arm] = res
            timing[arm] = dict(median_ms=round(float(np.median(ms)), 3), p90_ms=round(float(np.percentile(ms, 90)), 3))
        except Exception as exc:
            timing[arm] = dict(error=f"{type(exc).__name__}: {exc}")
            print(f"[gate] {arm} {key} failed: {type(exc).__name__}: {exc}", flush=True)
    rows = []
    for i, (c, feed) in enumerate(zip(crops, feeds)):
        r = ref.run(None, feed)
        row = dict(i=i, label=c["label"], synthetic=c["synthetic"], clip=c["clip"], frame=c["frame"],
                   yaw=round(c["yaw"], 1), luma=round(c["luma"], 1))
        for arm, res in outs.items():
            o = res[i]
            row[arm] = compare(r[0][0], o[0][0], p.model_denormalize)
            if len(r) > 1 and r[1].ndim == 4 and len(o) > 1 and np.asarray(o[1]).ndim == 4:
                row[arm + "_mask"] = mask_compare(r[1][0, 0], o[1][0, 0])
        if cpu is not None and i < 2:
            rc = cpu.run(None, feed)
            row["reference_vs_cpu"] = compare(rc[0][0], r[0][0], p.model_denormalize)
        rows.append(row)
    p.Release()

    def summarise(arm):
        have = [r for r in rows if arm in r]
        if not have:
            return None
        worst = max(have, key=lambda r: r[arm]["mae"])
        return dict(max_mae=worst[arm]["mae"], worst=worst["label"],
                    mean_mae=float(np.mean([r[arm]["mae"] for r in have])),
                    max_abs=max(r[arm]["max"] for r in have),
                    nonfinite=sum(r[arm]["nonfinite"] for r in have),
                    gate=bool(worst[arm]["mae"] < GATE_MAE and all(r[arm]["nonfinite"] == 0 for r in have)),
                    **timing.get(arm, {}))
    return dict(model=key, file=spec["file"], providers=prov, load_s=round(load_s, 1),
                trt_fp16=trt_opts.get("trt_fp16_enable"), engine_prefix=trt_opts.get("trt_engine_cache_prefix"),
                canary=None if canary is None else {k: getattr(canary, k, None) for k in ("passed", "ssim", "reason")},
                native=native_info, rows=rows,
                summary=summarise("production"),
                arms={arm: summarise(arm) for arm in outs})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="hyperswap,hififace,inswapper")
    ap.add_argument("--media", default=os.environ.get("ROOP_MEDIA_DIR", "G:/pinokio/roop-keep"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--cpu-check", action="store_true", default=True)
    ap.add_argument("--crops-cache", default=None,
                    help="npz holding the selected crops; written on first use, read afterwards")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from angle_bench import init_pipeline
    g = init_pipeline("tensorrt", args.models.split(",")[0], "None", "None")
    print(f"[gate] trt_precision={g.CFG.trt_precision}")
    from roop.face_util import get_all_faces
    srcs = sorted(glob.glob(os.path.join(APP, "facesets", "*.png")))
    source_face = None
    for s in srcs:
        faces = get_all_faces(cv2.imdecode(np.fromfile(s, np.uint8), cv2.IMREAD_COLOR)) or []
        if faces:
            source_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]))
            break
    if source_face is None:
        sys.exit("no source face found")
    meta_keys = ("label", "synthetic", "clip", "frame", "yaw", "pitch", "luma")
    if args.crops_cache and os.path.isfile(args.crops_cache):
        z = np.load(args.crops_cache, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        crops = [dict(m, crop=z["crops"][i]) for i, m in enumerate(meta)]
        print(f"[gate] {len(crops)} crops from {args.crops_cache}")
    else:
        cands = harvest(args.media)
        crops = select(cands)
        print(f"[gate] {len(cands)} candidate crops -> {len(crops)} selected: "
              + ", ".join(f"{c['label']}{'*' if c['synthetic'] else ''}" for c in crops))
        if args.crops_cache:
            np.savez_compressed(args.crops_cache, crops=np.stack([c["crop"] for c in crops]),
                                meta=json.dumps([{k: c[k] for k in meta_keys} for c in crops]))
    sheet = np.concatenate([cv2.resize(c["crop"], (128, 128)) for c in crops], axis=1)
    cv2.imwrite(os.path.join(args.out, "parity_gate_crops.jpg"), sheet)
    report = dict(trt_precision=g.CFG.trt_precision, gate_mae=GATE_MAE, n_crops=len(crops),
                  crops=[{k: c[k] for k in ("label", "synthetic", "clip", "frame", "yaw", "pitch", "luma")}
                         for c in crops], models=[])
    for key in args.models.split(","):
        res = run_model(key.strip(), crops, source_face, args)
        report["models"].append(res)
        for arm, s in res["arms"].items():
            if s is None:
                continue
            print(f"[gate] {key} {arm}: max MAE {s['max_mae']:.3f}/255 ({s['worst']}), mean {s['mean_mae']:.3f}, "
                  f"max abs {s['max_abs']:.0f}, non-finite {s['nonfinite']}, {s.get('median_ms', '?')} ms/call "
                  f"-> {'PASS' if s['gate'] else 'FAIL'}", flush=True)
        with open(os.path.join(args.out, "parity_gate.json"), "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, default=str)
    print("[gate] wrote", os.path.join(args.out, "parity_gate.json"))


if __name__ == "__main__":
    main()
