"""Stage 3 geometry probe: where the swap net puts the face's landmarks, against where the target's are.

    app/env/Scripts/python.exe tools/stage3_geometry_probe.py --crops-cache X.npz [--clips a.mp4,b.mp4] --out DIR
                                                             [--warp]   # also evaluate roop.dense_warp

For each real face crop: the production alignment (5-point similarity, arcface_128 at the model size), the
production swapper (FaceSwapInsightFace.Run, live config through angle_bench.init_pipeline), then the 68-point
(1k3d68) and 106-point (2d106det) landmark nets run on the TARGET crop and on the SWAP crop with the same box.
Same net, same box, same crop space on both sides, so a detector's own bias cancels and what is left is what
the swap net moved. Reported per pose bin and per region of the 68-point layout, in pixels of the model crop
and as a fraction of the inter-ocular distance.

--warp evaluates `roop.dense_warp` the honest way: the warp is DRIVEN by the 68-point net and SCORED by the
106-point net (a different network), so a residual that drops only because the driver moved its own points to
its own targets does not count. Identity (w600k cosine to the source) is reported before and after the warp.
It also writes a contact sheet (target | swap | warped swap).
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

REGIONS_68 = {"jaw": range(0, 17), "brows": range(17, 27), "nose": range(27, 36), "eyes": range(36, 48),
              "mouth": range(48, 68)}
BINS = (("frontal", 0, 20), ("yaw20_40", 20, 40), ("yaw40_60", 40, 60), ("yaw60_85", 60, 85))


def _bin(yaw):
    a = abs(yaw)
    for name, lo, hi in BINS:
        if lo <= a < hi:
            return name
    return "other"


def harvest_clips(clips, stride, max_frames, size=512):
    from roop.face_util import get_all_faces, align_crop
    from roop.head_pose import head_pose_from_kps
    out = []
    for clip in clips:
        cap = cv2.VideoCapture(clip)
        idx = n = 0
        while n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride:
                continue
            n += 1
            for f in get_all_faces(frame) or []:
                if float(f.bbox[2] - f.bbox[0]) < 110 or getattr(f, "kps", None) is None:
                    continue
                pose = head_pose_from_kps(f.kps)
                if pose is None:
                    continue
                crop, _ = align_crop(frame, f.kps, size, "arcface")
                out.append(dict(clip=os.path.basename(clip), frame=idx, yaw=float(pose.yaw), crop=crop))
        cap.release()
    return out


class Probe:
    def __init__(self, swap_model):
        from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace
        from roop import face_util
        self.fu = face_util
        self.p = FaceSwapInsightFace()
        self.p.Initialize({"devicename": "cuda", "swap_model": swap_model})
        self.size = int(self.p.model_output_size)
        fa = face_util.get_face_analyser()
        self.lm68 = getattr(fa, "lm68_model", None) or fa.models.get("landmark_3d_68")
        self.lm106 = fa.models.get("landmark_2d_106")
        self.rec = fa.models.get("recognition")
        if self.lm68 is None or self.lm106 is None:
            raise SystemExit("landmark models unavailable")

    def target(self, crop512):
        faces = self.fu.get_all_faces(crop512) or []
        if not faces:
            return None
        c = np.array([256.0, 256.0])
        return min(faces, key=lambda f: np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - c))

    def landmarks(self, img, bbox, kps):
        from insightface.app.common import Face
        out = {}
        for name, model, key in (("68", self.lm68, "landmark_3d_68"), ("106", self.lm106, "landmark_2d_106")):
            f = Face(bbox=np.asarray(bbox, np.float32), kps=np.asarray(kps, np.float32), det_score=1.0)
            model.get(img, f)
            out[name] = np.asarray(f[key], np.float64)[:, :2]
        return out

    def identity(self, img, kps):
        from insightface.app.common import Face
        f = Face(bbox=np.array([0, 0, img.shape[1], img.shape[0]], np.float32),
                 kps=np.asarray(kps, np.float32), det_score=1.0)
        self.rec.get(img, f)
        e = np.asarray(f.embedding, np.float64)
        return e / np.linalg.norm(e)

    def swap(self, source_face, target_face, crop):
        from roop.procmgr_tiling import to_blob
        blob = to_blob(crop, self.p.model_mean, self.p.model_standard_deviation)
        out = np.asarray(self.p.Run(source_face, target_face, blob))
        out = out.transpose(1, 2, 0)
        if self.p.model_denormalize:
            out = (out + 1.0) / 2.0
        return np.clip((out * 255.0).round(), 0, 255)[:, :, ::-1].astype(np.uint8)


def residuals(a, b, iod):
    d = np.linalg.norm(a - b, axis=1)
    return {r: dict(px=float(d[list(idx)].mean()), iod=float(d[list(idx)].mean() / iod)) for r, idx in REGIONS_68.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops-cache")
    ap.add_argument("--clips", default="")
    ap.add_argument("--media", default=os.environ.get("ROOP_MEDIA_DIR", "G:/pinokio/roop-keep"))
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=60)
    ap.add_argument("--swap-model", default="hyperswap")
    ap.add_argument("--warp", action="store_true")
    ap.add_argument("--regions", default="", help="comma list of dense_warp regions (jaw,mouth,nose,eyes,brows); "
                                                  "empty = all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from angle_bench import init_pipeline
    init_pipeline("tensorrt", args.swap_model, "None", "None")
    from roop.face_util import estimate_norm, get_all_faces

    src = None
    for s in sorted(glob.glob(os.path.join(APP, "facesets", "*.png"))):
        faces = get_all_faces(cv2.imdecode(np.fromfile(s, np.uint8), cv2.IMREAD_COLOR)) or []
        if faces:
            src = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
            break
    if src is None:
        sys.exit("no source face")
    items = []
    if args.crops_cache and os.path.isfile(args.crops_cache):
        z = np.load(args.crops_cache, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        items += [dict(clip=m["clip"], frame=m["frame"], yaw=m["yaw"], crop=z["crops"][i]) for i, m in enumerate(meta)]
    clips = [c if os.path.isabs(c) else os.path.join(args.media, c) for c in args.clips.split(",") if c]
    items += harvest_clips(clips, args.stride, args.max_frames)
    print(f"[geo] {len(items)} crops", flush=True)

    pr = Probe(args.swap_model)
    S = pr.size
    src_id = np.asarray(src.normed_embedding, np.float64)
    warp = None
    regions = tuple(r for r in args.regions.split(",") if r) or None
    if args.warp:
        from roop import dense_warp
        warp = dense_warp
    rows, sheet = [], []
    t0 = time.time()
    for it in items:
        tf = pr.target(it["crop"])
        if tf is None:
            continue
        M = estimate_norm(tf.kps, S, pr.p.model_template)
        tgt = cv2.warpAffine(it["crop"], M, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        box = np.array(tf.bbox, np.float64).reshape(2, 2)
        box = box @ M[:, :2].T + M[:, 2]
        bbox = np.concatenate([box.min(0), box.max(0)])
        kps = np.asarray(tf.kps, np.float64) @ M[:, :2].T + M[:, 2]
        sw = pr.swap(src, tf, tgt)
        lt, ls = pr.landmarks(tgt, bbox, kps), pr.landmarks(sw, bbox, kps)
        iod = float(np.linalg.norm(lt["68"][36:42].mean(0) - lt["68"][42:48].mean(0)))
        row = dict(clip=it["clip"], frame=it["frame"], yaw=round(it["yaw"], 1), bin=_bin(it["yaw"]), iod=iod,
                   r68=residuals(ls["68"], lt["68"], iod),
                   r106=float(np.linalg.norm(ls["106"] - lt["106"], axis=1).mean()),
                   r106_contour=float(np.linalg.norm(ls["106"][:33] - lt["106"][:33], axis=1).mean()),
                   target68=(lt["68"] / S).tolist(),
                   swap68=(ls["68"] / S).tolist(),
                   id_swap=float(pr.identity(sw, kps) @ src_id))
        if warp is not None:
            t_w = time.perf_counter()
            res = warp.dense_piecewise_warp(sw, ls["68"], lt["68"], yaw_deg=it["yaw"], force=True,
                                            regions=regions)
            row["warp_ms"] = (time.perf_counter() - t_w) * 1000.0
            ww = res.image
            lw = pr.landmarks(ww, bbox, kps)
            row["warp_applied"] = bool(res.applied)
            row["warp_reason"] = res.reason
            row["w_r68"] = residuals(lw["68"], lt["68"], iod)
            row["w_r106"] = float(np.linalg.norm(lw["106"] - lt["106"], axis=1).mean())
            row["w_r106_contour"] = float(np.linalg.norm(lw["106"][:33] - lt["106"][:33], axis=1).mean())
            row["id_warp"] = float(pr.identity(ww, kps) @ src_id)
            if len(sheet) < 24 and abs(it["yaw"]) >= 35:
                sheet.append(np.concatenate([tgt, sw, ww], axis=1))
        rows.append(row)
    print(f"[geo] {len(rows)} faces in {time.time() - t0:.0f}s", flush=True)

    summary = {}
    for name, _, _ in BINS:
        rs = [r for r in rows if r["bin"] == name]
        if not rs:
            continue
        s = dict(n=len(rs), id_swap=float(np.mean([r["id_swap"] for r in rs])),
                 r106=float(np.mean([r["r106"] for r in rs])),
                 r106_contour=float(np.mean([r["r106_contour"] for r in rs])),
                 **{f"{reg}_px": float(np.mean([r["r68"][reg]["px"] for r in rs])) for reg in REGIONS_68},
                 **{f"{reg}_iod": float(np.mean([r["r68"][reg]["iod"] for r in rs])) for reg in REGIONS_68})
        if warp is not None:
            s.update(w_r106=float(np.mean([r["w_r106"] for r in rs])),
                     w_r106_contour=float(np.mean([r["w_r106_contour"] for r in rs])),
                     id_warp=float(np.mean([r["id_warp"] for r in rs])),
                     warp_ms=float(np.median([r["warp_ms"] for r in rs])),
                     applied=int(sum(r["warp_applied"] for r in rs)),
                     **{f"w_{reg}_px": float(np.mean([r["w_r68"][reg]["px"] for r in rs])) for reg in REGIONS_68})
        summary[name] = s
        print(f"[geo] {name}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                            for k, v in s.items()), flush=True)
    frontal = [np.asarray(r["target68"]) for r in rows if r["bin"] == "frontal"]
    if frontal:
        mean = np.mean(frontal, axis=0)
        summary["canonical68_frontal_mean"] = mean.tolist()
    with open(os.path.join(args.out, "geometry_probe.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(swap_model=args.swap_model, size=S, summary=summary, rows=rows), fh, indent=1)
    if sheet:
        cv2.imwrite(os.path.join(args.out, "dense_warp_sheet.jpg"), np.concatenate(sheet[:12], axis=0))
    print("[geo] wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
