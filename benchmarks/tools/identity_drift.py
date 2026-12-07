"""identity_drift.py <video_a> <video_b> [--start N] [--end N] [--stride N]

ArcFace identity drift between two renders of the same clip: decode the same sampled frames from both, detect and
embed every face with an independent buffalo_l (RetinaFace det_10g + w600k), pair faces across the two videos by
bbox IoU >= 0.5, and report drift = 1 - cosine(embedding_a, embedding_b) per paired face.

Run it on (change vs baseline) and on (baseline vs a second baseline render) - the second is the null control:
renders of this pipeline are not bit-reproducible run to run, so a drift figure means something only next to it.
Run with the app's python from the repo root:  app/env/Scripts/python.exe benchmarks/tools/identity_drift.py a.mp4 b.mp4
"""
import argparse
import os
import sys

import cv2
import numpy as np

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app")


def frames(path, idx):
    cap = cv2.VideoCapture(path)
    want = set(idx)
    out = {}
    i = 0
    while want:
        ok, img = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = img
            want.discard(i)
        i += 1
    cap.release()
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--start", type=int, default=800)
    ap.add_argument("--end", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()

    from insightface.app import FaceAnalysis
    fa = FaceAnalysis(name="buffalo_l", root=os.path.join(APP, "models", ".."),
                      allowed_modules=["detection", "recognition"],
                      providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    fa.prepare(ctx_id=0, det_size=(640, 640))

    idx = list(range(args.start, args.end, args.stride))
    fa_frames, fb_frames = frames(args.a, idx), frames(args.b, idx)
    drift, unpaired = [], 0
    for i in idx:
        if i not in fa_frames or i not in fb_frames:
            continue
        da = fa.get(fa_frames[i])
        db = fa.get(fb_frames[i])
        used = set()
        for f in da:
            best, bj = 0.0, None
            for j, g in enumerate(db):
                if j in used:
                    continue
                v = iou(f.bbox, g.bbox)
                if v > best:
                    best, bj = v, j
            if bj is None or best < 0.5:
                unpaired += 1
                continue
            used.add(bj)
            ea, eb = f.normed_embedding, db[bj].normed_embedding
            drift.append(1.0 - float(np.dot(ea, eb)))
        unpaired += len(db) - len(used)
    d = np.asarray(drift, dtype=np.float64)
    print(f"frames sampled {len(idx)} | faces paired {d.size} | unpaired {unpaired}")
    if d.size:
        print(f"identity drift (1 - cos): mean {d.mean():.5f}  p50 {np.median(d):.5f}  "
              f"p95 {np.percentile(d, 95):.5f}  max {d.max():.5f}  share > 0.005: {100.0 * (d > 0.005).mean():.1f}%")


if __name__ == "__main__":
    sys.exit(main())
