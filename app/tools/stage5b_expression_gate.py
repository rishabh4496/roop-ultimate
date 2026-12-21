"""Stage 5B verification gate: does the swapped face follow the target's blinks, gaze and mouth, without flicker?

    app/env/Scripts/python.exe tools/stage5b_expression_gate.py --out DIR [--label NAME] [--glob K=V ...]

THE CLIP (built once, DIR/../stage5b_expression_clip.mp4): 1280x720, 25 fps CFR, hard cuts between segments, each
segment letterboxed into the frame:

    talking + glance    Monica Bellucci .mp4 476-536   (talking close-up, eyes moving)
    talking             Monica Bellucci .mp4 1203-1232
    side glances        Monica Bellucci .mp4 1236-1335 (long sideways looks)
    fast head motion    Monica Bellucci .mp4 840-900   (head turns, hand at the face)
    blinks / wink       roop-keep/expression/*_3.mp4 0-260 (blinks, a wink, a laugh, brow raises)
    mouth               roop-keep/expression/*_4.mp4 60-260 (tongue, smiles, laughs, brow raises)

THE RENDER: the Stage 5 gate's (`stage5_gate.render_all_faces`): the live config through the real 3-stage batch
path, `swap_mode = "all"`, the regression source face. Arms differ only by `--glob` (roop.globals) / `--enhancer`.

GRADED per frame, on the target frame and the output frame both cropped with the TARGET's own alignment (one
geometry for both), with LivePortrait's 203-point landmarker (as `tests/expression_eye_bench.py`):

  lid_err / lid_corr   eye opening (calc_eye_close_ratio), |out - target| and the Pearson correlation of the two
                       series: blink sync.
  blink_hit / false    of the frames where the target's eyes are closed (< 0.15) the share closed in the output,
                       and closed-in-output frames where the target's were open.
  lid_lag              the shift (frames, -3..3) that best aligns the output's eye series with the target's.
  pupil_err / corr     dark-iris centroid along the eye's corner axis, open eyes only: a horizontal gaze proxy.
  mouth_err / corr     lip opening (calc_lip_close_ratio).
  mouth_pos            |mouth centre(out) - mouth centre(target)| in the 224 crop, px: where the mouth sits.
  mouth_slide          |d centre(out) - d centre(target)| frame to frame, px: the mouth moving over the face
                       when the target's does not (the "slide" the brief names).
  tfi                  Temporal Flicker Index = motion-compensated high-band change in the face box, output over
                       target (the Stage 5 gate's flicker, as a ratio). The brief's bar: <= 1.15.
  id_src               cosine of the output face to the source identity (what the transfer costs).
"""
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
sys.path.insert(0, os.path.join(APP, "tools"))
os.chdir(APP)

import stage5_gate as s5  # noqa: E402

MEDIA = os.environ.get("ROOP_MEDIA_DIR", "G:/pinokio/roop-keep")
W, H, FPS = 1280, 720, 25
CLOSED = 0.15
MIN_FACE = 100        # px: smaller target faces are not graded (a 224 landmark crop of them is upsampled noise)
SEGMENTS = (("Monica Bellucci .mp4", 476, 536, "talk_glance"),
            ("Monica Bellucci .mp4", 1203, 1232, "talk"),
            ("Monica Bellucci .mp4", 1236, 1335, "glance"),
            ("Monica Bellucci .mp4", 840, 900, "head_motion"),
            ("expression/*_3.mp4", 0, 260, "blink"),
            ("expression/*_4.mp4", 60, 260, "mouth"))


def _letterbox(img):
    h, w = img.shape[:2]
    k = min(W / w, H / h)
    nw, nh = int(round(w * k)), int(round(h * k))
    out = np.zeros((H, W, 3), np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return out


def build_clip(path):
    """The gate clip and its segment table [(name, first, last)] in clip frames."""
    meta = path + ".json"
    if os.path.isfile(path) and os.path.isfile(meta):
        return path, json.load(open(meta))
    import subprocess
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "12", "-preset", "medium",
                             "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    table, n = [], 0
    for rel, a, b, name in SEGMENTS:
        src = sorted(glob.glob(os.path.join(MEDIA, rel)))[0]
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        first = n
        for _ in range(a, b + 1):
            ok, fr = cap.read()
            if not ok:
                break
            proc.stdin.write(_letterbox(fr).tobytes())
            n += 1
        cap.release()
        table.append((name, first, n - 1))
    proc.stdin.close()
    proc.wait()
    json.dump(table, open(meta, "w"))
    return path, table


def _ratio(p, a, b, c, d):
    return float(np.linalg.norm(p[a] - p[b]) / (np.linalg.norm(p[c] - p[d]) + 1e-6))


class Grader:
    def __init__(self):
        from roop.model_integrity import require_admitted_model_file
        import onnxruntime as ort
        from insightface import model_zoo

        lm_path = require_admitted_model_file(os.path.join(APP, "models", "liveportrait", "landmark.onnx"))
        det_path = require_admitted_model_file(os.path.join(APP, "models", "buffalo_l", "det_10g.onnx"))
        rec_path = require_admitted_model_file(os.path.join(APP, "models", "buffalo_l", "w600k_r50.onnx"))
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.lm = ort.InferenceSession(lm_path, providers=providers)
        # Load only the two admitted ONNX files directly; FaceAnalysis globs every *.onnx in buffalo_l/.
        self.det = model_zoo.get_model(det_path, providers=["CUDAExecutionProvider"])
        self.rec = model_zoo.get_model(rec_path, providers=["CUDAExecutionProvider"])
        if self.det is None or self.rec is None:
            raise RuntimeError("failed to initialize admitted detection/recognition models")
        self.det.prepare(ctx_id=0, input_size=(640, 640))
        self.rec.prepare(ctx_id=0)

    def biggest(self, frame):
        from insightface.app.common import Face
        bboxes, kpss = self.det.detect(frame, max_num=0, metric="default")
        if bboxes.shape[0] == 0:
            return None
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        best = int(np.argmax(areas))
        face = Face(bbox=bboxes[best, :4], kps=kpss[best] if kpss is not None else None,
                    det_score=float(bboxes[best, 4]))
        self.rec.get(frame, face)
        return face

    @staticmethod
    def crop(frame, kps):
        from roop.face_util import estimate_norm
        M = estimate_norm(np.asarray(kps, np.float32), 224, "arcface")
        return cv2.warpAffine(frame, M, (224, 224), borderMode=cv2.BORDER_REPLICATE)

    def points(self, crop):
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return self.lm.run(None, {"input": x})[2].reshape(-1, 2) * 224

    @staticmethod
    def pupil(crop, p, lo, a, b):
        poly = p[lo:lo + 24].astype(np.int32)
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        vals = gray[mask > 0]
        if vals.size < 12:
            return None
        w = np.maximum(0.0, np.percentile(vals, 30) - gray) * (mask > 0)
        tot = float(w.sum())
        if tot < 1e-3:
            return None
        ys, xs = np.indices(w.shape)
        c = np.array([(xs * w).sum() / tot, (ys * w).sum() / tot], np.float32)
        ax = p[b] - p[a]
        return float(np.dot(c - p[a], ax) / (np.dot(ax, ax) + 1e-6))

    def grade(self, crop):
        p = self.points(crop)
        el, er = _ratio(p, 6, 18, 0, 12), _ratio(p, 30, 42, 24, 36)
        return dict(eye=(el + er) / 2, el=el, er=er,
                    mouth=_ratio(p, 90, 102, 48, 66),
                    mc=p[[48, 66, 90, 102]].mean(axis=0),
                    pl=self.pupil(crop, p, 0, 0, 12) if el >= CLOSED else None,
                    pr=self.pupil(crop, p, 24, 24, 36) if er >= CLOSED else None)


def _corr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.size < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def target_track(grader, clip, cache):
    """Per frame: the target's biggest face kps + box (None when no face), cached beside the clip."""
    if os.path.isfile(cache):
        return [None if t is None else {k: np.asarray(v, np.float32) for k, v in t.items()}
                for t in json.load(open(cache))]
    out = []
    cap = cv2.VideoCapture(clip)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        f = grader.biggest(fr)
        out.append(None if f is None or float(f.det_score) < 0.5 else {"kps": f.kps, "bbox": f.bbox})
    # (a face under MIN_FACE is dropped in analyse(), so the cache keeps every detection)
    cap.release()
    json.dump([None if t is None else {k: v.tolist() for k, v in t.items()} for t in out], open(cache, "w"))
    return out


def analyse(grader, clip, output, track, table, src_embed):
    S, O = s5.Stream(clip), s5.Stream(output)
    n = min(s5.count_frames(clip), s5.count_frames(output))
    seg_of = {}
    for name, a, b in table:
        for i in range(a, b + 1):
            seg_of[i] = name
    rows, fl_out, fl_src = [], [], []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    prev = None
    for i in range(n):
        t = track[i] if i < len(track) else None
        if t is not None and float(t["bbox"][2] - t["bbox"][0]) < MIN_FACE:
            t = None
        si, oi = S.get(i), O.get(i)
        if t is None:
            prev = None
            continue
        tg = grader.grade(grader.crop(si, t["kps"]))
        og = grader.grade(grader.crop(oi, t["kps"]))
        x1, y1, x2, y2 = [max(0, int(v)) for v in t["bbox"]]
        swapped = float(np.abs(oi[y1:y2, x1:x2].astype(np.int16) - si[y1:y2, x1:x2]).mean()) > s5.CHANGED_MAD
        of = grader.biggest(oi)
        ident = None
        if of is not None and src_embed is not None:
            a = np.asarray(of.normed_embedding, np.float32)
            ident = float(np.dot(a, src_embed) / (np.linalg.norm(a) * np.linalg.norm(src_embed) + 1e-9))
        pe = [abs(og[k] - tg[k]) for k in ("pl", "pr") if og[k] is not None and tg[k] is not None]
        r = dict(i=i, seg=seg_of.get(i), swapped=swapped, t_eye=tg["eye"], o_eye=og["eye"],
                 t_closed=min(tg["el"], tg["er"]) < CLOSED, o_closed=min(og["el"], og["er"]) < CLOSED,
                 t_mouth=tg["mouth"], o_mouth=og["mouth"], mouth_pos=float(np.linalg.norm(og["mc"] - tg["mc"])),
                 t_pup=np.mean([tg[k] for k in ("pl", "pr") if tg[k] is not None]) if pe else None,
                 o_pup=np.mean([og[k] for k in ("pl", "pr") if og[k] is not None]) if pe else None,
                 pupil_err=float(np.mean(pe)) if pe else None, id_src=ident, slide=None)
        if prev is not None and prev["seg"] == r["seg"] and prev["i"] == i - 1:
            r["slide"] = float(np.linalg.norm((og["mc"] - prev["o_mc"]) - (tg["mc"] - prev["t_mc"])))
            sp, op = S.get(i - 1), O.get(i - 1)
            bx1, by1, bx2, by2 = s5._expand((x1, y1, x2, y2), si.shape[1], si.shape[0], 1.0)
            if bx2 - bx1 >= 64 and by2 - by1 >= 64:
                g_prev = cv2.cvtColor(sp[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
                g_cur = cv2.cvtColor(si[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
                flow = dis.calc(g_cur, g_prev, None)
                gy, gx = np.mgrid[0:by2 - by1, 0:bx2 - bx1].astype(np.float32)
                mx, my = gx + flow[..., 0], gy + flow[..., 1]

                def mc(cur_f, prev_f):
                    cur = cv2.cvtColor(cur_f[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    pv = cv2.cvtColor(prev_f[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    warped = cv2.remap(pv, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    return float(np.abs(s5._hf(cur) - s5._hf(warped))[6:-6, 6:-6].mean())
                fl_out.append(mc(oi, op))
                fl_src.append(mc(si, sp))
        r["o_mc"], r["t_mc"] = og["mc"], tg["mc"]
        rows.append(r)
        prev = r
    S.close()
    O.close()
    return rows, fl_out, fl_src


def summarise(rows, fl_out, fl_src, segs=None):
    rs = [r for r in rows if segs is None or r["seg"] in segs]
    if not rs:
        return {}
    closed = [r for r in rs if r["t_closed"]]
    pup = [r for r in rs if r["pupil_err"] is not None]
    t_eye, o_eye = np.array([r["t_eye"] for r in rs]), np.array([r["o_eye"] for r in rs])
    lags = {k: _corr(t_eye[max(0, -k):len(t_eye) - max(0, k)], o_eye[max(0, k):len(o_eye) - max(0, -k)])
            for k in range(-3, 4)}
    ids = [r["id_src"] for r in rs if r["id_src"] is not None]
    slides = [r["slide"] for r in rs if r["slide"] is not None]
    out = dict(frames=len(rs), swapped=sum(r["swapped"] for r in rs),
               lid_err=float(np.mean(np.abs(o_eye - t_eye))), lid_corr=_corr(t_eye, o_eye),
               lid_lag=max(lags, key=lambda k: -1 if np.isnan(lags[k]) else lags[k]),
               closed_frames=len(closed),
               blink_hit=(sum(r["o_closed"] for r in closed) / len(closed)) if closed else None,
               false_close=sum(r["o_closed"] for r in rs if not r["t_closed"]) / max(1, len(rs) - len(closed)),
               pupil_err=float(np.mean([r["pupil_err"] for r in pup])) if pup else None,
               pupil_corr=_corr([r["t_pup"] for r in pup], [r["o_pup"] for r in pup]) if pup else None,
               mouth_err=float(np.mean([abs(r["o_mouth"] - r["t_mouth"]) for r in rs])),
               mouth_corr=_corr([r["t_mouth"] for r in rs], [r["o_mouth"] for r in rs]),
               mouth_pos=float(np.mean([r["mouth_pos"] for r in rs])),
               mouth_slide=float(np.mean(slides)) if slides else None,
               mouth_slide_p95=float(np.percentile(slides, 95)) if slides else None,
               id_src=float(np.mean(ids)) if ids else None)
    if segs is None and fl_out:
        out.update(flicker_out=float(np.mean(fl_out)), flicker_src=float(np.mean(fl_src)),
                   tfi=float(np.mean(fl_out) / np.mean(fl_src)))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def regrade(out_dir, clip, table, root):
    """Re-run the grading of every saved run (the renders are untouched; only the metrics change)."""
    import torch  # noqa: F401  -- before onnxruntime, or torch's cuDNN DLLs fail to load (WinError 127)
    from roop.benchmark import regression as rg
    grader = Grader()
    src = grader.biggest(cv2.imread(rg.default_source()))
    src_embed = None if src is None else np.asarray(src.normed_embedding, np.float32)
    track = target_track(grader, clip, os.path.join(root, "stage5b_expression_track.json"))
    for path in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        res = json.load(open(path))
        output = res.get("output")
        if not output or not os.path.isfile(os.path.join(APP, output) if not os.path.isabs(output) else output):
            continue
        rows, fl_out, fl_src = analyse(grader, clip, output, track, table, src_embed)
        res["all"] = summarise(rows, fl_out, fl_src)
        for name, _a, _b in table:
            res[name] = summarise(rows, fl_out, fl_src, {name})
        res["min_face"] = MIN_FACE
        json.dump(res, open(path, "w"), indent=1, default=str)
        print("[stage5b] " + json.dumps({"label": res.get("label"), "fps": res.get("fps"),
                                         "vram": res.get("vram_card_peak_mb"), **res["all"]}, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--enhancer", default=None)
    ap.add_argument("--glob", action="append", default=[], help="K=V on roop.globals (literal eval)")
    ap.add_argument("--opt", action="append", default=[], help="K=V on ProcessOptions (literal eval)")
    ap.add_argument("--analyse-only", default=None, help="grade an existing output video")
    ap.add_argument("--regrade", action="store_true",
                    help="re-grade every DIR/*.json run from its saved output (no render, no pipeline)")
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.makedirs(args.out, exist_ok=True)
    root = os.path.dirname(os.path.abspath(args.out))
    clip, table = build_clip(os.path.join(root, "stage5b_expression_clip.mp4"))
    if args.regrade:
        return regrade(args.out, clip, table, root)
    from roop.benchmark import regression as rg
    import ast
    import roop.globals as _g
    setup = rg.prepare_pipeline(args.threads, rg.default_source(), print)
    src_embed = None
    try:
        src_embed = np.asarray(setup.faceset.faces[0].normed_embedding, np.float32)
    except Exception:
        pass

    def _val(v):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    for kv in args.glob:
        k, v = kv.split("=", 1)
        setattr(_g, k, _val(v))
    for kv in args.opt:
        k, v = kv.split("=", 1)
        setattr(setup.options, k, _val(v))
    if args.enhancer is not None or getattr(_g, "restorer_2", "None") not in (None, "", "None"):
        from api import map_mask_engines
        from roop.core import get_processing_plugins
        if args.enhancer is not None:
            _g.selected_enhancer = args.enhancer
        engines = rg.engine_list(map_mask_engines(_g.CFG.mask_engine, getattr(_g.CFG, "mask_engine_2", "None"), ""))
        setup.options.processors = get_processing_plugins(engines, swap_model=setup.options.swap_model)
    print(f"[stage5b] processors={list(setup.options.processors)} glob={args.glob}", flush=True)
    wall, vram = None, None
    if args.analyse_only:
        output = args.analyse_only
    else:
        with s5.NvmlPeak() as vram:
            t0 = time.perf_counter()
            output, _log = s5.render_all_faces(setup, clip, os.path.join(args.out, args.label))
            wall = time.perf_counter() - t0
    if not output:
        raise SystemExit("render produced no output")
    grader = Grader()
    track = target_track(grader, clip, os.path.join(root, "stage5b_expression_track.json"))
    rows, fl_out, fl_src = analyse(grader, clip, output, track, table, src_embed)
    res = dict(label=args.label, glob=args.glob, opt=args.opt, env=args.env, enhancer=args.enhancer, output=output,
               processors=list(setup.options.processors), all=summarise(rows, fl_out, fl_src))
    for name, _a, _b in table:
        res[name] = summarise(rows, fl_out, fl_src, {name})
    if wall is not None:
        n = s5.count_frames(clip)
        res.update(frames=n, wall_s=round(wall, 2), fps=round(n / wall, 3), vram_card_peak_mb=round(vram.card),
                   vram_card_base_mb=round(vram.base))
    json.dump(res, open(os.path.join(args.out, f"{args.label}.json"), "w"), indent=1, default=str)
    print("[stage5b] " + json.dumps({"label": args.label, "fps": res.get("fps"),
                                     "vram": res.get("vram_card_peak_mb"), **res["all"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
