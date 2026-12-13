"""Stage 5 verification gate: a 500-frame 1080p render through the real 3-stage path, measured.

    app/env/Scripts/python.exe tools/stage5_gate.py --out DIR [--label NAME] [--env K=V ...] [--frames 500]

THE CLIP (built once, cached in DIR/../stage5_gate_clip.mp4): 1920x1080, 25 fps CFR, 500 frames, hard cuts at known
frames, so the active ranges a correct pre-scan must find are known exactly:

    0-59     no face (testsrc2)
    60-209   roop-keep/single/s5.mp4 frames 0-149 (4K, scaled), one person
    210-249  no face (testsrc2)
    250-449  roop-keep/double/d1.mp4 frames 0-199 (1080p), two people
    450-499  no face (testsrc2)

THE RENDER: the regression harness's live-config pipeline (config.yaml, the user's enhancer / masks / provider), 20
threads, `swap_mode = "all"` so every visible face is a face that must be swapped, one source face, the real
`batch_process_with_options` path: sparse pre-scan -> active-range pre-pass -> main render.

MEASURED:
  * peak VRAM: NVML used memory of the whole card, sampled every 50 ms through the render, and this process's own
    peak (torch allocator peak is NOT the number: ORT / TensorRT allocate outside it);
  * fps: frames / render wall time (includes the pre-scan and pre-pass);
  * unswapped visible faces: every face the detector finds on the SOURCE frame (det >= 0.5, box >= 48 px) must have
    changed in the output (mean abs diff over the box > 4/255);
  * frame-index alignment: every source frame carries its index as a 16-bit barcode in the bottom-left corner
    (`stamp`); every output frame's barcode must read back as its own index. Reported for all frames, and listed
    at the first / middle / last frame of each active range +-2;
  * spurious swaps: frames OUTSIDE the active ranges that the pipeline's swap log says it swapped;
  * flicker: motion-compensated temporal high-band change inside the face boxes, output minus source, with the flow
    solved on the SOURCE (independent of the pipeline's own flow). Mean over all face frames.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "tests"))
MEDIA = os.environ.get("ROOP_MEDIA_DIR", "G:/pinokio/roop-keep")
SEGMENTS = (("none", 60), ("single/s5.mp4", 150), ("none", 40), ("double/d1.mp4", 200), ("none", 50))
ACTIVE = ((60, 209), (250, 449))
CHANGED_MAD = 4.0


def build_clip(path):
    if os.path.isfile(path) and count_frames(path) == 500:
        return path
    inputs, filters, labels = [], [], []
    for i, (src, n) in enumerate(SEGMENTS):
        if src == "none":
            inputs += ["-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=25:duration={n / 25.0}"]
            filters.append(f"[{i}:v]trim=end_frame={n},setpts=PTS-STARTPTS,format=yuv420p,setsar=1[v{i}]")
        else:
            inputs += ["-i", os.path.join(MEDIA, src)]
            filters.append(f"[{i}:v]fps=25,trim=end_frame={n},setpts=PTS-STARTPTS,"
                           f"scale=1920:1080:flags=lanczos,format=yuv420p,setsar=1[v{i}]")
        labels.append(f"[v{i}]")
    graph = ";".join(filters) + ";" + "".join(labels) + f"concat=n={len(SEGMENTS)}:v=1:a=0[out]"
    raw = path + ".concat.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[out]",
           "-c:v", "libx264", "-preset", "medium", "-crf", "10", "-g", "50", "-r", "25", raw]
    subprocess.run(cmd, check=True)
    stamp_clip(raw, path)
    os.remove(raw)
    n = count_frames(path)
    if n != 500:
        raise SystemExit(f"gate clip has {n} frames, expected 500")
    return path


# Frame-index barcode: 16 bits, MSB first, BAR_BLOCK px squares on a row at the bottom-left corner (no face is ever
# there in the gate clip). White = 1. Survives any sane encode: a block is read as its centre's mean > 128.
BAR_BITS, BAR_BLOCK, BAR_X, BAR_Y = 16, 24, 24, 1080 - 24 - 24


def stamp(frame, index):
    frame[BAR_Y - 6:BAR_Y + BAR_BLOCK + 6, BAR_X - 6:BAR_X + BAR_BITS * BAR_BLOCK + 6] = 64
    for b in range(BAR_BITS):
        v = 255 if (index >> (BAR_BITS - 1 - b)) & 1 else 0
        x = BAR_X + b * BAR_BLOCK
        frame[BAR_Y:BAR_Y + BAR_BLOCK, x:x + BAR_BLOCK] = v
    return frame


def read_stamp(frame):
    value = 0
    for b in range(BAR_BITS):
        x = BAR_X + b * BAR_BLOCK
        c = frame[BAR_Y + 6:BAR_Y + BAR_BLOCK - 6, x + 6:x + BAR_BLOCK - 6]
        value = (value << 1) | int(float(c.mean()) > 128)
    return value


def stamp_clip(src, dst):
    w, h = 1920, 1080
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                           stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                            "-crf", "14", "-g", "50", "-pix_fmt", "yuv420p", dst], stdin=subprocess.PIPE)
    i = 0
    while True:
        buf = dec.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        enc.stdin.write(stamp(frame, i).tobytes())
        i += 1
    enc.stdin.close()
    enc.wait()
    dec.wait()


def count_frames(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=nb_read_frames", "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return -1


class Stream:
    """Sequential frame access by index with a small look-behind / look-ahead window (no whole-clip load)."""

    def __init__(self, path, keep=8):
        self.cap = cv2.VideoCapture(path)
        self.buf, self.next, self.keep = {}, 0, keep

    def get(self, i):
        while self.next <= i:
            ok, f = self.cap.read()
            if not ok:
                return None
            self.buf[self.next] = f
            self.next += 1
            for k in [k for k in self.buf if k < self.next - self.keep]:
                del self.buf[k]
        return self.buf.get(i)

    def close(self):
        self.cap.release()


class NvmlPeak:
    """Whole-card and this-process peak used VRAM (MiB), 50 ms samples."""

    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self.nv = pynvml
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pid = os.getpid()
        self.card = self.proc = 0.0
        self.base = self._card()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _card(self):
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used / 2 ** 20

    def _own(self):
        try:
            for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.h):
                if p.pid == self.pid and p.usedGpuMemory:
                    return p.usedGpuMemory / 2 ** 20
        except self.nv.NVMLError:
            return 0.0
        return 0.0

    def _run(self):
        while not self._stop.is_set():
            self.card = max(self.card, self._card())
            self.proc = max(self.proc, self._own())
            time.sleep(0.05)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def render_all_faces(setup, clip, out_dir):
    import roop.globals as g
    from roop import ProcessMgr as pm
    from roop.core import batch_process_with_options
    from roop.ProcessEntry import ProcessEntry
    from roop.benchmark.regression import probe
    os.makedirs(out_dir, exist_ok=True)
    g.INPUT_FACESETS = [setup.faceset]
    g.TARGET_FACES = []
    g.TARGET_FACE_GROUP = []
    g.face_swap_mode = "all"
    setup.options.swap_mode = "all"
    setup.options.selection_state = None
    g.output_path = out_dir
    pm._SWAP_LOG = {}
    before = set(os.listdir(out_dir))
    entry = ProcessEntry(clip, 0, 0, probe(clip)[2])
    try:
        batch_process_with_options([entry], setup.options, None)
    finally:
        log = pm._SWAP_LOG or {}
        pm._SWAP_LOG = None
    if entry.finalname and os.path.exists(entry.finalname):
        return entry.finalname, log
    fresh = sorted((f for f in os.listdir(out_dir) if f not in before and f.lower().endswith(".mp4")),
                   key=lambda f: os.path.getmtime(os.path.join(out_dir, f)))
    return (os.path.join(out_dir, fresh[-1]) if fresh else None), log


def _expand(box, w, h, s=1.35):
    x1, y1, x2, y2 = box
    cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * s, (y2 - y1) * s
    return (max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2)), min(w, int(cx + bw / 2)), min(h, int(cy + bh / 2)))


def _hf(gray):
    return gray - cv2.GaussianBlur(gray, (0, 0), 1.5)


def analyse(src_path, out_path, boxes, swap_log):
    n = min(count_frames(src_path), count_frames(out_path))
    S, O = Stream(src_path), Stream(out_path)
    h, w = S.get(0).shape[:2]
    unswapped, spurious, face_frames, face_count = [], [], 0, 0
    stamps, src_stamp_errors = [], []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl_out, fl_src = [], []
    for i in range(n):
        si, oi = S.get(i), O.get(i)
        if boxes[i]:
            face_frames += 1
        for b in boxes[i]:
            face_count += 1
            x1, y1, x2, y2 = [max(0, int(v)) for v in b]
            mad = float(np.abs(oi[y1:y2, x1:x2].astype(np.int16) - si[y1:y2, x1:x2]).mean())
            if mad <= CHANGED_MAD:
                unswapped.append((i, [round(v) for v in b], round(mad, 2)))
        stamps.append(read_stamp(oi))
        if read_stamp(si) != i:
            src_stamp_errors.append(i)
        if i >= 1 and boxes[i] and boxes[i - 1]:
            sp, op = S.get(i - 1), O.get(i - 1)
            for bb in boxes[i]:
                x1, y1, x2, y2 = _expand(bb, w, h, 1.0)
                if x2 - x1 < 64 or y2 - y1 < 64:
                    continue
                g_prev = cv2.cvtColor(sp[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                g_cur = cv2.cvtColor(si[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                if float(np.abs(g_cur.astype(np.float32) - g_prev).mean()) > 40:   # a cut
                    continue
                flow = dis.calc(g_cur, g_prev, None)
                gy, gx = np.mgrid[0:y2 - y1, 0:x2 - x1].astype(np.float32)
                mx, my = gx + flow[..., 0], gy + flow[..., 1]

                def mc(cur_f, prev_f):
                    cur = cv2.cvtColor(cur_f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    prev = cv2.cvtColor(prev_f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    warped = cv2.remap(prev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    return float(np.abs(_hf(cur) - _hf(warped))[6:-6, 6:-6].mean())
                fl_out.append(mc(oi, op))
                fl_src.append(mc(si, sp))
    S.close()
    O.close()
    for i in range(n):
        if not any(a <= i <= b for a, b in ACTIVE) and swap_log.get(i):
            spurious.append(i)
    misaligned = [(i, v) for i, v in enumerate(stamps) if v != i]
    edges = {}
    for a, b in ACTIVE:
        for name, c in (("start", a), ("mid", (a + b) // 2), ("end", b)):
            edges[f"{a}-{b}:{name}"] = {str(j): stamps[j] for j in range(c - 2, c + 3) if 0 <= j < n}
    swapped_in_range = {f"{a}-{b}": sum(1 for i in range(a, b + 1) if swap_log.get(i)) for a, b in ACTIVE}
    return dict(frames=n, face_frames=face_frames, faces=face_count, unswapped=len(unswapped),
                unswapped_list=unswapped[:40], spurious=len(spurious), spurious_list=spurious[:20],
                stamp_misaligned=len(misaligned), src_stamp_errors=len(src_stamp_errors), stamp_misaligned_list=misaligned[:20], range_edges=edges,
                swapped_frames_in_range=swapped_in_range,
                flicker_out=round(float(np.mean(fl_out)), 4) if fl_out else None,
                flicker_src=round(float(np.mean(fl_src)), 4) if fl_src else None,
                flicker_excess=round(float(np.mean(fl_out) - np.mean(fl_src)), 4) if fl_out else None,
                flicker_pairs=len(fl_out))


def source_boxes(src_path):
    from roop.face_util import get_all_faces
    boxes = []
    S = Stream(src_path, keep=1)
    for i in range(count_frames(src_path)):
        f = S.get(i)
        bs = []
        for face in get_all_faces(f.copy()) or []:
            b = [float(v) for v in face.bbox]
            if float(getattr(face, "det_score", 1.0)) >= 0.5 and min(b[2] - b[0], b[3] - b[1]) >= 48:
                bs.append(b)
        boxes.append(bs)
    S.close()
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--env", action="append", default=[], help="K=V set before the pipeline is built")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--enhancer", default=None, help="selected_enhancer for this run ('None' = no restorer)")
    ap.add_argument("--opt", action="append", default=[], help="K=V set on ProcessOptions (literal eval)")
    ap.add_argument("--glob", action="append", default=[], help="K=V set on roop.globals (literal eval)")
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.makedirs(args.out, exist_ok=True)
    clip = build_clip(os.path.join(os.path.dirname(os.path.abspath(args.out)), "stage5_gate_clip.mp4"))
    from roop.benchmark import regression as rg
    setup = rg.prepare_pipeline(args.threads, rg.default_source(), print)
    import ast
    import roop.globals as _g

    def _val(v):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    for kv in args.opt:
        k, v = kv.split("=", 1)
        setattr(setup.options, k, _val(v))
    for kv in args.glob:
        k, v = kv.split("=", 1)
        setattr(_g, k, _val(v))
    if args.enhancer is not None:
        from api import map_mask_engines
        from roop.core import get_processing_plugins
        _g.selected_enhancer = args.enhancer
        engines = rg.engine_list(map_mask_engines(_g.CFG.mask_engine, getattr(_g.CFG, "mask_engine_2", "None"), ""))
        setup.options.processors = get_processing_plugins(engines, swap_model=setup.options.swap_model)
        print(f"[stage5-gate] enhancer={args.enhancer} processors={list(setup.options.processors)}", flush=True)
    with NvmlPeak() as vram:
        t0 = time.perf_counter()
        output, swap_log = render_all_faces(setup, clip, os.path.join(args.out, args.label))
        wall = time.perf_counter() - t0
    if not output:
        raise SystemExit("render produced no output")
    boxes_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "stage5_gate_boxes.json")
    if os.path.isfile(boxes_path):
        boxes = json.load(open(boxes_path))
    else:
        boxes = source_boxes(clip)
        json.dump(boxes, open(boxes_path, "w"))
    res = analyse(clip, output, boxes, {int(k): v for k, v in (swap_log or {}).items()})
    res.update(label=args.label, env=args.env, opt=args.opt, glob=args.glob, enhancer=args.enhancer, output=output, frames_out=count_frames(output), wall_s=round(wall, 2),
               fps=round(500 / wall, 3), vram_card_peak_mb=round(vram.card), vram_card_base_mb=round(vram.base),
               vram_proc_peak_mb=round(vram.proc), decided_frames=len(swap_log))
    json.dump(res, open(os.path.join(args.out, f"{args.label}.json"), "w"), indent=1)
    print("[stage5-gate] " + json.dumps({k: v for k, v in res.items()
                                          if k not in ("range_edges", "unswapped_list", "spurious_list", "stamp_misaligned_list")}), flush=True)


if __name__ == "__main__":
    main()
