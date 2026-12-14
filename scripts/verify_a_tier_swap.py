#!/usr/bin/env python3
"""Stage 7 — Automated A-Tier Swap Quality, Continuity, and Stability Harness.

Evaluates a real end-to-end render (Stage 1 sparse pre-scan -> Stage 2 temporal
tracking pre-pass -> Stage 3 swap/restore/composite/encode) plus distributed
GOP chunk boundary continuity, outputting JSON + Markdown scorecards.

Usage:
    app/env/Scripts/python.exe scripts/verify_a_tier_swap.py \
        --video <path.mp4> --source <img_or_dir_or_fsz> --out <output_dir>
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(APP_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(APP_DIR / "tests"))

CHANGED_MAD = 4.0  # > 5.6x measured GPU reduction noise floor (0.7142/255)
MIN_DET_SCORE = 0.50
MIN_FACE_PX = 48

# REALY-style 68-pt anatomical region mapping
REALY_REGIONS_68 = {
    "forehead": list(range(17, 27)),          # brow/glabella upper ridge
    "nose": list(range(27, 36)),              # nose bridge + alar base
    "mouth": list(range(48, 68)),             # outer + inner lip contour
    "cheek": [1, 2, 3, 4, 12, 13, 14, 15],    # left & right zygomatic/cheek contour
}


def resolve_media_root() -> Optional[Path]:
    for env_key in ("ROOP_MEDIA_DIR", "ROOP_KEEP_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw and Path(raw).is_dir():
            return Path(raw)
    pinokio_home = os.environ.get("PINOKIO_HOME", "").strip()
    if pinokio_home and (Path(pinokio_home) / "roop-keep").is_dir():
        return Path(pinokio_home) / "roop-keep"
    sibling = REPO_ROOT.parent.parent / "roop-keep"
    if sibling.is_dir():
        return sibling
    return None


def default_video_path() -> str:
    media = resolve_media_root()
    if media is not None:
        for rel in ("angle.mp4", "single/s7.mp4", "single/s1.mp4", "double/d4.mp4"):
            cand = media / rel
            if cand.is_file():
                return str(cand)
    raise FileNotFoundError("No --video provided and no default roop-keep clip found; set ROOP_MEDIA_DIR or pass --video")


def default_source_paths() -> List[str]:
    facesets_dir = APP_DIR / "facesets"
    if facesets_dir.is_dir():
        fsz_list = sorted(facesets_dir.glob("*.fsz"))
        if fsz_list:
            return [str(fsz_list[0])]
        png_list = sorted(facesets_dir.glob("*.png"))
        if png_list:
            return [str(png_list[0])]
    from roop.benchmark import regression as rg
    return [rg.default_source()]


class NvmlPeakMonitor:
    """Poll NVML card and process VRAM every 50 ms during a render."""

    def __init__(self) -> None:
        self.available = False
        self.card_peak_mb = 0.0
        self.card_base_mb = 0.0
        self.proc_peak_mb = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pid = os.getpid()
            self.card_base_mb = self._read_card_mb()
            self.card_peak_mb = self.card_base_mb
            self.available = True
        except Exception:
            self._nv = None

    def _read_card_mb(self) -> float:
        if not self._nv:
            return 0.0
        return float(self._nv.nvmlDeviceGetMemoryInfo(self._handle).used) / (1024.0 * 1024.0)

    def _read_proc_mb(self) -> float:
        if not self._nv:
            return 0.0
        try:
            for proc in self._nv.nvmlDeviceGetComputeRunningProcesses(self._handle):
                if proc.pid == self._pid and proc.usedGpuMemory:
                    return float(proc.usedGpuMemory) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
        return 0.0

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.card_peak_mb = max(self.card_peak_mb, self._read_card_mb())
            self.proc_peak_mb = max(self.proc_peak_mb, self._read_proc_mb())
            time.sleep(0.05)

    def __enter__(self) -> "NvmlPeakMonitor":
        if self.available:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)


def count_frames(path: str) -> int:
    from roop.ffmpeg_path import ffprobe_binary
    res = subprocess.run(
        [ffprobe_binary(), "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=False,
    )
    try:
        return int(res.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        cap = cv2.VideoCapture(path)
        try:
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()


def prepare_cfr_slice(src_path: str, dst_path: str, max_frames: int, gop: int = 0) -> str:
    """Transcode a clean CFR slice when --frames or --gop is requested."""
    from roop.ffmpeg_path import ffmpeg_binary
    cap = cv2.VideoCapture(src_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    cmd = [ffmpeg_binary(), "-y", "-v", "error", "-i", src_path]
    if max_frames > 0:
        cmd += ["-frames:v", str(int(max_frames))]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p", "-r", f"{fps:.6g}"]
    if gop > 0:
        cmd += ["-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "2"]
    cmd += ["-an", dst_path]
    subprocess.run(cmd, check=True)
    return dst_path


def load_sources_into_globals(source_inputs: Sequence[str], setup: Any) -> Tuple[Any, List[str]]:
    """Load single image, directory of multi-angle images, or .fsz into roop.globals.INPUT_FACESETS."""
    import roop.globals as g
    from roop.FaceSet import FaceSet
    from roop.capturer import get_image_frame
    from roop.face_util import extract_face_images
    from roop.utilities import has_image_extension

    resolved_paths: List[str] = []
    for raw in source_inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and has_image_extension(str(child)):
                    resolved_paths.append(str(child))
        elif p.is_file():
            resolved_paths.append(str(p))
        else:
            raise FileNotFoundError(f"Source path not found: {raw}")

    if not resolved_paths:
        raise ValueError("No valid source images or .fsz faceset supplied")

    # Single .fsz archive
    if len(resolved_paths) == 1 and resolved_paths[0].lower().endswith(".fsz"):
        from source_gallery import _ingest_faceset, _sources_clear
        _sources_clear()
        fs = _ingest_faceset(resolved_paths[0])
        g.INPUT_FACESETS = [fs]
        g.use_source_bank = True
        return fs, resolved_paths

    # Multi-angle reference images -> pose-aware FaceSet via source_gallery
    if len(resolved_paths) > 1:
        from source_gallery import add_reference_folder
        fs = add_reference_folder(resolved_paths, min_cosine=0.55)
        g.INPUT_FACESETS = [fs]
        g.use_source_bank = True
        return fs, resolved_paths

    # Single still image
    img_path = resolved_paths[0]
    faces = extract_face_images(img_path, (False, 0))
    if not faces:
        raise RuntimeError(f"No face detected in source image: {img_path}")
    fs = FaceSet()
    fs.faces = [faces[0][0]]
    img = get_image_frame(img_path)
    if img is not None:
        fs.ref_images = [img]
    g.INPUT_FACESETS = [fs]
    return fs, resolved_paths


def run_production_render(setup: Any, clip: str, out_dir: str, swap_mode: str = "all") -> Tuple[str, Dict[int, Any], float, Dict[str, float]]:
    """Run the real 3-stage pipeline via batch_process_with_options."""
    import roop.globals as g
    from roop import ProcessMgr as pm
    from roop.core import batch_process_with_options
    from roop.ProcessEntry import ProcessEntry
    from roop.benchmark.regression import probe

    os.makedirs(out_dir, exist_ok=True)
    g.TARGET_FACES = []
    g.TARGET_FACE_GROUP = []
    g.face_swap_mode = swap_mode
    setup.options.swap_mode = swap_mode
    setup.options.selection_state = None
    g.output_path = out_dir
    pm._SWAP_LOG = {}
    before = set(os.listdir(out_dir))
    _, _, fps, _ = probe(clip)
    entry = ProcessEntry(clip, 0, 0, fps)

    t0 = time.perf_counter()
    with NvmlPeakMonitor() as vram:
        try:
            batch_process_with_options([entry], setup.options, None)
        finally:
            swap_log = {int(k): v for k, v in (pm._SWAP_LOG or {}).items()}
            pm._SWAP_LOG = None
    wall_s = time.perf_counter() - t0

    out_path = entry.finalname if (entry.finalname and os.path.exists(entry.finalname)) else None
    if out_path is None:
        fresh = sorted(
            (f for f in os.listdir(out_dir) if f not in before and f.lower().endswith(".mp4")),
            key=lambda f: os.path.getmtime(os.path.join(out_dir, f)),
        )
        if fresh:
            out_path = os.path.join(out_dir, fresh[-1])
    if not out_path or not os.path.isfile(out_path):
        raise RuntimeError("Production render produced no output video")

    vram_stats = {
        "card_peak_mb": round(vram.card_peak_mb, 1),
        "card_base_mb": round(vram.card_base_mb, 1),
        "proc_peak_mb": round(vram.proc_peak_mb, 1),
        "card_peak_gb": round(vram.card_peak_mb / 1024.0, 3),
    }
    return out_path, swap_log, wall_s, vram_stats


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def _expand_box(box: Sequence[float], w: int, h: int, scale: float = 1.35) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (
        max(0, int(round(cx - 0.5 * bw))),
        max(0, int(round(cy - 0.5 * bh))),
        min(w, int(round(cx + 0.5 * bw))),
        min(h, int(round(cy + 0.5 * bh))),
    )


def _bgr_to_cie_lab(bgr_pixels: np.ndarray) -> np.ndarray:
    """Convert (N, 3) uint8 BGR pixels to standard CIE L*a*b* float64."""
    if bgr_pixels.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    lab = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    lab[:, 0] = lab[:, 0] * (100.0 / 255.0)
    lab[:, 1] = lab[:, 1] - 128.0
    lab[:, 2] = lab[:, 2] - 128.0
    return lab


def _compute_seam_and_delta_e(
    src: np.ndarray,
    out: np.ndarray,
    bbox: Sequence[float],
    kps: np.ndarray,
    lm106: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Compute outer-6px boundary seam gradient step and CIE LAB Delta-E.

    Returns (seam_excess, seam_ratio, delta_e, native_delta_e, target_skin_delta_e).
    """
    h, w = src.shape[:2]
    rx1, ry1, rx2, ry2 = _expand_box(bbox, w, h, 1.45)
    if rx2 - rx1 < 48 or ry2 - ry1 < 48:
        return None, None, None, None, None

    src_roi = src[ry1:ry2, rx1:rx2]
    out_roi = out[ry1:ry2, rx1:rx2]
    rh, rw = src_roi.shape[:2]

    # Estimate swapped mask region inside ROI from |out - src|
    diff = np.abs(out_roi.astype(np.float32) - src_roi.astype(np.float32)).mean(axis=2)
    diff_smooth = cv2.GaussianBlur(diff, (5, 5), 1.2)
    mask = (diff_smooth > 4.0).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)

    seam_excess = None
    seam_ratio = None
    if int(mask.sum()) >= 100:
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))  # ~6px radius outward
        dil6 = cv2.dilate(mask, k_outer)
        outer_6px = (dil6 > 0) & (mask == 0)
        if int(outer_6px.sum()) >= 24:
            g_out = cv2.cvtColor(out_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g_src = cv2.cvtColor(src_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx_o = cv2.Sobel(g_out, cv2.CV_32F, 1, 0, ksize=3)
            gy_o = cv2.Sobel(g_out, cv2.CV_32F, 0, 1, ksize=3)
            gx_s = cv2.Sobel(g_src, cv2.CV_32F, 1, 0, ksize=3)
            gy_s = cv2.Sobel(g_src, cv2.CV_32F, 0, 1, ksize=3)
            mag_o = np.hypot(gx_o, gy_o)[outer_6px]
            mag_s = np.hypot(gx_s, gy_s)[outer_6px]
            mean_o = float(np.mean(mag_o))
            mean_s = float(np.mean(mag_s))
            seam_excess = mean_o - mean_s
            seam_ratio = mean_o / max(mean_s, 1e-6)

    # Color Fidelity Delta-E: swapped inner skin vs adjacent target cheek/neck skin & vs target inner skin
    delta_e = None
    native_delta_e = None
    target_skin_delta_e = None
    if lm106 is not None and len(lm106) >= 33:
        pts = np.asarray(lm106, dtype=np.float32)[:, :2].copy()
        pts[:, 0] -= rx1
        pts[:, 1] -= ry1
        hull = cv2.convexHull(np.rint(pts).astype(np.int32))
        face_mask = np.zeros((rh, rw), np.uint8)
        cv2.fillConvexPoly(face_mask, hull, 1)
    else:
        # Approximate face oval from 5-pt bbox
        bx1, by1, bx2, by2 = bbox
        cx, cy = int(round((bx1 + bx2) * 0.5 - rx1)), int(round((by1 + by2) * 0.5 - ry1))
        ax, ay = max(8, int(round((bx2 - bx1) * 0.42))), max(8, int(round((by2 - by1) * 0.48)))
        face_mask = np.zeros((rh, rw), np.uint8)
        cv2.ellipse(face_mask, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)

    inner_erode = cv2.erode(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    skin_inner = (inner_erode > 0) & (mask > 0)
    # Exclude eye/mouth horizontal bands using 5-pt kps to focus on cheek/nose skin
    kps_roi = np.asarray(kps, dtype=np.float32) - np.array([rx1, ry1], dtype=np.float32)
    iod = max(8.0, float(np.linalg.norm(kps_roi[1] - kps_roi[0])))
    eye_r = max(4, int(round(0.22 * iod)))
    mouth_r = max(4, int(round(0.25 * iod)))
    excl = np.zeros((rh, rw), np.uint8)
    for ex, ey in (kps_roi[0], kps_roi[1]):
        cv2.circle(excl, (int(round(ex)), int(round(ey))), eye_r, 1, -1)
    mc = 0.5 * (kps_roi[3] + kps_roi[4])
    cv2.circle(excl, (int(round(mc[0])), int(round(mc[1]))), mouth_r, 1, -1)
    skin_inner = skin_inner & (excl == 0)

    # Adjacent target cheek/neck skin: ring outside swap mask & near lower face/neck
    ring_out = cv2.dilate(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    ring_in = cv2.dilate(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    adj_ring = (ring_out > 0) & (ring_in == 0) & (mask == 0)
    # Keep skin-chroma pixels in YCrCb (Cr in [133, 173], Cb in [77, 127]) so background/hair isn't sampled
    ycrcb = cv2.cvtColor(src_roi, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    skin_chroma = (y_ch > 25) & (y_ch < 245) & (cr_ch >= 130) & (cr_ch <= 178) & (cb_ch >= 75) & (cb_ch <= 132)
    adj_skin = adj_ring & skin_chroma
    if int(adj_skin.sum()) < 40:
        adj_skin = adj_ring & (y_ch > 20) & (y_ch < 245)

    if int(skin_inner.sum()) >= 40:
        lab_swap = _bgr_to_cie_lab(out_roi[skin_inner]).mean(axis=0)
        lab_src_inner = _bgr_to_cie_lab(src_roi[skin_inner]).mean(axis=0)
        target_skin_delta_e = float(np.linalg.norm(lab_swap - lab_src_inner))
        if int(adj_skin.sum()) >= 25:
            lab_adj = _bgr_to_cie_lab(src_roi[adj_skin]).mean(axis=0)
            delta_e = float(np.linalg.norm(lab_swap - lab_adj))
            native_delta_e = float(np.linalg.norm(lab_src_inner - lab_adj))

    return seam_excess, seam_ratio, delta_e, native_delta_e, target_skin_delta_e


class Evaluator:
    """Shared detector + 68-pt landmarker + recogniser for quantitative scoring."""

    def __init__(self) -> None:
        from insightface.app import FaceAnalysis
        from insightface.app.common import Face
        from roop import face_util
        self._Face = Face
        self._fu = face_util
        self.fa = FaceAnalysis(
            name="buffalo_l",
            root=str(APP_DIR),
            allowed_modules=["detection", "recognition", "landmark_2d_106", "landmark_3d_68"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.fa.prepare(ctx_id=0, det_size=(640, 640))
        self.lm68 = getattr(self.fa, "lm68_model", None) or self.fa.models.get("landmark_3d_68")
        self.lm106 = self.fa.models.get("landmark_2d_106")

    def detect(self, frame: np.ndarray) -> List[Any]:
        faces = self.fa.get(frame) or []
        kept = []
        for f in faces:
            b = f.bbox
            if float(getattr(f, "det_score", 1.0)) >= MIN_DET_SCORE and min(b[2] - b[0], b[3] - b[1]) >= MIN_FACE_PX:
                kept.append(f)
        return sorted(kept, key=lambda x: float(x.bbox[0]))

    def landmarks_68_in_crop(self, frame: np.ndarray, kps: np.ndarray, size: int = 256) -> Optional[np.ndarray]:
        if self.lm68 is None:
            return None
        crop, _ = self._fu.align_crop(frame, np.asarray(kps, dtype=np.float32), size, "arcface")
        faces = self.detect(crop)
        if faces:
            c = np.array([size * 0.5, size * 0.5])
            best = min(faces, key=lambda f: float(np.linalg.norm((f.bbox[:2] + f.bbox[2:]) * 0.5 - c)))
            bbox, fkps = np.asarray(best.bbox, np.float32), np.asarray(best.kps, np.float32)
        else:
            bbox = np.array([0.0, 0.0, float(size), float(size)], np.float32)
            fkps = np.asarray(kps, np.float32)
        face = self._Face(bbox=bbox, kps=fkps, det_score=1.0)
        pts = self.lm68.get(crop, face)
        if pts is None:
            return None
        return np.asarray(pts, dtype=np.float32)[:, :2]

    def realy_region_errors(self, src_frame: np.ndarray, out_frame: np.ndarray, bbox: Sequence[float], kps: np.ndarray, size: int = 256) -> Optional[Dict[str, float]]:
        """Evaluate REALY-style region alignment errors using identical full-frame box on target & output."""
        if self.lm68 is None:
            return None
        b = np.asarray(bbox, np.float32)
        k = np.asarray(kps, np.float32)
        f_src = self._Face(bbox=b.copy(), kps=k.copy(), det_score=1.0)
        f_out = self._Face(bbox=b.copy(), kps=k.copy(), det_score=1.0)
        lm_src = self.lm68.get(src_frame, f_src)
        lm_out = self.lm68.get(out_frame, f_out)
        if lm_src is None or lm_out is None:
            return None
        p_src = np.asarray(lm_src, dtype=np.float32)[:, :2]
        p_out = np.asarray(lm_out, dtype=np.float32)[:, :2]
        face_span = max(1.0, float(max(b[2] - b[0], b[3] - b[1])))
        iod = max(4.0, float(np.linalg.norm(p_src[36:42].mean(axis=0) - p_src[42:48].mean(axis=0))))
        scale_256 = float(size) / face_span
        dists = np.linalg.norm(p_out - p_src, axis=1)
        out_dict = {}
        for region, idxs in REALY_REGIONS_68.items():
            err_px = float(np.mean(dists[idxs]))
            out_dict[f"{region}_px"] = err_px * scale_256
            out_dict[f"{region}_nme"] = err_px / iod
        return out_dict


def evaluate_video_pair(
    ev: Evaluator,
    src_path: str,
    out_path: str,
    swap_log: Optional[Dict[int, Any]] = None,
    max_frames: int = 0,
) -> Dict[str, Any]:
    from roop.head_pose import head_pose_from_kps

    cap_s = cv2.VideoCapture(src_path)
    cap_o = cv2.VideoCapture(out_path)
    n_src = count_frames(src_path)
    n_out = count_frames(out_path)
    n = min(n_src, n_out)
    if max_frames > 0:
        n = min(n, max_frames)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    # Tracklets for continuity / single-frame dropout counting
    active_tracklets: List[Dict[str, Any]] = []
    finished_tracklets: List[List[bool]] = []
    next_tid = 1

    visible_face_instances = 0
    swapped_face_instances = 0
    visible_face_frames = 0
    swapped_face_frames = 0
    nan_black_frames = 0

    tfi_l1_src, tfi_l1_out = [], []
    tfi_hf_src, tfi_hf_out = [], []
    tfi_ssim_src, tfi_ssim_out = [], []

    seam_excess_vals, seam_ratio_vals = [], []
    delta_e_vals, native_delta_e_vals, target_skin_delta_e_vals = [], [], []

    extreme_pose_total = 0
    extreme_pose_survived = 0
    pose_35_45_total = pose_35_45_ok = 0
    pose_45_75_total = pose_45_75_ok = 0

    realy_frontal: Dict[str, List[float]] = defaultdict(list)
    realy_profile: Dict[str, List[float]] = defaultdict(list)

    prev_s = prev_o = None
    prev_faces: List[Any] = []
    per_frame_records: List[Dict[str, Any]] = []

    def _hf(gray: np.ndarray) -> np.ndarray:
        return gray - cv2.GaussianBlur(gray, (0, 0), 1.5)

    for idx in range(n):
        ok_s, si = cap_s.read()
        ok_o, oi = cap_o.read()
        if not ok_s or not ok_o:
            break

        # Stability: NaN/black check
        if not np.isfinite(oi).all():
            nan_black_frames += 1
        else:
            o_mean, o_std = float(oi.mean()), float(oi.std())
            s_mean = float(si.mean())
            if o_mean < 1.0 and o_std < 1.0 and s_mean > 5.0:
                nan_black_frames += 1

        s_faces = ev.detect(si)
        o_faces = ev.detect(oi)

        frame_had_swap = False
        matched_tracklets: set[int] = set()
        frame_face_recs = []

        if s_faces:
            visible_face_frames += 1

        for sf in s_faces:
            visible_face_instances += 1
            x1, y1, x2, y2 = [max(0, int(v)) for v in sf.bbox]
            x2 = min(si.shape[1], x2)
            y2 = min(si.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                continue

            mad = float(np.abs(oi[y1:y2, x1:x2].astype(np.int16) - si[y1:y2, x1:x2]).mean())
            is_swapped = mad > CHANGED_MAD
            if is_swapped:
                swapped_face_instances += 1
                frame_had_swap = True

            # Associate to evaluation tracklet by IoU
            best_tr = None
            best_iou = 0.25
            for tr in active_tracklets:
                if tr["id"] in matched_tracklets:
                    continue
                iou = _bbox_iou(sf.bbox, tr["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tr = tr
            if best_tr is None:
                best_tr = {"id": next_tid, "bbox": list(sf.bbox), "states": [], "last_frame": idx}
                next_tid += 1
                active_tracklets.append(best_tr)
            else:
                best_tr["bbox"] = list(sf.bbox)
                best_tr["last_frame"] = idx
            best_tr["states"].append(is_swapped)
            matched_tracklets.add(best_tr["id"])

            # Pose + extreme-pose survival
            pose = head_pose_from_kps(sf.kps)
            yaw = abs(float(pose.yaw)) if pose is not None else 0.0
            o_match = None
            if o_faces:
                best_o_iou = 0.30
                for of in o_faces:
                    oiou = _bbox_iou(sf.bbox, of.bbox)
                    if oiou > best_o_iou:
                        best_o_iou = oiou
                        o_match = of

            if 35.0 <= yaw <= 75.0:
                extreme_pose_total += 1
                crop_std = float(oi[y1:y2, x1:x2].std())
                survived = bool(is_swapped and np.isfinite(oi[y1:y2, x1:x2]).all() and crop_std > 8.0 and o_match is not None)
                if survived:
                    extreme_pose_survived += 1
                if yaw < 45.0:
                    pose_35_45_total += 1
                    if survived:
                        pose_35_45_ok += 1
                else:
                    pose_45_75_total += 1
                    if survived:
                        pose_45_75_ok += 1

            # Boundary seam & Delta-E
            if is_swapped:
                lm106 = getattr(sf, "landmark_2d_106", None)
                se, sr, de, nde, tsde = _compute_seam_and_delta_e(si, oi, sf.bbox, sf.kps, lm106)
                if se is not None:
                    seam_excess_vals.append(se)
                    seam_ratio_vals.append(sr)
                if de is not None:
                    delta_e_vals.append(de)
                if nde is not None:
                    native_delta_e_vals.append(nde)
                if tsde is not None:
                    target_skin_delta_e_vals.append(tsde)

                # REALY region-wise alignment scoring
                if yaw < 35.0 or (45.0 <= yaw <= 75.0):
                    reg = ev.realy_region_errors(si, oi, sf.bbox, sf.kps)
                    if reg is not None:
                        bucket = realy_frontal if yaw < 35.0 else realy_profile
                        for rk, rv in reg.items():
                            bucket[rk].append(rv)

            frame_face_recs.append({"tid": best_tr["id"], "bbox": [float(v) for v in sf.bbox], "swapped": is_swapped, "yaw": round(yaw, 1)})

        # Retire stale tracklets after 3 frames missing
        still_active = []
        for tr in active_tracklets:
            if idx - tr["last_frame"] > 3:
                finished_tracklets.append(tr["states"])
            else:
                still_active.append(tr)
        active_tracklets = still_active

        if frame_had_swap:
            swapped_face_frames += 1

        # Temporal Flicker Index (TFI) across consecutive frames
        frame_mc_l1_out = None
        frame_mc_l1_src = None
        if prev_s is not None and prev_o is not None and s_faces and prev_faces:
            h_img, w_img = si.shape[:2]
            pair_out_l1, pair_src_l1 = [], []
            for sf in s_faces:
                bx1, by1, bx2, by2 = _expand_box(sf.bbox, w_img, h_img, 1.0)
                if bx2 - bx1 < 64 or by2 - by1 < 64:
                    continue
                g_prev = cv2.cvtColor(prev_s[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
                g_cur = cv2.cvtColor(si[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
                if float(np.abs(g_cur.astype(np.float32) - g_prev).mean()) > 40.0:
                    continue  # scene cut
                flow = dis.calc(g_cur, g_prev, None)
                gy, gx = np.mgrid[0:by2 - by1, 0:bx2 - bx1].astype(np.float32)
                mx, my = gx + flow[..., 0], gy + flow[..., 1]

                def _mc(cur_f: np.ndarray, prev_f: np.ndarray) -> Tuple[float, float, float]:
                    cur_g = cv2.cvtColor(cur_f[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    prv_g = cv2.cvtColor(prev_f[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    warped = cv2.remap(prv_g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    c_crop = cur_g[6:-6, 6:-6]
                    w_crop = warped[6:-6, 6:-6]
                    l1 = float(np.mean(np.abs(c_crop - w_crop)))
                    hf = float(np.mean(np.abs(_hf(cur_g) - _hf(warped))[6:-6, 6:-6]))
                    ssim_d = max(0.0, 1.0 - _ssim_gray(c_crop, w_crop))
                    return l1, hf, ssim_d

                l1_o, hf_o, sd_o = _mc(oi, prev_o)
                l1_s, hf_s, sd_s = _mc(si, prev_s)
                tfi_l1_out.append(l1_o)
                tfi_l1_src.append(l1_s)
                tfi_hf_out.append(hf_o)
                tfi_hf_src.append(hf_s)
                tfi_ssim_out.append(sd_o)
                tfi_ssim_src.append(sd_s)
                pair_out_l1.append(l1_o)
                pair_src_l1.append(l1_s)
            if pair_out_l1:
                frame_mc_l1_out = float(np.mean(pair_out_l1))
                frame_mc_l1_src = float(np.mean(pair_src_l1))

        per_frame_records.append({
            "frame": idx,
            "faces": frame_face_recs,
            "mc_l1_out": frame_mc_l1_out,
            "mc_l1_src": frame_mc_l1_src,
        })
        prev_s, prev_o = si, oi
        prev_faces = s_faces

    cap_s.release()
    cap_o.release()

    for tr in active_tracklets:
        finished_tracklets.append(tr["states"])

    single_frame_dropouts = 0
    on_off_transitions = 0
    for states in finished_tracklets:
        for k in range(1, len(states)):
            if states[k] != states[k - 1]:
                on_off_transitions += 1
        for k in range(1, len(states) - 1):
            if states[k - 1] and (not states[k]) and states[k + 1]:
                single_frame_dropouts += 1

    def _summarize_realy(bucket: Dict[str, List[float]]) -> Dict[str, Any]:
        res = {}
        for region in ("nose", "mouth", "forehead", "cheek"):
            pxs = bucket.get(f"{region}_px", [])
            nmes = bucket.get(f"{region}_nme", [])
            res[region] = {
                "samples": len(pxs),
                "mean_px": round(float(np.mean(pxs)), 3) if pxs else None,
                "mean_nme_pct": round(100.0 * float(np.mean(nmes)), 3) if nmes else None,
            }
        return res

    continuity_pct = (100.0 * swapped_face_instances / visible_face_instances) if visible_face_instances else 0.0
    tfi_l1_ratio = (float(np.mean(tfi_l1_out)) / max(float(np.mean(tfi_l1_src)), 1e-6)) if tfi_l1_out else None
    tfi_hf_ratio = (float(np.mean(tfi_hf_out)) / max(float(np.mean(tfi_hf_src)), 1e-6)) if tfi_hf_out else None
    tfi_ssim_ratio = (float(np.mean(tfi_ssim_out)) / max(float(np.mean(tfi_ssim_src)), 1e-6)) if tfi_ssim_out else None

    decided_frames = len([k for k, v in (swap_log or {}).items() if v]) if swap_log is not None else None

    return {
        "frames_source": n_src,
        "frames_output": n_out,
        "frames_evaluated": n,
        "frame_count_parity": (n_src == n_out) if max_frames <= 0 else (n_out == n),
        "prescan_main_parity": {
            "exact_frame_count_match": (n_src == n_out) if max_frames <= 0 else (n_out == n),
            "visible_face_frames": visible_face_frames,
            "swapped_face_frames": swapped_face_frames,
            "decided_frames_in_log": decided_frames,
            "missing_in_main_render": max(0, visible_face_frames - swapped_face_frames),
        },
        "swap_continuity": {
            "visible_face_instances": visible_face_instances,
            "swapped_face_instances": swapped_face_instances,
            "continuity_pct": round(continuity_pct, 2),
            "visible_face_frames": visible_face_frames,
            "swapped_face_frames": swapped_face_frames,
            "single_frame_dropouts": single_frame_dropouts,
            "on_off_transitions": on_off_transitions,
            "target_dropouts": 0,
            "passed": single_frame_dropouts == 0 and continuity_pct >= 95.0,
        },
        "temporal_flicker_index": {
            "pairs_evaluated": len(tfi_l1_out),
            "out_mc_l1_mean": round(float(np.mean(tfi_l1_out)), 4) if tfi_l1_out else None,
            "src_mc_l1_mean": round(float(np.mean(tfi_l1_src)), 4) if tfi_l1_src else None,
            "tfi_l1_ratio": round(tfi_l1_ratio, 4) if tfi_l1_ratio is not None else None,
            "tfi_hf_ratio": round(tfi_hf_ratio, 4) if tfi_hf_ratio is not None else None,
            "tfi_ssim_ratio": round(tfi_ssim_ratio, 4) if tfi_ssim_ratio is not None else None,
            "target_ratio_max": 1.15,
            "passed": tfi_l1_ratio is not None and tfi_l1_ratio <= 1.15,
        },
        "boundary_seam": {
            "samples": len(seam_excess_vals),
            "mean_outer_6px_grad_excess": round(float(np.mean(seam_excess_vals)), 3) if seam_excess_vals else None,
            "mean_outer_6px_grad_ratio": round(float(np.mean(seam_ratio_vals)), 4) if seam_ratio_vals else None,
            "passed": (len(seam_excess_vals) > 0 and float(np.mean(seam_excess_vals)) <= 2.5),
        },
        "color_fidelity_delta_e": {
            "samples": len(delta_e_vals),
            "mean_delta_e": round(float(np.mean(delta_e_vals)), 3) if delta_e_vals else None,
            "p95_delta_e": round(float(np.percentile(delta_e_vals, 95)), 3) if delta_e_vals else None,
            "native_face_to_neck_delta_e": round(float(np.mean(native_delta_e_vals)), 3) if native_delta_e_vals else None,
            "swap_vs_target_skin_delta_e": round(float(np.mean(target_skin_delta_e_vals)), 3) if target_skin_delta_e_vals else None,
            "target_max": 4.0,
            "passed": bool(delta_e_vals) and float(np.mean(delta_e_vals)) < 4.0,
        },
        "extreme_pose_survival": {
            "total_35_75": extreme_pose_total,
            "survived_35_75": extreme_pose_survived,
            "survival_rate_pct": round(100.0 * extreme_pose_survived / extreme_pose_total, 2) if extreme_pose_total else None,
            "yaw_35_45": {"total": pose_35_45_total, "survived": pose_35_45_ok},
            "yaw_45_75": {"total": pose_45_75_total, "survived": pose_45_75_ok},
            "passed": (extreme_pose_total == 0) or (extreme_pose_survived / extreme_pose_total >= 0.90),
        },
        "realy_region_alignment": {
            "frontal_lt_35": _summarize_realy(realy_frontal),
            "profile_45_75": _summarize_realy(realy_profile),
        },
        "stability": {
            "nan_black_frame_count": nan_black_frames,
            "decided_frames_in_log": decided_frames,
            "passed": nan_black_frames == 0,
        },
        "_per_frame_records": per_frame_records,
    }


def run_gop_boundary_continuity_test(
    ev: Evaluator,
    src_video: str,
    source_paths: Sequence[str],
    out_dir: Path,
    gop_frames: int = 72,
    threads: int = 20,
) -> Dict[str, Any]:
    """Verify 0 flicker spikes and 0 track-ID resets across distributed GOP chunk splices."""
    from roop import distributed_render as dist
    from roop import project_io

    gop_dir = out_dir / "gop_boundary_test"
    gop_dir.mkdir(parents=True, exist_ok=True)
    cfr_clip = str(gop_dir / "gop_source_cfr.mp4")
    prepare_cfr_slice(src_video, cfr_clip, max_frames=gop_frames, gop=24)

    chunks, codec, rate = dist.plan_chunks(cfr_clip, target_seconds=None, n_chunks=3, halo=12)
    seam_frames = [c.start_frame for c in chunks[1:]]
    if not seam_frames:
        raise RuntimeError("GOP boundary test requires >= 2 chunks")

    proj_path = str(gop_dir / "gop_test.roop")
    rendered_joined = str(gop_dir / "gop_joined.mp4")

    from settings import Settings
    cfg = Settings(str(APP_DIR / "config.yaml"))
    settings_payload = {
        "provider": cfg.provider,
        "trt_precision": cfg.trt_precision,
        "swap_model": cfg.swap_model,
        "selected_enhancer": cfg.selected_enhancer,
        "mask_engine": cfg.mask_engine,
        "mask_engine_2": cfg.mask_engine_2,
        "detector_engine": cfg.detector_engine,
        "max_threads": int(threads),
        "temporal_detection": True,
        "track_identities": True,
        "stabilize_face": True,
        "stabilize_mask": True,
        "stabilize_enhancer": True,
        "skip_audio": True,
        "face_detection_mode": "All faces",
        "face_swap_mode": "all",
    }

    doc = {
        "format": project_io.PROJECT_FORMAT,
        "project_version": project_io.PROJECT_VERSION,
        "id": "stage7_gop_seam_test",
        "name": "Stage 7 GOP Seam Test",
        "media": {
            "target": project_io.media_reference(cfr_clip, proj_path, kind="target", asset_id="gop-tgt"),
            "sources": [
                project_io.media_reference(p, proj_path, kind="source", asset_id=f"src-{i}")
                for i, p in enumerate(source_paths)
            ],
        },
        "face_bank": {"embeddings": [], "clusters": [], "target_to_source": {}},
        "timeline": {"frame_start": 0, "frame_end": gop_frames, "fps": float(rate), "scene_cuts": []},
        # Include sliced automation keyframes to verify Stage 7's automation unlock end-to-end
        "automation": {
            "keyframes": [{"frame": 0, "fidelity": 0.55}, {"frame": gop_frames - 1, "fidelity": 0.55}],
            "fidelity_ramps": [{"in": 0, "out": gop_frames - 1, "from": 0.55, "to": 0.55}],
            "mask_parameters": [{"frame": 12, "face_mask_blend": int(getattr(cfg, "face_mask_blend", 25))}],
            "in_out": {"in": 0, "out": gop_frames},
        },
        "settings": settings_payload,
        "render": {"directory": str(gop_dir), "filename": "gop_joined.mp4"},
    }
    project_io.save_project(proj_path, doc, journal=False)

    # Cut exact 3-chunk target_seconds so render_distributed exercises halo=12 + _project_for_chunk + concat
    chunk_seconds = float(chunks[0].frames) / float(rate)
    t0 = time.perf_counter()
    dist.render_distributed(
        proj_path,
        rendered_joined,
        target_seconds=chunk_seconds,
        work_dir=str(gop_dir / "chunks"),
        workers_per_gpu=1,
    )
    wall_s = time.perf_counter() - t0

    timeline_errs = dist._timeline_problems(rendered_joined, rate, gop_frames)
    eval_res = evaluate_video_pair(ev, cfr_clip, rendered_joined, max_frames=gop_frames)
    recs = eval_res.pop("_per_frame_records")

    # Measure seam flicker spikes & track-ID continuity at every chunk boundary
    interior_l1 = [r["mc_l1_out"] for r in recs if r["frame"] not in seam_frames and r["mc_l1_out"] is not None]
    interior_median = float(np.median(interior_l1)) if interior_l1 else 1.0

    seam_reports = []
    flicker_spikes = 0
    track_resets = 0
    for sf_idx in seam_frames:
        r_prev = recs[sf_idx - 1] if 0 <= sf_idx - 1 < len(recs) else None
        r_curr = recs[sf_idx] if 0 <= sf_idx < len(recs) else None
        l1_seam = r_curr["mc_l1_out"] if r_curr else None
        l1_src = r_curr["mc_l1_src"] if r_curr else None
        spike_ratio = (l1_seam / max(interior_median, 1e-6)) if l1_seam is not None else None
        src_ratio = (l1_seam / max(l1_src, 1e-6)) if (l1_seam is not None and l1_src is not None) else None
        # Check track-ID continuity across seam (all faces on sf_idx matching sf_idx-1 keep same tid and stayed swapped)
        reset_here = False
        if r_prev and r_curr and r_prev["faces"] and r_curr["faces"]:
            prev_tids = {f["tid"]: f for f in r_prev["faces"]}
            for cf in r_curr["faces"]:
                if cf["tid"] not in prev_tids:
                    # Only count as a track reset if it spatially overlaps an existing face from sf_idx-1
                    if any(_bbox_iou(cf["bbox"], pf["bbox"]) >= 0.30 for pf in r_prev["faces"]):
                        reset_here = True
                if not cf["swapped"]:
                    reset_here = True
        if reset_here:
            track_resets += 1
        # A true seam flicker spike is > 1.75x interior median AND > 1.35x source delta
        is_spike = bool(spike_ratio is not None and spike_ratio > 1.75 and (src_ratio is None or src_ratio > 1.35))
        if is_spike:
            flicker_spikes += 1
        seam_reports.append({
            "seam_frame": sf_idx,
            "mc_l1_out": round(l1_seam, 4) if l1_seam is not None else None,
            "mc_l1_src": round(l1_src, 4) if l1_src is not None else None,
            "interior_median_l1": round(interior_median, 4),
            "spike_ratio_vs_interior": round(spike_ratio, 3) if spike_ratio is not None else None,
            "flicker_spike": is_spike,
            "track_reset_or_drop": reset_here,
        })

    return {
        "chunks": len(chunks),
        "halo_frames": 12,
        "frames": gop_frames,
        "wall_s": round(wall_s, 2),
        "timeline_problems": timeline_errs,
        "seam_frames": seam_frames,
        "flicker_spikes": flicker_spikes,
        "track_id_resets": track_resets,
        "continuity_pct": eval_res["swap_continuity"]["continuity_pct"],
        "seam_details": seam_reports,
        "passed": (len(timeline_errs) == 0 and flicker_spikes == 0 and track_resets == 0
                   and eval_res["swap_continuity"]["single_frame_dropouts"] == 0),
    }


def render_markdown_scorecard(report: Dict[str, Any]) -> str:
    m = report["metrics"]
    sc = m["swap_continuity"]
    tfi = m["temporal_flicker_index"]
    seam = m["boundary_seam"]
    de = m["color_fidelity_delta_e"]
    ep = m["extreme_pose_survival"]
    st = m["stability"]
    perf = report["performance"]
    realy = m["realy_region_alignment"]
    gop = report.get("gop_boundary_continuity")

    lines = [
        "# A-Tier Swap Verification Scorecard",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Target Video:** `{report['inputs']['video']}` ({m['frames_evaluated']} frames evaluated)",
        f"- **Source(s):** `{', '.join(report['inputs']['sources'])}`",
        f"- **Pipeline Config:** swap=`{report['config']['swap_model']}`, enhancer=`{report['config']['enhancer']}`, mask=`{report['config']['mask_engine']}`, detector=`{report['config']['detector_engine']}`, provider=`{report['config']['provider']}`",
        "",
        "## Core Quantitative Gates",
        "",
        "| Metric | Measured | Target | Status |",
        "|---|---:|---:|---|",
        f"| Swap Continuity | {sc['continuity_pct']}% ({sc['swapped_face_instances']}/{sc['visible_face_instances']} faces), {sc['single_frame_dropouts']} single-frame dropouts | 0 dropouts | {'PASS' if sc['passed'] else 'FAIL'} |",
        f"| Temporal Flicker Index (TFI L1 ratio) | {tfi['tfi_l1_ratio']}x (HF {tfi['tfi_hf_ratio']}x, SSIM-delta {tfi['tfi_ssim_ratio']}x) | <= 1.15x | {'PASS' if tfi['passed'] else 'FAIL'} |",
        f"| Boundary Seam (outer 6px grad excess) | {seam['mean_outer_6px_grad_excess']} ({seam['mean_outer_6px_grad_ratio']}x) | <= 2.5 | {'PASS' if seam['passed'] else 'FAIL'} |",
        f"| Color Fidelity (CIE LAB Delta-E) | {de['mean_delta_e']} (p95 {de['p95_delta_e']}, native {de['native_face_to_neck_delta_e']}, swap-vs-target-skin {de.get('swap_vs_target_skin_delta_e')}) | < 4.0 | {'PASS' if de['passed'] else 'FAIL'} |",
        f"| Extreme-Pose Survival (35°-75°) | {ep['survival_rate_pct']}% ({ep['survived_35_75']}/{ep['total_35_75']}) | >= 90% | {'PASS' if ep['passed'] else 'FAIL'} |",
        f"| NaN / Black Frames | {st['nan_black_frame_count']} | 0 | {'PASS' if st['passed'] else 'FAIL'} |",
        f"| Peak Card VRAM | {perf['vram_card_peak_gb']} GB ({perf['vram_card_peak_mb']} MB; base {perf['vram_card_base_mb']} MB) | < 10.5 GB | {'PASS' if perf['vram_passed'] else 'FAIL'} |",
        f"| Sustained FPS & Frame Parity | {perf['sustained_fps']} fps, parity={m['frame_count_parity']} | exact parity | {'PASS' if m['frame_count_parity'] else 'FAIL'} |",
        "",
        "## REALY-Style Region-Wise Alignment Scoring",
        "",
        "| Region | Frontal (<35°) px / NME% (N) | Side Profile (45°-75°) px / NME% (N) |",
        "|---|---:|---:|",
    ]
    for region in ("forehead", "nose", "mouth", "cheek"):
        fr = realy["frontal_lt_35"][region]
        pr = realy["profile_45_75"][region]
        fr_str = f"{fr['mean_px']} px / {fr['mean_nme_pct']}% ({fr['samples']})" if fr["samples"] else "n/a (0)"
        pr_str = f"{pr['mean_px']} px / {pr['mean_nme_pct']}% ({pr['samples']})" if pr["samples"] else "n/a (0)"
        lines.append(f"| {region} | {fr_str} | {pr_str} |")

    if gop is not None:
        lines += [
            "",
            "## GOP Chunk Boundary Continuity Test (Distributed Multi-Chunk Halos)",
            "",
            f"- **Chunks:** {gop['chunks']} (halo={gop['halo_frames']} frames, seam frames={gop['seam_frames']})",
            f"- **Timeline Problems:** {len(gop['timeline_problems'])}",
            f"- **Flicker Spikes at Seams:** {gop['flicker_spikes']}",
            f"- **Track-ID Resets / Drops at Seams:** {gop['track_id_resets']}",
            f"- **Status:** {'PASS' if gop['passed'] else 'FAIL'}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 7 A-Tier Automated Swap Verification Suite")
    ap.add_argument("--video", default=None, help="Target video path")
    ap.add_argument("--source", action="append", default=None, help="Source image, directory, or .fsz (repeatable)")
    ap.add_argument("--out", default=None, help="Output directory for scorecard & artifacts")
    ap.add_argument("--frames", type=int, default=0, help="Evaluate first N frames (0 = full clip)")
    ap.add_argument("--threads", type=int, default=20, help="Worker thread count (default 20)")
    ap.add_argument("--swap-mode", choices=["all", "selected"], default="all")
    ap.add_argument("--skip-gop-test", action="store_true", help="Skip distributed GOP chunk boundary test")
    ap.add_argument("--gop-frames", type=int, default=72, help="Frames for GOP chunk boundary test")
    ap.add_argument("--render-only-video", default=None, help="Score an existing rendered video without re-rendering")
    args = ap.parse_args(argv)

    video_path = os.path.abspath(args.video) if args.video else default_video_path()
    source_inputs = [os.path.abspath(s) for s in args.source] if args.source else default_source_paths()
    render_only_video = os.path.abspath(args.render_only_video) if args.render_only_video else None
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out).resolve() if args.out else (REPO_ROOT / ".roop" / "a_tier_verify" / ts)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Initialize the real pipeline (config_sync + TensorRT DLL PATH + model admission)
    from roop.benchmark import regression as rg
    setup = rg.prepare_pipeline(int(args.threads), rg.default_source(), print)
    _, resolved_sources = load_sources_into_globals(source_inputs, setup)

    eval_clip = video_path
    if args.frames > 0 and not render_only_video:
        eval_clip = str(out_dir / f"input_{args.frames}f.mp4")
        prepare_cfr_slice(video_path, eval_clip, max_frames=args.frames)

    if render_only_video:
        rendered_path = render_only_video
        swap_log = {}
        wall_s = 0.0
        vram_stats = {"card_peak_mb": 0.0, "card_base_mb": 0.0, "proc_peak_mb": 0.0, "card_peak_gb": 0.0}
    else:
        rendered_path, swap_log, wall_s, vram_stats = run_production_render(
            setup, eval_clip, str(out_dir / "render"), swap_mode=args.swap_mode
        )

    evaluator = Evaluator()
    metrics = evaluate_video_pair(evaluator, eval_clip, rendered_path, swap_log=swap_log, max_frames=args.frames)
    metrics.pop("_per_frame_records", None)

    gop_result = None
    if not args.skip_gop_test:
        # Release main-render pools cleanly before spawning distributed chunk workers
        from roop.core import release_resources
        release_resources()
        gop_result = run_gop_boundary_continuity_test(
            evaluator, video_path, resolved_sources, out_dir,
            gop_frames=int(args.gop_frames), threads=int(args.threads),
        )

    n_eval = max(1, int(metrics["frames_evaluated"]))
    sustained_fps = round(n_eval / wall_s, 3) if wall_s > 0 else None
    vram_passed = vram_stats["card_peak_gb"] < 10.5

    import roop.globals as g
    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "video": video_path,
            "eval_clip": eval_clip,
            "rendered_output": rendered_path,
            "sources": resolved_sources,
        },
        "config": {
            "swap_model": setup.options.swap_model,
            "enhancer": getattr(g, "selected_enhancer", None),
            "mask_engine": getattr(getattr(g, "CFG", None), "mask_engine", None),
            "detector_engine": getattr(getattr(g, "CFG", None), "detector_engine", None),
            "provider": getattr(getattr(g, "CFG", None), "provider", None),
            "threads": int(args.threads),
            "swap_mode": args.swap_mode,
        },
        "performance": {
            "wall_s": round(wall_s, 2),
            "sustained_fps": sustained_fps,
            "vram_card_peak_mb": vram_stats["card_peak_mb"],
            "vram_card_base_mb": vram_stats["card_base_mb"],
            "vram_proc_peak_mb": vram_stats["proc_peak_mb"],
            "vram_card_peak_gb": vram_stats["card_peak_gb"],
            "vram_target_max_gb": 10.5,
            "vram_passed": vram_passed,
        },
        "metrics": metrics,
        "gop_boundary_continuity": gop_result,
    }

    json_path = out_dir / "a_tier_scorecard.json"
    md_path = out_dir / "a_tier_scorecard.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_scorecard(report), encoding="utf-8")
    print(f"[A-Tier Verify] JSON scorecard -> {json_path}", flush=True)
    print(f"[A-Tier Verify] Markdown scorecard -> {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
