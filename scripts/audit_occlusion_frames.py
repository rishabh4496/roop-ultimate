#!/usr/bin/env python3
"""Every-frame occlusion audit and diagnostic exporter.

Cluster manifest schema (roop.occlusion-clusters/v1)::

    {"schema":"roop.occlusion-clusters/v1",
     "target_embeddings":{"Synth_A":[...],"Synth_B":[...]},
     "clusters":{"Cluster_A":{"source_centroid":[...],"frames":{
       "0":{"bbox":[x1,y1,x2,y2],"visible":true,"embedding":[...],
            "yaw_deg":0,"landmarks":[[x,y],...],"foreground_mask":[[0,1,...]]}}}}}

Telemetry schema (roop.occlusion-telemetry/v1), JSON or JSONL::

    {"schema":"roop.occlusion-telemetry/v1","frames":[{"frame_idx":0,
     "tracks":{"Cluster_A":{"bbox":[...],"output_bbox":[...],
       "embedding":[...],"output_embedding":[...],"yaw_deg":0,
       "landmarks":[[x,y],...],"warp_matrix":[[1,0,0],[0,1,0]],
       "occlusion_ratio":0,"depth_map":[[...]],"z_mask":[[...]],
       "foreground_mask":[[...],...],"active_layer_mask":[[...],...],
       "dropout":false,"gap_bridged":false,"peak_vram_mb":0,
       "swap_engine":"...","enhancer":"..."}}}]}

The `frames` list can be a frame-indexed object instead. Target and per-frame
embeddings are unit-normalized on read. CUDA model use goes through the app's
headless initializer and is rejected if the resulting sessions are CPU-led.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLUSTER_SCHEMA = "roop.occlusion-clusters/v1"
TELEMETRY_SCHEMA = "roop.occlusion-telemetry/v1"
BLEED_LIMIT = 2.0 / 255.0
IDENTITY_GAIN_MIN = 0.02
CROSS_TRACK_MARGIN = 0.05
FLICKER_LIMIT = 0.05
LANDMARK_JUMP_LIMIT_IOD = 0.5
BLUR_RATIO_MIN = 0.5
HALO_RATIO_MAX = 1.5
_MISSING = object()


def unit(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    norm = float(np.linalg.norm(vector))
    return vector / norm if vector.size and np.isfinite(norm) and norm > 1e-8 else None


def cosine(left: Any, right: Any) -> Optional[float]:
    a, b = unit(left), unit(right)
    if a is None or b is None or a.size != b.size:
        return None
    return float(np.dot(a, b))


def bbox_iou(a: Any, b: Any) -> Optional[float]:
    if a is None or b is None:
        return None
    try:
        ax1, ay1, ax2, ay2 = np.asarray(a, dtype=float).reshape(4)
        bx1, by1, bx2, by2 = np.asarray(b, dtype=float).reshape(4)
    except (TypeError, ValueError):
        return None
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / max(area_a + area_b - inter, 1e-9))


def assert_frame_count(audited_frames: list[int], total_frames: int) -> None:
    assert len(audited_frames) == total_frames


def identity_dropout(source_embedding: Any, output_embedding: Any, target_embedding: Any,
                     source_cluster: Any, mean_abs_delta: Optional[float]) -> tuple[bool, dict]:
    source_target = cosine(source_embedding, target_embedding)
    output_target = cosine(output_embedding, target_embedding)
    output_source = cosine(output_embedding, source_cluster)
    gain = (output_target - source_target
            if output_target is not None and source_target is not None else None)
    dropout = (output_target is None or gain is None or gain <= IDENTITY_GAIN_MIN
               or (mean_abs_delta is not None and mean_abs_delta <= (1.0 / 255.0)))
    if output_target is not None and output_source is not None and output_source >= output_target:
        dropout = True
    return bool(dropout), {"source_to_target": source_target, "output_to_target": output_target,
                           "output_to_source_cluster": output_source, "target_gain": gain}


def cross_track_id_switch(assigned_cosine: Optional[float], other_cosine: Optional[float]) -> bool:
    return (assigned_cosine is not None and other_cosine is not None
            and other_cosine > assigned_cosine + CROSS_TRACK_MARGIN)


def _bbox_mask(shape: tuple[int, int], bbox: Any, inset: int = 0) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), np.uint8)
    if bbox is None:
        return mask
    try:
        x1, y1, x2, y2 = np.rint(np.asarray(bbox, dtype=float).reshape(4)).astype(int)
    except (TypeError, ValueError):
        return mask
    x1, y1 = max(0, x1 + inset), max(0, y1 + inset)
    x2, y2 = min(width, x2 - inset), min(height, y2 - inset)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask


def measure_bleed(source: np.ndarray, output: np.ndarray, bbox: Any,
                  segmentation: Any = None) -> dict:
    """Measure unmodified foreground after a two-pixel AA-boundary erosion."""
    if source.shape != output.shape:
        raise ValueError("bleed inputs must have matching dimensions")
    mask_source = "segmentation" if segmentation is not None else "bbox_inset_fallback"
    if segmentation is None:
        mask = _bbox_mask(source.shape[:2], bbox, inset=2)
    else:
        mask = np.asarray(segmentation, dtype=np.uint8)
        if mask.shape != source.shape[:2]:
            mask = cv2.resize(mask, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    pixels = np.abs(source.astype(np.float64) - output.astype(np.float64)).mean(axis=2) / 255.0
    values = pixels[mask > 0]
    return {"mask_source": mask_source,
            "mean_abs_delta": float(values.mean()) if values.size else None,
            "p95_abs_delta": float(np.percentile(values, 95)) if values.size else None,
            "max_abs_delta": float(values.max()) if values.size else None,
            "pixel_count": int(values.size)}


def landmark_jump_iod(previous: Any, current: Any) -> Optional[float]:
    if previous is None or current is None:
        return None
    try:
        a, b = np.asarray(previous, dtype=np.float32), np.asarray(current, dtype=np.float32)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 2:
            return None
        iod = _interocular_distance(a)
        return float(np.linalg.norm(b - a, axis=1).mean() / max(iod, 1e-6))
    except (TypeError, ValueError):
        return None


def _interocular_distance(points: np.ndarray) -> float:
    if len(points) >= 68:
        left_eye = points[36:42].mean(axis=0)
        right_eye = points[42:48].mean(axis=0)
        return float(np.linalg.norm(left_eye - right_eye))
    return float(np.linalg.norm(points[0] - points[1])) if len(points) >= 2 else 1.0


def yaw_from_5pt(landmarks: Any) -> Optional[float]:
    """Approximate yaw from the nose offset relative to the two eye centers."""
    try:
        points = np.asarray(landmarks, dtype=np.float32)
        if points.shape != (5, 2):
            return None
        eye_mid = (points[0] + points[1]) * 0.5
        iod = max(float(np.linalg.norm(points[0] - points[1])), 1e-6)
        ratio = 2.0 * float(points[2, 0] - eye_mid[0]) / iod
        return float(np.degrees(np.arcsin(np.clip(ratio, -0.95, 0.95))))
    except (TypeError, ValueError):
        return None


def _flow_flicker(source_prev: np.ndarray, source_now: np.ndarray,
                  output_prev: np.ndarray, output_now: np.ndarray, bbox: Any) -> Optional[float]:
    if bbox is None or source_prev.shape != source_now.shape or output_prev.shape != output_now.shape:
        return None
    prev_gray = cv2.cvtColor(source_prev, cv2.COLOR_BGR2GRAY)
    now_gray = cv2.cvtColor(source_now, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, now_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h, w = prev_gray.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = xx - flow[..., 0], yy - flow[..., 1]
    warped_source = cv2.remap(source_prev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_output = cv2.remap(output_prev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = _bbox_mask((h, w), bbox).astype(bool)
    if not mask.any():
        return None
    source_delta = np.abs(source_now.astype(np.float32) - warped_source.astype(np.float32)).mean(axis=2)
    output_delta = np.abs(output_now.astype(np.float32) - warped_output.astype(np.float32)).mean(axis=2)
    return float(np.abs(output_delta[mask] - source_delta[mask]).mean() / 255.0)


def _roi_delta(source: np.ndarray, output: Optional[np.ndarray], bbox: Any) -> dict:
    if output is None or bbox is None:
        return {"mean_abs_delta": None, "max_abs_delta": None}
    mask = _bbox_mask(source.shape[:2], bbox)
    if not mask.any():
        return {"mean_abs_delta": None, "max_abs_delta": None}
    values = np.abs(source.astype(np.float32) - output.astype(np.float32)).mean(axis=2)[mask > 0] / 255.0
    return {"mean_abs_delta": float(values.mean()), "max_abs_delta": float(values.max())}


def _edge_metrics(source: np.ndarray, output: Optional[np.ndarray], bbox: Any) -> dict:
    if output is None or bbox is None:
        return {"edge_halo_ratio": None, "laplacian_sharpness_ratio": None}
    x1, y1, x2, y2 = np.rint(np.asarray(bbox, dtype=float).reshape(4)).astype(int)
    h, w = source.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return {"edge_halo_ratio": None, "laplacian_sharpness_ratio": None}
    a = cv2.cvtColor(source[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(output[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    border = np.zeros(a.shape, np.uint8)
    border[:2, :] = border[-2:, :] = 1
    border[:, :2] = border[:, -2:] = 1
    interior = border == 0
    ea, eb = cv2.Canny(a, 80, 160), cv2.Canny(b, 80, 160)
    halo_a = float((ea[border > 0] > 0).mean())
    halo_b = float((eb[border > 0] > 0).mean())
    sharp_a = float(cv2.Laplacian(a, cv2.CV_32F).var())
    sharp_b = float(cv2.Laplacian(b, cv2.CV_32F).var())
    return {"edge_halo_ratio": (halo_b + 1e-6) / (halo_a + 1e-6),
            "laplacian_sharpness_ratio": (sharp_b + 1e-6) / (sharp_a + 1e-6),
            "interior_edge_density_source": float((ea[interior] > 0).mean()),
            "interior_edge_density_output": float((eb[interior] > 0).mean())}


def load_records(path: Optional[Path], expected_schema: str) -> dict:
    if path is None:
        return {}
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
        header = (lines.pop(0) if lines and lines[0].get("schema") == expected_schema
                  and "frame_idx" not in lines[0] else {"schema": expected_schema})
        value = {**header, "frames": lines}
    else:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
            header = (lines.pop(0) if lines and lines[0].get("schema") == expected_schema
                      and "frame_idx" not in lines[0] else {"schema": expected_schema})
            value = {**header, "frames": lines}
    if value.get("schema") != expected_schema:
        raise ValueError(f"{path}: expected schema {expected_schema!r}")
    frames = value.get("frames", [])
    if isinstance(frames, dict):
        frames = [dict(v, frame_idx=int(k)) for k, v in frames.items()]
    if not isinstance(frames, list) or any(not isinstance(row, dict) or "frame_idx" not in row for row in frames):
        raise ValueError(f"{path}: frames must be a list or frame-indexed object")
    frame_map = {int(row["frame_idx"]): row for row in frames}
    if len(frame_map) != len(frames) or any(idx < 0 for idx in frame_map):
        raise ValueError(f"{path}: duplicate or negative frame_idx")
    value["_frames"] = frame_map
    return value


def _records_from_clusters(manifest: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for name, cluster in (manifest.get("clusters") or {}).items():
        for frame_idx, record in (cluster.get("frames") or {}).items():
            out.setdefault(int(frame_idx), {}).setdefault("tracks", {})[name] = record
    return out


def _validate_vector(value: Any, name: str) -> None:
    if value is None:
        return
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if not vector.size or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a non-empty finite numeric vector")


def _validate_bbox(value: Any, name: str) -> None:
    if value is None:
        return
    box = np.asarray(value, dtype=np.float32).reshape(-1)
    if box.size != 4 or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"{name} must be finite [x1,y1,x2,y2] with positive area")


def _validate_cluster_manifest(manifest: dict) -> None:
    clusters = manifest.get("clusters")
    if not isinstance(clusters, dict):
        raise ValueError("cluster manifest needs a clusters object")
    targets = manifest.get("target_embeddings", {})
    if not isinstance(targets, dict):
        raise ValueError("cluster manifest target_embeddings must be an object")
    for label, vector in targets.items():
        _validate_vector(vector, f"target_embeddings.{label}")
    for name, cluster in clusters.items():
        if not isinstance(cluster, dict) or not isinstance(cluster.get("frames", {}), dict):
            raise ValueError(f"clusters.{name}.frames must be a frame-indexed object")
        _validate_vector(cluster.get("source_centroid"), f"clusters.{name}.source_centroid")
        for idx, row in cluster.get("frames", {}).items():
            try:
                if int(idx) < 0:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"clusters.{name} has an invalid frame index {idx!r}") from None
            if not isinstance(row, dict):
                raise ValueError(f"clusters.{name}.frames.{idx} must be an object")
            _validate_bbox(row.get("bbox", row.get("source_bbox")), f"clusters.{name}.frames.{idx}.bbox")
            _validate_vector(row.get("embedding", row.get("source_embedding")),
                             f"clusters.{name}.frames.{idx}.embedding")


def _validate_telemetry(telemetry: dict) -> None:
    for idx, frame in telemetry.get("_frames", {}).items():
        tracks = frame.get("tracks")
        if not isinstance(tracks, dict):
            raise ValueError(f"telemetry frame {idx} needs a tracks object")
        for name, row in tracks.items():
            if not isinstance(row, dict):
                raise ValueError(f"telemetry frame {idx} track {name} must be an object")
            for key in ("bbox", "source_bbox", "output_bbox"):
                _validate_bbox(row.get(key), f"telemetry frame {idx} {name}.{key}")
            for key in ("embedding", "source_embedding", "output_embedding"):
                _validate_vector(row.get(key), f"telemetry frame {idx} {name}.{key}")


def _fps(value: Any) -> Optional[float]:
    try:
        result = float(Fraction(str(value)))
        return result if math.isfinite(result) and result > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _ffprobe(path: Path) -> dict:
    proc = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
                           "-show_format", "-of", "json", str(path)], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", check=True)
    value = json.loads(proc.stdout)
    video = next((s for s in value.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"no video stream: {path}")
    audio = next((s for s in value.get("streams", []) if s.get("codec_type") == "audio"), None)
    def duration(stream):
        if stream is None:
            return None
        if stream.get("duration") not in (None, "N/A"):
            return float(stream["duration"])
        if stream.get("duration_ts") is not None and stream.get("time_base"):
            return float(stream["duration_ts"]) * float(Fraction(stream["time_base"]))
        return float(value.get("format", {}).get("duration", 0) or 0)
    count = video.get("nb_read_frames") or video.get("nb_frames")
    try:
        count = int(count) if count not in (None, "N/A") else None
    except (TypeError, ValueError):
        count = None
    return {"width": int(video["width"]), "height": int(video["height"]),
            "fps": _fps(video.get("avg_frame_rate")) or _fps(video.get("r_frame_rate")),
            "frame_count": count, "video_codec": video.get("codec_name"),
            "has_audio": audio is not None, "audio_codec": audio.get("codec_name") if audio else None,
            "audio_duration_s": duration(audio)}


def _read_still(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise OSError(f"could not decode image: {path}")
    return frame


def _ffmpeg_frames(path: Path, width: int, height: int) -> Iterable[np.ndarray]:
    frame_bytes = width * height * 3
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "pipe:1"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    try:
        assert proc.stdout is not None
        while True:
            block = bytearray()
            while len(block) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(block))
                if not chunk:
                    break
                block.extend(chunk)
            if not block:
                break
            if len(block) != frame_bytes:
                raise OSError(f"truncated ffmpeg frame pipe for {path}")
            yield np.frombuffer(block, dtype=np.uint8).reshape(height, width, 3).copy()
        if proc.wait() != 0:
            raise OSError(f"ffmpeg could not decode {path}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def decode_frames(path: Path, probe: dict) -> Iterable[np.ndarray]:
    if path.suffix.lower() in IMAGE_EXTS:
        yield _read_still(path)
        return
    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read() if capture.isOpened() else (False, None)
    if not ok or frame is None:
        capture.release()
        yield from _ffmpeg_frames(path, probe["width"], probe["height"])
        return
    try:
        yield frame
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


class AppFaceAnalyzer:
    """Use roop's admitted face analyzer and fail closed on a CPU CUDA request."""
    def __init__(self, device: str):
        if str(APP) not in sys.path:
            sys.path.insert(0, str(APP))
        tests_dir = APP / "tests"
        if str(tests_dir) not in sys.path:
            sys.path.insert(0, str(tests_dir))
        from angle_bench import init_pipeline
        self.globals = init_pipeline("cuda" if device == "cuda" else "cpu", "hyperswap", "none", "none",
                                     sync_config=True)
        from roop import face_util
        self.face_util = face_util

    def verify_provider(self) -> None:
        analyzer = self.face_util.FACE_ANALYSER
        if analyzer is None:
            return
        sessions = [getattr(model, "session", None) for model in getattr(analyzer, "models", {}).values()]
        sessions = [session for session in sessions if session is not None and hasattr(session, "get_providers")]
        if self.globals.CFG.provider == "cuda":
            providers = [session.get_providers() for session in sessions]
            if not providers or any(not chain or chain[0] != "CUDAExecutionProvider" for chain in providers):
                raise RuntimeError(f"CUDA requested but Roop face sessions are not CUDA-led: {providers}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        faces = self.face_util.get_all_faces(frame, rescue=False) or []
        if self.face_util.FACE_ANALYSER is None:
            raise RuntimeError("Roop face analyzer returned without initializing a model")
        self.verify_provider()
        result = []
        for face in faces:
            bbox = getattr(face, "bbox", None)
            if bbox is None and isinstance(face, dict):
                bbox = face.get("bbox")
            emb = getattr(face, "embedding", None)
            if emb is None and isinstance(face, dict):
                emb = face.get("embedding")
            landmarks = getattr(face, "kps", None)
            if landmarks is None and isinstance(face, dict):
                landmarks = face.get("kps")
            pose = getattr(face, "pose", None)
            result.append({"bbox": np.asarray(bbox, dtype=np.float32).tolist() if bbox is not None else None,
                           "embedding": np.asarray(emb, dtype=np.float32).tolist() if emb is not None else None,
                           "landmarks": np.asarray(landmarks, dtype=np.float32).tolist() if landmarks is not None else None,
                           "yaw_deg": float(np.asarray(pose).reshape(-1)[1]) if pose is not None and len(pose) > 1 else None})
        return result


def _load_faceset_embedding(path: Path, analyzer: Optional[AppFaceAnalyzer]) -> np.ndarray:
    from roop.faceset_manager import load_and_validate_faceset
    result = load_and_validate_faceset(str(path), "default")
    if analyzer is not None:
        analyzer.verify_provider()
    if not result.entries:
        raise ValueError(f"faceset has no usable embeddings: {path}; skipped={list(result.skipped)}")
    mean = unit(np.mean(np.asarray(result.embeddings, dtype=np.float32), axis=0))
    if mean is None:
        raise ValueError(f"faceset embeddings are invalid: {path}")
    return mean


def _assign_faces(boxes: dict[str, Any], faces: list[dict], minimum_iou: float = 0.05) -> dict[str, dict]:
    candidates = []
    for name, box in boxes.items():
        if box is None:
            continue
        for index, face in enumerate(faces):
            score = bbox_iou(box, face.get("bbox")) or 0.0
            if score >= minimum_iou:
                candidates.append((score, name, index))
    assigned_names, assigned_faces, result = set(), set(), {}
    for _score, name, index in sorted(candidates, key=lambda value: (-value[0], value[1], value[2])):
        if name not in assigned_names and index not in assigned_faces:
            result[name] = faces[index]
            assigned_names.add(name)
            assigned_faces.add(index)
    return result


def _track_detections(faces: list[dict], previous: dict[str, dict]) -> dict[str, dict]:
    """Stable geometry/appearance association; no detector result indexes are identities."""
    if not previous:
        ordered = sorted(faces, key=lambda face: (float(face["bbox"][0]) if face.get("bbox") else math.inf,
                                                  float(face["bbox"][1]) if face.get("bbox") else math.inf))
        return {"Cluster_A" if i == 0 else "Cluster_B" if i == 1 else f"Subject_{i + 1}": face
                for i, face in enumerate(ordered)}
    unused = list(faces)
    matched = {}
    for name, old in previous.items():
        if not unused:
            break
        old_vec = unit(old.get("embedding"))
        def score(face):
            overlap = bbox_iou(old.get("bbox"), face.get("bbox")) or 0.0
            appearance = cosine(old_vec, face.get("embedding"))
            return overlap + 0.2 * ((appearance + 1.0) / 2.0 if appearance is not None else 0.0)
        picked = max(unused, key=score)
        if (bbox_iou(old.get("bbox"), picked.get("bbox")) or 0.0) >= 0.02:
            matched[name] = picked
            unused.remove(picked)
    for face in sorted(unused, key=lambda item: item.get("bbox", [math.inf])[0]):
        next_id = 1
        while f"Subject_{next_id}" in matched or f"Subject_{next_id}" in previous:
            next_id += 1
        matched[f"Subject_{next_id}"] = face
    return matched


def _frame_map(record: dict, frame_idx: int) -> dict:
    item = record.get("_frames", {}).get(frame_idx, {})
    return item.get("tracks", item)


def _get(value: Any, *keys: str, default=None):
    for key in keys:
        if isinstance(value, dict) and key in value:
            return value[key]
    return default


def match_tracks(telemetry_tracks: dict, named: dict) -> dict:
    """Telemetry rows renamed to the manifest's cluster names by box overlap (the app keys them by track id)."""
    boxes = {name: _get(meta, "bbox", "source_bbox") for name, meta in named.items() if name not in telemetry_tracks}
    unnamed = {key: row for key, row in telemetry_tracks.items() if key not in named}
    matched = _assign_faces(boxes, list(unnamed.values()))
    taken = {id(row) for row in matched.values()}
    return {**{key: row for key, row in telemetry_tracks.items() if id(row) not in taken}, **matched}


def _target_reference(manifest: dict, faceset_vec: Optional[np.ndarray], label: str,
                      target_key: str) -> Optional[np.ndarray]:
    if faceset_vec is not None:
        return faceset_vec
    vectors = manifest.get("target_embeddings") or {}
    value = vectors.get(label)
    return unit(vectors.get(target_key) if value is None else value)


def _metric_row(frame_idx: int, source: np.ndarray, output: Optional[np.ndarray],
                detections_source: list[dict], detections_output: list[dict],
                source_tracks: dict[str, dict], manifest: dict, telemetry: dict,
                mode: str, target_a: Optional[np.ndarray], target_b: Optional[np.ndarray],
                previous: dict) -> dict:
    track_meta = _frame_map(manifest, frame_idx)
    tel_meta = match_tracks(_frame_map(telemetry, frame_idx), {**source_tracks, **track_meta})
    tracks = {}
    flags = []
    active_names = {"Cluster_A"} if mode == "phase_a" else {"Cluster_A", "Cluster_B"} if mode == "phase_b" else set()
    references = {"target_a": target_a, "target_b": target_b}
    cluster_defs = manifest.get("clusters") or {}
    names = ["Cluster_A", "Cluster_B"] + sorted((set(track_meta) | set(tel_meta) | set(source_tracks) | set(cluster_defs)) -
                                                       {"Cluster_A", "Cluster_B"})
    source_boxes = {}
    output_boxes = {}
    output_search_boxes = {}
    for name in names:
        meta, tel, tracked = track_meta.get(name, {}), tel_meta.get(name, {}), source_tracks.get(name, {})
        source_boxes[name] = _get(meta, "bbox", "source_bbox",
                                  default=_get(tel, "source_bbox", "bbox", default=tracked.get("bbox")))
        output_boxes[name] = _get(tel, "output_bbox", "bbox_out", default=meta.get("output_bbox"))
        output_search_boxes[name] = output_boxes[name] if output_boxes[name] is not None else source_boxes[name]
    source_face_map = _assign_faces(source_boxes, detections_source)
    output_face_map = _assign_faces(output_search_boxes, detections_output)
    for name in names:
        meta = track_meta.get(name, {})
        tel = tel_meta.get(name, {})
        tracked = source_tracks.get(name, {})
        source_box = source_boxes[name]
        source_face = source_face_map.get(name)
        source_embedding = _get(meta, "embedding", "source_embedding",
                                default=_get(tel, "embedding", "source_embedding",
                                             default=source_face.get("embedding") if source_face else tracked.get("embedding")))
        output_face = output_face_map.get(name)
        output_box = output_boxes[name]
        if output is not None and output_box is None and output_face is not None:
            output_box = output_face.get("bbox")
        output_embedding = _get(tel, "output_embedding", default=_get(meta, "output_embedding", default=output_face.get("embedding") if output_face else None))
        source_embedding = unit(source_embedding)
        output_embedding = unit(output_embedding)
        centroid = unit(cluster_defs.get(name, {}).get("source_centroid"))
        if centroid is None:
            old_sum = previous.get(name, {}).get("source_embedding_sum")
            if source_embedding is not None:
                old = np.asarray(old_sum, dtype=np.float32) if old_sum is not None else None
                if old is None or old.shape != source_embedding.shape:
                    old = source_embedding.copy()
                else:
                    old = old + source_embedding
                centroid = unit(old)
            else:
                old = np.asarray(old_sum, dtype=np.float32) if old_sum is not None else None
                centroid = unit(old)
        assigned_key, other_key = (("target_a", "target_b") if name == "Cluster_A" else
                                   ("target_b", "target_a") if name == "Cluster_B" else (None, None))
        assigned_ref = references[assigned_key] if assigned_key else None
        delta = _roi_delta(source, output, source_box)
        source_cos_a, source_cos_b = cosine(source_embedding, target_a), cosine(source_embedding, target_b)
        output_cos_a, output_cos_b = cosine(output_embedding, target_a), cosine(output_embedding, target_b)
        output_assigned = (output_cos_a if assigned_key == "target_a" else output_cos_b) if assigned_key else None
        output_other = (output_cos_b if other_key == "target_b" else output_cos_a) if other_key else None
        visible = bool(_get(meta, "visible", default=_get(tel, "visible", default=source_box is not None)))
        if _get(meta, "gap_bridged", default=False) or _get(tel, "gap_bridged", default=False):
            visible = True
        yaw_input = _get(tel, "yaw_deg", default=meta.get("yaw_deg"))
        face_yaw = (source_face or {}).get("yaw_deg")
        yaw = yaw_input if yaw_input is not None else face_yaw
        landmarks = _get(tel, "landmarks", default=_get(meta, "landmarks", default=(source_face or {}).get("landmarks")))
        yaw_method = "telemetry_or_manifest" if yaw_input is not None else "face_pose" if face_yaw is not None else None
        if yaw is None:
            yaw = yaw_from_5pt(landmarks)
            if yaw is not None:
                yaw_method = "five_point_estimate"
        details = {"source_bbox": source_box, "output_bbox": output_box,
                   "visible_source": visible, "visible_output": output_box is not None,
                   "source_embedding_available": source_embedding is not None,
                   "output_embedding_available": output_embedding is not None,
                   "bbox_iou_source_output": bbox_iou(source_box, output_box),
                   "mean_abs_pixel_delta": delta["mean_abs_delta"],
                   "max_abs_pixel_delta": delta["max_abs_delta"],
                   "cosines": {"source_to_target_a": source_cos_a, "source_to_target_b": source_cos_b,
                               "output_to_target_a": output_cos_a, "output_to_target_b": output_cos_b,
                               "source_to_cluster_centroid": cosine(source_embedding, centroid),
                               "output_to_cluster_centroid": cosine(output_embedding, centroid)},
                   "yaw_deg": yaw, "yaw_method": yaw_method,
                   "landmarks": landmarks,
                   "warp_matrix": _get(tel, "warp_matrix", default=meta.get("warp_matrix")),
                   "occlusion_ratio": _get(tel, "occlusion_ratio", default=meta.get("occlusion_ratio")),
                   "foreground_mask": _get(tel, "foreground_mask", default=meta.get("foreground_mask")),
                   "active_layer_mask": _get(tel, "active_layer_mask", default=meta.get("active_layer_mask")),
                   "depth_map": _get(tel, "depth_map", default=meta.get("depth_map")),
                   "z_mask": _get(tel, "z_mask", default=meta.get("z_mask")),
                   "dropout_telemetry": bool(_get(tel, "dropout", default=meta.get("dropout", False))),
                   "gap_bridged": bool(_get(tel, "gap_bridged", default=meta.get("gap_bridged", False))),
                   "swap_engine": _get(tel, "swap_engine", default=meta.get("swap_engine")),
                   "enhancer": _get(tel, "enhancer", default=meta.get("enhancer")),
                   "peak_vram_mb": _get(tel, "peak_vram_mb", default=meta.get("peak_vram_mb"))}
        if name in active_names and visible:
            if assigned_ref is None:
                flags.append({"category": "identity_reference_missing", "track": name})
            else:
                dropped, identity = identity_dropout(source_embedding, output_embedding, assigned_ref,
                                                     centroid, delta["mean_abs_delta"])
                details["identity_execution"] = identity
                if dropped or details["dropout_telemetry"] or not details["visible_output"]:
                    flags.append({"category": "track_or_processing_dropout", "track": name})
                if mode == "phase_b" and cross_track_id_switch(output_assigned, output_other):
                    flags.append({"category": "cross_track_id_switch", "track": name})
        if mode == "phase_a" and name != "Cluster_A" and output is not None and visible and source_box is not None:
            segmentation = _get(tel, "foreground_mask", default=meta.get("foreground_mask"))
            bleed = measure_bleed(source, output, source_box, segmentation)
            details["foreground_bleed"] = bleed
            if bleed["mean_abs_delta"] is not None and bleed["mean_abs_delta"] > BLEED_LIMIT:
                flags.append({"category": "phase_a_foreground_bleed", "track": name})
        prev = previous.get(name, {})
        jump = landmark_jump_iod(prev.get("landmarks"), details["landmarks"])
        if jump is not None:
            details["landmark_jump_iod"] = jump
            if jump > LANDMARK_JUMP_LIMIT_IOD:
                flags.append({"category": "alignment_landmark_jump", "track": name})
        warp = details["warp_matrix"]
        if warp is not None and prev.get("warp_matrix") is not None:
            try:
                wa, wb = np.asarray(prev["warp_matrix"], dtype=float).reshape(2, 3), np.asarray(warp, dtype=float).reshape(2, 3)
                points = np.asarray(details.get("landmarks") if details.get("landmarks") is not None else [[0, 0], [1, 0]], dtype=float)
                iod = max(1.0, _interocular_distance(points))
                warp_jump = float((np.linalg.norm(wa[:, 2] - wb[:, 2]) + np.linalg.norm(wa[:, :2] - wb[:, :2])) / iod)
                details["warp_jump_iod"] = warp_jump
                if warp_jump > LANDMARK_JUMP_LIMIT_IOD:
                    flags.append({"category": "alignment_warp_jump", "track": name})
            except (ValueError, TypeError, IndexError):
                details["warp_jump_iod"] = None
        if output is not None:
            details.update(_edge_metrics(source, output, source_box))
        if details.get("laplacian_sharpness_ratio") is not None and details["laplacian_sharpness_ratio"] < BLUR_RATIO_MIN:
            flags.append({"category": "blur_collapse", "track": name})
        if details.get("edge_halo_ratio") is not None and details["edge_halo_ratio"] > HALO_RATIO_MAX:
            flags.append({"category": "edge_halo", "track": name})
        tracks[name] = details
        old_sum = previous.get(name, {}).get("source_embedding_sum")
        if centroid is not None:
            # Store the unnormalized sum so a no-manifest cluster centroid grows across frames.
            old_sum_arr = np.asarray(old_sum, dtype=np.float32) if old_sum is not None else None
            if source_embedding is not None:
                old_sum = (old_sum_arr + source_embedding if old_sum_arr is not None and old_sum_arr.shape == source_embedding.shape
                           else source_embedding.copy()).tolist()
        previous[name] = {"landmarks": details["landmarks"], "warp_matrix": warp,
                          "source_embedding_sum": old_sum}

    overlap = bbox_iou(tracks["Cluster_A"]["source_bbox"], tracks["Cluster_B"]["source_bbox"])
    overlap = overlap or 0.0
    occ = max([float(t.get("occlusion_ratio") or 0) for t in tracks.values()] + [0.0])
    row = {"frame_idx": frame_idx, "tracks": tracks,
           "pairwise_bbox_iou": overlap, "occlusion_overlap": bool(overlap > 0.01 or occ > 0.05),
           "occlusion_ratio": occ, "flags": flags,
           "global_mean_abs_pixel_delta": (float(np.abs(source.astype(np.float32) - output.astype(np.float32)).mean() / 255.0)
                                             if output is not None else None)}
    return row


def _ranges(indices: Iterable[int]) -> list[list[int]]:
    values = sorted(set(int(i) for i in indices))
    if not values:
        return []
    out, start, end = [], values[0], values[0]
    for item in values[1:]:
        if item == end + 1:
            end = item
        else:
            out.append([start, end])
            start = end = item
    out.append([start, end])
    return out


def _add_contact(contacts: dict, frame_idx: int, priority: int,
                 source: np.ndarray, output: Optional[np.ndarray], row: dict, maximum: int,
                 spool_dir: Optional[Path] = None) -> None:
    if maximum <= 0:
        return
    old = contacts.get(frame_idx)
    if old is not None and old["priority"] <= priority:
        return
    if spool_dir is None:
        spool_dir = Path(tempfile.gettempdir()) / "roop_occlusion_contact_spool"
    spool_dir.mkdir(parents=True, exist_ok=True)
    token = f"{frame_idx:09d}_{priority}_{id(row):x}"
    source_path = spool_dir / f"{token}_source.png"
    ok, encoded = cv2.imencode(".png", source)
    if not ok:
        raise OSError(f"could not spool contact source frame {frame_idx}")
    encoded.tofile(str(source_path))
    output_path = None
    if output is not None:
        output_path = spool_dir / f"{token}_output.png"
        ok, encoded = cv2.imencode(".png", output)
        if not ok:
            raise OSError(f"could not spool contact output frame {frame_idx}")
        encoded.tofile(str(output_path))
    if old is not None:
        for key in ("source_path", "output_path"):
            if old.get(key):
                Path(old[key]).unlink(missing_ok=True)
    contacts[frame_idx] = {"priority": priority, "source_path": str(source_path),
                           "output_path": str(output_path) if output_path else None, "row": row}


def _remove_contact(contacts: dict, frame_idx: Optional[int]) -> None:
    if frame_idx is None:
        return
    item = contacts.get(frame_idx)
    if item is None or item["priority"] != 2:
        return
    contacts.pop(frame_idx)
    for key in ("source_path", "output_path"):
        if item.get(key):
            Path(item[key]).unlink(missing_ok=True)


def _resize_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.zeros((height, width, 3), np.uint8)
    if image is None:
        return out
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
    x, y = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2
    out[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return out


def _contact_sheet(base_path: Path, contacts: dict, max_rows: int) -> list[str]:
    if not contacts:
        return []
    if max_rows <= 0:
        return []
    panel_w, panel_h, header = 480, 270, 54
    base_path.parent.mkdir(parents=True, exist_ok=True)
    indices = sorted(contacts)
    paths = []
    for offset in range(0, len(indices), max_rows):
        rows = []
        for idx in indices[offset:offset + max_rows]:
            item = contacts[idx]
            source = _read_still(Path(item["source_path"]))
            output = _read_still(Path(item["output_path"])) if item.get("output_path") else None
            metrics = item["row"]
            processed = output if output is not None else np.zeros_like(source)
            diff = cv2.applyColorMap(np.clip(np.abs(source.astype(np.int16) - processed.astype(np.int16)).mean(2) * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            overlay = diff.copy()
            colors = ((0, 255, 0), (0, 128, 255), (255, 0, 255), (255, 255, 0), (255, 128, 0))
            for index, (track, details) in enumerate(metrics["tracks"].items()):
                color = colors[index % len(colors)]
                box = details.get("source_bbox")
                if box is not None:
                    x1, y1, x2, y2 = np.rint(box).astype(int)
                    mask_value = details.get("active_layer_mask")
                    if mask_value is None:
                        mask_value = details.get("foreground_mask")
                    if mask_value is not None:
                        mask = np.asarray(mask_value, dtype=np.uint8)
                        if mask.shape != source.shape[:2]:
                            mask = cv2.resize(mask, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_NEAREST)
                        mask = mask > 0
                    else:
                        mask = _bbox_mask(source.shape[:2], box).astype(bool)
                    overlay[mask] = (overlay[mask].astype(np.float32) * 0.55 + np.asarray(color, np.float32) * 0.45).astype(np.uint8)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            boxes = [source, processed, diff, overlay]
            title = "Diff + BBox/IoU/Mask Overlay"
            zmask = None
            for name in metrics["tracks"]:
                track = metrics["tracks"][name]
                zmask = track.get("z_mask")
                if zmask is None:
                    zmask = track.get("depth_map")
                if zmask is not None:
                    break
            if zmask is not None:
                arr = np.asarray(zmask, dtype=np.float32)
                if arr.ndim == 2 and arr.size:
                    finite = np.isfinite(arr)
                    lo, hi = (float(arr[finite].min()), float(arr[finite].max())) if finite.any() else (0.0, 1.0)
                    heat = cv2.applyColorMap(np.uint8(np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255)), cv2.COLORMAP_TURBO)
                    heat = cv2.resize(heat, (source.shape[1], source.shape[0]))
                    boxes[3] = cv2.addWeighted(source, 0.45, heat, 0.55, 0)
                    title = "Depth + Z-Mask Overlay"
            if title == "Depth + Z-Mask Overlay":
                for index, (track, details) in enumerate(metrics["tracks"].items()):
                    box = details.get("source_bbox")
                    if box is not None:
                        x1, y1, x2, y2 = np.rint(box).astype(int)
                        cv2.rectangle(boxes[3], (x1, y1), (x2, y2), colors[index % len(colors)], 2)
            def short(value):
                return "n/a" if value is None else f"{float(value):.2f}"
            line = (f"F{idx} IoU {metrics['pairwise_bbox_iou']:.2f} A {short(metrics['tracks']['Cluster_A']['cosines']['output_to_target_a'])} "
                    f"B {short(metrics['tracks']['Cluster_B']['cosines']['output_to_target_b'])} "
                    f"bleed {short(metrics['tracks']['Cluster_B'].get('foreground_bleed', {}).get('mean_abs_delta'))} "
                    f"flicker {short(metrics['tracks']['Cluster_A'].get('flow_warped_roi_l1_flicker'))}")
            panels = []
            for image, label in zip(boxes, ("Original", "Processed", "Diff Heatmap x4", title)):
                panel = np.zeros((panel_h + header, panel_w, 3), np.uint8)
                panel[header:] = _resize_panel(image, panel_w, panel_h)
                cv2.putText(panel, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
                cv2.putText(panel, line, (8, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (200, 220, 255), 1, cv2.LINE_AA)
                panels.append(panel)
            rows.append(np.hstack(panels))
        image = np.vstack(rows)
        page = offset // max_rows + 1
        output_path = base_path.parent / f"{base_path.stem}_{page:02d}.png"
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError(f"could not encode contact sheet {output_path}")
        encoded.tofile(str(output_path))
        paths.append(str(output_path))
    return paths


class _SbsEncoder:
    def __init__(self, path: Path, source: Path, width: int, height: int, fps: float):
        self.path = path
        self.source = source
        self.width, self.height, self.fps = width, height, fps
        path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = path.with_name(path.stem + ".video-only.mp4")
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                      "-s", f"{width * 2}x{height}", "-r", str(fps), "-i", "pipe:0",
                                      "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                      str(self.temp)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write(self, source: np.ndarray, output: Optional[np.ndarray], idx: int, row: dict) -> None:
        right = output.copy() if output is not None else np.zeros_like(source)
        cv2.putText(right, f"frame {idx}  IoU {row['pairwise_bbox_iou']:.3f}  flags {len(row['flags'])}",
                    (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        self.proc.stdin.write(np.ascontiguousarray(np.hstack((source, right))).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise OSError("ffmpeg failed while encoding side-by-side video")
        probe = _ffprobe(self.source)
        if probe["has_audio"]:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(self.temp), "-i", str(self.source),
                                "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", "-shortest",
                                "-movflags", "+faststart", str(self.path)], check=True)
            finally:
                self.temp.unlink(missing_ok=True)
        else:
            self.temp.replace(self.path)

    def __del__(self):
        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass


def _run_video_pair(source_path: Path, output_path: Path, mode: str, manifest: dict, telemetry: dict,
                    refs: tuple[Optional[np.ndarray], Optional[np.ndarray]], out_dir: Path,
                    skip_sbs: bool, max_contact_rows: int, detect: Optional[AppFaceAnalyzer],
                    contact_spool: Path) -> tuple[dict, list[dict]]:
    src_info, out_info = _ffprobe(source_path), _ffprobe(output_path)
    source_frames, output_frames = decode_frames(source_path, src_info), decode_frames(output_path, out_info)
    fps = src_info["fps"] or out_info["fps"] or 30.0
    sbs = None if skip_sbs else _SbsEncoder(out_dir / "side_by_side" / f"{source_path.stem}_sbs.mp4",
                                            source_path, src_info["width"], src_info["height"], fps)
    rows, contacts, track_history, metric_history, prior_pair, prior_overlap = [], {}, {}, {}, None, False
    current_overlap_peak, current_peak_idx = -1.0, None
    output_count = 0
    for idx, pair in enumerate(zip_longest(source_frames, output_frames, fillvalue=_MISSING)):
        src, out = pair
        if src is _MISSING:
            output_count += 1
            continue
        if out is not _MISSING:
            output_count += 1
        if out is _MISSING:
            out = None
        if out is not None and src.shape != out.shape:
            raise ValueError(f"decoded frame resolution mismatch at frame {idx}: {src.shape} vs {out.shape}")
        if detect is not None:
            source_detections = detect.detect(src)
            output_detections = detect.detect(out) if out is not None else []
        else:
            source_detections, output_detections = [], []
        tracked = _track_detections(source_detections, track_history)
        track_history.update(tracked)
        row = _metric_row(idx, src, out, source_detections, output_detections, tracked,
                          manifest, telemetry, mode, refs[0], refs[1], metric_history)
        if out is None:
            row["flags"].append({"category": "output_frame_missing", "track": None})
        if idx == 0 or idx in {max(0, (src_info.get("frame_count") or 1) // 4),
                               max(0, (src_info.get("frame_count") or 1) // 2),
                               max(0, 3 * (src_info.get("frame_count") or 1) // 4)}:
            _add_contact(contacts, idx, 3, src, out, row, max_contact_rows, contact_spool)
        if row["occlusion_overlap"]:
            if not prior_overlap:
                current_overlap_peak, current_peak_idx = -1.0, None
                _add_contact(contacts, idx, 1, src, out, row, max_contact_rows, contact_spool)
            if row["pairwise_bbox_iou"] > current_overlap_peak:
                _remove_contact(contacts, current_peak_idx)
                current_overlap_peak = row["pairwise_bbox_iou"]
                current_peak_idx = idx
                _add_contact(contacts, idx, 2, src, out, row, max_contact_rows, contact_spool)
        elif prior_overlap and prior_pair is not None:
            _add_contact(contacts, idx, 1, src, out, row, max_contact_rows, contact_spool)
            current_overlap_peak, current_peak_idx = -1.0, None
        for name in ("Cluster_A", "Cluster_B"):
            if prior_pair is not None:
                flicker = _flow_flicker(prior_pair[1], src, prior_pair[2], out, row["tracks"][name].get("source_bbox")) if out is not None and prior_pair[2] is not None else None
                row["tracks"][name]["flow_warped_roi_l1_flicker"] = flicker
                if flicker is not None and flicker > FLICKER_LIMIT:
                    row["flags"].append({"category": "temporal_flicker", "track": name})
        if row["flags"]:
            _add_contact(contacts, idx, 0, src, out, row, max_contact_rows, contact_spool)
        if sbs is not None:
            sbs.write(src, out, idx, row)
        rows.append(row)
        prior_overlap = row["occlusion_overlap"]
        prior_pair = (idx, src.copy(), out.copy() if out is not None else None, row)
    if sbs is not None:
        sbs.close()
    if prior_pair is not None:
        _add_contact(contacts, prior_pair[0], 3, prior_pair[1], prior_pair[2], prior_pair[3], max_contact_rows, contact_spool)
    total = len(rows)
    audited_frames = [row["frame_idx"] for row in rows]
    total_frames = total
    assert len(audited_frames) == total_frames
    audio_duration_tolerance = max(0.25, 1.0 / fps)
    source_count_match = src_info["frame_count"] is None or src_info["frame_count"] == total
    output_count_match = out_info["frame_count"] is None or out_info["frame_count"] == output_count
    audio_parity = (src_info["has_audio"] == out_info["has_audio"] and
                    (not src_info["has_audio"] or abs((src_info["audio_duration_s"] or 0) -
                                                       (out_info["audio_duration_s"] or 0)) <= audio_duration_tolerance))
    fps_parity = src_info["fps"] is not None and out_info["fps"] is not None and abs(src_info["fps"] - out_info["fps"]) <= 1e-3
    parity = {"source_frame_count": total, "output_frame_count": output_count,
              "source_ffprobe_frame_count": src_info["frame_count"], "output_ffprobe_frame_count": out_info["frame_count"],
              "frame_count_match": total == output_count and source_count_match and output_count_match,
              "source_fps": src_info["fps"], "output_fps": out_info["fps"],
              "fps_match": fps_parity, "source_resolution": [src_info["width"], src_info["height"]],
              "output_resolution": [out_info["width"], out_info["height"]],
              "resolution_match": (src_info["width"], src_info["height"]) == (out_info["width"], out_info["height"]),
              "source_audio_present": src_info["has_audio"], "output_audio_present": out_info["has_audio"],
              "source_audio_codec": src_info["audio_codec"], "output_audio_codec": out_info["audio_codec"],
              "source_audio_duration_s": src_info["audio_duration_s"], "output_audio_duration_s": out_info["audio_duration_s"],
              "audio_duration_tolerance_s": audio_duration_tolerance, "audio_parity": audio_parity}
    return parity, rows, contacts


def _run_still_pair(source_path: Path, output_path: Path, mode: str, manifest: dict,
                    telemetry: dict, refs: tuple[Optional[np.ndarray], Optional[np.ndarray]],
                    max_contact_rows: int, detect: Optional[AppFaceAnalyzer],
                    contact_spool: Path) -> tuple[dict, list[dict], dict]:
    source, output = _read_still(source_path), _read_still(output_path)
    if source.shape != output.shape:
        raise ValueError(f"still resolution mismatch: {source.shape} vs {output.shape}")
    src_faces = detect.detect(source) if detect else []
    out_faces = detect.detect(output) if detect else []
    previous = {}
    row = _metric_row(0, source, output, src_faces, out_faces,
                      _track_detections(src_faces, {}), manifest, telemetry,
                      mode, refs[0], refs[1], previous)
    for track in row["tracks"].values():
        track["flow_warped_roi_l1_flicker"] = None
    contacts = {}
    _add_contact(contacts, 0, 3, source, output, row, max_contact_rows, contact_spool)
    meta = {"source_frame_count": 1, "output_frame_count": 1, "frame_count_match": True,
            "source_fps": None, "output_fps": None, "fps_match": True,
            "source_resolution": [source.shape[1], source.shape[0]], "output_resolution": [output.shape[1], output.shape[0]],
            "resolution_match": True, "source_audio_present": False, "output_audio_present": False,
            "source_audio_codec": None, "output_audio_codec": None,
            "source_audio_duration_s": None, "output_audio_duration_s": None, "audio_parity": True}
    return meta, [row], contacts


def audit_file(source_path: Path, output_path: Path, out_dir: Path, mode: str = "baseline",
               cluster_manifest: Optional[dict] = None, telemetry: Optional[dict] = None,
               target_a: Optional[np.ndarray] = None, target_b: Optional[np.ndarray] = None,
               skip_sbs: bool = False, max_contact_rows: int = 24,
               detect: Optional[AppFaceAnalyzer] = None) -> dict:
    source_path, output_path, out_dir = Path(source_path), Path(output_path), Path(out_dir)
    cluster_manifest, telemetry = cluster_manifest or {}, telemetry or {}
    refs = (target_a, target_b)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="roop_occlusion_contacts_") as contact_temp:
        contact_spool = Path(contact_temp)
        if source_path.suffix.lower() in IMAGE_EXTS:
            parity, rows, contacts = _run_still_pair(source_path, output_path, mode, cluster_manifest,
                                                     telemetry, refs, max_contact_rows, detect, contact_spool)
        else:
            parity, rows, contacts = _run_video_pair(source_path, output_path, mode, cluster_manifest,
                                                     telemetry, refs, out_dir, skip_sbs, max_contact_rows,
                                                     detect, contact_spool)
        contact_paths = _contact_sheet(out_dir / "contact_sheets" / f"{source_path.stem}_sheet.png",
                                       contacts, max_contact_rows)
    failures = {}
    for row in rows:
        for flag in row["flags"]:
            failures.setdefault(flag["category"], []).append(row["frame_idx"])
    if not parity["frame_count_match"]:
        failures.setdefault("media_frame_count", []).extend(range(min(parity["source_frame_count"], parity["output_frame_count"]),
                                                                    max(parity["source_frame_count"], parity["output_frame_count"])))
    names = ["every_frame", "media_frame_count", "media_fps", "media_resolution", "media_audio",
             "output_frame_missing", "track_or_processing_dropout", "cross_track_id_switch",
             "phase_a_foreground_bleed", "alignment_landmark_jump", "alignment_warp_jump",
             "temporal_flicker", "blur_collapse", "edge_halo", "identity_reference_missing"]
    if mode == "baseline":
        names = names[:5]
    gates = {}
    for name in names:
        parity_key = {"media_frame_count": "frame_count_match", "media_fps": "fps_match",
                      "media_resolution": "resolution_match", "media_audio": "audio_parity"}.get(name)
        frame_ids = failures.get(name, [])
        file_failure = ((parity_key is not None and not parity[parity_key]) or
                        (name == "every_frame" and len(rows) != parity["source_frame_count"]))
        gates[name] = {"pass": not frame_ids and not file_failure,
                       "failing_frame_ranges": _ranges(frame_ids), "file_level_failure": bool(file_failure)}
    failing = {name: value for name, value in gates.items() if not value["pass"]}
    total = len(rows)
    summary = {"schema": "roop.occlusion-audit-summary/v1", "file": source_path.name,
               "source": str(source_path), "output": str(output_path), "mode": mode,
               "total_frames": total, "audited_frame_count": total,
               "pass": not failing, "gate_thresholds": {"phase_a_bleed_mean": BLEED_LIMIT,
                    "identity_gain_min": IDENTITY_GAIN_MIN, "cross_track_margin": CROSS_TRACK_MARGIN,
                    "flow_flicker_max": FLICKER_LIMIT, "alignment_jump_iod_max": LANDMARK_JUMP_LIMIT_IOD,
                    "sharpness_ratio_min": BLUR_RATIO_MIN, "edge_halo_ratio_max": HALO_RATIO_MAX},
               "media_parity": parity, "gates": gates, "failing_categories": list(failing)}
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = source_path.stem
    audit_path = out_dir / f"{stem}.audit.json"
    summary_path = out_dir / f"{stem}.summary.json"
    summary["contact_sheets"] = contact_paths
    summary["side_by_side"] = str(out_dir / "side_by_side" / f"{stem}_sbs.mp4") if source_path.suffix.lower() in VIDEO_EXTS and not skip_sbs else None
    summary["audit_json"] = str(audit_path)
    summary["summary_json"] = str(summary_path)
    audit = {"schema": "roop.occlusion-audit/v1", "summary": summary,
             "audited_frames": list(range(total)), "frames": rows}
    assert len(audit["audited_frames"]) == total
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary


def _exclude_names(value: str) -> set[str]:
    return {Path(name.strip()).name.casefold() for name in value.split(",") if name.strip()}


def _batch_pairs(source_dir: Path, output_dir: Path, excluded: set[str]) -> list[tuple[Path, Path]]:
    pairs = []
    for source in sorted(source_dir.iterdir(), key=lambda p: p.name.casefold()):
        if source.suffix.lower() not in VIDEO_EXTS | IMAGE_EXTS or source.name.casefold() in excluded:
            continue
        output = output_dir / source.name
        if not output.is_file():
            raise FileNotFoundError(f"missing rendered counterpart for {source.name}: {output}")
        pairs.append((source, output))
    return pairs


def _json_schemas() -> dict:
    vector = {"type": "array", "items": {"type": "number"}, "minItems": 1}
    bbox = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
    point = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    mask = {"type": "array", "items": {"type": "array", "items": {"type": ["number", "boolean"]}}}
    track = {"type": "object", "properties": {
        "bbox": bbox, "source_bbox": bbox, "output_bbox": bbox, "bbox_out": bbox,
        "visible": {"type": "boolean"}, "embedding": vector, "source_embedding": vector,
        "output_embedding": vector, "yaw_deg": {"type": "number"},
        "landmarks": {"type": "array", "items": point},
        "warp_matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "occlusion_ratio": {"type": "number", "minimum": 0, "maximum": 1},
        "depth_map": mask, "z_mask": mask, "foreground_mask": mask, "active_layer_mask": mask,
        "dropout": {"type": "boolean"}, "gap_bridged": {"type": "boolean"},
        "peak_vram_mb": {"type": "number", "minimum": 0},
        "swap_engine": {"type": "string"}, "enhancer": {"type": "string"}},
        "additionalProperties": True}
    frame = {"type": "object", "properties": {
        "frame_idx": {"type": "integer", "minimum": 0},
        "tracks": {"type": "object", "additionalProperties": {"$ref": "#/$defs/track"}}},
        "required": ["tracks"], "additionalProperties": True}
    frame_record = {"allOf": [{"$ref": "#/$defs/frame"},
                              {"type": "object", "required": ["frame_idx"]}]}
    cluster_manifest = {"$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "roop.occlusion-clusters/v1", "title": "Roop Occlusion Cluster Manifest",
        "type": "object", "properties": {
            "schema": {"const": CLUSTER_SCHEMA},
            "target_embeddings": {"type": "object", "additionalProperties": vector},
            "clusters": {"type": "object", "additionalProperties": {
                "type": "object", "properties": {
                    "source_centroid": vector,
                    "frames": {"type": "object", "patternProperties": {
                        "^[0-9]+$": {"$ref": "#/$defs/track"}}, "additionalProperties": False}},
                "additionalProperties": True}}},
        "required": ["schema", "clusters"], "additionalProperties": True,
        "$defs": {"track": track}}
    telemetry = {"$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "roop.occlusion-telemetry/v1", "title": "Roop Occlusion Frame Telemetry",
        "$comment": "JSON accepts frames as an array or frame-indexed object. JSONL uses one optional schema header followed by frame records.",
        "type": "object", "properties": {
            "schema": {"const": TELEMETRY_SCHEMA},
            "frames": {"oneOf": [
                {"type": "array", "items": {"$ref": "#/$defs/frame_record"}},
                {"type": "object", "patternProperties": {"^[0-9]+$": {"$ref": "#/$defs/frame"}},
                 "additionalProperties": False}]}},
        "required": ["schema"], "additionalProperties": True,
        "$defs": {"frame": frame, "frame_record": frame_record, "track": track}}
    return {"cluster_manifest": cluster_manifest, "telemetry": telemetry}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="directory containing the rendered counterparts")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--mode", choices=("phase_a", "phase_b", "baseline"), default="baseline")
    parser.add_argument("--cluster-manifest", type=Path)
    parser.add_argument("--target-a-faceset", type=Path)
    parser.add_argument("--target-b-faceset", type=Path)
    parser.add_argument("--target-a-label", default="Synth_A")
    parser.add_argument("--target-b-label", default="Synth_B")
    parser.add_argument("--exclude-files", default="")
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dry-run-schema", action="store_true")
    parser.add_argument("--skip-sbs", action="store_true")
    parser.add_argument("--max-contact-rows", type=int, default=24,
                        help="rows per contact-sheet PNG; 0 disables contact sheets")
    args = parser.parse_args(argv)
    if args.dry_run_schema:
        print(json.dumps(_json_schemas(), indent=2))
        return 0
    for name in ("source", "output", "source_dir", "output_dir", "out_dir", "cluster_manifest",
                 "target_a_faceset", "target_b_faceset", "telemetry"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    single = args.source is not None or args.output is not None
    batch = args.source_dir is not None or args.output_dir is not None
    if single == batch or (single and (args.source is None or args.output is None)) or (batch and (args.source_dir is None or args.output_dir is None)) or args.out_dir is None:
        parser.error("use --source/--output or --source-dir/--output-dir, and always set --out-dir")
    if args.max_contact_rows < 0:
        parser.error("--max-contact-rows must be >= 0")
    try:
        manifest = load_records(args.cluster_manifest, CLUSTER_SCHEMA) if args.cluster_manifest else {}
        if manifest:
            _validate_cluster_manifest(manifest)
            manifest["_frames"] = _records_from_clusters(manifest)
        telemetry = load_records(args.telemetry, TELEMETRY_SCHEMA) if args.telemetry else {}
        if telemetry:
            _validate_telemetry(telemetry)
        pairs = ([(args.source, args.output)] if single else
                 _batch_pairs(args.source_dir, args.output_dir, _exclude_names(args.exclude_files)))
        if not pairs:
            raise FileNotFoundError("no matching source/output media pairs found")
        needs_detector = bool(args.target_a_faceset or args.target_b_faceset)
        active_tracks = ("Cluster_A",) if args.mode == "phase_a" else ("Cluster_A", "Cluster_B") if args.mode == "phase_b" else ()
        tracked_names = {"Cluster_A", "Cluster_B"} | set(manifest.get("clusters", {}))
        for frame in telemetry.get("_frames", {}).values():
            tracked_names.update((frame.get("tracks", frame) or {}).keys())
        if args.mode == "phase_a":
            checked_names = set(active_tracks) | (tracked_names - {"Cluster_A"})
        elif args.mode == "phase_b":
            checked_names = set(active_tracks)
        else:
            checked_names = tracked_names
        for source, _output in pairs:
            count = 1 if source.suffix.lower() in IMAGE_EXTS else _ffprobe(source)["frame_count"]
            if count is None:
                needs_detector = True
                break
            for frame_idx in range(count):
                m_tracks, t_tracks = _frame_map(manifest, frame_idx), _frame_map(telemetry, frame_idx)
                for name in checked_names:
                    m_row, t_row = m_tracks.get(name, {}), t_tracks.get(name, {})
                    visible = _get(m_row, "visible", default=_get(t_row, "visible", default=_MISSING))
                    source_box = _get(m_row, "bbox", "source_bbox",
                                      default=_get(t_row, "bbox", "source_bbox"))
                    if visible is False:
                        continue
                    if source_box is None:
                        needs_detector = True
                        break
                    if args.mode == "baseline" or name in active_tracks:
                        output_box = _get(t_row, "output_bbox", "bbox_out", default=m_row.get("output_bbox"))
                        source_vector = _get(m_row, "embedding", "source_embedding",
                                             default=_get(t_row, "embedding", "source_embedding"))
                        output_vector = _get(t_row, "output_embedding", default=m_row.get("output_embedding"))
                        if output_box is None or source_vector is None or output_vector is None:
                            needs_detector = True
                            break
                if needs_detector:
                    break
            if needs_detector:
                break
        detector = AppFaceAnalyzer(args.device) if needs_detector else None
        target_a = (_load_faceset_embedding(args.target_a_faceset, detector) if args.target_a_faceset else
                    _target_reference(manifest, None, args.target_a_label, "target_a"))
        target_b = (_load_faceset_embedding(args.target_b_faceset, detector) if args.target_b_faceset else
                    _target_reference(manifest, None, args.target_b_label, "target_b"))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        all_summaries, runtime_errors = [], []
        excluded = sorted(_exclude_names(args.exclude_files))
        for source, output in pairs:
            try:
                result = audit_file(source, output, args.out_dir, args.mode, manifest, telemetry,
                                    target_a, target_b, args.skip_sbs, args.max_contact_rows, detector)
                all_summaries.append(result)
                print(f"{source.name}: {'PASS' if result['pass'] else 'FAIL'} ({result['audited_frame_count']} frames)")
            except Exception as error:
                runtime_errors.append({"source": str(source), "output": str(output), "error": f"{type(error).__name__}: {error}"})
                print(runtime_errors[-1]["error"], file=sys.stderr)
        folder = {"schema": "roop.occlusion-audit-folder/v1", "mode": args.mode,
                  "excluded_files": excluded, "audited_files": all_summaries, "runtime_errors": runtime_errors,
                  "pass": not runtime_errors and all(item["pass"] for item in all_summaries)}
        (args.out_dir / "summary_all.json").write_text(json.dumps(folder, indent=2, ensure_ascii=False), encoding="utf-8")
        if runtime_errors:
            return 1
        return 0 if folder["pass"] else 2
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
