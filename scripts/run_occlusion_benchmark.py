#!/usr/bin/env python3
"""Render the authorized occlusion clips through Roop's production batch path."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
DEFAULT_CLUSTER_DIR = ROOT / "outputs" / "occlusion_audit" / "step2_baseline"
DEFAULT_FACES_DIR = ROOT / "outputs" / "occlusion_audit" / "synthetic_faces"
DEFAULT_CLIPS = ("z1", "z3", "z4", "z5", "z6")
SUMMARY_NAME = "clusters_summary.json"
PIPELINE_LINE = re.compile(
    r"\[Pipeline\] done: (\d+) frames in ([\d.]+)s = ([\d.]+) fps.*?"
    r"(?:([\d.]+) faces/frame, ([\d.]+) faces/s)?"
)
TRT_BUILD = re.compile(r"\[TRT CACHE MISS: built in ([\d.]+)s\] ([^\r\n]+)")
TRT_CANARY = re.compile(r"\[AuxCanary\].*?\(([\d.]+)s\)")
SUCCESS_LINE = re.compile(r"Processing .*? took\s+([\d.]+)\s+secs,\s*([\d.]+)\s+frames/s")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _cosine(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.size != b.size or not a.size:
        raise ValueError("identity embedding dimensions do not match")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("identity embedding has zero or invalid norm")
    return float(np.dot(a, b) / denom)


def _parse_clips(value: str) -> list[str]:
    names = [Path(part.strip()).name for part in value.split(",") if part.strip()]
    if not names:
        raise ValueError("--clips must include at least one clip")
    stems = []
    for name in names:
        stem = Path(name).stem.casefold()
        if stem == "z2":
            raise ValueError("z2.mp4 is excluded and will not be opened")
        if stem not in DEFAULT_CLIPS:
            raise ValueError(f"clip is not authorized: {name}")
        if stem in stems:
            raise ValueError(f"duplicate clip: {name}")
        stems.append(stem)
    return stems


def _load_summary(cluster_dir: Path, clips: list[str]) -> dict[str, dict[str, Any]]:
    """Read the summary first, then require a manifest row for each requested clip."""
    summary_path = cluster_dir / SUMMARY_NAME
    if not summary_path.is_file():
        raise FileNotFoundError(f"required cluster summary is missing: {summary_path}")
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{summary_path} must contain a list")
    by_stem = {str(row.get("stem", "")).casefold(): row for row in rows if isinstance(row, dict)}
    missing = [stem for stem in clips if stem not in by_stem]
    if missing:
        raise ValueError(f"cluster summary has no rows for: {', '.join(missing)}")
    return by_stem


def _load_manifest(cluster_dir: Path, stem: str, summary: dict[str, Any]) -> dict[str, Any]:
    path = cluster_dir / f"clusters_{stem}.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "roop.occlusion-clusters/v1":
        raise ValueError(f"unsupported cluster manifest schema: {path}")
    if int(value.get("total_frames", -1)) != int(summary.get("total_frames", -2)):
        raise ValueError(f"summary/manifest frame count differs for {stem}")
    clusters = value.get("clusters")
    if not isinstance(clusters, dict) or not clusters:
        raise ValueError(f"no clusters in {path}")
    for cluster_name, cluster in clusters.items():
        centroid = cluster.get("source_centroid")
        frames = cluster.get("frames")
        if not centroid or not isinstance(frames, dict) or not frames:
            raise ValueError(f"incomplete centroid/frame data for {cluster_name} in {path}")
    return value


def _probe_media(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format",
         "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    data = json.loads(result.stdout)
    video = next((row for row in data.get("streams", []) if row.get("codec_type") == "video"), None)
    audio = next((row for row in data.get("streams", []) if row.get("codec_type") == "audio"), None)
    if video is None:
        raise ValueError(f"no video stream in {path}")
    count_value = video.get("nb_read_frames") or video.get("nb_frames")
    try:
        count = int(count_value)
    except (TypeError, ValueError):
        count = None
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/0"
    try:
        numerator, denominator = (float(part) for part in rate.split("/", 1))
        fps = numerator / denominator if denominator else None
    except (ValueError, ZeroDivisionError):
        fps = None
    return {
        "frames": count,
        "fps": fps,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name") if audio else None,
        "audio_duration_s": (float(audio["duration"]) if audio and audio.get("duration") not in (None, "N/A") else None),
    }


def _source_identity(faceset: Any):
    import numpy as np

    for name in ("identity_embedding", "normalized_embedding"):
        value = getattr(faceset, name, None)
        if value is not None:
            return np.asarray(value, dtype=np.float32).reshape(-1)
    backup = getattr(faceset, "embeddings_backup", None)
    embeddings = []
    for index, face in enumerate(getattr(faceset, "faces", ())):
        value = backup if index == 0 and backup is not None else getattr(face, "embedding", None)
        if value is not None:
            embeddings.append(np.asarray(value, dtype=np.float32).reshape(-1))
    if not embeddings:
        raise ValueError("faceset has no usable identity embedding")
    mean = np.mean(embeddings, axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 0:
        raise ValueError("faceset identity embedding has zero norm")
    return mean / norm


def _load_source_facesets(paths: dict[str, Path]) -> dict[str, Any]:
    from source_gallery import _ingest_faceset

    loaded = {}
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing source faceset for {label}: {path}")
        loaded[label] = _ingest_faceset(str(path))
        _source_identity(loaded[label])
    return loaded


def _target_face(cluster: dict[str, Any]):
    import numpy as np
    from insightface.app.common import Face

    centroid = np.asarray(cluster["source_centroid"], dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(centroid))
    if not np.isfinite(centroid).all() or norm <= 0:
        raise ValueError("cluster centroid is not finite and non-zero")
    centroid /= norm
    best = None
    best_similarity = -float("inf")
    for row in cluster["frames"].values():
        embedding = row.get("source_embedding", row.get("embedding"))
        if embedding is None:
            continue
        similarity = _cosine(centroid, embedding)
        if similarity > best_similarity:
            best, best_similarity = row, similarity
    if best is None:
        raise ValueError("cluster has no frame embedding to anchor its centroid")
    payload = {
        "bbox": np.asarray(best.get("bbox", best.get("source_bbox")), dtype=np.float32),
        "embedding": centroid.copy(),
        "det_score": 1.0,
    }
    if best.get("landmarks") is not None:
        payload["kps"] = np.asarray(best["landmarks"], dtype=np.float32)
    if best.get("yaw_deg") is not None:
        payload["pose"] = np.asarray([0.0, float(best["yaw_deg"]), 0.0], dtype=np.float32)
    return Face(payload), best_similarity


def _redirect_trt_provider_cache(providers: list[Any], cache_root: Path, globals_: Any) -> list[Any]:
    redirected = []
    for provider in providers:
        if isinstance(provider, tuple) and provider[0] == "TensorrtExecutionProvider":
            options = dict(provider[1])
            cache_path = cache_root / Path(options["trt_engine_cache_path"]).name
            cache_path.mkdir(parents=True, exist_ok=True)
            options["trt_engine_cache_path"] = str(cache_path)
            options["trt_timing_cache_path"] = str(cache_path)
            globals_.trt_active_cache_dir = str(cache_path)
            redirected.append((provider[0], options))
        else:
            redirected.append(provider)
    return redirected


class _Tee:
    def __init__(self, stream, logfile):
        self.stream = stream
        self.logfile = logfile

    def write(self, value):
        try:
            self.stream.write(value)
        except UnicodeEncodeError:
            encoding = getattr(self.stream, "encoding", None) or "utf-8"
            self.stream.write(value.encode(encoding, errors="replace").decode(encoding, errors="replace"))
        self.logfile.write(value)
        return len(value)

    def flush(self):
        self.stream.flush()
        self.logfile.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()


def _face_audit_counts(face_log: Any) -> tuple[int, int]:
    seen = swapped = 0
    for entries in (face_log or {}).values():
        for entry in entries or ():
            seen += 1
            hits = entry[1] if isinstance(entry, (tuple, list)) and len(entry) > 1 else ()
            if any(str(hit).startswith("swapped") for hit in (hits or ())):
                swapped += 1
    return seen, swapped


class _NvidiaSampler:
    def __init__(self):
        self.peak_mb = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, name="occlusion-nvidia-smi", daemon=True)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True,
                )
                value = int(proc.stdout.splitlines()[0].strip())
                self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)
            except (OSError, ValueError, subprocess.SubprocessError, IndexError):
                pass
            self.stop_event.wait(1.0)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=6)


def _cluster_identity_pins(manifest: dict[str, Any], required_clusters: tuple[str, ...], max_per_cluster: int = 30) -> list[dict[str, Any]]:
    """Build deterministic Stage-11 identity_pins from full-clip cluster manifests.

    Prefers frames where the cluster box does not overlap another cluster's box so
    overlapping kissing frames cannot seed a wrong-person pin.
    """
    all_clusters = manifest.get("clusters") or {}
    pins: list[dict[str, Any]] = []

    def _iou(a: list[float], b: list[float]) -> float:
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if inter <= 0.0:
            return 0.0
        aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(1e-6, aa + bb - inter)

    for rank, cname in enumerate(required_clusters):
        c = all_clusters.get(cname) or {}
        centroid = c.get("source_centroid")
        frames = c.get("frames") or {}
        other_names = [k for k in all_clusters.keys() if k != cname]
        clean_rows: list[tuple[int, float, list[float]]] = []
        fallback_rows: list[tuple[int, float, list[float]]] = []
        for fkey, row in sorted(frames.items(), key=lambda kv: int(kv[0])):
            fidx = int(fkey)
            box = row.get("bbox", row.get("source_bbox"))
            emb = row.get("source_embedding", row.get("embedding"))
            if not box or len(box) < 4 or not emb or not centroid:
                continue
            sim = _cosine(centroid, emb)
            if sim < 0.55:
                continue
            b = [float(v) for v in box[:4]]
            max_other_iou = 0.0
            for oname in other_names:
                orow = (all_clusters[oname].get("frames") or {}).get(fkey)
                if orow:
                    ob = orow.get("bbox", orow.get("source_bbox"))
                    if ob and len(ob) >= 4:
                        max_other_iou = max(max_other_iou, _iou(b, [float(v) for v in ob[:4]]))
            item = (fidx, sim, b)
            fallback_rows.append(item)
            if max_other_iou <= 0.05:
                clean_rows.append(item)
        pool = clean_rows if clean_rows else fallback_rows
        if not pool:
            continue
        # Evenly sample across the timeline, picking highest centroid similarity inside each bin
        bins = min(max_per_cluster, len(pool))
        step = len(pool) / float(bins)
        picked = set()
        for bi in range(bins):
            lo = int(bi * step)
            hi = max(lo + 1, int((bi + 1) * step))
            best = max(pool[lo:hi], key=lambda it: it[1])
            fidx, sim, b = best
            if fidx in picked:
                continue
            picked.add(fidx)
            pins.append({
                "id": f"pin_{cname}_f{fidx}",
                "frame": fidx + 1,  # 1-indexed matching roop.globals.roto_frame_base = 1
                "bbox": [round(v, 2) for v in b],
                "source_index": rank,
            })
    return pins


def _render_one(args, stem: str, summary_row: dict[str, Any], manifest: dict[str, Any],
                loaded_sources: dict[str, Any], root_metrics: dict[str, Any],
                metrics_path: Path, metrics_lock: threading.RLock,
                pipeline_globals: Any, clip_index: int) -> dict[str, Any]:
    import torch
    from roop import ProcessMgr as process_mgr_module
    from roop import procmgr_runtime
    from roop.ProcessEntry import ProcessEntry
    from roop import core

    clip_path = args.media_dir / f"{stem}.mp4"
    if not clip_path.is_file():
        raise FileNotFoundError(f"authorized clip not found: {clip_path}")
    telemetry_path = (args.telemetry_dir / f"{stem}.json") if args.telemetry_dir else None
    if telemetry_path:
        os.environ["ROOP_AUDIT_TELEMETRY_PATH"] = str(telemetry_path)
    else:
        os.environ.pop("ROOP_AUDIT_TELEMETRY_PATH", None)
    source_info = _probe_media(clip_path)
    expected_frames = int(summary_row["total_frames"])
    if source_info["frames"] is not None and source_info["frames"] != expected_frames:
        raise ValueError(f"{stem}: summary says {expected_frames} frames, ffprobe says {source_info['frames']}")

    required_clusters = ("Cluster_A",) if args.mode == "phase_a" else ("Cluster_A", "Cluster_B")
    sources_by_label = loaded_sources
    ordered_facesets, targets, groups, mapping = [], [], [], []
    for cluster_name in required_clusters:
        cluster = manifest["clusters"].get(cluster_name)
        if cluster is None:
            raise ValueError(f"{stem} is missing {cluster_name}")
        label = str(cluster.get("target_label", ""))
        if label not in sources_by_label or label not in manifest.get("target_embeddings", {}):
            raise ValueError(f"{stem}/{cluster_name} names an unavailable source label: {label!r}")
        source_vector = _source_identity(sources_by_label[label])
        expected_vector = manifest["target_embeddings"][label]
        source_match = _cosine(source_vector, expected_vector)
        target, centroid_match = _target_face(cluster)
        rank = len(targets)
        targets.append(target)
        ordered_facesets.append(sources_by_label[label])
        groups.append(rank)
        mapping.append({
            "cluster": cluster_name,
            "source_label": label,
            "person_rank_derived_from_embedding_binding": rank,
            "source_faceset_embedding_match_cosine": round(source_match, 6),
            "cluster_centroid_anchor_cosine": round(centroid_match, 6),
        })

    pins = _cluster_identity_pins(manifest, required_clusters)
    pipeline_globals.TARGET_FACES = targets
    pipeline_globals.TARGET_FACE_GROUP = groups
    pipeline_globals.INPUT_FACESETS = ordered_facesets
    pipeline_globals.identity_pins = pins
    pipeline_globals.roto_frame_base = 1
    pipeline_globals.output_path = str(args.out_dir)
    pipeline_globals.face_swap_mode = "selected"
    pipeline_globals.execution_threads = args.threads
    pipeline_globals.CFG.max_threads = args.threads
    pipeline_globals.CFG.auto_bypass_restorer_native_swap = False
    pipeline_globals.auto_bypass_restorer_native_swap = False
    selection = {"selection_mode": "multi_person", "person_ids": list(groups)}
    processing_request = {
        "source_index": min(groups),
        "source_index_mapping": list(groups),
        "selection_mode": "multi_person",
        "person_ids": list(groups),
    }
    entry = ProcessEntry(str(clip_path), 0, 0, float(source_info["fps"] or 30.0))

    plugin_map = core.get_processing_plugins(args.resolved_mask_engine, swap_model=args.swap_model)
    expected_enhancer_key = {"Restore Ultra": "restore_ultra", "GPEN 256": "gpen", "UltraMax": "ultramax"}.get(args.enhancer)
    if expected_enhancer_key and expected_enhancer_key not in plugin_map:
        raise RuntimeError(f"{args.enhancer} did not register its {expected_enhancer_key} processor: {plugin_map}")
    if pipeline_globals.selected_enhancer != args.enhancer:
        raise RuntimeError(f"selected enhancer drifted: {pipeline_globals.selected_enhancer!r}")

    process_mgr_module._SWAP_LOG = {}
    procmgr_runtime.FACE_LOG = {}
    stage_calls = Counter()
    stage_lock = threading.Lock()

    def stage_sink(name, _seconds):
        with stage_lock:
            stage_calls[str(name)] += 1

    procmgr_runtime.set_stage_sink(stage_sink)
    log_dir = args.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stem}.log"
    before = set(args.out_dir.glob("*.mp4"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    sampler = _NvidiaSampler()
    error = None
    swap_log_data = None
    face_log_data = None
    try:
        with sampler, log_path.open("w", encoding="utf-8", errors="replace") as log:
            tee = _Tee(sys.stdout, log)
            with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
                core.batch_process_regular(
                    None, [entry], args.resolved_mask_engine, "", True, None, False, 1, None,
                    selected_index=min(groups), use_source_bank=bool(pipeline_globals.CFG.use_source_bank),
                    use_frontalization=bool(getattr(pipeline_globals.CFG, "use_frontalization", False)),
                    frontalization_threshold=float(getattr(pipeline_globals.CFG, "frontalization_threshold", 25.0)),
                    swap_model=args.swap_model,
                    stabilize_face=bool(getattr(pipeline_globals.CFG, "stabilize_face", False)),
                    stabilize_method=str(getattr(pipeline_globals.CFG, "stabilize_method", "one_euro")),
                    stabilize_min_cutoff=float(getattr(pipeline_globals.CFG, "stabilize_min_cutoff", 0.05)),
                    stabilize_beta=float(getattr(pipeline_globals.CFG, "stabilize_beta", 0.02)),
                    stabilize_enhancer=bool(getattr(pipeline_globals.CFG, "stabilize_enhancer", False)),
                    stabilize_enhancer_strength=float(getattr(pipeline_globals.CFG, "stabilize_enhancer_strength", 0.5)),
                    stabilize_mask=bool(getattr(pipeline_globals.CFG, "stabilize_mask", False)),
                    stabilize_mask_strength=float(getattr(pipeline_globals.CFG, "stabilize_mask_strength", 0.5)),
                    stabilize_landmarks=bool(getattr(pipeline_globals.CFG, "stabilize_landmarks", True)),
                    stabilize_hf_texture=bool(getattr(pipeline_globals.CFG, "stabilize_hf_texture", True)),
                    stabilize_hf_texture_weight=float(getattr(pipeline_globals.CFG, "stabilize_hf_texture_weight", 0.15)),
                    input_facesets=ordered_facesets,
                    selection_state=selection,
                    processing_request=processing_request,
                )
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        procmgr_runtime.set_stage_sink(None)
        swap_log_data = process_mgr_module._SWAP_LOG
        face_log_data = procmgr_runtime.FACE_LOG
        process_mgr_module._SWAP_LOG = None
        procmgr_runtime.FACE_LOG = None
    wall = time.perf_counter() - started
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        torch_peak_mb = None

    output_path = Path(entry.finalname) if entry.finalname else None
    if output_path is None or not output_path.is_file():
        fresh = [p for p in args.out_dir.glob("*.mp4") if p not in before]
        output_path = max(fresh, key=lambda p: p.stat().st_mtime) if fresh else None
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    pipeline_rows = [PIPELINE_LINE.search(line) for line in log_text.splitlines()]
    pipeline_rows = [match for match in pipeline_rows if match]
    pipeline_match = pipeline_rows[-1] if pipeline_rows else None
    success_rows = [SUCCESS_LINE.search(line) for line in log_text.splitlines()]
    success_rows = [match for match in success_rows if match]
    success_match = success_rows[-1] if success_rows else None
    stage_snapshot = dict(stage_calls)
    face_log_seen, face_log_swapped = _face_audit_counts(face_log_data)
    faces_seen = face_log_seen or stage_snapshot.get("alignment", 0)
    faces_swapped = face_log_swapped if face_log_seen else stage_snapshot.get("swap", 0)
    result_code = 1 if error else 0
    if output_path is None or not output_path.is_file():
        result_code = 1
        error = error or "production renderer returned without a final video"
    if stage_snapshot.get("enhance", 0) < 1:
        result_code = 1
        error = error or "Restore Ultra stage did not execute"
    if stage_snapshot.get("alignment", 0) < 1 or stage_snapshot.get("swap", 0) < 1:
        result_code = 1
        error = error or "production alignment and swap stages did not execute"
    output_info = _probe_media(output_path) if output_path and output_path.is_file() else None
    parity_errors = []
    if output_info:
        if output_info["frames"] != expected_frames:
            parity_errors.append(f"frame count {output_info['frames']} != {expected_frames}")
        if source_info["fps"] and output_info["fps"] and abs(source_info["fps"] - output_info["fps"]) > 1e-3:
            parity_errors.append(f"fps {output_info['fps']} != {source_info['fps']}")
        if (source_info["width"], source_info["height"]) != (output_info["width"], output_info["height"]):
            parity_errors.append("output resolution differs from source")
        if source_info["audio_codec"] != output_info["audio_codec"]:
            parity_errors.append("audio stream presence or codec differs from source")
        if source_info["audio_duration_s"] and output_info["audio_duration_s"]:
            if abs(source_info["audio_duration_s"] - output_info["audio_duration_s"]) > max(0.25, 1.0 / (source_info["fps"] or 30.0)):
                parity_errors.append("audio duration differs from source")
    if parity_errors:
        result_code = 1
        error = "; ".join(parity_errors)

    cache_builds = [(float(match.group(1)), match.group(2).strip())
                    for match in TRT_BUILD.finditer(log_text)]
    canary_times = [float(match.group(1)) for match in TRT_CANARY.finditer(log_text)]
    intent_frames = len(swap_log_data) if isinstance(swap_log_data, dict) else 0
    intent_faces = sum(len(entries or ()) for entries in swap_log_data.values()) if isinstance(swap_log_data, dict) else 0
    pipeline_fps = (float(pipeline_match.group(3)) if pipeline_match else
                    float(success_match.group(2)) if success_match else None)
    pipeline_seconds = (float(pipeline_match.group(2)) if pipeline_match else
                        float(success_match.group(1)) if success_match else
                        expected_frames / pipeline_fps if pipeline_fps else None)

    row = {
        "clip": f"{stem}.mp4",
        "total_frames": expected_frames,
        "under_600_frames": expected_frames < 600,
        "cold_start_candidate": clip_index == 0,
        "warmup_note": ("first clip may include TensorRT engine build/cache warm-up; exclude from steady-state summaries"
                        if clip_index == 0 else None),
        "wall_time_s": round(wall, 3),
        "processing_fps": pipeline_fps,
        "pipeline_fps": pipeline_fps,
        "end_to_end_fps": round(expected_frames / wall, 4) if wall else None,
        "pipeline_processing_s": round(pipeline_seconds, 3) if pipeline_seconds is not None else None,
        "setup_and_finalize_s": round(max(0.0, wall - pipeline_seconds), 3) if pipeline_seconds is not None else None,
        "trt_cache_miss_build_s": round(sum(seconds for seconds, _ in cache_builds), 3),
        "trt_cache_miss_builds": [{"seconds": round(seconds, 3), "engine": engine}
                                   for seconds, engine in cache_builds],
        "trt_aux_canary_s": round(sum(canary_times), 3),
        "faces_per_frame": round(faces_seen / expected_frames, 6) if expected_frames else None,
        "faces_per_second": round(faces_seen / pipeline_seconds, 4) if pipeline_seconds else None,
        "faces_seen": faces_seen,
        "faces_swapped": faces_swapped,
        "swap_rate": round(faces_swapped / faces_seen, 6) if faces_seen else None,
        "swap_rate_kind": ("face-audit intent" if face_log_seen else
                           "production swap-stage attempts; pixel outcome is in the full-frame audit"),
        "face_audit_log_seen": face_log_seen,
        "face_audit_log_swapped": face_log_swapped,
        "swap_intent_log_frames": intent_frames,
        "swap_intent_log_faces": intent_faces,
        "enhancer": args.enhancer,
        "enhancer_registered": True,
        "enhancer_stage_calls": stage_snapshot.get("enhance", 0),
        "enhancer_ran": stage_snapshot.get("enhance", 0) > 0,
        "stage_calls": stage_snapshot,
        "selected_mapping": mapping,
        "torch_peak_allocated_mb": round(float(torch_peak_mb), 2) if torch_peak_mb is not None else None,
        "nvidia_smi_peak_used_mb": sampler.peak_mb,
        "return_code": result_code,
        "error": error,
        "output_path": str(output_path) if output_path else None,
        "source_media": source_info,
        "output_media": output_info,
        "render_log": str(log_path),
        "telemetry_path": str(telemetry_path) if telemetry_path and telemetry_path.is_file() else None,
    }
    with metrics_lock:
        root_metrics["results"].append(row)
        root_metrics["active_clip"] = None
        root_metrics["last_completed_clip"] = stem
        root_metrics["status"] = "failed" if result_code else "running"
        root_metrics["updated_at"] = utc_now()
        _write_json(metrics_path, root_metrics)
    print(f"[OcclusionBenchmark] {stem}: {row['processing_fps']} pipeline fps, "
          f"{faces_seen} seen, {faces_swapped} swapped, enhancer stage calls={row['enhancer_stage_calls']}, "
          f"return_code={result_code}", flush=True)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("phase_a", "phase_b"), required=True)
    parser.add_argument("--clips", default=",".join(DEFAULT_CLIPS))
    parser.add_argument("--swap-model", default="hyperswap")
    parser.add_argument("--enhancer", default="Restore Ultra")
    parser.add_argument("--mask-engine", default="RealityUX")
    parser.add_argument("--provider", default="tensorrt")
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cluster-dir", type=Path, default=DEFAULT_CLUSTER_DIR)
    parser.add_argument("--target-a-faceset", type=Path, default=DEFAULT_FACES_DIR / "synth_a.fsz3d")
    parser.add_argument("--target-b-faceset", type=Path, default=DEFAULT_FACES_DIR / "synth_b.fsz3d")
    parser.add_argument("--telemetry-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        clips = _parse_clips(args.clips)
        args.out_dir = args.out_dir.resolve()
        args.cluster_dir = args.cluster_dir.resolve()
        args.target_a_faceset = args.target_a_faceset.resolve()
        args.target_b_faceset = args.target_b_faceset.resolve()
        args.media_dir = ROOT.parents[1] / "roop-keep" / "z"
        args.telemetry_dir = args.telemetry_dir.resolve() if args.telemetry_dir else None
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        if args.enhancer not in ("Restore Ultra", "GPEN 256", "UltraMax"):
            raise ValueError(f"unsupported benchmark enhancer: {args.enhancer!r}")

        # The cluster summary is deliberately the first data file read.
        summary_rows = _load_summary(args.cluster_dir, clips)
        manifests = {stem: _load_manifest(args.cluster_dir, stem, summary_rows[stem]) for stem in clips}
        required_labels = {str(manifests[stem]["clusters"].get("Cluster_A", {}).get("target_label", ""))
                           for stem in clips}
        if args.mode == "phase_b":
            required_labels |= {str(manifests[stem]["clusters"].get("Cluster_B", {}).get("target_label", ""))
                                for stem in clips}
        if "Synth_A" not in required_labels or (args.mode == "phase_b" and "Synth_B" not in required_labels):
            raise ValueError("cluster manifests do not bind the required synthetic faceset labels")

        source_paths = {"Synth_A": args.target_a_faceset}
        if args.mode == "phase_b":
            source_paths["Synth_B"] = args.target_b_faceset
        if not args.target_a_faceset.is_file() or (args.mode == "phase_b" and not args.target_b_faceset.is_file()):
            raise FileNotFoundError("one or more requested synthetic facesets are missing")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.telemetry_dir:
            args.telemetry_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = args.out_dir / "benchmark_metrics.json"
        if metrics_path.exists():
            raise FileExistsError(f"benchmark output already exists; choose a fresh --out-dir: {metrics_path}")

        owner_rights = APP / "models" / "owner_local_rights.json"
        runtime_cache = args.cluster_dir / "runtime_trt_cache"
        os.environ.update({
            "ROOP_OWNER_LOCAL_RIGHTS": str(owner_rights),
            "ROOP_RESUME": "0",
            "ROOP_STAB_CHUNK_MB": "1024",
            "ROOP_AUTO_BYPASS_RESTORER_NATIVE_SWAP": "0",
            "ROOP_TRT_CACHE_ROOT": str(runtime_cache),
            "ROOP_TRT_CACHE_DIR": str(runtime_cache),
        })
        if args.telemetry_dir:
            # No-op on older trees; Step 3 can consume this path without a driver change.
            os.environ["ROOP_AUDIT_TELEMETRY_PATH"] = str(args.telemetry_dir / "active.json")

        app_tests = APP / "tests"
        for path in (APP, app_tests):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        import angle_bench

        globals_ = angle_bench.init_pipeline(
            args.provider, args.swap_model, args.enhancer, args.mask_engine, sync_config=True,
        )
        from two_face_video import map_mask_engine
        args.resolved_mask_engine = map_mask_engine(args.mask_engine)
        if not args.resolved_mask_engine:
            raise ValueError(f"unknown mask engine: {args.mask_engine}")
        import roop.core as core
        decode_providers = core.decode_execution_providers

        def decode_with_external_cache(requested):
            return _redirect_trt_provider_cache(decode_providers(requested), runtime_cache, globals_)

        core.decode_execution_providers = decode_with_external_cache
        globals_.execution_providers = _redirect_trt_provider_cache(
            globals_.execution_providers, runtime_cache, globals_,
        )
        globals_.execution_threads = args.threads
        globals_.CFG.max_threads = args.threads
        globals_.CFG.auto_bypass_restorer_native_swap = False
        globals_.selected_enhancer = args.enhancer
        globals_.detector_engine = globals_.CFG.detector_engine
        globals_.CFG.detector_engine = globals_.detector_engine
        if args.provider == "tensorrt" and not __import__("torch").cuda.is_available():
            raise RuntimeError("TensorRT baseline requested but CUDA is unavailable")
        loaded_sources = _load_source_facesets(source_paths)

        metrics_lock = threading.RLock()
        started_at = utc_now()
        metrics = {
            "schema": "roop.occlusion-benchmark/v1",
            "status": "running",
            "mode": args.mode,
            "started_at": started_at,
            "updated_at": started_at,
            "active_clip": None,
            "requested_clips": clips,
            "run_config": {
                "swap_model": args.swap_model,
                "enhancer": args.enhancer,
                "mask_engine": args.mask_engine,
                "resolved_mask_engine": args.resolved_mask_engine,
                "provider": args.provider,
                "threads": args.threads,
                "detector": globals_.detector_engine,
                "stabilizer_chunk_mb": 1024,
                "auto_bypass_restorer_native_swap": False,
                "gpu": __import__("torch").cuda.get_device_name(0) if __import__("torch").cuda.is_available() else None,
                "clip_below_600_warning": "z4 and z6 are short workload rows and are not >=600-frame acceptance claims",
            },
            "results": [],
        }
        _write_json(metrics_path, metrics)
        heartbeat_stop = threading.Event()
        active_state = {"started": None}

        def heartbeat():
            while not heartbeat_stop.wait(15):
                with metrics_lock:
                    if metrics.get("active_clip"):
                        active_started = active_state.get("started") or time.perf_counter()
                        metrics["active_clip_elapsed_s"] = round(time.perf_counter() - active_started, 1)
                        metrics["updated_at"] = utc_now()
                        _write_json(metrics_path, metrics)

        heartbeat_thread = threading.Thread(target=heartbeat, name="occlusion-metrics-heartbeat", daemon=True)
        heartbeat_thread.start()
        try:
            for index, stem in enumerate(clips):
                with metrics_lock:
                    metrics["active_clip"] = stem
                    metrics["active_clip_elapsed_s"] = 0
                    metrics["updated_at"] = utc_now()
                    active_state["started"] = time.perf_counter()
                    _write_json(metrics_path, metrics)
                row = _render_one(
                    args, stem, summary_rows[stem], manifests[stem], loaded_sources,
                    metrics, metrics_path, metrics_lock, globals_, index,
                )
                if row["return_code"]:
                    break
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=2)
        with metrics_lock:
            metrics["status"] = "completed" if len(metrics["results"]) == len(clips) and all(
                row["return_code"] == 0 for row in metrics["results"]) else "failed"
            metrics["active_clip"] = None
            metrics["finished_at"] = utc_now()
            metrics["updated_at"] = metrics["finished_at"]
            _write_json(metrics_path, metrics)
        return 0 if metrics["status"] == "completed" else 1
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
