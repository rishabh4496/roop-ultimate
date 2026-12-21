"""UI-facing Face Bank: video scanning, identity clustering, and character management.

Scans target videos across frames/scenes, extracts 512-dimensional normalized embeddings
(ArcFace/AdaFace), clusters all detected faces into distinct physical people using
DBSCAN or Agglomerative Clustering, and prepares thumbnail galleries for multi-target mapping.
"""

import base64
import os
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

import roop.globals
from roop.degrade import swallowed as _swallowed
from roop import recognizer_adaface as _ada
from roop.recognition_registry import RECOGNITION_REGISTRY, get_model_spec
from roop.face_clustering import (
    cluster_face_embeddings,
    cluster_face_embeddings_gpu,
    compute_cosine_distance,
    extract_face_embedding,
    normalize_embedding,
)
from roop.face_util import (
    _attach_source_crops,
    clamp_cut_values,
    get_all_faces,
)
from roop.scene_detector import ContentAwareSceneDetector


def crop_to_dataurl(crop: np.ndarray, quality: int = 85) -> str:
    """Encode an image crop as a base64 JPEG data URL."""
    if crop is None or crop.size == 0:
        return ""
    try:
        success, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not success:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except (cv2.error, ValueError, TypeError):
        return ""


def extract_face_crop(img: np.ndarray, face: Any, pad_pct: float = 0.15) -> np.ndarray:
    """Extract padded square face crop from frame for thumbnail display."""
    if img is None or face is None:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    try:
        bbox = getattr(face, 'bbox', None)
        if bbox is None and isinstance(face, dict):
            bbox = face.get('bbox')
        if bbox is None:
            return np.zeros((64, 64, 3), dtype=np.uint8)

        x0, y0, x1, y1 = [int(v) for v in bbox]
        h, w = img.shape[:2]
        bw, bh = x1 - x0, y1 - y0
        pad_x = int(bw * pad_pct)
        pad_y = int(bh * pad_pct)

        sx = max(0, x0 - pad_x)
        sy = max(0, y0 - pad_y)
        ex = min(w, x1 + pad_x)
        ey = min(h, y1 + pad_y)

        crop = img[sy:ey, sx:ex]
        if crop.size == 0:
            return np.zeros((64, 64, 3), dtype=np.uint8)
        return crop
    except (ValueError, TypeError, KeyError, AttributeError):
        return np.zeros((64, 64, 3), dtype=np.uint8)


class FaceBank:
    """Persistent Face Bank manager for unique identities in target clips."""

    def __init__(self):
        self.characters: List[Dict[str, Any]] = []
        self.last_video_path: Optional[str] = None
        self.scene_cuts: Set[int] = set()
        # Every frame the scan LOOKED at, with a face or without. Presence needs the misses as much
        # as the hits: a sample where a person was absent is what ends their stretch.
        self.sample_frames: Set[int] = set()
        self.total_frames: int = 0

    def clear(self):
        self.characters.clear()
        self.last_video_path = None
        self.scene_cuts.clear()
        self.sample_frames.clear()
        self.total_frames = 0

    def _aggregate_characters(self, collected_faces: List[Dict[str, Any]], cluster_labels: Any) -> List[Dict[str, Any]]:
        """Aggregate clustered face detections into character records with thumbnails and pose angles."""
        namespaces = {item.get('embedding_space_id') for item in collected_faces}
        if len(namespaces) != 1 or None in namespaces:
            raise ValueError("Face Bank cannot aggregate unknown or mixed recognition namespaces")
        embedding_space_id = next(iter(namespaces))
        if embedding_space_id not in {spec.embedding_space_id for spec in RECOGNITION_REGISTRY.values()}:
            raise ValueError("Face Bank cannot aggregate an unregistered recognition namespace")
        unique_labels = sorted(set(cluster_labels))
        characters = []

        # Every cluster's mean first: a sample's runner-up (the number the timeline's identity
        # confidence strip needs) is the NEAREST OTHER cluster's mean, which cannot be known until
        # all of them exist.
        cluster_means: Dict[Any, Any] = {}
        for c_id in unique_labels:
            e = np.asarray([collected_faces[i]['embedding']
                            for i, lbl in enumerate(cluster_labels) if lbl == c_id], dtype=np.float32)
            cluster_means[c_id] = normalize_embedding(np.mean(e, axis=0))

        for c_id in unique_labels:
            indices = [i for i, lbl in enumerate(cluster_labels) if lbl == c_id]
            members = [collected_faces[i] for i in indices]

            # Compute cluster mean embedding
            embs = np.asarray([m['embedding'] for m in members], dtype=np.float32)
            mean_raw = np.mean(embs, axis=0)
            mean_norm = normalize_embedding(mean_raw)

            # Per sampled detection: [frame, distance to this person's mean, distance to the nearest
            # OTHER person's mean | None]. SAMPLED, like `frames` - one look every `stride` frames.
            frame_scores = []
            if mean_norm is not None:
                others = [v for k, v in cluster_means.items() if k != c_id and v is not None]
                for m in members:
                    own = compute_cosine_distance(m['embedding'], mean_norm)
                    runner = min((compute_cosine_distance(m['embedding'], v) for v in others), default=None)
                    frame_scores.append([int(m['frame_idx']), float(own),
                                         None if runner is None else float(runner)])

            # Sort by quality: high detection score
            members.sort(key=lambda m: -m['det_score'])
            best_member = members[0]
            angles = [best_member]

            thumb_url = crop_to_dataurl(best_member['crop'])

            char_record = {
                'person_id': f"tp_{c_id}",
                'display_rank': int(c_id),
                'name': f"Actor {c_id + 1}",
                'thumbnail': thumb_url,
                'cluster_size': len(members),
                'best_frame': int(best_member['frame_idx']),
                # Every sampled frame this person was detected in (0-based), for the timeline's
                # presence lane. Sampled, not exhaustive: see roop.timeline_tracks.presence_intervals.
                'frames': sorted({int(m['frame_idx']) for m in members}),
                'frame_scores': frame_scores,
                'off_axis': float(best_member['off_axis']),
                'det_score': float(best_member['det_score']),
                'mean_embedding': mean_norm.tolist() if mean_norm is not None else [],
                'embedding_space_id': embedding_space_id,
                'target_faces': [a['face'] for a in angles],
                'angles_count': len(angles),
            }
            characters.append(char_record)

        # Sort characters by cluster size descending (main characters first)
        characters.sort(key=lambda c: -c['cluster_size'])
        # Re-assign display ranks
        for rank, ch in enumerate(characters):
            ch['display_rank'] = rank
            ch['name'] = f"Actor {rank + 1}"

        self.characters = characters
        return characters

    def scan_video(
        self,
        video_path: str,
        max_samples: int = 150,
        time_budget: float = 60.0,
        clustering_method: str = "dbscan",
        eps: float = 0.45,
        distance_threshold: float = 0.45,
        min_det_score: float = 0.55,
        min_face_size: int = 50,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Scan video, detect faces, cluster into unique characters, and build Face Bank.

        Returns list of character dictionaries with distinct thumbnails and metadata.
        """
        if not video_path or not os.path.isfile(video_path):
            return []

        t0 = time.time()
        self.clear()
        self.last_video_path = video_path
        embedding_model_name = 'adaface' if _ada.ready() else 'default'
        embedding_space_id = get_model_spec(embedding_model_name).embedding_space_id

        # ── Hardware Path: Keyframe-only sparse sampling + Bitstream Cut Detector + GPU clustering ──
        from roop.video_io_hw import hw_io_wanted, NvSparseKeyframeReader
        from roop.scene_detector import HardwareBitstreamCutDetector

        if hw_io_wanted():
            try:
                cut_detector = HardwareBitstreamCutDetector()
                collected_faces: List[Dict[str, Any]] = []
                with NvSparseKeyframeReader(video_path, adaptive_midpoints=True, max_gop_gap=60, enable_decode_stats=True) as reader:
                    sample_tbl = reader.sample_table(max_gop_gap=60)
                    total_samples = len(sample_tbl)
                    if max_samples and total_samples > max_samples:
                        step = max(1, total_samples // max_samples)
                        sample_tbl = sample_tbl[::step]
                    
                    frames_batch = []
                    import torch

                    def process_hw_frames(batch):
                        for hw_f in batch:
                            if (time.time() - t0) > time_budget:
                                return
                            self.sample_frames.add(int(hw_f.index))
                            # Observe bitstream stats & GPU L1 tensor diff
                            if cut_detector.observe_hw_frame(hw_f):
                                self.scene_cuts.add(hw_f.index)

                            bgr = hw_f.bgr()
                            detected = get_all_faces(bgr) or []
                            for face in detected:
                                det_score = float(getattr(face, 'det_score', 0.0) or 0.0)
                                if det_score < min_det_score:
                                    continue
                                bbox = getattr(face, 'bbox', None)
                                if bbox is None:
                                    continue
                                bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                                if min(bw, bh) < min_face_size:
                                    continue
                                emb = extract_face_embedding(face, bgr, model_name=embedding_model_name)
                                if emb is None:
                                    continue
                                crop = extract_face_crop(bgr, face)
                                _attach_source_crops(face, bgr)
                                collected_faces.append({
                                    'face': face,
                                    'embedding': emb,
                                    'embedding_space_id': embedding_space_id,
                                    'frame_idx': hw_f.index,
                                    'det_score': det_score,
                                    'off_axis': 0.0,
                                    'crop': crop,
                                    'yaw': 0.0,
                                    'pitch': 0.0,
                                })

                    s_count = 0
                    for hw_f in reader.sample_frames(enable_stats=True):
                        if (time.time() - t0) > time_budget:
                            break
                        frames_batch.append(hw_f)
                        s_count += 1
                        if len(frames_batch) >= 4:
                            process_hw_frames(frames_batch)
                            frames_batch.clear()
                        if on_progress and (s_count % 10 == 0 or s_count == total_samples):
                            pct = int(s_count * 100 / max(1, total_samples))
                            on_progress(s_count, total_samples, f"Scanning faces: {pct}%")
                    if frames_batch:
                        process_hw_frames(frames_batch)
                        frames_batch.clear()

                self.scene_cuts = set(cut_detector.scene_cuts)
                if collected_faces:
                    if {item.get('embedding_space_id') for item in collected_faces} != {embedding_space_id}:
                        raise ValueError("Face Bank scan contains mixed recognition namespaces")
                    embs = np.asarray([cf['embedding'] for cf in collected_faces], dtype=np.float32)
                    if torch.cuda.is_available():
                        embs_t = torch.as_tensor(embs, device="cuda")
                        cluster_labels = cluster_face_embeddings_gpu(
                            embs_t,
                            method=clustering_method,
                            eps=eps,
                            distance_threshold=distance_threshold,
                        )
                    else:
                        cluster_labels = cluster_face_embeddings(
                            embs,
                            method=clustering_method,
                            eps=eps,
                            distance_threshold=distance_threshold,
                        )
                    return self._aggregate_characters(collected_faces, cluster_labels)
            except Exception as exc:
                _swallowed("face_bank.py:hw_scan", exc, "hardware scan failed; falling back to capture")
                from roop.video_io_hw import BACKEND_CPU, BACKEND_NVDEC_DLPACK, telemetry as _io_telemetry
                _io_telemetry.hardware_fallback("decode", "stage1-keyframes", BACKEND_NVDEC_DLPACK, BACKEND_CPU,
                                                f"face bank scan: {type(exc).__name__}: {exc}")

        # ── Fallback Capture Path ──
        from roop import hdr_pipeline
        cap = hdr_pipeline.open_capture(video_path)
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.total_frames = total_frames
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

        # 1. Detect scene cuts and select sample frames
        scene_detector = ContentAwareSceneDetector()
        cuts: Set[int] = set()

        # Build candidate frame indices: scene cuts + regular intervals
        sample_indices: List[int] = []
        if total_frames <= max_samples:
            sample_indices = list(range(total_frames))
        else:
            step = max(1, int(total_frames / max_samples))
            sample_indices = list(range(0, total_frames, step))

        collected_faces: List[Dict[str, Any]] = []

        # Read and detect on selected frames
        for s_idx, f_num in enumerate(sample_indices):
            if (time.time() - t0) > time_budget:
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, f_num)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            self.sample_frames.add(int(f_num))

            # Scene cut tracking
            if scene_detector.observe_frame(frame, f_num):
                cuts.add(f_num)

            detected = get_all_faces(frame) or []
            for face in detected:
                det_score = float(getattr(face, 'det_score', 0.0) or 0.0)
                if det_score < min_det_score:
                    continue

                bbox = getattr(face, 'bbox', None)
                if bbox is None:
                    continue
                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                if min(bw, bh) < min_face_size:
                    continue

                emb = extract_face_embedding(face, frame, model_name=embedding_model_name)
                if emb is None:
                    continue

                crop = extract_face_crop(frame, face)
                _attach_source_crops(face, frame)

                collected_faces.append({
                    'face': face,
                    'embedding': emb,
                    'embedding_space_id': embedding_space_id,
                    'frame_idx': f_num,
                    'det_score': det_score,
                    'off_axis': 0.0,
                    'crop': crop,
                    'yaw': 0.0,
                    'pitch': 0.0,
                })

            if on_progress and (s_idx % 10 == 0 or s_idx == len(sample_indices) - 1):
                pct = int((s_idx + 1) * 100 / max(1, len(sample_indices)))
                on_progress(s_idx + 1, len(sample_indices), f"Scanning faces: {pct}%")

        cap.release()
        self.scene_cuts = cuts

        if not collected_faces:
            return []
        if {item.get('embedding_space_id') for item in collected_faces} != {embedding_space_id}:
            raise ValueError("Face Bank scan contains mixed recognition namespaces")

        # 2. Cluster faces by identity
        embeddings = [cf['embedding'] for cf in collected_faces]
        cluster_labels = cluster_face_embeddings(
            embeddings,
            method=clustering_method,
            eps=eps,
            distance_threshold=distance_threshold,
        )

        return self._aggregate_characters(collected_faces, cluster_labels)

    def apply_to_globals(self, characters: Optional[List[Dict[str, Any]]] = None) -> int:
        """Populate roop.globals with target faces and person IDs from Face Bank."""
        chars = characters if characters is not None else self.characters
        if not chars:
            return 0

        roop.globals.TARGET_FACES.clear()
        roop.globals.TARGET_FACE_GROUP.clear()
        roop.globals.TARGET_FACE_PERSON_IDS.clear()
        roop.globals.TARGET_REFERENCE_FACE_IDS.clear()
        if getattr(roop.globals, 'TARGET_FACE_NAMES', None) is None:
            roop.globals.TARGET_FACE_NAMES = {}
        else:
            roop.globals.TARGET_FACE_NAMES.clear()

        # Import UI globals safely
        try:
            from roop import ui_globals
            ui_globals.ui_target_thumbs.clear()
        except (ImportError, AttributeError):
            ui_globals = None

        count = 0
        from target_person_state import new_target_reference_face_id

        for rank, ch in enumerate(chars):
            person_id = ch['person_id']
            roop.globals.TARGET_FACE_NAMES[rank] = ch['name']
            for face in ch.get('target_faces', []):
                if isinstance(face, dict):
                    face['embedding_space_id'] = ch['embedding_space_id']
                else:
                    try:
                        setattr(face, 'embedding_space_id', ch['embedding_space_id'])
                    except (AttributeError, TypeError):
                        raise ValueError("Face Bank target face cannot preserve its embedding namespace")
                roop.globals.TARGET_FACES.append(face)
                roop.globals.TARGET_FACE_GROUP.append(rank)
                roop.globals.TARGET_FACE_PERSON_IDS.append(person_id)
                roop.globals.TARGET_REFERENCE_FACE_IDS.append(new_target_reference_face_id())
                crop = extract_face_crop(None, face)
                if ui_globals is not None:
                    try:
                        from roop import util
                        ui_globals.ui_target_thumbs.append(util.convert_to_gradio(crop))
                    except Exception as _exc:
                        _swallowed("face_bank.py:thumb_convert", _exc, "fallback continued")
                count += 1

        return count


# Singleton instance
_GLOBAL_FACE_BANK = FaceBank()


def get_face_bank() -> FaceBank:
    """Return singleton FaceBank instance."""
    return _GLOBAL_FACE_BANK
