"""Source face gallery: the in-memory list of loaded facesets, its
reordering/removal operations, and the payloads the UI reads it through.

A layer of its own because api.py's /api/source routes and the faceset
library routes both build on it; leaving it in api.py would have forced
routes_faceset to import back from api.py, which is a cycle.

Moved verbatim from api.py.
"""
from roop.degrade import swallowed as _swallowed

import os
import shutil
import tempfile
import threading
from uuid import uuid4

import cv2
import numpy as np

import roop.globals as roop_globals
import ui.globals as ui_globals
from roop import utilities as util
from roop.FaceSet import FaceSet
from roop.face_util import extract_face_images
from roop.capturer import get_image_frame
from api_media import _rgb_to_dataurl
from roop.faceset_v2 import _pose_bin, read_faceset_metadata
from roop.face_reference import clustered_faceset
from roop import faceset_manager
from roop.model_integrity import sha256_file


# ── Injected by api.py at import time ────────────────────────────────────
# Never rebound in api.py, only read or mutated in place, so binding the same
# object here keeps one shared value instead of two that drift apart.
API_TEMP = None


def _mask_offsets_from_cfg():
    c = roop_globals.CFG
    # Faceset uploads can arrive while the API is still publishing its runtime
    # configuration.  Source ingestion only needs a valid mask-offset tuple at
    # this point; the configured values are applied on the next update once CFG
    # is ready.  Do not turn that startup race into a request hang or a 500.
    if c is None:
        return [0.0, 0.0, 0.0, 0.0,
                12.0, 10.0, 1.0, 1.0, 1.0, 1.0]
    return [c.mask_top, c.mask_bottom, c.mask_left, c.mask_right,
            c.face_mask_blend, c.mouth_mask_blend,
            c.mouth_top_scale, c.mouth_bottom_scale,
            c.mouth_left_scale, c.mouth_right_scale]

def face_pose_label(face):
    """Pose bin from the detector's own yaw; 'unknown' when it measured none (never a default)."""
    raw = face.get("pose") if isinstance(face, dict) else getattr(face, "pose", None)
    try:
        yaw = float(np.asarray(raw, dtype=float).reshape(-1)[1])
    except (TypeError, ValueError, IndexError):
        return "unknown"
    return _pose_bin(yaw) if np.isfinite(yaw) else "unknown"


def _get_source_faces_info():
    source_faces_info = []
    for source_index, fs in enumerate(roop_globals.INPUT_FACESETS):
        faces = getattr(fs, "faces", []) or []
        source_id = str(getattr(fs, "_source_id", "") or "").strip()
        if not source_id:
            source_path = str(getattr(fs, "_source_path", "") or "").strip()
            source_id = os.path.abspath(source_path) if source_path else f"memory:{uuid4().hex}"
            try:
                fs._source_id = source_id
            except Exception:
                pass
        faces_poses = [face_pose_label(face) for face in faces]
        source_faces_info.append({
            "count": len(faces),
            "poses": faces_poses,
            "id": source_id,
            # The basename is stable across gallery reordering and is used by
            # queued jobs to re-resolve their selected source.  It is metadata,
            # not a replacement for the numeric source index in a mapping.
            "name": os.path.basename(str(getattr(fs, "_source_path", "") or ""))
                    or f"Face {source_index + 1}",
        })
    return source_faces_info

def _sources_append(faceset, thumb_rgb):
    roop_globals.INPUT_FACESETS.append(faceset)
    ui_globals.ui_input_thumbs.append(thumb_rgb)

def _sources_pop(idx):
    """Remove one entry. Returns True when something was actually removed."""
    if not (0 <= idx < len(roop_globals.INPUT_FACESETS)):
        return False
    roop_globals.INPUT_FACESETS.pop(idx)
    if 0 <= idx < len(ui_globals.ui_input_thumbs):
        ui_globals.ui_input_thumbs.pop(idx)
    return True

def _sources_move(idx, new_idx):
    n = len(roop_globals.INPUT_FACESETS)
    if not (0 <= idx < n and 0 <= new_idx < n):
        return False
    for arr in (roop_globals.INPUT_FACESETS, ui_globals.ui_input_thumbs):
        if idx < len(arr) and new_idx < len(arr):
            arr.insert(new_idx, arr.pop(idx))
    return True

def _sources_clear():
    roop_globals.INPUT_FACESETS.clear()
    ui_globals.ui_input_thumbs.clear()

def _sources_desync():
    """Non-empty message when the two lists have fallen out of step.

    Checked on every gallery payload, so a divergence surfaces on the very next
    UI refresh instead of being discovered later as "that face didn't swap".
    """
    nf = len(roop_globals.INPUT_FACESETS)
    nt = len(ui_globals.ui_input_thumbs)
    if nf == nt:
        return ""
    msg = (f"source gallery out of step: {nf} faceset(s) but {nt} thumbnail(s) — "
           f"clear the input faces and re-add them")
    print(f"[SOURCES] BUG: {msg}", flush=True)
    return msg

def _source_thumbs():
    return [_rgb_to_dataurl(t if t is None else _shrink_for_thumb(t)) for t in ui_globals.ui_input_thumbs]


def source_digests():
    """Source id -> SHA-256 of the archive bytes loaded under it (archives only)."""
    return {fs._source_id: fs._source_sha256 for fs in list(roop_globals.INPUT_FACESETS)
            if getattr(fs, "_source_sha256", None) and getattr(fs, "_source_id", None)}


def missing_reason(fs):
    """Why a loaded source can no longer be read back from its file, or None. Photos carry no digest."""
    path = str(getattr(fs, "_source_path", "") or "")
    if not path:
        return "no_file"
    if not os.path.isfile(path):
        return "missing_file"
    loaded = getattr(fs, "_source_sha256", None)
    try:
        return "content_changed" if loaded and sha256_file(path) != loaded else None
    except OSError:
        return "unreadable_file"


def _source_faces_payload():
    payload = {
        "source_faces": _source_thumbs(),
        "source_faces_info": _get_source_faces_info(),
        "faceset_count": len(roop_globals.INPUT_FACESETS),
    }
    desync = _sources_desync()
    if desync:
        payload["desync"] = desync
    return payload


def _largest_detected_face(detections):
    """Pick the intended subject from a reference image without extra inference."""
    def area(item):
        try:
            face = item[0]
            bbox = face.get("bbox") if isinstance(face, dict) else face.bbox
            box = np.asarray(bbox, dtype=np.float32).reshape(4)
            return max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
        except (AttributeError, TypeError, ValueError):
            return 0.0
    return max(detections or [], key=area, default=None)


def add_reference_folder(paths, min_cosine=0.65):
    """Add many images as one identity-bearing, pose-aware FaceSet.

    The existing analyser detects each reference once.  ArcFace validation and
    clustering do not create a second CUDA/ORT session, which preserves the
    small-GPU single-context safety policy.
    """
    candidates = []
    for path in paths or []:
        if not util.has_image_extension(path):
            continue
        frame = get_image_frame(path)
        if frame is None:
            continue
        item = _largest_detected_face(extract_face_images(path, (False, 0)))
        if item is not None:
            candidates.append((item[0], frame, path, item[1]))
    cluster = clustered_faceset([(face, frame, path)
                                 for face, frame, path, _ in candidates],
                                min_cosine=min_cosine)
    accepted_paths = {sample.path for sample in cluster.samples}
    accepted = [item for item in candidates if str(item[2]) in accepted_paths]
    if not accepted:
        raise ValueError("no reference image survived identity clustering")

    face_set = FaceSet()
    face_set.faces = [face for face, _, _, _ in accepted]
    face_set.ref_images = [frame for _, frame, _, _ in accepted]
    for face in face_set.faces:
        face.mask_offsets = _mask_offsets_from_cfg()
    face_set.reference_embeddings = cluster.embeddings
    face_set.reference_weights = [sample.weight for sample in cluster.samples]
    face_set.reference_paths = [sample.path for sample in cluster.samples]
    face_set.reference_rejected = cluster.rejected
    face_set.identity_embedding = cluster.embedding
    face_set.normalized_embedding = cluster.embedding.copy()
    face_set._source_path = os.path.abspath(accepted[0][2])
    face_set._source_id = os.path.abspath(accepted[0][2])
    thumb_index = min(range(len(accepted)), key=lambda i: _frontality(getattr(accepted[i][0], "kps", None)))
    _sources_append(face_set, util.convert_to_gradio(accepted[thumb_index][3]))
    return face_set

def _faceset_member(filename):
    """(frame, faces) of one picture in a faceset."""
    frame, faces = get_image_frame(filename), extract_face_images(filename, (False, 0))
    if faces or frame is None:
        return frame, faces
    # A face saved from a single photo is a tight crop, and the detector needs some room around a face.
    h, w = frame.shape[:2]
    frame = cv2.copyMakeBorder(frame, h // 2, h // 2, w // 2, w // 2, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    padded = filename + ".padded.png"
    cv2.imwrite(padded, frame)
    return frame, extract_face_images(padded, (False, 0))


def _ingest_faceset(path):
    # Validate V2 before touching the shared extraction directory. A corrupt
    # metadata member or checksum must fail loudly instead of silently loading
    # a partially valid source bank. Legacy PNG-only archives return None and
    # follow the unchanged V1 path below.
    # A V3 (.fsz3d) without metadata.json has no V2 metadata: it takes the legacy PNG path below.
    faceset_metadata = read_faceset_metadata(path)
    # Recorded so a later rebake or relink can refuse an archive whose bytes changed.
    archive_sha256 = sha256_file(path)
    temp_base = os.environ.get("TEMP") or API_TEMP or None
    if temp_base:
        os.makedirs(temp_base, exist_ok=True)
    unzipfolder = tempfile.mkdtemp(prefix="roop-faceset-", dir=temp_base)
    try:
        util.unzip(path, unzipfolder)
        face_set = FaceSet()
        best_crop = None
        best_score = None
        def append_face(fd, frame):
            nonlocal best_score, best_crop
            face = fd[0]
            face.mask_offsets = _mask_offsets_from_cfg()
            face_set.faces.append(face)
            face_set.ref_images.append(frame)
            # Use the most frontal face as the gallery thumbnail, not just the first
            # one (which is often a profile in a multi-angle set).
            kps = getattr(face, "kps", None)
            if kps is None and isinstance(face, dict):
                kps = face.get("kps")
            score = _frontality(kps) if kps is not None else 999.0
            if best_score is None or score < best_score:
                best_score, best_crop = score, fd[1]

        if faceset_metadata is not None:
            # A V2 archive can contain the same full reference frame more than once
            # when a source image held multiple faces. Match each cached metadata
            # entry to one detected face by bbox so loading never duplicates all
            # detections for every metadata row or changes source-bank ordering.
            detected = {}
            used = {}
            members = ((faceset_metadata.get("index") or {}).get("reference_members")
                       or [entry.get("reference_member")
                           for entry in faceset_metadata.get("sources", [])])
            for member in members:
                filename = os.path.join(unzipfolder, member)
                detected[member] = _faceset_member(filename)
                used[member] = set()
            for entry in faceset_metadata.get("sources", []):
                member = entry.get("reference_member")
                frame, candidates = detected.get(member, (None, []))
                if not candidates:
                    continue
                target = ((entry.get("geometry") or {}).get("bbox"))
                target = np.asarray(target, dtype=np.float32).reshape(4) if target is not None else None
                best_i, best_value = None, -1.0
                for i, fd in enumerate(candidates):
                    if i in used[member]:
                        continue
                    box = getattr(fd[0], "bbox", None)
                    if box is None and isinstance(fd[0], dict):
                        box = fd[0].get("bbox")
                    if target is None or box is None:
                        value = 0.0 if best_i is not None else 1.0
                    else:
                        box = np.asarray(box, dtype=np.float32).reshape(4)
                        ix0, iy0 = max(target[0], box[0]), max(target[1], box[1])
                        ix1, iy1 = min(target[2], box[2]), min(target[3], box[3])
                        inter = max(0.0, float(ix1 - ix0)) * max(0.0, float(iy1 - iy0))
                        area = max(1.0, float((target[2] - target[0]) * (target[3] - target[1])))
                        value = inter / area
                    if value > best_value:
                        best_i, best_value = i, value
                if best_i is not None:
                    used[member].add(best_i)
                    append_face(candidates[best_i], frame)
        else:
            for file in sorted(os.listdir(unzipfolder)):
                if file.lower().endswith(".png"):
                    filename = os.path.join(unzipfolder, file)
                    frame, found = _faceset_member(filename)
                    for fd in found:
                        append_face(fd, frame)
        if len(face_set.faces) < 1:
            # A faceset that contributes no face must not vanish silently: the
            # caller reported "loaded", the gallery did not grow, and every mapping
            # naming this source became a silent skip.  Raise with the reason so
            # /api/source/add, the library loader and project restore can report a
            # structured error instead.
            members = [name for name in os.listdir(unzipfolder) if name.lower().endswith(".png")]
            if faceset_metadata is None and not members:
                raise ValueError("FaceSet archive contains no PNG reference members")
            raise ValueError("FaceSet contains no detectable faces")
        if len(face_set.faces) > 0:
            # Keep the originating archive with the in-memory FaceSet so a durable
            # processing project can reload the exact source rather than only a
            # thumbnail or an embedding snapshot.
            face_set._source_path = os.path.abspath(path)
            face_set._source_id = os.path.abspath(path)
            face_set._source_sha256 = archive_sha256
            if faceset_metadata is not None:
                face_set.attach_v2_metadata(faceset_metadata)
            elif len(face_set.faces) > 1:
                face_set.AverageEmbeddings()
            # A faceset with no usable crop still gets a (blank) gallery slot: the
            # two lists are positional, so skipping the thumbnail would shift every
            # later face's picture onto the wrong faceset.
            _sources_append(face_set,
                            util.convert_to_gradio(best_crop) if best_crop is not None else None)
        return face_set
    finally:
        shutil.rmtree(unzipfolder, ignore_errors=True)

def _frontality(kps):
    """0 = perfectly frontal, larger = more turned to a profile. Uses the same
    eye/nose geometry as estimate_face_pose_from_kps (ratio ~1 == front)."""
    try:
        import math
        le_x = kps[0][0]
        re_x = kps[1][0]
        nose_x = kps[2][0]
        dx_left = abs(nose_x - le_x)
        dx_right = abs(re_x - nose_x)
        ratio = dx_left / (dx_right + 1e-6)
        return abs(math.log(ratio + 1e-6))
    except Exception as _degrade_error:
        _swallowed("source_gallery.py:310", _degrade_error, "fallback continued")
        return 999.0

# ── Source lifecycle (explicit user actions) ─────────────────────────────
# Each action changes the gallery and the in-memory vector cache only. None
# deletes a file: the archive on disk is the user's only copy. Responses carry
# status, reason codes, indices and counts, never a path or a vector.
# shortcut: the cache has no disk tier, so cache removal is an in-memory evict;
# a disk derived cache would need its own root check before any delete.
_job_lock = threading.Lock()
_job = {"running": False, "cancel": False}


def _refused(reason):
    return {"status": "refused", "reason": reason}


def _source_at(index):
    if isinstance(index, bool) or not isinstance(index, int):
        return None
    if 0 <= index < len(roop_globals.INPUT_FACESETS):
        return roop_globals.INPUT_FACESETS[index]
    return None


def _is_reparse_or_symlink(path):
    try:
        st = os.lstat(path)
    except (OSError, ValueError):
        return False
    from roop.safe_archive import _zip_is_reparse
    return bool(_zip_is_reparse(st))


def _evict_derived(archive_sha256):
    """Drop the cached vectors made from one archive; returns how many were dropped."""
    with faceset_manager._cache_lock:
        keys = [key for key in faceset_manager._cache if key[0] == archive_sha256]
        for key in keys:
            del faceset_manager._cache[key]
    return len(keys)


def revoke_source(index):
    with _job_lock:
        if _job["running"]:
            return _refused("busy")
        fs = _source_at(index)
        if fs is None:
            return _refused("no_such_source")
        sha = getattr(fs, "_source_sha256", None)
        _sources_pop(index)
    return {
        "status": "ok",
        "index": index,
        "evicted": _evict_derived(sha) if sha else 0,
        "disk_cache_present": False,
    }


def remove_source_cache(index):
    fs = _source_at(index)
    if fs is None:
        return _refused("no_such_source")
    sha = getattr(fs, "_source_sha256", None)
    if not sha:
        return _refused("no_archive_source")
    return {
        "status": "ok",
        "index": index,
        "evicted": _evict_derived(sha),
        "disk_cache_present": False,
    }


def _reingest(index, path, expected_sha256):
    """Replace gallery entry `index` with the archive at `path`, all or nothing.

    The old entry and its derived cache stay until the new archive is verified,
    ingested, and not cancelled.
    """
    import safe_paths as _safe_paths
    with _job_lock:
        if _job["running"]:
            return _refused("busy")
        fs = _source_at(index)
        if fs is None:
            return _refused("no_such_source")
        if not expected_sha256:
            return _refused("no_archive_source")
        _job.update(running=True, cancel=False)
    try:
        if not isinstance(path, str) or "\x00" in path:
            return _refused("unsafe_path")
        path = path.strip()
        if not path or _safe_paths.is_unc(path):
            return _refused("unsafe_path")
        if _is_reparse_or_symlink(path):
            return _refused("symlink_refused")
        if not os.path.isfile(path):
            return _refused("missing_file")
        try:
            actual_sha = sha256_file(path)
        except OSError:
            return _refused("unreadable_file")
        if actual_sha != expected_sha256:
            return _refused("content_changed")
        old_id = getattr(fs, "_source_id", None)
        before_ids = {id(item) for item in roop_globals.INPUT_FACESETS}
        try:
            new_fs = _ingest_faceset(path)
        except ValueError:
            return _refused("invalid_archive")
        with _job_lock:
            cancelled = bool(_job["cancel"])
            try:
                new_pos = roop_globals.INPUT_FACESETS.index(new_fs)
            except ValueError:
                new_pos = None
                for pos, item in enumerate(roop_globals.INPUT_FACESETS):
                    if id(item) not in before_ids:
                        new_fs = item
                        new_pos = pos
                        break
            if cancelled:
                if new_pos is not None:
                    _sources_pop(new_pos)
                return {"status": "cancelled", "index": index}
            if getattr(new_fs, "_source_sha256", None) != expected_sha256:
                if new_pos is not None:
                    _sources_pop(new_pos)
                return _refused("content_changed")
            try:
                old_pos = roop_globals.INPUT_FACESETS.index(fs)
            except ValueError:
                if new_pos is not None:
                    _sources_pop(new_pos)
                return _refused("no_such_source")
            if old_id and new_fs is not None:
                new_fs._source_id = old_id
            if new_pos is not None:
                _sources_pop(old_pos)
                adj_new = new_pos - 1 if new_pos > old_pos else new_pos
                _sources_move(adj_new, old_pos)
            result_index = old_pos
        _evict_derived(expected_sha256)
        return {"status": "ok", "index": result_index}
    finally:
        with _job_lock:
            _job["running"] = False


def rebake_source(index):
    fs = _source_at(index)
    if fs is None:
        return _refused("no_such_source")
    return _reingest(index, str(getattr(fs, "_source_path", "") or ""),
                     getattr(fs, "_source_sha256", None))


def relink_source(index, path, *, share_mode=False):
    import safe_paths as _safe_paths
    fs = _source_at(index)
    if fs is None:
        return _refused("no_such_source")
    if not isinstance(path, str) or "\x00" in path:
        return _refused("unsafe_path")
    path = path.strip()
    if not path or _safe_paths.is_unc(path):
        return _refused("unsafe_path")
    if share_mode:
        confined = _safe_paths.confine_file(path)
        if not confined:
            return _refused("outside_allowed_roots")
        path = confined
    else:
        path = os.path.abspath(path)
    if not path.lower().endswith((".fsz", ".fsz3d")):
        return _refused("not_an_archive")
    return _reingest(index, path, getattr(fs, "_source_sha256", None))


def cancel_source_job():
    with _job_lock:
        if not _job["running"]:
            return {"status": "not_running"}
        _job["cancel"] = True
    return {"status": "cancel_requested"}


def _shrink_for_thumb(img, max_side=256):
    """Downscale a thumbnail candidate so sidecars (and the base64 data URLs the
    library list embeds for every entry) stay small even when the source is a
    full-resolution frame."""
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    scale = max_side / float(s)
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)
