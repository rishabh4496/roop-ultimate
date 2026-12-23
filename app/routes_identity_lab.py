"""Face Manager extras: the Pose Radar, Auto-Prune, and the Embedding Mixer & Morph Lab.

The rules live in ``roop/identity_lab.py`` (pure, tested against hand-built sets). This module is the
thin layer that reads the live Face Manager lists (``routes_facemgr``) and the source gallery, and
writes results back. Registered in api.py beside the other routers; every route is a literal path.

The Morph Lab blends 2-5 identities on the ArcFace hypersphere (``identity_algebra.blend_vectors``: Slerp or
linear) and can push the result away from reference identities (``identity_algebra.deidentify``).
The blend can be loaded as a Face Swap SOURCE to preview on the active frame, or saved as a V2 .fsz
whose cached identity IS the blend: ``FaceSet.attach_v2_metadata`` reads ``default_embedding`` and
``pose_bins`` from the archive, not the embedding of the detected photo, so a saved blend survives
reload. (Loading re-detects a face in the stored reference image, which is why the anchor image has to
be a real photo of the dominant identity rather than a bare vector.)
"""
from __future__ import annotations

import os
import re
import shutil
import time
import traceback
import zipfile

import cv2
import numpy as np
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

import api_state as state
import roop.globals as roop_globals
import routes_facemgr as fm
from api_media import _rgb_to_dataurl
from roop import identity_lab as lab
from roop import utilities as util
from roop.degrade import swallowed as _swallowed
from roop.identity_algebra import BLEND_MODES, DEFAULT_BLEND_MODE, DEFAULT_PRIVACY_COSINE, MAX_BLEND_SOURCES
from roop.recognition_registry import RECOGNITION_REGISTRY, get_model_spec
from roop.safe_archive import open_validated_zip, read_member_bounded

router = APIRouter()


# ── Pose radar + Auto-Prune ─────────────────────────────────────────────────

def _keep_only(keep) -> None:
    """Rebuild the Face Manager's parallel lists keeping the given indices, in place so any held
    reference stays valid."""
    keep = sorted({int(i) for i in keep})
    kept = {
        "imgs": [fm.fm_images[i] for i in keep],
        "thumbs": [fm.fm_thumbs[i] for i in keep],
        "scores": [fm.fm_scores[i] for i in keep],
        "meta": [fm.fm_meta[i] for i in keep],
        "faces": [fm.fm_faces[i] for i in keep if i < len(fm.fm_faces)],
    }
    for target, key in ((fm.fm_images, "imgs"), (fm.fm_thumbs, "thumbs"), (fm.fm_scores, "scores"),
                        (fm.fm_meta, "meta"), (fm.fm_faces, "faces")):
        target.clear()
        target.extend(kept[key])
    fm._update_fm_mean_embedding()


def _embedding_of(face):
    e = getattr(face, "normed_embedding", None)
    if e is None:
        e = getattr(face, "embedding", None)
    if e is None and isinstance(face, dict):
        e = face.get("normed_embedding", face.get("embedding"))
    return e


def _state():
    rows = lab.face_rows(fm.fm_meta, fm.fm_scores)
    return rows, [_embedding_of(f) for f in fm.fm_faces]


@router.get("/api/facemgr/radar")
def facemgr_radar():
    """Pose coverage of the current set (yaw/pitch buckets, sharpness) and what Auto-Prune would do."""
    rows, embeddings = _state()
    out = lab.radar(rows)
    out["faces"] = rows
    out["prune_preview"] = lab.plan_prune(rows, embeddings) if rows else None
    out["bucket_order"] = list(lab.BUCKETS)
    return out


@router.post("/api/facemgr/auto_prune")
def facemgr_auto_prune(payload: dict = Body(default=None)):
    """Drop blurry and near-duplicate faces. ``dry_run: true`` returns the plan and changes nothing."""
    payload = payload or {}
    rows, embeddings = _state()
    if not rows:
        return JSONResponse(status_code=400, content={"message": "no faces to prune"})
    plan = lab.plan_prune(rows, embeddings,
                          duplicate_cosine=float(payload.get("duplicate_cosine", lab.DUPLICATE_COSINE)))
    dry = bool(payload.get("dry_run"))
    if not dry:
        _keep_only(plan["keep"])
    resp = fm._facemgr_faces_payload()
    resp["removed"] = 0 if dry else len(plan["remove"])
    resp["plan"] = plan
    resp["dry_run"] = dry
    return resp


# ── Embedding Mixer & Morph Lab ─────────────────────────────────────────────

_embedding_cache = {}          # (abspath, device, inode, size, mtime_ns) -> unit embedding
_SPACE_ID = re.compile(r"^[0-9a-f]{64}$")


def _valid_space_id(value):
    if not isinstance(value, str) or not _SPACE_ID.fullmatch(value):
        raise ValueError("identity has no verified full recognition namespace")
    if value not in {spec.embedding_space_id for spec in RECOGNITION_REGISTRY.values()}:
        raise ValueError("identity recognition namespace is not registered")
    return value


def _face_space_id(face):
    values = []
    for key in ("embedding_space_id", "_normed_embedding_space_id"):
        value = face.get(key) if isinstance(face, dict) else getattr(face, key, None)
        if value is not None:
            values.append(_valid_space_id(value))
    if len(set(values)) > 1:
        raise ValueError("face has conflicting recognition namespaces")
    return values[0] if values else None


def _faceset_space_id(faceset):
    metadata = getattr(faceset, "faceset_metadata", None)
    if isinstance(metadata, dict):
        identity = metadata.get("identity") or {}
        return _valid_space_id(metadata.get("embedding_space_id") or identity.get("embedding_space_id"))
    faces = list(getattr(faceset, "faces", None) or [])
    spaces = [_face_space_id(face) for face in faces if _face_vector(face) is not None]
    if not spaces or any(space is None for space in spaces) or len(set(spaces)) != 1:
        raise ValueError("FaceSet faces have unknown or mixed recognition namespaces")
    return spaces[0]


def _archive_revision(path):
    with open_validated_zip(path) as zf:
        st = os.fstat(zf.fp.fileno())
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _is_v2(path):
    """Does the archive carry V2 metadata (cached embeddings)? Cheap: reads the member list only."""
    from roop.faceset_v2 import METADATA_MEMBER
    try:
        with open_validated_zip(path) as zf:
            return METADATA_MEMBER in zf.namelist()
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid or corrupt .fsz ZIP archive") from exc


def _legacy_detect(path):
    """[(face, full BGR image)] for every face the detector finds in a legacy (PNG-only) archive.

    A legacy .fsz stores no embeddings; the loader re-detects its images (source_gallery._ingest_faceset)
    and so does this, which costs a detector pass per image - which is why it runs on first USE of an
    identity, never when the candidate list is built."""
    import tempfile
    from roop.face_util import extract_face_images
    folder = tempfile.mkdtemp(prefix="lab_legacy_")
    out = []
    try:
        util.unzip(path, folder)
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(".png"):
                continue
            full = os.path.join(folder, fn)
            img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_COLOR)
            for found in extract_face_images(full, (False, 0)):
                out.append((found[0], img))
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid or corrupt .fsz ZIP archive") from exc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return out


def _face_vector(face):
    e = face.get("embedding") if isinstance(face, dict) else getattr(face, "embedding", None)
    return e


def _library_embedding(path):
    """The identity of a library .fsz as a unit vector.

    V2: the centroid of the embeddings cached in its metadata. Legacy: the mean of the embeddings the
    detector finds in its images (what V1 loading does), computed once per file version and cached."""
    from roop.faceset_v2 import read_faceset_metadata
    from roop.identity_algebra import blend_embeddings
    revision = _archive_revision(path)
    key = (os.path.abspath(path), *revision)
    if key in _embedding_cache:
        return _embedding_cache[key]
    if _is_v2(path):
        md = read_faceset_metadata(path)
        space_id = _valid_space_id(
            md.get("embedding_space_id") or (md.get("identity") or {}).get("embedding_space_id"))
        vectors = [v for v in ((md.get("index") or {}).get("normalized_embeddings") or []) if v]
        if not vectors:
            vectors = [((s.get("identity") or {}).get("normalized_embedding")) for s in md.get("sources", [])]
            vectors = [v for v in vectors if v]
    else:
        detected = _legacy_detect(path)
        space_id = get_model_spec("default").embedding_space_id
        for face, _ in detected:
            observed_space = _face_space_id(face)
            if observed_space is not None and observed_space != space_id:
                raise ValueError("legacy FaceSet was detected in a different recognition namespace")
        vectors = [v for v in (_face_vector(f) for f, _ in detected) if v is not None]
    if not vectors:
        raise ValueError(f"no face found in '{os.path.basename(path)}'")
    vec = blend_embeddings(vectors, [1.0] * len(vectors))
    if _archive_revision(path) != revision:
        raise ValueError("FaceSet archive changed while its identity was being read")
    value = (vec, space_id)
    _embedding_cache[key] = value
    return value


def _library_anchor(path):
    """(reference BGR image, reference face) a blend of this identity can be anchored to."""
    from roop.faceset_v2 import read_faceset_metadata
    revision = _archive_revision(path)
    if _is_v2(path):
        img = None
        try:
            with open_validated_zip(path) as zf:
                members = sorted(n for n in zf.namelist() if n.lower().endswith(".png") and "/" not in n)
                if members:
                    raw = read_member_bounded(zf, zf.getinfo(members[0]))
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except zipfile.BadZipFile as exc:
            raise ValueError("invalid or corrupt .fsz ZIP archive") from exc
        src0 = ((read_faceset_metadata(path) or {}).get("sources") or [{}])[0]
        if _archive_revision(path) != revision:
            raise ValueError("FaceSet archive changed while its anchor was being read")
        bbox = (src0.get("geometry") or {}).get("bbox")
        face = ({"bbox": np.asarray(bbox, np.float32), "det_score": 1.0, "pose": [0.0, 0.0, 0.0]}
                if bbox is not None else None)
        return img, face
    found = _legacy_detect(path)
    if not found:
        return None, None
    face, img = max(found, key=lambda t: float((t[0].get("det_score") if isinstance(t[0], dict)
                                                 else getattr(t[0], "det_score", 0.0)) or 0.0))
    if _archive_revision(path) != revision:
        raise ValueError("FaceSet archive changed while its anchor was being read")
    return img, face


def _candidates():
    """Every identity the lab can mix, with an ``available`` flag and the reason when it is not."""
    import ui.globals as ui_globals
    from routes_faceset import _library_entries
    from roop.faceset_v2 import read_faceset_metadata
    from roop.identity_algebra import faceset_identity_vector
    out = []
    for i, fs in enumerate(roop_globals.INPUT_FACESETS):
        vec = faceset_identity_vector(fs)
        try:
            space_id = _faceset_space_id(fs)
            reason = None if vec is not None else "no embedding"
        except ValueError as exc:
            space_id, reason = None, str(exc)
        thumb = ui_globals.ui_input_thumbs[i] if i < len(ui_globals.ui_input_thumbs) else None
        # The cast face's own name, as the source gallery shows it (source_gallery._get_source_faces_info):
        # three cast faces all read "Source face N" in the Morph Lab, so it was blind which was which.
        name = os.path.basename(str(getattr(fs, "_source_path", "") or ""))
        out.append({"id": f"src:{i}", "kind": "source", "label": name or f"Source face {i + 1}",
                    "thumb": _rgb_to_dataurl(thumb) if thumb is not None else "",
                    "available": vec is not None and reason is None, "reason": reason,
                    "embedding_space_id": space_id})
    for entry in _library_entries():
        try:
            legacy = not _is_v2(entry["path"])
            if legacy:
                space_id = get_model_spec("default").embedding_space_id
            else:
                md = read_faceset_metadata(entry["path"])
                space_id = _valid_space_id(
                    md.get("embedding_space_id") or (md.get("identity") or {}).get("embedding_space_id"))
            reason = None
        except ValueError as exc:
            legacy, space_id, reason = False, None, str(exc)
        # A legacy archive is usable: its identity is computed from its images the first time it is
        # blended (see _legacy_detect), not here, so listing a library of fifty never runs the detector.
        out.append({"id": f"lib:{entry['filename']}", "kind": "library", "label": entry["name"],
                    "thumb": entry.get("thumb", ""), "faces": entry.get("faces"), "legacy": legacy,
                    "available": reason is None, "reason": reason, "embedding_space_id": space_id})
    if fm.fm_faces:
        try:
            spaces = [_face_space_id(face) for face in fm.fm_faces if _face_vector(face) is not None]
            space_id = spaces[0] if spaces and all(s == spaces[0] and s is not None for s in spaces) else None
        except ValueError:
            space_id = None
        ready = fm.fm_mean_embedding is not None and space_id is not None
        out.append({"id": "fm:set", "kind": "facemgr", "label": "Face Manager set",
                    "thumb": _rgb_to_dataurl(fm.fm_thumbs[0]) if fm.fm_thumbs else "",
                    "faces": len(fm.fm_faces), "available": ready,
                    "reason": None if ready else "no embedding or recognition namespace",
                    "embedding_space_id": space_id})
    return out


def _library_path(ref):
    from routes_faceset import _faceset_library_dir
    fn = os.path.basename(ref)
    path = os.path.join(_faceset_library_dir(), fn)
    if not (fn.lower().endswith((".fsz", ".fsz3d")) and os.path.exists(path)):
        raise ValueError(f"saved identity '{fn}' not found")
    return fn, path


def _identity(cid):
    """(unit embedding, label, recognition namespace) for one candidate id. Cheap after the first use of a legacy archive; touches
    no images, so the live blend readout (one request per slider pause) never re-runs a detector."""
    from roop.identity_algebra import faceset_identity_vector
    kind, _, ref = str(cid).partition(":")
    if kind == "src":
        idx = int(ref)
        if not 0 <= idx < len(roop_globals.INPUT_FACESETS):
            raise ValueError(f"no source face {ref}")
        fs = roop_globals.INPUT_FACESETS[idx]
        return faceset_identity_vector(fs), f"Source face {idx + 1}", _faceset_space_id(fs)
    if kind == "lib":
        fn, path = _library_path(ref)
        embedding, space_id = _library_embedding(path)
        return embedding, os.path.splitext(fn)[0], space_id
    if kind == "fm" and fm.fm_faces:
        mean = fm.fm_mean_embedding
        spaces = [_face_space_id(face) for face in fm.fm_faces if _face_vector(face) is not None]
        if not spaces or any(space != spaces[0] for space in spaces):
            raise ValueError("Face Manager set has unknown or mixed recognition namespaces")
        return (np.asarray(mean, np.float32) if mean is not None else None), "Face Manager set", spaces[0]
    raise ValueError(f"unknown identity '{cid}'")


def _anchor(cid):
    """(reference BGR image, reference face) to anchor a SAVED blend to. Only Save / Preview need it,
    and only for the identity with the largest share."""
    from routes_faceset import _faceset_member_images
    kind, _, ref = str(cid).partition(":")
    if kind == "src":
        idx = int(ref)
        fs = roop_globals.INPUT_FACESETS[idx]
        imgs = _faceset_member_images(idx)
        return (imgs[0] if imgs else None), (fs.faces[0] if getattr(fs, "faces", None) else None)
    if kind == "lib":
        return _library_anchor(_library_path(ref)[1])
    if kind == "fm" and fm.fm_faces:
        best = int(np.argmax(fm.fm_scores)) if fm.fm_scores else 0
        return (fm.fm_images[best] if best < len(fm.fm_images) else None), fm.fm_faces[best]
    raise ValueError(f"unknown identity '{cid}'")


def _components(payload):
    comps = payload.get("components") or []
    if not 2 <= len(comps) <= MAX_BLEND_SOURCES:
        raise ValueError(f"pick 2 to {MAX_BLEND_SOURCES} identities")
    ids = [str(c.get("id", "")) for c in comps]
    if len(set(ids)) != len(ids):
        raise ValueError("each identity can be used once")
    try:
        weights = [float(c.get("weight", 1.0)) for c in comps]
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be numbers") from exc
    return ids, [_identity(i) for i in ids], weights


def _options(payload, embedding_space_id):
    """(mode, deid) from a morph request: the blend mode and the optional de-identification
    ``{"references": [candidate ids], "max_cosine", "min_primary_cosine"}`` with the references
    resolved to unit vectors. ``deid`` is None unless ``deidentify.enabled`` and it names references."""
    mode = str(payload.get("mode") or DEFAULT_BLEND_MODE).strip().lower()
    if mode not in BLEND_MODES:
        raise ValueError(f"mode must be one of {', '.join(BLEND_MODES)}")
    raw = payload.get("deidentify")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return mode, None
    refs = [str(r) for r in (raw.get("references") or [])]
    if not refs:
        return mode, None
    if len(refs) > MAX_BLEND_SOURCES or len(set(refs)) != len(refs):
        raise ValueError(f"name 1 to {MAX_BLEND_SOURCES} different de-identification references")
    try:
        max_cosine = float(raw.get("max_cosine", DEFAULT_PRIVACY_COSINE))
        floor = float(raw.get("min_primary_cosine", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("de-identification thresholds must be numbers") from exc
    vectors = []
    for ref in refs:
        vec, _label, ref_space = _identity(ref)
        if vec is None:
            raise ValueError(f"de-identification reference '{ref}' has no usable embedding")
        if ref_space != embedding_space_id:
            raise ValueError(f"de-identification reference '{ref}' uses a different recognition namespace")
        vectors.append(vec)
    return mode, {"references": vectors, "max_cosine": max_cosine, "min_primary_cosine": floor}


def _summarise(payload):
    """(ids, resolved, summary) for a morph request, validated."""
    ids, resolved, weights = _components(payload)
    spaces = [r[2] for r in resolved]
    if any(space is None for space in spaces) or len(set(spaces)) != 1:
        raise ValueError("morph identities must share one verified recognition namespace")
    mode, deid = _options(payload, spaces[0])
    summary = lab.morph_summary([r[0] for r in resolved], weights, mode=mode, deid=deid,
                                embedding_space_ids=spaces)
    return ids, resolved, summary


@router.get("/api/facemgr/morph/candidates")
def morph_candidates():
    return {"candidates": _candidates()}


@router.post("/api/facemgr/morph/blend")
def morph_blend(payload: dict = Body(...)):
    """Normalised weights, the blend's cosine to each input, and a warning if it is far from all."""
    try:
        ids, resolved, summary = _summarise(payload)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"message": str(exc)})
    summary.pop("embedding")
    summary["components"] = [{"id": i, "label": r[1]} for i, r in zip(ids, resolved)]
    return summary


def write_blended_fsz(path, embedding, base_image, base_face, name, embedding_space_id=None):
    """Write a V2 .fsz whose cached identity is ``embedding``, keeping ``base_face``'s geometry."""
    from roop.FaceSet import FaceSet
    from roop.faceset_v2 import write_faceset_v2
    embedding_space_id = _valid_space_id(embedding_space_id or _face_space_id(base_face))
    if base_image is None:
        raise ValueError("the dominant identity has no reference image to anchor the blend to")
    h, w = base_image.shape[:2]
    if base_face is None:
        face = {"bbox": np.array([0, 0, w, h], np.float32), "det_score": 1.0, "pose": [0.0, 0.0, 0.0]}
    else:
        # insightface's Face is a dict subclass that copy.copy cannot copy (its attribute fallback answers
        # None for the copy protocol); faceset_v2 rebuilds it as type(face)(face), and so does this.
        try:
            face = type(base_face)(base_face)
        except Exception as exc:
            _swallowed("routes_identity_lab:morph_faceset", exc, "face copy fallback to dict")
            face = dict(base_face)
    vec = np.asarray(embedding, np.float32)
    # Item assignment, never setattr: insightface's Face derives `normed_embedding` from `embedding` as a
    # read-only property (so the unit vector below is its normed form too), and a plain dict stands in for
    # a Face in tests, where both keys are just keys.
    face["embedding"] = vec
    face["embedding_space_id"] = embedding_space_id
    face["_normed_embedding_space_id"] = embedding_space_id
    if type(face) is dict:
        face["normed_embedding"] = vec
    fs = FaceSet()
    fs.faces = [face]
    fs.ref_images = [base_image]
    # One entry, so there is no median to reject it against and no reason to gate it on photo quality:
    # the blend is a vector, the photo is only its anchor.
    write_faceset_v2(path, fs, [base_image], source_name=name, min_quality=0.0, max_entries=1,
                     laplacian_floor=0.0, min_identity_cosine=0.0)
    return path


def save_blended_to_library(name, embedding, image, face, extra):
    """Write ``embedding`` into the faceset library as a new V2 .fsz (plus a thumbnail) and return the library
    payload with ``saved`` and ``extra``. Raises ValueError when there is no anchor image. Shared by the Morph Lab
    (``/api/facemgr/morph/save``) and the Face Swap blender's export (``/api/identity/export_fsz``)."""
    from routes_faceset import (
        _faceset_library_payload,
        _publish_fsz_no_replace,
        _temporary_fsz_path,
        _write_library_thumb,
    )
    embedding_space_id = _valid_space_id(extra.get("embedding_space_id"))
    tmp = _temporary_fsz_path(name)
    try:
        write_blended_fsz(tmp, embedding, image, face, name, embedding_space_id)
        path = _publish_fsz_no_replace(tmp, name)
        tmp = None
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    if image is not None:
        _write_library_thumb(path, images=[image])
    return _faceset_library_payload({"saved": os.path.splitext(os.path.basename(path))[0], **extra})


def _prepared(payload):
    """(summary, anchor image, anchor face): the blend and what to anchor it to (the dominant identity's)."""
    ids, resolved, summary = _summarise(payload)
    image, face = _anchor(ids[summary["dominant"]])
    return summary, image, face


@router.post("/api/facemgr/morph/save")
def morph_save(payload: dict = Body(...)):
    """Save the blend to the faceset library as a new .fsz."""
    from api import _terms_refusal
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
        return JSONResponse(status_code=403, content={
            "message": "Confirm rights and informed consent for the selected source faces before saving a blend.",
            "consent_required": True})
    payload = dict(payload)
    payload.pop("consent_attested", None)
    try:
        summary, image, face = _prepared(payload)
        name = str(payload.get("name") or "Blended identity").strip() or "Blended identity"
        return save_blended_to_library(name, summary["embedding"], image, face,
                                       {"weights": summary["weights"], "mode": summary["mode"],
                                        "deidentify": summary["deidentify"],
                                        "cosine_to_each": summary["cosine_to_each"],
                                        "embedding_space_id": summary["embedding_space_id"]})
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"message": str(exc)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": "failed to write the blended faceset"})


@router.post("/api/facemgr/morph/preview")
def morph_preview(payload: dict = Body(...)):
    """Load the blend as a Face Swap source (not added to the library) and select it, so the Face Swap
    preview on the active frame renders it."""
    from api import _terms_refusal
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
        return JSONResponse(status_code=403, content={
            "message": "Confirm rights and informed consent for the selected source faces before previewing a blend.",
            "consent_required": True})
    payload = dict(payload)
    payload.pop("consent_attested", None)
    from routes_faceset import _faceset_library_dir
    from source_gallery import _ingest_faceset, _source_faces_payload
    try:
        summary, image, face = _prepared(payload)
        folder = os.path.join(_faceset_library_dir(), ".morph_preview")   # hidden: not a library entry
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "blend_%d.fsz" % int(time.time() * 1000))
        write_blended_fsz(path, summary["embedding"], image, face, "morph preview",
                          summary["embedding_space_id"])
        _ingest_faceset(path)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"message": str(exc)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": "failed to load the blend as a source"})
    index = len(roop_globals.INPUT_FACESETS) - 1
    state.selected_input_face_index = index
    out = _source_faces_payload()
    out["index"] = index
    out["weights"] = summary["weights"]
    out["mode"] = summary["mode"]
    out["deidentify"] = summary["deidentify"]
    return out
