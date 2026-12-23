"""HTTP boundary for persistent processing projects."""

from __future__ import annotations
from roop.degrade import swallowed as _swallowed

import os
import json
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

import project_checkpoint as checkpoints


router = APIRouter()


def _api():
    # api.py includes this router before wiring its shared objects. Importing at
    # request time avoids a module cycle while keeping one state owner.
    import api
    return api


def _failure(record, reasons):
    reasons = list(reasons)
    checkpoints.update_state(record["id"], "RECOVERABLE", "; ".join(reasons))
    return JSONResponse(status_code=409, content={
        "message": "cannot safely resume this project",
        "recoverability_error": True,
        "project": checkpoints.summarize(record, reasons),
        "reasons": reasons,
    })


def _restore_face(data):
    from insightface.app.common import Face
    restored = {}
    for key, value in (data or {}).items():
        if key in ("bbox", "kps", "embedding", "landmark_2d_106", "landmark_3d_68"):
            restored[key] = np.asarray(value, dtype=np.float32)
        else:
            restored[key] = value
    return Face(**restored)


def _recover_stale(record):
    api = _api()
    if (record.get("state") == "PROCESSING" and
            not getattr(api, "_progress", {}).get("processing", False)):
        record = checkpoints.update_state(
            record["id"], "RECOVERABLE",
            "application stopped before the project completed") or record
    return record


def _load_into_runtime(record):
    api = _api()
    from source_gallery import _ingest_faceset, _sources_clear, _sources_append
    from roop.face_util import extract_face_images
    from roop.FaceSet import FaceSet
    import roop.globals as globals_
    import ui.globals as ui_globals
    from roop.ProcessEntry import ProcessEntry

    _sources_clear()
    globals_.source_path = None
    for source in (record.get("inputs") or {}).get("sources") or []:
        path = source["path"]
        saved_id = str(source.get("source_id") or "")
        if path.lower().endswith((".fsz", ".fsz3d")):
            faceset = _ingest_faceset(path)
            if saved_id and faceset is not None:
                faceset._source_id = saved_id
            continue
        api._check_decode_limits_for_image(path)
        faces = extract_face_images(path, (False, 0))
        if not faces:
            raise ValueError(f"no source face could be restored from {path}")
        globals_.source_path = path
        # Image uploads are one faceset per detected face; a record written
        # before source_id existed is restored under the same "#face-N" ids
        # the upload path allocates, so an old mapping still resolves.
        saved_face = None
        if "#face-" in saved_id:
            try:
                saved_face = int(saved_id.rsplit("#face-", 1)[1])
            except ValueError:
                saved_face = None
        for face_index, fd in enumerate(faces):
            if saved_face is not None and face_index != saved_face:
                continue
            faceset = FaceSet()
            faceset._source_path = os.path.abspath(path)
            faceset._source_id = (saved_id if saved_face is not None
                                  else f"{os.path.abspath(path)}#face-{face_index}")
            face = fd[0]
            faceset.faces.append(face)
            _sources_append(faceset, api.util.convert_to_gradio(fd[1]))

    target = (record.get("inputs") or {}).get("target") or {}
    target_path = target.get("path")
    api._check_decode_limits_for_target(target_path)
    api.list_files_process.clear()
    target_context = (record.get("inputs") or {}).get("target_context") or {}
    media_id = target_context.get("target_media_id") or target.get("target_media_id")
    # A project load replaces the active target, even when it happens to reuse
    # the same persisted media id.  Clear the compatibility globals and discard
    # that id's in-memory context before restoring checkpoint data, otherwise
    # the restore loop would append its faces to stale faces from the old run.
    with api._target_context_lock:
        api._clear_active_target_globals_locked()
        api.state.active_target_media_id = None
        api.state.selected_target_face_index = 0
        if media_id:
            api._target_contexts.remove(media_id)
    entry = ProcessEntry(target_path, 0, 0, 0, media_id=media_id)
    api.list_files_process.append(entry)
    api._refresh_target_frames(0)
    entry.startframe = int((record.get("inputs") or {}).get("frame_start", 0) or 0)
    saved_end = int((record.get("inputs") or {}).get("frame_end", 0) or 0)
    if saved_end:
        entry.endframe = min(saved_end, int(getattr(entry, "total_frames", saved_end) or saved_end))
    api.state.selected_target_index = 0
    api._activate_target_media(index=0, media_id=entry.media_id, refresh=False)
    globals_.target_path = target_path
    output_directory = (record.get("output") or {}).get("directory")
    if output_directory:
        globals_.output_path = os.path.abspath(output_directory)

    for item in (record.get("inputs") or {}).get("target_faces") or []:
        face = _restore_face(item.get("data"))
        globals_.TARGET_FACES.append(face)
        globals_.TARGET_FACE_GROUP.append(int(item.get("group", len(globals_.TARGET_FACE_GROUP))))
        globals_.TARGET_FACE_PERSON_IDS.append(
            item.get("target_person_id") or "")
        globals_.TARGET_REFERENCE_FACE_IDS.append(
            item.get("target_reference_face_id") or "")
        bbox = np.asarray(getattr(face, "bbox", face.get("bbox")), dtype=np.int32)
        thumbnail = item.get("thumbnail") or ""
        if thumbnail:
            try:
                ui_globals.ui_target_thumbs.append(
                    api.util.convert_to_gradio(api._dataurl_to_bgr(thumbnail)))
                continue
            except Exception as _degrade_error:
                _swallowed("routes_projects.py:116", _degrade_error, "fallback continued")
                pass
        # Older records have no thumbnail. It is display-only; processing uses
        # the restored detector object above, so do not run a detector here.
        frame = np.zeros((max(1, int(bbox[3] + 2)), max(1, int(bbox[2] + 2)), 3), dtype=np.uint8)
        ui_globals.ui_target_thumbs.append(frame)
    names = target_context.get("target_face_names") or {}
    if names:
        # Pre-Stage 13 checkpoints keyed names by raw integer group. Stable
        # checkpoints use target_person_names instead; ignore an unexpected
        # non-numeric legacy key rather than turning restore into a 500.
        for key, value in names.items():
            try:
                globals_.TARGET_FACE_NAMES[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
    api.state.active_target_person_source_mapping = dict(
        target_context.get("target_person_source_mapping") or {})
    api.state.active_target_person_names = dict(
        target_context.get("target_person_names") or {})
    api.state.selected_target_person_id = target_context.get("selected_target_person_id")
    api.state.selected_reference_face_id = target_context.get("selected_reference_face_id")
    api.state.active_target_selected_source_id = target_context.get("target_selected_source_id")
    if api.state.active_target_selected_source_id:
        selected_source_id = str(api.state.active_target_selected_source_id)
        for index, info in enumerate(api._get_source_faces_info()):
            if str(info.get("id") or "") == selected_source_id:
                api.state.selected_input_face_index = index
                break
    try:
        api.state.selected_target_face_index = max(
            0, int(target_context.get("selected_target_face_index", 0) or 0))
    except (TypeError, ValueError):
        api.state.selected_target_face_index = 0
    saved_mapping = target_context.get("face_mapping", {})
    api.state.active_target_source_mapping = (
        dict(saved_mapping) if isinstance(saved_mapping, dict)
        else list(saved_mapping or []) if isinstance(saved_mapping, list) else {})
    api._save_active_target_context_locked()
    return api.get_state()


def _restore_settings(record):
    """Put the project's saved look back into Settings. Returns the keys applied.

    Each value is validated on its own, so one value this build no longer accepts costs that key
    and not the whole set."""
    api = _api()
    cfg = api.roop_globals.CFG
    if cfg is None:
        return []
    values = checkpoints.settings_from_payload((record.get("settings") or {}).get("payload"))
    hold_key = "track_hold_distance"
    accepted = {key: value for key, value in values.items()
                if key != hold_key and hasattr(cfg, key)
                and api._validate_settings_payload({key: value}) is None}
    if hold_key in values and hasattr(cfg, hold_key):
        gate = {hold_key: values[hold_key]}
        if "max_face_distance" in accepted:
            gate["max_face_distance"] = accepted["max_face_distance"]
        if api._validate_settings_payload(gate) is None:
            accepted[hold_key] = gate[hold_key]
    if accepted:
        api.save_settings(accepted)
    return sorted(accepted)


def _validated(record):
    api = _api()
    # Request thread: size-only file checks (the worker re-verifies the digests before touching files).
    reasons = checkpoints.validate(record, api.roop_globals.CFG, quick=True)
    return reasons


@router.get("/api/projects")
def projects_list():
    api = _api()
    result = []
    for record in checkpoints.list_projects():
        record = _recover_stale(record)
        reasons = checkpoints.validate(record, api.roop_globals.CFG, quick=True)
        result.append(checkpoints.summarize(record, reasons))
    return {"projects": result}


_BIOMETRIC_VECTOR_KEYS = frozenset({
    "embedding",
    "mean_embedding",
    "normed_embedding",
    "landmark_2d_106",
    "landmark_3d_68",
    "kps",
})


def _strip_biometric_vectors(obj):
    """Return a copy of obj omitting raw biometric vector fields."""
    if isinstance(obj, dict):
        return {
            k: _strip_biometric_vectors(v)
            for k, v in obj.items()
            if k not in _BIOMETRIC_VECTOR_KEYS
        }
    if isinstance(obj, list):
        return [_strip_biometric_vectors(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_strip_biometric_vectors(item) for item in obj)
    return obj


@router.get("/api/projects/{project_id}")
def project_detail(project_id: str):
    try:
        record = checkpoints.load(project_id)
    except (OSError, ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"message": "project not found"})
    record = _recover_stale(record)
    public_record = _strip_biometric_vectors(record)
    public_record.pop("consent_records", None)
    return {
        "project": checkpoints.summarize(record, _validated(record)),
        "record": public_record,
    }


@router.get("/api/projects/{project_id}/consent")
def project_consent_status(project_id: str):
    """Expose consent state without source paths or content digests."""
    try:
        record = checkpoints.load(project_id)
    except (OSError, ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"message": "project not found"})
    public = []
    for item in record.get("consent_records") or []:
        if not isinstance(item, dict):
            continue
        public.append({
            "record_id": (item.get("record_id")
                          if isinstance(item.get("record_id"), str) else None),
            "subject_id": (item.get("subject_id")
                           if isinstance(item.get("subject_id"), str) else None),
            "target_ids": (
                [value for value in item.get("target_ids", []) if isinstance(value, str)]
                if isinstance(item.get("target_ids"), list) else []),
            "operations": (
                [value for value in item.get("operations", []) if isinstance(value, str)]
                if isinstance(item.get("operations"), list) else []),
            "granted_at": (item.get("granted_at")
                           if isinstance(item.get("granted_at"), str) else None),
            "expires_at": (item.get("expires_at")
                           if isinstance(item.get("expires_at"), str) else None),
            "revoked_at": (item.get("revoked_at")
                           if isinstance(item.get("revoked_at"), str) else None),
        })
    return {"consent_records": public}


@router.post("/api/projects/{project_id}/consent/revoke")
def project_consent_revoke(project_id: str, payload: dict = Body(default={})):
    """Revoke one or every project consent record and stop its active render."""
    record_id = payload.get("record_id") if isinstance(payload, dict) else None
    if record_id is not None and not isinstance(record_id, str):
        return JSONResponse(status_code=400, content={"message": "record_id must be a string"})
    from roop import consent_record
    import routes_queue
    api = _api()
    # Match the worker's queue->checkpoint lock order. A worker cannot create a
    # new consent record from its ephemeral queue attestation between this
    # revocation and disabling pending jobs.
    with routes_queue._lock:
        with checkpoints._RECORD_LOCK:
            try:
                record = checkpoints.load(project_id)
            except (OSError, ValueError, json.JSONDecodeError):
                return JSONResponse(status_code=404, content={"message": "project not found"})
            items = list(record.get("consent_records") or [])
            matches = [item for item in items if isinstance(item, dict)
                       and (record_id is None or item.get("record_id") == record_id)]
            if not matches:
                return JSONResponse(status_code=404, content={"message": "consent record not found"})
            now = datetime.now(timezone.utc).isoformat()
            revoked_ids = []
            revoked_records = []
            updated = []
            for item in items:
                if isinstance(item, dict) and (record_id is None or item.get("record_id") == record_id):
                    item = consent_record.revoke(item, now)
                    revoked_ids.append(item.get("record_id"))
                    revoked_records.append(item)
                updated.append(item)
            record["consent_records"] = updated
            checkpoints.save(record)
            revoke_previews = getattr(api, "_revoke_preview_consents_for_project_records", None)
            if callable(revoke_previews):
                revoke_previews(revoked_records)
        disabled_jobs = routes_queue.revoke_project_jobs(project_id)
    import routes_autotune
    if routes_autotune.replaying(project_id):
        routes_autotune.autotune_cancel()
    stop_camera = getattr(api, "_stop_live_camera", None)
    if callable(stop_camera):
        stop_camera()
    if (getattr(api, "_active_project_id", "") == project_id
            and getattr(api, "_progress", {}).get("processing")):
        api.stop_swap()
    return {"project_id": project_id, "revoked_record_ids": revoked_ids,
            "disabled_queue_jobs": disabled_jobs}


@router.post("/api/projects/{project_id}/discard")
def project_discard(project_id: str):
    """Delete the rendered parts of an unfinished project. Its sources, target and finished videos stay."""
    api = _api()
    import routes_queue
    if (getattr(api, "_progress", {}).get("processing")
            and getattr(api, "_active_project_id", "") in ("", project_id)) or routes_queue.project_is_running(project_id):
        return JSONResponse(status_code=409, content={"message": "this project is rendering; stop it first"})
    try:
        freed = checkpoints.discard_parts(project_id)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return JSONResponse(status_code=404 if isinstance(exc, (FileNotFoundError, ValueError)) else 409,
                            content={"message": f"the finished parts could not be deleted: {exc}"})
    return {**freed, "project": checkpoints.summarize(checkpoints.load(project_id))}


@router.post("/api/projects/{project_id}/validate")
def project_validate(project_id: str):
    try:
        record = checkpoints.load(project_id)
    except (OSError, ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"message": "project not found"})
    record = _recover_stale(record)
    reasons = _validated(record)
    if reasons:
        return _failure(record, reasons)
    return {"project": checkpoints.summarize(record), "valid": True}


@router.post("/api/projects/{project_id}/load")
def project_load(project_id: str):
    try:
        record = checkpoints.load(project_id)
    except (OSError, ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"message": "project not found"})
    # Loading only reads the record back into the Studio, so a settings, provider or hardware
    # difference is a warning here (Resume stays strict) and a refusal never rewrites its state.
    blockers = checkpoints.load_blockers(record)
    if blockers:
        return JSONResponse(status_code=409, content={
            "message": "; ".join(blockers), "reasons": blockers,
            "project": checkpoints.summarize(record, blockers)})
    warnings = _validated(record)
    from update_lock import try_acquire_runtime_lease
    try:
        runtime_lease = try_acquire_runtime_lease()
    except Exception as exc:
        _swallowed("routes_projects.py:project_load.runtime_lease", exc, "returning 503", strict=False)
        return JSONResponse(status_code=503, content={
            "message": f"project load admission could not verify updater state: {exc}"})
    if runtime_lease is None:
        return JSONResponse(status_code=409, content={
            "message": "an update transaction is active or awaiting recovery; retry project load after it finishes"})
    try:
        record = _recover_stale(record)
        blockers = checkpoints.load_blockers(record)
        if blockers:
            return JSONResponse(status_code=409, content={
                "message": "; ".join(blockers), "reasons": blockers,
                "project": checkpoints.summarize(record, blockers)})
        warnings = _validated(record)
        api = _api()
        if getattr(api, "_progress", {}).get("processing"):
            return JSONResponse(status_code=409, content={
                "message": "a render is running: it owns the loaded media and settings"})
        state = _load_into_runtime(record)
        # Load only: Resume renders from the saved request and leaves the user's Settings alone.
        _restore_settings(record)
    except Exception as exc:
        _swallowed("routes_projects.py:182", exc, "fallback continued")
        reason = f"project inputs could not be reloaded: {exc}"
        return JSONResponse(status_code=409, content={"message": reason, "reasons": [reason]})
    finally:
        runtime_lease.release()
    from roop import project_io
    payload = (record.get("settings") or {}).get("payload") or {}
    return {"project": checkpoints.summarize(record), "state": state, "warnings": warnings,
            "clip_fx": project_io.clip_tool_state(payload, record.get("automation") or {},
                                                  record.get("timeline") or {}),
            "identity_blend": payload.get("identity_blend")}


@router.post("/api/projects/{project_id}/resume")
def project_resume(project_id: str, payload: dict = Body(default={})):
    # Project recovery can touch checkpoint files, load identity-bearing media
    # into runtime state, or wake an already-paused worker. Refuse before any
    # of those side effects, using the same gate as a fresh /api/swap.
    refused = _api()._terms_refusal()
    if refused is not None:
        return refused
    consent_attested = isinstance(payload, dict) and payload.get("consent_attested") is True
    try:
        record = checkpoints.load(project_id)
    except (OSError, ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"message": "project not found"})
    api = _api()
    # A paused in-process worker already owns the admission lease for its full
    # lifetime. Reuse that lease and wake it directly; taking a second lock
    # would reject the legitimate continuation.
    active_paused_worker = (
        record.get("state") == "PAUSED"
        and getattr(api, "_active_project_id", "") == project_id
        and getattr(api, "_progress", {}).get("processing"))
    runtime_lease = None
    if not active_paused_worker:
        from update_lock import try_acquire_runtime_lease
        try:
            runtime_lease = try_acquire_runtime_lease()
        except Exception as exc:
            _swallowed("routes_projects.py:project_resume.runtime_lease", exc, "returning 503", strict=False)
            return JSONResponse(status_code=503, content={
                "message": f"project resume admission could not verify updater state: {exc}"})
        if runtime_lease is None:
            return JSONResponse(status_code=409, content={
                "message": "an update transaction is active or awaiting recovery; retry resume after it finishes"})
    transferred = False
    try:
        try:
            changed = checkpoints.finalize_inputs(project_id)
        except Exception as exc:
            _swallowed("routes_projects.py:project_resume.finalize_inputs", exc, "returning 409", strict=False)
            changed = [f"project inputs could not be verified: {exc}"]
        if changed:
            return JSONResponse(status_code=409, content={
                "message": "project inputs changed or could not be verified",
                "reasons": changed})
        allowed, consent_reason = api._authorize_project_consent(
            project_id, {"consent_attested": True} if consent_attested else {}, "resume")
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": "project-specific authorization required: " + consent_reason,
                "consent_required": True})
        record = checkpoints.load(project_id)
        record = _recover_stale(record)
        reasons = _validated(record)
        if reasons:
            return _failure(record, reasons)
        from roop.journal import verify_and_recover_segments
        checkpoint_data = record.get("checkpoint") or {}
        segs = list(checkpoint_data.get("segments") or [])
        output_dir = (record.get("output") or {}).get("directory") or checkpoints.PROJECTS_DIR
        verified, done, discarded = verify_and_recover_segments(output_dir, segs, discard_truncated_tail=True)
        if discarded:
            checkpoint_data["segments"] = verified
            record["checkpoint"] = checkpoint_data
            checkpoints.save(record)
        # A paused in-process project already owns the live worker and model
        # sessions. Wake that worker instead of reloading globals underneath it.
        if active_paused_worker:
            return api.resume_swap()
        import routes_queue
        if record.get("job_id"):
            # The queue runner will acquire its own lease before persisting a
            # runnable state. Do not initialize global model/source state here.
            return routes_queue.resume_project_job(project_id, consent_attested=False)
        _load_into_runtime(record)
        saved_payload = dict((record.get("settings") or {}).get("payload") or {})
        saved_payload["_consent_operation"] = "resume"
        saved_payload.pop("consent_attested", None)
        response = api._start_existing_project(
            project_id, saved_payload, runtime_lease=runtime_lease)
        transferred = (runtime_lease is not None and isinstance(response, dict)
                       and response.get("status") == "started")
        return response
    except Exception as exc:
        _swallowed("routes_projects.py:211", exc, "fallback continued")
        return _failure(record, [f"project could not be loaded: {exc}"])
    finally:
        if runtime_lease is not None and not transferred:
            runtime_lease.release()
