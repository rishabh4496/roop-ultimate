"""FastAPI backend for the React UI (react-ui/).

This runs in a daemon thread alongside the Gradio app (see run.py) and shares the
same roop.globals state. It mirrors the Gradio Face Swap / Face Manager / Settings /
Extras handlers as plain HTTP endpoints so the React front-end can reach full parity.

The Gradio UI (app/ui/) is the frozen legacy/backup UI and is NOT touched here.
"""
from roop.degrade import swallowed as _swallowed

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False,max_split_size_mb:128"
import copy
import collections
import hashlib
import math
from collections import OrderedDict
from collections.abc import Mapping
import sys
import functools
import json
import shutil
import secrets
import subprocess
import asyncio
import contextlib
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File, Body, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

import api_state as state
from source_gallery import (
    _mask_offsets_from_cfg,
    _shrink_for_thumb,
    _source_thumbs,
    _sources_append,
    _sources_pop,
    _sources_move,
    _sources_clear,
    _sources_desync,
    _get_source_faces_info,
    _source_faces_payload,
    _ingest_faceset,
    face_pose_label,
    add_reference_folder,
    missing_reason,
    revoke_source,
    source_digests,
    rebake_source,
    relink_source,
    remove_source_cache,
    cancel_source_job,
)
from api_media import (_save_upload, _rgb_to_dataurl, _bgr_to_dataurl,
                       _bgr_to_preview_dataurl, _dataurl_to_bgr)
import roop.globals as roop_globals
from roop import utilities as util
from roop import face_contact
from roop.face_util import extract_face_images, get_all_faces
from roop.FaceSet import FaceSet
from roop.capturer import get_video_frame, get_video_frame_total, get_image_frame, FrameSuperseded
from roop import preview_provider as _preview_provider
from roop.ProcessEntry import ProcessEntry
from roop import capture_seed
from roop import segment_writer
from roop import segment_output as _segment_output
from roop import timeline_tracks as _timeline_tracks
from roop import live_preview
from roop import stage_telemetry as _stage_telemetry
from roop import render_policy as _render_policy
from settings import TRT_PRECISION_CHOICES
from roop import pipeline_status as _pipeline_status
from roop import terminal_dashboard as _terminal_dashboard
from roop import procmgr_runtime as _procmgr_runtime
from roop import runtime_state as _runtime_state
from roop.processing_request import (
    normalize_processing_request,
    normalize_source_index_mapping,
    normalize_swap_mode,
    resolve_selected_source_index,
    selection_log_line,
)
from roop.processing_selection import (
    apply_processing_selection,
    build_processing_selection,
    is_stale_version,
    selection_diagnostics,
    selection_invalidation_reasons,
    selection_signature,
)
from roop.target_selection import (normalize_target_selection,
                                   selection_diagnostic_for_mode)
from target_media_state import TargetMediaContextStore
from target_person_state import (
    normalize_parallel_ids,
    person_records,
    person_id_for_rank,
    rank_for_person_id,
    person_id_for_face_index,
    new_target_person_id,
    new_target_reference_face_id,
)
import project_checkpoint as _project_checkpoint
import stage_checkpoint as _stage_checkpoint
from roop import project_io as _project_io
import ui.globals as ui_globals
import api_access as _api_access
import safe_paths as _safe_paths
import intended_use as _intended_use

app = FastAPI()
# CORS is only ever needed by a LOCAL page on another port (the Vite dev
# server); the production UI is same-origin. `*` with credentials echoed any
# site's Origin back, which let a remote web page read responses from this
# API. The regex admits loopback names and Pinokio's *.localhost proxy only.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\]|[A-Za-z0-9.-]+\.localhost)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "Range", "range", "Accept-Ranges", "Content-Range", "Content-Length"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "Content-Type"],
)
# Cap multipart bodies before Starlette spools their file parts to temporary disk.
app.add_middleware(_api_access.UploadBodyLimitMiddleware)
# Outermost: a foreign Origin or host name is refused (403) before any handler
# runs. Covers every /api and /ws route, the telemetry WebSocket included. There
# is no token in any mode. See api_access.
app.add_middleware(_api_access.AccessControlMiddleware)


@app.exception_handler(_safe_paths.UploadRejected)
async def _upload_rejected(request, exc):
    """An upload the filesystem boundary refused (name, kind, content, size, count)."""
    return JSONResponse(status_code=400, content={"detail": exc.detail})

# Preview updates several process-wide globals while it performs detection and
# swapping. React can issue overlapping requests when a user scrubs frames or
# changes controls quickly, so keep those requests from interleaving and
# restoring one another's state out of order.
_preview_request_lock = threading.Lock()
_preview_consent_lock = threading.RLock()
_preview_consent_sessions = {}
# Target-face globals are retained for the legacy processing core, but they
# are only the active target context.  This lock makes the save/load transition
# atomic and is held for a final render so selecting another target cannot
# replace the faces that ProcessMgr is using halfway through a job.
_target_context_lock = threading.RLock()
_target_contexts = TargetMediaContextStore()
# Stage 14: the newest selection_version the client has written for each
# target media id.  A late-arriving request that carries an OLDER version (a
# preview built before the user changed the mapping/person) must not write its
# selection over the newer one.  Unversioned (legacy) writes are accepted.
_selection_versions = {}


def _selection_write_is_stale(payload, media_id):
    """True when `payload` carries a selection_version older than the newest
    version already applied to `media_id`.  Records the version otherwise."""
    if not media_id:
        return False
    selection = build_processing_selection(payload)
    incoming = selection.get("selection_version")
    if incoming is None:
        return False
    current = _selection_versions.get(str(media_id))
    if is_stale_version(incoming, current):
        print(f"[Selection] stale-write-skipped media={media_id} "
              f"incoming={incoming} current={current} "
              f"request={selection.get('request_id')}", flush=True)
        return True
    _selection_versions[str(media_id)] = int(incoming)
    return False


def _target_context_signature():
    """Short hash of the identity-bearing state a preview result depends on
    beyond the request itself: the active target's people/angles/mapping and
    the loaded source identities.  Part of every preview_signature so a result
    computed against a different target context is distinguishable."""
    try:
        body = {
            "media": getattr(state, "active_target_media_id", None),
            "people": list(getattr(roop_globals, "TARGET_FACE_PERSON_IDS", []) or []),
            "refs": list(getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", []) or []),
            "mapping": dict(getattr(state, "active_target_person_source_mapping", {}) or {}),
            "sources": [str(info.get("id") or "") for info in _get_source_faces_info()],
        }
    except Exception as _degrade_error:
        _swallowed("api.py:_target_context_signature", _degrade_error, "fallback continued")
        return None
    return selection_signature({}, context=body)


def _configuration_ready():
    """Whether core has published the Settings object used by API workers."""
    return getattr(roop_globals, "CFG", None) is not None


def _dfm_swap_models():
    """`dfm:<name>` for every DeepFaceLab model under models/dfm (Stage 3)."""
    try:
        from roop.processors.frame.dfm_swapper import discover
        from roop.utilities import resolve_relative_path
        return discover(resolve_relative_path('../models'))
    except Exception as exc:          # a listing must never break /api/options
        print(f"[api] DFM discovery failed: {type(exc).__name__}: {exc}")
        return []


def _render_active() -> bool:
    """Whether a render job owns the GPU right now (the one `processing` flag the
    other busy-guards in this module read)."""
    return bool(_progress.get("processing"))


def _render_active_response():
    """409 for a request that would run inference beside an active render."""
    return JSONResponse(status_code=409, content={
        "message": "A render is in progress - swap previews are paused so they do not "
                   "share the GPU with it. The live view shows the render's own frames.",
        "render_active": True,
    })


def _preview_busy_response(cached: bool = False):
    """503 Busy for a frame request that would decode while Stage 1/2 owns the GPU burst.

    Fast on purpose (no decode, no lock): the React frame requester (a786b33) reads `retry_after_ms`
    and `Retry-After` and waits, instead of queueing a seek behind detectors running flat out. A frame
    already in the encoded cache is served as usual (`cached=True` skips the refusal), so scrubbing back
    over frames already shown keeps working through a pre-pass."""
    if cached:
        return None
    stage = _stage_telemetry.busy_stage()
    if stage is None:
        return None
    return JSONResponse(status_code=503, headers={"Retry-After": "1", "Cache-Control": "no-store"},
                        content={"status": "busy", "busy": True, "stage": stage,
                                 "retry_after_ms": 1000,
                                 "message": "The pipeline is in its pre-pass (" + stage +
                                            "); uncached frames resume when it ends."})


def _configuration_initializing():
    """Consistent response for requests arriving during model/config bootstrap."""
    return JSONResponse(status_code=503, content={
        "status": "initializing",
        "ready": False,
        "message": "The backend is still initializing. Retry shortly.",
        "retry_after_ms": 500,
    })


def mapped_facesets(mapping, swap_mode=""):
    """Reorder the loaded source facesets into person order for a swap.

    `mapping[rank]` is the source faceset index chosen for target person `rank`,
    so the swap can address a source by person rank. Returns None when there is
    no mapping (the caller then uses INPUT_FACESETS as-is).

    Not every swap mode addresses sources by person. "All input faces" walks the
    detected faces and the source list in lockstep by POSITION — its whole
    contract is "one input face per detected face, in gallery order" — so a
    person-ordered list is meaningless to it and, worse, is only as long as the
    number of captured people: with three sources loaded and one person
    captured it silently swapped one face instead of three. That mode therefore
    opts out and keeps the gallery order. The modes that DO use the mapping are
    "Selected face" / "Selected people" (indexes by person rank) and the
    single-source modes (whose gallery index is translated by
    mapped_selected_index below).

    This returns a NEW list and never touches roop_globals.INPUT_FACESETS. An
    earlier version swapped the global out for the duration of the swap and
    restored it afterwards — but a swap holds that window for seconds (preview)
    to minutes (a run), and /api/source/* mutates the same global from another
    thread. An upload landing inside the window appended to the temporary list
    and was then thrown away by the restore, while its thumbnail (a separate
    list) survived: the gallery showed the new face but the backend no longer
    had it, so that person swapped with an empty faceset — i.e. stayed
    un-swapped — until the face was removed and re-added outside the window.
    """
    source_indices = normalize_source_index_mapping(
        mapping, len(roop_globals.INPUT_FACESETS), swap_mode)
    if source_indices is None:
        return None
    facesets = list(roop_globals.INPUT_FACESETS)
    mapped = []
    for src_idx in source_indices:
        if 0 <= src_idx < len(facesets):
            mapped.append(facesets[src_idx])
        else:
            mapped.append(FaceSet())
    return mapped


def mapped_selected_index(mapping, mapped, selected):
    """Translate the gallery-selected source index into the mapped list's space.

    `selected_input_face_index` counts positions in the input-faces gallery, but
    once a mapping is active the swap sees the person-ordered list instead — the
    two only agree when the mapping is the identity. The modes that use a single
    source for every face ("All faces", "First found", gender) index it with
    `selected_index`, so an untranslated gallery index either picks the wrong
    source or (with fewer persons than source faces) runs off the end, in which
    case the face is skipped and nothing is swapped at all. When the selected
    gallery source is mapped to nobody, the result is ``-1`` and the caller
    keeps the frame untouched rather than guessing source 0.
    """
    if mapped is None:
        return selected
    # Per-entry coercion, matching mapped_facesets: one unparseable entry must
    # not throw away the translation for every other face (a bare
    # `[int(x) for x in mapping]` would, and silently pin every mode to source 0).
    source_indices = normalize_source_index_mapping(
        mapping,
        len(roop_globals.INPUT_FACESETS) or (
            max([int(value) for value in (mapping or [])
                 if isinstance(value, (int, float)) and int(value) >= 0] + [-1])
            + 1),
        "")
    return resolve_selected_source_index(source_indices, selected)

API_TEMP = os.path.join(os.getcwd(), "temp", "api_uploads")
# The folders a request may name a file in (besides the output folder and
# the faceset library, which safe_paths reads live): uploads, and the drop
# folders Pinokio's own browser writes pasted/dropped files into.
for _root in (API_TEMP, os.path.join(os.getcwd(), "temp"),
              os.path.join(os.getcwd(), ".pinokio-temp"),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pinokio-temp"),
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".pinokio-temp")):
    _safe_paths.register_root(_root)
os.makedirs(API_TEMP, exist_ok=True)

# ── Multi-angle target bank gates ────────────────────────────────────────────
# All in scipy cosine distance (0..2). A same-person PROFILE is routinely 0.7-1.0
# from a frontal angle, so these have to stay loose or the bank ends up holding
# only near-frontal angles and the person stops being recognised the moment they
# turn. Wrong-person capture is prevented by the relative cross-person checks at
# the call sites, not by these absolute cutoffs.
_ANGLE_MANUAL_MAX = float(os.environ.get('ROOP_ANGLE_MANUAL_MAX', '0.90'))  # /target/add_angle
_ANGLE_ACCEPT     = float(os.environ.get('ROOP_ANGLE_ACCEPT', '0.60'))      # /target/auto_angles
_ANGLE_SEED_MAX   = float(os.environ.get('ROOP_ANGLE_SEED_MAX', '0.85'))    # /target/auto_angles

# ── Auto-angles intake, for the frames where the relative guards go silent ───
# The cross-person and runner-up checks in consider_frame are RELATIVE, which is
# why they can be strict without punishing a hard pose. But both need a second
# face to compare against: the runner-up check is literally `len(scored) > 1`,
# and the cross-person one needs ANOTHER captured person. On a frame holding one
# face — thousands of them in a long clip, and by definition every frame where
# the target has walked off — neither can run, and the only things left are two
# absolute distances against the target's own bank.
#
# A typical stranger (0.93-1.07 measured) fails those. What crosses them is a
# DEGRADED frame, where the embedding collapses toward the middle of the space
# and lands near everybody. Hence the two gates below, which cost nothing on a
# clean frame:
#
#   BLUR_FRAC / MIN_PX / MIN_QUALITY — refuse to bank a blurred or tiny crop at
#     all. Judged on image quality only (face_quality.image_quality), never on
#     pose, or the gate would reject the profiles this feature exists to collect.
#
#     Blur is gated RELATIVE to what this clip actually offers — a candidate
#     less than BLUR_FRAC of the median sharpness of the faces scanned so far.
#     An absolute cutoff cannot work at both ends: measured on face-like crops,
#     a clean face scores 0.96-1.00 on the sharpness axis and a mildly blurred
#     one 0.03, but the numbers move wholesale with grain, compression and
#     focus, so a fixed line either passes everything on a crisp clip or rejects
#     everything on a soft one. The composite score cannot carry this either —
#     a heavily blurred 200px face still totals 0.505, because size and detector
#     confidence prop up exactly the frame whose embedding is worthless. Hence a
#     dedicated blur gate, with MIN_QUALITY left as a weak backstop.
#   LONE_ACCEPT — on those unguarded frames, require the face to be closer to
#     the bank than the usual ACCEPT. Deliberately tightens the BANK distance
#     rather than the seed distance: a genuine profile arrives by chaining, so
#     it sits near an intermediate angle already banked and its bank distance is
#     small, while a marginal admission sits out near the limit. Tightening the
#     seed distance instead would have hit the profiles hardest.
#
# Pollution matters more than one bad thumbnail: every swap-time gate takes the
# MINIMUM over a person's angles, so one wrong angle makes a stranger's whole
# track measure ~0 to that person and inherit their source.
_ANGLE_MIN_QUALITY = float(os.environ.get('ROOP_ANGLE_MIN_QUALITY', '0.35'))
_ANGLE_MIN_PX      = float(os.environ.get('ROOP_ANGLE_MIN_PX', '64'))
# ROOP_ANGLE_BLUR_FRAC / ROOP_ANGLE_BLUR_WARMUP are owned by face_quality, which
# applies them; re-reading them here would be a second source of truth for the
# same gate. Only a per-request override is resolved below, and None means "use
# the module default".
_ANGLE_LONE_ACCEPT = float(os.environ.get('ROOP_ANGLE_LONE_ACCEPT', '0.55'))
# Banked angles this far from the seed are the ones nearest the drift limit, so
# they are listed for review. NOT a rejection — a true extreme profile lands
# here too; the point is that a polluted bank stops being invisible.
_ANGLE_REVIEW      = float(os.environ.get('ROOP_ANGLE_REVIEW', '0.70'))

# ── Shared server-side state (mirrors the Gradio module globals) ──────────────
list_files_process: list = []          # list[ProcessEntry] – the target media queue

fm_selected_index = -1


def _ensure_target_media_id(entry) -> str:
    """Attach an opaque id to legacy/current ProcessEntry-like objects."""
    return _target_contexts.ensure_media_id(entry)


def _target_index_for_ref(payload=None, *, index=None, media_id=None):
    """Resolve a target by stable id first, with an index compatibility fallback."""
    payload = payload if isinstance(payload, dict) else {}
    requested_id = media_id or payload.get("target_media_id") or payload.get("media_id")
    if requested_id:
        requested_id = str(requested_id)
        for target_index, entry in enumerate(list_files_process):
            if _ensure_target_media_id(entry) == requested_id:
                return target_index, requested_id
        return None, requested_id
    raw_index = index if index is not None else payload.get("index")
    if raw_index is None:
        raw_index = state.selected_target_index
    try:
        target_index = int(raw_index)
    except (TypeError, ValueError):
        return None, None
    if target_index < 0 or target_index >= len(list_files_process):
        return None, None
    return target_index, _ensure_target_media_id(list_files_process[target_index])


def _save_active_target_context_locked():
    with _target_context_lock:
        media_id = getattr(state, "active_target_media_id", None)
        if not media_id:
            return
        person_ids, reference_ids, stable_mapping = _normalize_target_identity_locked()
        _target_contexts.save(
            media_id,
            target_faces=roop_globals.TARGET_FACES,
            target_face_group=roop_globals.TARGET_FACE_GROUP,
            target_face_names=getattr(roop_globals, "TARGET_FACE_NAMES", {}) or {},
            target_thumbs=ui_globals.ui_target_thumbs,
            selected_target_face_index=getattr(state, "selected_target_face_index", 0),
            source_mapping=getattr(state, "active_target_source_mapping", {}) or {},
            target_person_ids=person_ids,
            target_reference_face_ids=reference_ids,
            selected_target_person_id=getattr(state, "selected_target_person_id", None),
            selected_reference_face_id=getattr(state, "selected_reference_face_id", None),
            target_person_source_mapping=stable_mapping,
            target_person_names=getattr(state, "active_target_person_names", {}) or {},
            selected_source_id=getattr(state, "active_target_selected_source_id", None),
        )


def _clear_active_target_globals_locked():
    roop_globals.TARGET_FACES.clear()
    roop_globals.TARGET_FACE_GROUP.clear()
    getattr(roop_globals, "TARGET_FACE_PERSON_IDS", []).clear()
    getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", []).clear()
    if getattr(roop_globals, "TARGET_FACE_NAMES", None) is None:
        roop_globals.TARGET_FACE_NAMES = {}
    else:
        roop_globals.TARGET_FACE_NAMES.clear()
    ui_globals.ui_target_thumbs.clear()
    state.active_target_source_mapping = {}
    state.active_target_person_source_mapping = {}
    state.active_target_selected_source_id = None
    state.active_target_person_names = {}
    state.selected_target_person_id = None
    state.selected_reference_face_id = None


def _load_target_context_locked(media_id: str):
    context = _target_contexts.load(media_id)
    _clear_active_target_globals_locked()
    roop_globals.TARGET_FACES.extend(context.target_faces)
    roop_globals.TARGET_FACE_GROUP.extend(context.target_face_group)
    person_ids, reference_ids = normalize_parallel_ids(
        context.target_person_ids,
        context.target_reference_face_ids,
        len(context.target_faces),
        context.target_face_group,
    )
    roop_globals.TARGET_FACE_PERSON_IDS.extend(person_ids)
    roop_globals.TARGET_REFERENCE_FACE_IDS.extend(reference_ids)
    roop_globals.TARGET_FACE_NAMES.update(context.target_face_names)
    ui_globals.ui_target_thumbs.extend(context.target_thumbs)
    state.active_target_media_id = str(media_id)
    state.selected_target_face_index = min(
        max(0, int(context.selected_target_face_index or 0)),
        max(0, len(roop_globals.TARGET_FACES) - 1),
    )
    state.active_target_source_mapping = (
        dict(context.source_mapping) if isinstance(context.source_mapping, dict)
        else list(context.source_mapping or []))
    state.active_target_person_source_mapping = dict(
        context.target_person_source_mapping or {})
    state.active_target_selected_source_id = context.selected_source_id
    if state.active_target_selected_source_id:
        source_id = str(state.active_target_selected_source_id)
        for index, info in enumerate(_get_source_faces_info()):
            if str(info.get("id") or "") == source_id:
                state.selected_input_face_index = index
                break
    state.active_target_person_names = dict(context.target_person_names or {})
    state.selected_target_person_id = context.selected_target_person_id
    state.selected_reference_face_id = context.selected_reference_face_id
    _normalize_target_identity_locked()


def _normalize_target_identity_locked():
    """Synchronize stable target-person identity with active legacy arrays.

    This is the only compatibility bridge.  It is intentionally loss-averse:
    an old rank/index mapping is converted when the current source identity is
    known; otherwise it is left only in the legacy mirror and the canonical
    stable mapping omits that ambiguous entry instead of selecting source 0.
    """
    people, references = normalize_parallel_ids(
        getattr(roop_globals, "TARGET_FACE_PERSON_IDS", []),
        getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", []),
        len(roop_globals.TARGET_FACES),
        getattr(roop_globals, "TARGET_FACE_GROUP", []),
    )
    roop_globals.TARGET_FACE_PERSON_IDS[:] = people
    roop_globals.TARGET_REFERENCE_FACE_IDS[:] = references
    records = person_records(
        people, references,
        getattr(roop_globals, "TARGET_FACE_NAMES", {}) or {},
        getattr(state, "active_target_person_source_mapping", {}) or {},
    )
    person_ids = [record["target_person_id"] for record in records]

    stable = {}
    existing = getattr(state, "active_target_person_source_mapping", {})
    if isinstance(existing, dict):
        for person_id, source_id in existing.items():
            if person_id in person_ids and source_id not in (None, ""):
                stable[person_id] = source_id

    # Migrate old rank-keyed dicts/lists once.  Numeric source entries are only
    # promoted to a source identity when the source gallery exposes that id.
    legacy = getattr(state, "active_target_source_mapping", {})
    source_infos = _get_source_faces_info()
    source_ids = [str(info.get("id") or "") for info in source_infos]

    def source_identity(value):
        if value in (None, "", -1, "-1"):
            return None
        if isinstance(value, str) and not value.strip().lstrip("-").isdigit():
            return value
        try:
            index = int(value)
        except (TypeError, ValueError):
            return None
        return source_ids[index] if 0 <= index < len(source_ids) else None

    pairs = legacy.items() if isinstance(legacy, dict) else enumerate(legacy or [])
    for raw_rank, raw_source in pairs:
        try:
            rank = int(raw_rank)
        except (TypeError, ValueError):
            continue
        target_person_id = person_id_for_rank(records, rank)
        source_id = source_identity(raw_source)
        if target_person_id and source_id is not None and target_person_id not in stable:
            stable[target_person_id] = source_id

    state.active_target_person_source_mapping = stable
    selected_face = getattr(state, "selected_target_face_index", 0)
    selected_person = getattr(state, "selected_target_person_id", None)
    if selected_person not in person_ids:
        selected_person = person_id_for_face_index(people, selected_face)
    state.selected_target_person_id = selected_person
    selected_ref = getattr(state, "selected_reference_face_id", None)
    if selected_ref not in references:
        try:
            selected_ref = references[int(selected_face)]
        except (TypeError, ValueError, IndexError):
            selected_ref = references[0] if references else None
    state.selected_reference_face_id = selected_ref
    return people, references, stable


def _activate_target_media(*, index=None, media_id=None, refresh=True):
    """Make exactly one target context active and return ``(index, id)``.

    A missing id/index or a failed media refresh leaves the old active context
    untouched.  That property is important for failed target loads: a failed
    B selection must never leave A's identity arrays paired with B's media.
    """
    with _target_context_lock:
        target_index, resolved_id = _target_index_for_ref(
            index=index, media_id=media_id)
        if target_index is None or resolved_id is None:
            raise ValueError("target media is no longer loaded")
        if refresh:
            _refresh_target_frames(target_index)
        current_id = getattr(state, "active_target_media_id", None)
        if current_id != resolved_id:
            _save_active_target_context_locked()
            _load_target_context_locked(resolved_id)
        else:
            state.active_target_media_id = resolved_id
        state.selected_target_index = target_index
        return target_index, resolved_id


def _ensure_active_target_context():
    """Synchronize globals with the selected queue entry for legacy callers."""
    if not list_files_process:
        with _target_context_lock:
            _save_active_target_context_locked()
            _clear_active_target_globals_locked()
            state.active_target_media_id = None
            state.selected_target_face_index = 0
        return None, None
    # Already active: nothing to switch, so do not wait for the lock. A render
    # holds it for the whole job, and /api/state used to block until it ended.
    index = state.selected_target_index
    if isinstance(index, int) and 0 <= index < len(list_files_process):
        media_id = getattr(list_files_process[index], "media_id", None)
        if media_id and media_id == getattr(state, "active_target_media_id", None):
            return index, media_id
    return _activate_target_media(index=state.selected_target_index, refresh=False)


def _target_context_payload():
    _normalize_target_identity_locked()
    records = _target_person_records()
    stable_mapping = getattr(state, "active_target_person_source_mapping", {}) or {}
    scene_cuts = []
    try:
        from roop.face_bank import get_face_bank
        bank = get_face_bank()
        active_path = None
        if list_files_process and 0 <= getattr(state, "selected_target_index", 0) < len(list_files_process):
            active_path = list_files_process[state.selected_target_index].filename
        bank_path = getattr(bank, "last_video_path", None)
        if bank_path and (not active_path or os.path.abspath(str(bank_path)) == os.path.abspath(str(active_path))):
            scene_cuts = sorted(int(frame) for frame in getattr(bank, "scene_cuts", set()) or set())
    except Exception as exc:
        _swallowed("api.py:target_context_scene_cuts", exc, "omitted scene_cuts")
    return {
        "target_media_id": getattr(state, "active_target_media_id", None),
        "selected_target_face_index": getattr(state, "selected_target_face_index", 0),
        # Stable contract.  `legacy_face_mapping` is a derived compatibility
        # view for older UI builds; it is never used as durable identity.
        "face_mapping": dict(stable_mapping),
        "target_person_source_mapping": dict(stable_mapping),
        "target_selected_source_id": (
            getattr(state, "active_target_selected_source_id", None)),
        "legacy_face_mapping": _target_legacy_mapping_array(),
        "target_faces": [_rgb_to_dataurl(t) for t in ui_globals.ui_target_thumbs],
        "target_groups": _target_groups_ranked(),
        "target_faces_info": _target_faces_info(),
        "target_names": _target_names_ranked(),
        "target_person_ids": list(getattr(roop_globals, "TARGET_FACE_PERSON_IDS", [])),
        "target_reference_face_ids": list(getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", [])),
        "target_persons": records,
        "selected_target_person_id": getattr(state, "selected_target_person_id", None),
        "selected_reference_face_id": getattr(state, "selected_reference_face_id", None),
        "scene_cuts": scene_cuts,
    }

# Live progress, polled by the React UI
_progress = {"processing": False, "paused": False, "pause_requested": False,
             "stop_requested": False,
             "progress": 0.0, "desc": "", "error": ""}
_resume_context = {"base": 0.0, "total": 0}
_active_project_id = ""
_last_output = {"path": "", "kind": ""}
_project_autosave = None

# Per-run accumulator, reset at the start of every swap and read back when the
# run is recorded into history. Wall time + the highest "done / total" frame
# count seen in the status line let the Run History view show how long a run
# took and its average throughput — data that used to evaporate the instant the
# job finished. Populated centrally in get_progress() so it captures every stage
# without touching the pipeline. `start == 0` means no run has begun this session.
import re as _re
_FRAME_RE = _re.compile(r"(\d[\d,]*)\s*/\s*(\d[\d,]*)")
_run_stats = {"start": 0.0, "frames_done": 0, "frames_total": 0, "duration_s": 0.0}

# Rolling terminal-style log tail surfaced to the preview box while a job runs.
# Capture is centralized in get_progress() (see below) so it mirrors _progress["desc"]
# regardless of which stage produced it (swap / upscale / interpolate / combine).
from collections import deque as _deque
_log_lines = _deque(maxlen=250)
_log_state = {"last": "", "last_ts": 0.0, "seq": 0, "last_err": "", "status": "",
              "parts_seen": 0, "counter_shapes": set()}


# A status line the UI pins and rewrites in place rather than scrolling. Matches
# "12 / 300", "45%", "20.3 fps" — anything whose whole content is a counter that
# changes every poll. Keeping these OUT of the log is what makes the history
# readable: one run used to bury its stage changes under thousands of near
# identical frame lines, which is the same information the progress bar already
# shows, once per frame instead of once.
_COUNTER_RE = _re.compile(r"\d[\d,]*\s*/\s*\d[\d,]*|\bfps\b|\d+\s*%", _re.I)

# The same line with every number blanked. Two counter updates from the SAME
# stage share a shape; a different stage does not. That distinction is what
# keeps the history honest: dropping counter lines outright also dropped the
# only evidence a stage ever ran, because "Processing frame N / M" is the ONLY
# thing the swap stage ever says — a video run's history went straight from
# "Analyzing faces" to "Combining", with the swap itself invisible.
#
# Parenthesised numbers are stripped BEFORE blanking because the rate suffix is
# not always there: tqdm reports "(20.3 FPS)" only once it has a rate, and drops
# it again on a stall. Without this, that suffix appearing and disappearing
# reads as the stage starting over and over, and the spam comes straight back.
_COUNTER_SHAPE_RE = _re.compile(r"\d[\d,.]*")
_COUNTER_PAREN_RE = _re.compile(r"\s*\([^)]*\d[^)]*\)")


def is_counter_line(msg):
    """True for a live counter (frames done / fps / percent) — pinned, not logged."""
    return bool(msg) and bool(_COUNTER_RE.search(msg))


def counter_shape(msg):
    """Identity of a counter line independent of its numbers."""
    return _COUNTER_SHAPE_RE.sub('#', _COUNTER_PAREN_RE.sub('', msg or ''))


def _push_log(msg, force=False, part=None):
    """Append a line to the rolling terminal feed, de-duped.

    A counter line (frames done / fps / percent) is kept ONCE — the first time
    its shape appears, which is the moment that stage started — and every later
    update of the same shape is dropped, because it is the pinned status line's
    job to show those. So the history reads as one line per thing that happened:
    stages beginning, parts finalized, warnings, errors, done. `force=True`
    keeps a line whatever it looks like.
    """
    import time as _time
    if not msg:
        return
    msg = str(msg).strip()
    if not msg or msg == _log_state["last"]:
        return
    if not force and is_counter_line(msg):
        # Kept once per shape per PHASE. The phase ends when something real is
        # logged (a stage message, a finalized part, an error), which is also
        # what separates one file from the next in a batch — so file 2's swap
        # announces itself again rather than being mistaken for file 1's.
        shape = counter_shape(msg)
        if shape in _log_state["counter_shapes"]:
            return
        _log_state["counter_shapes"].add(shape)
    else:
        _log_state["counter_shapes"] = set()
    _log_state["last"] = msg
    _log_state["last_ts"] = _time.time()
    _log_state["seq"] += 1
    # Tag the line with the output part that was open when it arrived, so the
    # console can group its history by part (the [1✓][2✓][3•] tabs). An explicit
    # `part` is for lines ABOUT a part, which are emitted just after it closed.
    if part is None:
        try:
            part = segment_writer.current_part_index()
        except Exception as _degrade_error:
            _swallowed("api.py:295", _degrade_error, "fallback continued")
            part = 0
    category, level = _runtime_state.classify_log(msg)
    _log_lines.append({"t": _time.strftime("%H:%M:%S"), "msg": msg,
                       "seq": _log_state["seq"], "part": part,
                       "category": category, "level": level,
                       "event": "terminal_line"})
# Set by /api/stop, reset at the start of each run — lets the post-swap upscale
# pass know the run was aborted (so it doesn't start a long upscale on a
# deliberately-stopped output).
_stop_requested = {"flag": False}
_run_control_lock = threading.Lock()
_PROJECT_ID_KEY = "_project_id"


def _client_fields(payload):
    """A request body without "_" keys: those carry server decisions (project, consent operation, auto-tune)."""
    return {key: value for key, value in (payload or {}).items() if not str(key).startswith("_")}


def _checkpoint_payload(payload):
    """Remove dispatch-only fields before binding settings to a project."""
    from roop import render_policy
    cleaned = {key: value for key, value in (payload or {}).items()
               if not str(key).startswith("_") and key not in ("target_index", "consent_attested")}
    # cfg= as `_apply_enhancer_settings` does: a payload without the keys renders at
    # the config.yaml values, so the checkpoint must record those, not the hard-coded ones.
    defaults = render_policy.ultramax_realism_settings(cleaned, cfg=roop_globals.CFG)
    for k, v in defaults.items():
        if k not in cleaned or cleaned[k] is None:
            cleaned[k] = v
    return cleaned


def _project_sources():
    sources = []
    for index, faceset in enumerate(roop_globals.INPUT_FACESETS):
        path = getattr(faceset, "_source_path", "") or ""
        if not path and index == 0:
            path = getattr(roop_globals, "source_path", "") or ""
        if not path:
            raise ValueError(
                f"source faceset {index + 1} has no reloadable file; save it to the faceset library first")
        identity = _project_checkpoint.file_identity(path, defer_hash=True)
        # Record the bytes this faceset was loaded from: if the file was replaced since,
        # finalize_inputs then refuses the render instead of approving a face nobody rendered.
        loaded_sha256 = getattr(faceset, "_source_sha256", None)
        if loaded_sha256:
            identity["sha256"] = loaded_sha256
            identity.pop("sha256_pending", None)
        # The person->source mapping is keyed by this id.  Restoring a
        # multi-face image without it re-created ids as the bare path, so the
        # saved mapping matched nothing and every person silently skipped.
        identity["source_id"] = str(getattr(faceset, "_source_id", "") or "")
        sources.append(identity)
    return sources


def _consent_source_key(source_id):
    """Hash source IDs before storing them in a consent record; IDs may contain local paths."""
    return hashlib.sha256(str(source_id).encode("utf-8")).hexdigest()[:32]


def _project_consent_scopes(record):
    """Resolve exact selected person/source pairs and finalized content digests from a checkpoint."""
    from roop import consent_record

    inputs = record.get("inputs") or {}
    target = inputs.get("target") or {}
    target_id = str(target.get("target_media_id") or "")
    target_digest = target.get("sha256")
    context = inputs.get("target_context") or {}
    payload = (record.get("settings") or {}).get("payload") or {}
    selection = payload.get("processing_selection")
    selection = selection if isinstance(selection, Mapping) else {}
    selected_state = selection.get("selection_state")
    selected_state = selected_state if isinstance(selected_state, Mapping) else {}
    mapping = (selection.get("target_person_source_mapping")
               or context.get("target_person_source_mapping") or {})
    if not isinstance(mapping, Mapping):
        return [], "project source mapping is malformed"
    mapping = {str(person): str(source) for person, source in mapping.items()
               if person not in (None, "") and source not in (None, "", "-1")}
    people = selection.get("target_person_ids") or selected_state.get("person_ids") or []
    selected = selection.get("target_person_id") or selected_state.get("person_id")
    if selected:
        people = [selected]
    elif not people:
        people = list(mapping)
    people = list(dict.fromkeys(str(person) for person in people if person))
    if len(people) == 1 and not mapping.get(people[0]) and selection.get("source_identity_id"):
        mapping[people[0]] = str(selection["source_identity_id"])

    source_records = {str(item.get("source_id") or ""): item
                      for item in inputs.get("sources") or [] if item.get("source_id")}
    if not target_id or not people or not isinstance(target_digest, str):
        return [], "project target identity or finalized digest is missing"
    scopes = []
    for person in people:
        source_id = mapping.get(person)
        source = source_records.get(source_id or "")
        if not source_id or not source:
            return [], f"target person {person} has no approved source mapping"
        source_digest = source.get("sha256")
        source_key = _consent_source_key(source_id)
        source_mapping = {person: source_key}
        try:
            digest = consent_record.input_set_sha256(
                target_sha256=target_digest,
                source_sha256_by_id={source_key: source_digest})
            # Reuse the record validator so identifiers and scope cannot drift at the API edge.
            consent_record.create_record(
                project_id=str(record.get("id") or ""), subject_id=person,
                target_ids=[target_id], source_mapping=source_mapping,
                input_sha256=digest, operations=["render"],
                terms_version=_intended_use.terms_version(),
                granted_at=datetime.now(timezone.utc).isoformat(),
                expires_at=(datetime.now(timezone.utc) + timedelta(days=30)).isoformat())
        except (TypeError, ValueError) as exc:
            return [], f"consent scope is incomplete: {exc}"
        scopes.append({"subject_id": person, "target_id": target_id,
                       "source_mapping": source_mapping, "input_sha256": digest})
    return scopes, ""


def _authorize_project_consent(project_id, payload, operation="render"):
    """Persist explicit per-job self-attestation or validate an existing immutable scope."""
    from roop import consent_record

    with _project_checkpoint._RECORD_LOCK:
        try:
            record = _project_checkpoint.load(project_id)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return False, f"project consent record is unavailable: {exc}"
        scopes, reason = _project_consent_scopes(record)
        if reason or not scopes:
            return False, reason or "project has no mapped target people"
        now = datetime.now(timezone.utc).isoformat()
        records = [item for item in (record.get("consent_records") or []) if isinstance(item, dict)]
        if payload.get("consent_attested") is True:
            for scope in scopes:
                already_granted = any(consent_record.check_job_start(
                    candidate, project_id=str(project_id), target_id=scope["target_id"],
                    subject_id=scope["subject_id"], source_mapping=scope["source_mapping"],
                    operation=operation, terms_version=_intended_use.terms_version(),
                    input_sha256=scope["input_sha256"], now=now)[0]
                    for candidate in records)
                if not already_granted:
                    operations = ["export"] if operation == "export" else ["render", "resume"]
                    records.append(consent_record.create_record(
                        project_id=str(project_id), subject_id=scope["subject_id"],
                        target_ids=[scope["target_id"]], source_mapping=scope["source_mapping"],
                        input_sha256=scope["input_sha256"], operations=operations,
                        terms_version=_intended_use.terms_version(), granted_at=now,
                        expires_at=(datetime.now(timezone.utc) + timedelta(days=30)).isoformat()))
            record["consent_records"] = records
            _project_checkpoint.save(record)
        for scope in scopes:
            allowed, why = False, "no consent record"
            for candidate in reversed(records):
                if candidate.get("subject_id") != scope["subject_id"]:
                    continue
                allowed, why = consent_record.check_job_start(
                    candidate, project_id=str(project_id), target_id=scope["target_id"],
                    subject_id=scope["subject_id"], source_mapping=scope["source_mapping"],
                    operation=operation, terms_version=_intended_use.terms_version(),
                    input_sha256=scope["input_sha256"], now=now)
                if allowed:
                    break
            if not allowed:
                return False, f"target person {scope['subject_id']}: {why}"
        return True, "ok"


def _replay_consent(project_id, payload):
    """May auto-tune replay that project's render? Only on the same bytes, under its own unrevoked permission."""
    try:
        inputs = _project_checkpoint.load(project_id)["inputs"]
        target = list_files_process[int(payload["target_index"])].filename
        now = [(s.get("source_id"), s.get("sha256") or _project_checkpoint.file_sha256(s["path"]))
               for s in _project_sources()]
        same = (_project_checkpoint.file_sha256(target) == inputs["target"]["sha256"]
                and now == [(s.get("source_id"), s.get("sha256")) for s in inputs["sources"]])
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        return False, f"the last render's record is unavailable: {exc}"
    if not same:
        return False, "the video or the faces changed since the last render; render once more"
    return _authorize_project_consent(project_id, {}, "render")


def _preview_request_binding(processing_request):
    """Return the exact target-person/source mapping used by a swapped preview."""
    target_id = str(processing_request.get("target_media_id") or "")
    all_people = list(processing_request.get("target_person_ids") or [])
    selection = processing_request.get("selection_state") or {}
    mode = processing_request.get("swap_mode")
    if mode == "selected":
        people = [selection.get("person_id")] if selection.get("person_id") else []
    elif mode == "selected_multi":
        people = list(selection.get("person_ids") or [])
    else:
        people = all_people
    people = list(dict.fromkeys(str(person) for person in people if person))
    explicit = processing_request.get("target_person_source_mapping") or {}
    resolved = processing_request.get("source_mapping_ids") or []
    mapping = {}
    for person in people:
        source_id = explicit.get(person) if isinstance(explicit, Mapping) else None
        if not source_id and person in all_people:
            rank = all_people.index(person)
            if rank < len(resolved):
                source_id = resolved[rank]
        if not source_id and len(people) == 1:
            source_id = (processing_request.get("processing_selection") or {}).get("source_identity_id")
        if not source_id:
            return None, "every previewed target person needs an exact source mapping"
        mapping[person] = str(source_id)
    if not target_id or not mapping:
        return None, "preview target or person selection is unavailable"
    return {"target_id": target_id, "mapping": mapping}, ""


def _create_preview_consent_session(processing_request, target_path):
    """Create a short-lived, revocable in-memory grant for one exact preview scope."""
    from roop import consent_record

    binding, reason = _preview_request_binding(processing_request)
    if reason:
        return None, reason
    source_files = {item["source_id"]: item for item in _project_sources()
                    if item.get("source_id")}
    target = _project_checkpoint.file_identity(target_path)
    token = secrets.token_hex(32)
    project_id = "preview-" + token[:48]
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    expires = (now_dt + timedelta(minutes=30)).isoformat()
    scopes = []
    file_stats = {}
    file_digests = {}
    target_stat = os.stat(target_path)
    if (int(target_stat.st_size), int(target_stat.st_mtime_ns)) != (
            int(target["size"]), int(target["mtime_ns"])):
        return None, "preview target changed while it was being authorized"
    file_stats[target_path] = (int(target_stat.st_size), int(target_stat.st_mtime_ns))
    file_digests[target_path] = target["sha256"]
    for person, source_id in binding["mapping"].items():
        source = source_files.get(source_id)
        if not source:
            return None, "mapped preview source is unavailable"
        source_path = str(source.get("path") or "")
        identity = _project_checkpoint.file_identity(source_path)
        if source.get("sha256") and source["sha256"] != identity["sha256"]:
            return None, "mapped preview source changed on disk since it was loaded"
        source_key = _consent_source_key(source_id)
        digest = consent_record.input_set_sha256(
            target_sha256=target["sha256"],
            source_sha256_by_id={source_key: identity["sha256"]})
        record = consent_record.create_record(
            project_id=project_id, subject_id=person,
            target_ids=[binding["target_id"]],
            source_mapping={person: source_key}, input_sha256=digest,
            operations=["preview"], terms_version=_intended_use.terms_version(),
            granted_at=now, expires_at=expires)
        stat = os.stat(source_path)
        if (int(stat.st_size), int(stat.st_mtime_ns)) != (
                int(identity["size"]), int(identity["mtime_ns"])):
            return None, "preview source changed while it was being authorized"
        file_stats[source_path] = (int(stat.st_size), int(stat.st_mtime_ns))
        file_digests[source_path] = identity["sha256"]
        scopes.append({"record": record, "subject_id": person,
                       "target_id": binding["target_id"],
                       "source_mapping": {person: source_key},
                       "input_sha256": digest})
    session = {"project_id": project_id, "binding": binding, "scopes": scopes,
               "file_stats": file_stats, "file_digests": file_digests,
               "preview_output_digests": [], "expires_at": expires, "revoked_at": None}
    with _preview_consent_lock:
        current = datetime.now(timezone.utc)
        for key, saved in list(_preview_consent_sessions.items()):
            try:
                expired = current >= datetime.fromisoformat(saved["expires_at"])
            except (KeyError, TypeError, ValueError):
                expired = True
            if expired or saved.get("revoked_at"):
                _preview_consent_sessions.pop(key, None)
        if len(_preview_consent_sessions) >= 128:
            return None, "too many active preview authorizations; revoke an old one and retry"
        _preview_consent_sessions[token] = session
    return {"preview_consent_id": token, "expires_at": expires}, ""


def _check_preview_consent(token, processing_request=None, *, preview_image=None,
                           verify_inputs=True):
    from roop import consent_record

    if not isinstance(token, str) or len(token) != 64:
        return False, "preview authorization is required"
    now = datetime.now(timezone.utc).isoformat()
    with _preview_consent_lock:
        session = _preview_consent_sessions.get(token)
        if not isinstance(session, dict) or session.get("revoked_at"):
            return False, "preview authorization is unavailable or revoked"
        if processing_request is not None:
            binding, reason = _preview_request_binding(processing_request)
            if reason or binding != session.get("binding"):
                return False, reason or "preview target or source mapping changed"
        if verify_inputs:
            for path, expected in session.get("file_stats", {}).items():
                try:
                    before = os.stat(path)
                    digest = _project_checkpoint.file_sha256(path)
                    after = os.stat(path)
                except OSError:
                    return False, "preview input is no longer available"
                if ((int(before.st_size), int(before.st_mtime_ns)) != tuple(expected)
                        or (int(after.st_size), int(after.st_mtime_ns)) != tuple(expected)
                        or digest != session.get("file_digests", {}).get(path)):
                    return False, "preview input changed after authorization"
        if preview_image is not None:
            if not isinstance(preview_image, str):
                return False, "preview output is not authorized"
            image_digest = hashlib.sha256(preview_image.encode("utf-8")).hexdigest()
            if image_digest not in session.get("preview_output_digests", []):
                return False, "preview output was not produced under this authorization"
        for scope in session.get("scopes", []):
            allowed, reason = consent_record.check_job_start(
                scope["record"], project_id=session["project_id"],
                target_id=scope["target_id"], subject_id=scope["subject_id"],
                source_mapping=scope["source_mapping"], operation="preview",
                terms_version=_intended_use.terms_version(),
                input_sha256=scope["input_sha256"], now=now)
            if not allowed:
                return False, reason
    return True, "ok"


def _preview_consent_error(token, processing_request):
    allowed, reason = _check_preview_consent(token, processing_request)
    return None if allowed else JSONResponse(status_code=403, content={
        "message": reason, "consent_required": True})


def _remember_preview_output(token, image):
    if not isinstance(token, str) or len(token) != 64 or not isinstance(image, str):
        return False
    digest = hashlib.sha256(image.encode("utf-8")).hexdigest()
    with _preview_consent_lock:
        session = _preview_consent_sessions.get(token)
        if not isinstance(session, dict) or session.get("revoked_at"):
            return False
        outputs = session.setdefault("preview_output_digests", [])
        if digest not in outputs:
            outputs.append(digest)
        del outputs[:-32]
    return True


def _stop_live_camera():
    """The live camera has no project record, so any withdrawn permission stops it."""
    from roop import virtualcam
    if virtualcam.cam_active:
        virtualcam.stop_virtual_cam()


def _revoke_preview_consent(token):
    from roop import consent_record

    if not isinstance(token, str) or len(token) != 64:
        return False
    with _preview_consent_lock:
        session = _preview_consent_sessions.get(token)
        if not isinstance(session, dict):
            return False
        at = datetime.now(timezone.utc).isoformat()
        session["revoked_at"] = at
        for scope in session.get("scopes", []):
            scope["record"] = consent_record.revoke(scope["record"], at)
        return True


def _revoke_preview_consents_for_project_records(project_records):
    """Revoke active preview grants with the exact scope of a revoked project grant."""
    records = [record for record in project_records if isinstance(record, dict)]
    if not records:
        return 0

    def matches(scope, record):
        return (scope.get("subject_id") == record.get("subject_id")
                and scope.get("target_id") in (record.get("target_ids") or [])
                and scope.get("source_mapping") == record.get("source_mapping")
                and scope.get("input_sha256") == record.get("input_sha256"))

    revoked = 0
    with _preview_consent_lock:
        for token, session in list(_preview_consent_sessions.items()):
            if (isinstance(session, dict)
                    and any(matches(scope, record)
                            for scope in session.get("scopes", [])
                            if isinstance(scope, dict)
                            for record in records)):
                if _revoke_preview_consent(token):
                    revoked += 1
    return revoked


def _project_target_faces():
    """Serialize the detector facts needed to restore target-face selection."""
    fields = ("bbox", "kps", "embedding", "embedding_space_id", "landmark_2d_106",
              "landmark_3d_68", "gender", "age")
    result = []
    thumbnails = list(getattr(ui_globals, "ui_target_thumbs", []) or [])
    groups = list(getattr(roop_globals, "TARGET_FACE_GROUP", []) or [])
    person_ids, reference_ids, _mapping = _normalize_target_identity_locked()
    for index, face in enumerate(roop_globals.TARGET_FACES):
        data = {}
        for key in fields:
            value = face.get(key) if isinstance(face, dict) else getattr(face, key, None)
            if value is not None:
                data[key] = value
        item = {
            "data": data,
            "group": groups[index] if index < len(groups) else index,
            "target_person_id": person_ids[index] if index < len(person_ids) else None,
            "target_reference_face_id": (
                reference_ids[index] if index < len(reference_ids) else None),
        }
        if index < len(thumbnails):
            item["thumbnail"] = _rgb_to_dataurl(thumbnails[index])
        result.append(item)
    return result


def _project_face_bank(target_path):
    """Return JSON-safe Face Bank summaries associated with the target clip."""
    try:
        from roop.face_bank import get_face_bank
        bank = get_face_bank()
        if os.path.abspath(str(getattr(bank, "last_video_path", "") or "")) != os.path.abspath(str(target_path)):
            return {"clusters": [], "scene_cuts": []}
        clusters = []
        for item in list(getattr(bank, "characters", []) or []):
            clusters.append({key: item.get(key) for key in (
                "person_id", "display_rank", "name", "cluster_size", "best_frame",
                "off_axis", "det_score", "mean_embedding", "angles_count")
                if key in item})
        return {"clusters": clusters, "scene_cuts": sorted(int(frame) for frame in getattr(bank, "scene_cuts", set()) or set())}
    except Exception as exc:
        _swallowed("api.py:project_face_bank", exc, "face-bank metadata omitted")
        return {"clusters": [], "scene_cuts": []}


def _clear_output_folder(has_checkpoint=False):
    """Apply "Clear output folder before each run". Returns True when it cleared.

    Queued renders share an output directory across jobs and restarts. Preserve
    earlier deliverables and any committed segments needed to resume a project.
    """
    if not roop_globals.CFG.clear_output:
        return False
    spec = getattr(roop_globals, "_segment_spec", None)
    if spec is not None:
        print(f"[Segments] keeping the output folder: segment {spec.index}/{spec.count} of a "
              f"split render (clear_output is skipped)", flush=True)
        return False
    if has_checkpoint or getattr(roop_globals, "_dashboard_job", None) is not None:
        return False
    out = roop_globals.output_path
    keep = _segment_output.SEGMENTS_DIRNAME
    if os.path.isdir(os.path.join(out, keep)):
        # Finished slices of a split render live here until their join exists; an ordinary job queued
        # between two slices must not take them with it.
        for name in os.listdir(out):
            if name != keep:
                path = os.path.join(out, name)
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        return True
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    return True


def _create_processing_project(payload, job_id=None):
    target_index = payload.get("target_index", state.selected_target_index)
    try:
        target_index = int(target_index)
    except (TypeError, ValueError):
        target_index = state.selected_target_index
    if not (0 <= target_index < len(list_files_process)):
        raise ValueError("target is no longer loaded")
    entry = list_files_process[target_index]
    face_bank = _project_face_bank(entry.filename)
    # Batch jobs can carry a cast assignment made after the Studio context was saved.
    target_mapping = payload.get("target_person_source_mapping")
    if not isinstance(target_mapping, dict):
        target_mapping = getattr(state, "active_target_person_source_mapping", {}) or {}
    # Digests are deferred: this runs on the /api/swap request thread, and SHA-256 of a long target is
    # seconds of disk reads against a 200 ms response budget. `_run_swap` completes them first thing.
    target = _project_checkpoint.file_identity(entry.filename, defer_hash=True)
    target["target_media_id"] = _ensure_target_media_id(entry)
    cfg = roop_globals.CFG
    start = int(getattr(entry, "startframe", 0) or 0)
    end = int(getattr(entry, "endframe", 0) or getattr(entry, "total_frames", 0) or 0)
    output = {
        "directory": os.path.abspath(roop_globals.output_path or os.path.join(os.getcwd(), "output")),
        "format": str(getattr(cfg, "output_video_format", "mp4") or "mp4"),
        "codec": str(getattr(cfg, "output_video_codec", "") or ""),
        "quality": getattr(cfg, "video_quality", None),
        "method": str(payload.get("output_method") or getattr(cfg, "output_method", "File")),
        "template": str(getattr(cfg, "output_template", "") or ""),
    }
    record = _project_checkpoint.new_project(
        job_id=job_id,
        name=os.path.basename(entry.filename),
        payload=_checkpoint_payload(payload),
        sources=_project_sources(),
        target=target,
        frame_start=start,
        frame_end=end,
        output=output,
        cfg=cfg,
        target_faces=_project_target_faces(),
        target_context={
            "target_media_id": target["target_media_id"],
            "target_face_names": dict(getattr(roop_globals, "TARGET_FACE_NAMES", {}) or {}),
            "selected_target_face_index": getattr(state, "selected_target_face_index", 0),
            "face_mapping": getattr(state, "active_target_source_mapping", {}) or payload.get("face_mapping", {}),
            "target_person_ids": list(getattr(roop_globals, "TARGET_FACE_PERSON_IDS", [])),
            "target_reference_face_ids": list(getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", [])),
            "selected_target_person_id": getattr(state, "selected_target_person_id", None),
            "selected_reference_face_id": getattr(state, "selected_reference_face_id", None),
            "target_selected_source_id": getattr(state, "active_target_selected_source_id", None),
            "target_person_source_mapping": dict(target_mapping),
            "target_person_names": dict(getattr(state, "active_target_person_names", {}) or {}),
            "clusters": face_bank["clusters"],
        },
        app_version=_get_git_version(),
    )
    # The Studio's per-clip timeline (scene overrides, curves, markers). Recorded for the .roop
    # project; the render receives the overrides and curves as per-piece settings.
    clip_timeline = payload.get("clip_timeline")
    clip_timeline = clip_timeline if isinstance(clip_timeline, dict) else {}
    record["timeline"] = {"scene_cuts": face_bank["scene_cuts"],
                          "markers": list(clip_timeline.get("markers") or [])}
    record["automation"] = {
        "keyframes": list(payload.get("keyframes") or payload.get("automation_keyframes") or []),
        "fidelity_ramps": list(payload.get("fidelity_ramps") or []),
        "mask_parameters": copy.deepcopy(payload.get("mask_parameters") or payload.get("mask_per_frame") or []),
        "scene_overrides": copy.deepcopy(clip_timeline.get("overrides") or []),
        "curves": copy.deepcopy(clip_timeline.get("curves") or {}),
    }
    _project_checkpoint.save(record)
    # The checkpoint is an internal recovery record.  Write the portable
    # user-facing session beside it so every render can be reopened in another
    # installation without depending on the queue database.
    roop_path = os.path.splitext(_project_checkpoint.project_path(record["id"]))[0] + ".roop"
    _project_io.save_project(roop_path, _project_io.from_checkpoint(record, roop_path))
    global _project_autosave
    try:
        if _project_autosave is not None:
            _project_autosave.stop(save=False)
        _project_autosave = _project_io.AutosaveController(
            roop_path,
            lambda: _project_io.from_checkpoint(
                _project_checkpoint.load(record["id"]), roop_path),
        ).start()
    except Exception as exc:
        _swallowed("api.py:project_autosave_start", exc, "fallback continued")
    record["project_file"] = roop_path
    return record


def _unavailable_target_entries(payload=None):
    """Return target entries that the requested run cannot open.

    Target metadata can outlive an uploaded file: a completed run keeps the
    selected target in the in-memory UI state while temporary upload cleanup
    removes the media.  Letting that stale entry reach ``file_identity`` turns
    a simple re-add operation into a misleading recoverability failure.  The
    worker also accepts either one explicit target or the complete target list,
    so validate the same effective set here.
    """
    payload = payload or {}
    raw_index = payload.get("target_index")
    indices = range(len(list_files_process))
    if raw_index is not None:
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            index = -1
        if 0 <= index < len(list_files_process):
            indices = (index,)

    missing = []
    for index in indices:
        entry = list_files_process[index]
        path = str(getattr(entry, "filename", "") or "")
        if not os.path.isfile(path):
            missing.append({
                "index": int(index),
                "name": os.path.basename(path),
                "path": path,
            })
    return missing


def _checkpoint_segment(project_id, writer=None, frame_idx=None, manager=None):
    if not project_id:
        return
    try:
        record = _project_checkpoint.load(project_id)
        inputs = record.get("inputs") or {}
        start = int(inputs.get("frame_start", 0) or 0)
        segments = list(getattr(writer, "segments", []) or []) if writer is not None else []
        safe_frame = start + sum(int(item.get("frames", 0) or 0) for item in segments)
        if writer is None and frame_idx is not None:
            safe_frame = max(safe_frame, start + int(frame_idx) + 1)
        files = []
        if writer is not None:
            base = os.path.dirname(writer.target_video)
            for item in segments:
                path = os.path.join(base, str(item.get("file") or ""))
                if os.path.isfile(path):
                    cached_sha = str(item.get("sha256") or "").strip()
                    files.append(_project_checkpoint.file_identity(path, precomputed_sha256=cached_sha))
            # manifest_path belongs to segment_writer, which owns the manifest.
            # This said `_project_checkpoint.manifest_path` and that function
            # has never existed, so the AttributeError was raised on EVERY
            # segment commit and swallowed by the handler below as
            # "[Resume] project checkpoint failed". The consequence is quiet
            # and total: `update_checkpoint` was never reached from the writer
            # path, so no project ever recorded its committed segments,
            # partial files or manifest. Every project on disk reads
            # `segments: 0` however many parts it actually wrote — which is
            # also what left safe_frame as the only thing a resume could look
            # at, and safe_frame is not backed by anything on disk.
            manifest = segment_writer.manifest_path(writer.target_video, writer.tag)
        else:
            manifest = ""
        paused = _procmgr_runtime.pause_controller.snapshot()["acknowledged"]
        stopping = _stop_requested["flag"]          # the last part of a stopped run must not undo the stop
        _project_checkpoint.update_checkpoint(
            project_id, safe_frame=safe_frame, next_frame=safe_frame,
            segments=segments, manifest=manifest, partial_files=files,
            state=None if stopping else "PAUSED" if paused else "PROCESSING")
        if stopping:
            return
        try:
            import routes_queue as _queue_routes
            _queue_routes.mark_project_checkpoint(
                project_id, "PAUSED" if paused else "PROCESSING")
        except Exception as _degrade_error:
            _swallowed("api.py:425", _degrade_error, "fallback continued")
            pass
    except Exception as exc:
        # A failed checkpoint must not kill a render; the safe writer manifest is
        # still present and the project is marked recoverable by the next load.
        print(f"[Resume] project checkpoint failed: {exc}", flush=True)


def _validate_processing_project(project_id, payload=None, quick=False):
    """`quick=True` for a request thread (size-only file checks); the worker re-verifies the digests."""
    record = _project_checkpoint.load(project_id)
    return _project_checkpoint.validate(
        record, roop_globals.CFG, current_payload=_checkpoint_payload(payload)
        if payload is not None else None, quick=quick)


def _set_processing_project_state(project_id, state_value, error=""):
    """Record a run's project state.  This is bookkeeping ABOUT a run and must
    never be able to abort the run it is describing.

    The first call sits at the top of `_run_swap`, BEFORE that function's `try`
    (api.py:2892), so an exception here escaped the worker entirely: the render
    never began, the `finally` that clears `_progress["processing"]` never ran,
    and the application sat at `processing: true, progress: 0.0,
    desc: 'Starting...', error: ''` indefinitely.  Observed on the physical RTX
    3060 host when a checkpoint rename hit a transient Windows WinError 5.
    The last call sits inside the `except` handler, where raising would replace
    the real failure with this one.

    The underlying flakiness is fixed in `project_checkpoint._atomic_write`;
    this is the second layer, so no future checkpoint fault can wedge a render.
    It is deliberately LOUD -- a persistence failure is reported to the terminal
    and the run's log rather than swallowed, because degraded resumability the
    user cannot see is its own defect.
    """
    if not project_id:
        return
    mapped = {"INTERRUPTED": "INTERRUPTED", "RECOVERABLE": "RECOVERABLE",
              "FAILED": "FAILED", "COMPLETED": "COMPLETED",
              "PROCESSING": "PROCESSING", "PAUSED": "PAUSED"}
    try:
        _project_checkpoint.update_state(
            project_id, mapped.get(state_value, state_value), error)
    except Exception as exc:
        traceback.print_exc()
        _push_log(f"⚠ project state could not be saved as {state_value}: {exc}. "
                  f"The run continues, but this project may not be resumable.",
                  force=True)


def _start_existing_project(project_id, payload, *, output_directory=None, runtime_lease=None):
    """Start a validated project using its existing durable identity."""
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if _progress["processing"]:
        return JSONResponse(status_code=409, content={"message": "already processing"})
    import routes_autotune
    if routes_autotune.is_running():
        return JSONResponse(status_code=409, content={
            "message": "Auto-tune is measuring this GPU -- stop it or wait for it to finish."})
    if _benchmark_state["running"]:
        return JSONResponse(status_code=409, content={
            "message": "The hardware benchmark is running — cancel it first, or wait for it to finish."})
    unsigned = _publication_refusal()
    if unsigned is not None:
        return unsigned
    resumed = dict(payload or {})
    if resumed.get("consent_attested") is not True:
        operation = str(resumed.get("_consent_operation") or "resume")
        if operation not in ("render", "resume"):
            operation = "resume"
        allowed, reason = _authorize_project_consent(str(project_id), {}, operation)
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": "project-specific authorization required: " + reason,
                "consent_required": True})
        resumed["_consent_operation"] = operation
    _mouth_error = _normalize_mouth_custody(resumed)         # before any state is touched: a bad request starts nothing
    if _mouth_error is not None:
        return _mouth_error
    owns_runtime_lease = runtime_lease is None
    if owns_runtime_lease:
        from update_lock import try_acquire_runtime_lease
        try:
            runtime_lease = try_acquire_runtime_lease()
        except Exception as exc:
            _swallowed("api.py:_start_existing_project.runtime_lease", exc, "returning 503", strict=False)
            return JSONResponse(status_code=503, content={
                "message": f"render admission could not verify updater state: {exc}"})
        if runtime_lease is None:
            return JSONResponse(status_code=409, content={
                "message": "an update transaction is active or awaiting recovery; retry rendering after it finishes"})
    transferred = False
    claimed = False
    try:
        with _run_control_lock:
            # Recheck under the same short lock used by stop_swap: concurrent
            # callers must not both claim the single process-wide render slot.
            if _progress["processing"]:
                return JSONResponse(status_code=409, content={"message": "already processing"})
            _procmgr_runtime.pause_controller.start()
            # A prior stopped run may leave the worker flag set until its finally
            # block. Reset it only while atomically claiming a fresh run. A stop
            # after this point wins and is never cleared by the worker preamble.
            _stop_requested["flag"] = False
            _progress.update({"processing": True, "paused": False, "pause_requested": False,
                              "stop_requested": False, "progress": 0.0,
                              "desc": "Starting…", "error": ""})
            claimed = True
        resumed["_project_id"] = str(project_id)
        kwargs = {"runtime_lease": runtime_lease}
        if output_directory:
            kwargs["output_directory"] = output_directory
        worker = threading.Thread(target=_run_swap, args=(resumed,), kwargs=kwargs, daemon=True)
        worker.start()
        transferred = True
        return {"status": "started", "project_id": str(project_id)}
    except Exception as exc:
        _swallowed("api.py:_start_existing_project.worker_start", exc, "returning 500", strict=False)
        if claimed:
            with _run_control_lock:
                _progress.update({"processing": False, "progress": 0.0,
                                  "error": f"render worker could not start: {exc}",
                                  "desc": "Render start failed"})
            roop_globals.processing = False
        return JSONResponse(status_code=500, content={"message": f"render worker could not start: {exc}"})
    finally:
        if owns_runtime_lease and not transferred:
            runtime_lease.release()

no_face_choices = ["Use untouched original frame", "Retry rotated", "Skip Frame",
                   "Skip Frame if no similar face", "Use last swapped"]














def _update_mask_offsets_from_payload(payload: dict):
    keys = ["mask_top", "mask_bottom", "mask_left", "mask_right",
            "face_mask_blend", "mouth_mask_blend",
            "mouth_top_scale", "mouth_bottom_scale", "mouth_left_scale", "mouth_right_scale"]
    
    # Update CFG so they are persisted. Only hit the disk when a value actually
    # changed — /api/preview calls this on every scrub/slider debounce.
    if roop_globals.CFG:
        cfg_changed = False
        for k in keys:
            if k in payload and payload[k] is not None:
                if getattr(roop_globals.CFG, k, None) != payload[k]:
                    setattr(roop_globals.CFG, k, payload[k])
                    cfg_changed = True
        if cfg_changed:
            roop_globals.CFG.save()

    # Update current faceset face offsets
    face_index = state.selected_input_face_index
    if len(roop_globals.INPUT_FACESETS) > face_index:
        faceset = roop_globals.INPUT_FACESETS[face_index]
        if faceset.faces:
            face = faceset.faces[0]
            if not hasattr(face, "mask_offsets") or face.mask_offsets is None:
                face.mask_offsets = _mask_offsets_from_cfg()
            offs = list(face.mask_offsets)
            while len(offs) < 10:
                offs.append(1.0)
            
            mapping = {
                "mask_top": 0,
                "mask_bottom": 1,
                "mask_left": 2,
                "mask_right": 3,
                "face_mask_blend": 4,
                "mouth_mask_blend": 5,
                "mouth_top_scale": 6,
                "mouth_bottom_scale": 7,
                "mouth_left_scale": 8,
                "mouth_right_scale": 9
            }
            updated = False
            for k, idx in mapping.items():
                if k in payload and payload[k] is not None:
                    try:
                        offs[idx] = float(payload[k])
                        updated = True
                    except (ValueError, TypeError):
                        pass
            if updated:
                face.mask_offsets = offs


def translate_swap_mode(text):
    return normalize_swap_mode(text)


_TARGET_REQUIRED_MESSAGE = "Capture a target face before using Selected face mode"
_SELECTION_MESSAGES = {
    "selection_required": "Select a target person before using this mode",
    "invalid_person_id": "The selected target person is no longer available; select another person",
    "invalid_reference_face_id": "The selected target reference face is no longer available; select another angle",
}


def _selected_face_target_required(detection):
    return (translate_swap_mode(detection) == "selected"
            and len(roop_globals.TARGET_FACES) < 1)


def _target_selection_for_payload(payload):
    raw = dict((payload or {}).get("selection_state") or {})
    records = _target_person_records()
    stable_ids = [r["target_person_id"] for r in records]

    def convert(value):
        if value is None:
            return None
        text = str(value)
        if text in stable_ids:
            return text
        try:
            return person_id_for_rank(records, int(value))
        except (TypeError, ValueError):
            return text

    if "person_id" in raw:
        raw["person_id"] = convert(raw.get("person_id"))
    if isinstance(raw.get("person_ids"), list):
        raw["person_ids"] = [convert(value) for value in raw["person_ids"]]
    selection = normalize_target_selection(
        raw,
        person_count=len(set(_target_groups_ranked())),
        target_person_ids=stable_ids,
    )
    reference_id = selection.get("target_reference_face_id")
    if reference_id is not None:
        reference_ids = set(getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", []) or [])
        if reference_id not in reference_ids:
            selection.update({
                "person_id": None,
                "person_ids": [],
                "valid": False,
                "diagnostic": "invalid_reference_face_id",
            })
    return selection


def _selection_diagnostic_for_mode(mode, selection):
    return selection_diagnostic_for_mode(
        mode, selection, len(roop_globals.TARGET_FACES),
        target_person_ids=[r["target_person_id"] for r in _target_person_records()])


def _selection_message(code):
    return _SELECTION_MESSAGES.get(code, _TARGET_REQUIRED_MESSAGE)


def _canonical_processing_request(payload, target_media_index=None,
                                  target_media_id=None, request_id=None):
    """Resolve all selection/index semantics once for either route."""
    payload = dict(payload or {})
    # Stage 14: the canonical processing_selection carried by the request is
    # authoritative.  Project it onto the flat fields FIRST so every legacy
    # reader below (detection, selection_state, mapping, selected source,
    # media id) sees the selection that was actually sent.
    selection = build_processing_selection(
        payload, target_media_id=target_media_id or payload.get("target_media_id"),
        request_id=request_id)
    payload = apply_processing_selection(payload, selection)
    # Keep the API boundary's target-person normalization as the single place
    # that applies the current ranked target bank to the serializable state.
    payload["selection_state"] = _target_selection_for_payload(payload)
    selection = dict(selection, selection_state=dict(payload["selection_state"]))
    # A legacy client may have addressed the person by display rank; the
    # converted selection_state now carries the stable id, so the canonical
    # person fields must follow it rather than keep the rank.
    resolved_state = payload["selection_state"]
    if resolved_state.get("selection_mode") == "selected":
        selection["target_person_id"] = resolved_state.get("person_id")
        selection["target_person_ids"] = (
            [resolved_state["person_id"]] if resolved_state.get("person_id") else [])
    elif resolved_state.get("selection_mode") == "multi_person":
        selection["target_person_id"] = None
        selection["target_person_ids"] = list(resolved_state.get("person_ids") or [])
    if selection.get("source_identity_id") is None:
        selected_gallery = payload.get("source_index")
        if selected_gallery is None:
            selected_gallery = state.selected_input_face_index
        infos = _get_source_faces_info()
        try:
            selected_gallery = int(selected_gallery)
        except (TypeError, ValueError):
            selected_gallery = -1
        if 0 <= selected_gallery < len(infos):
            selection["source_identity_id"] = str(infos[selected_gallery].get("id") or "") or None
            payload["selected_source_id"] = selection["source_identity_id"]
    selected_source = payload.get("source_index")
    if selected_source is None:
        selected_source = state.selected_input_face_index
    source_infos = _get_source_faces_info()
    source_names = [info.get("name", "") for info in source_infos]
    source_ids = [info.get("id", "") for info in source_infos]
    return normalize_processing_request(
        payload,
        target_groups=_target_groups_ranked(),
        source_count=len(roop_globals.INPUT_FACESETS),
        selected_source_gallery_index=selected_source,
        target_media_index=target_media_index,
        target_media_id=target_media_id or payload.get("target_media_id"),
        current_source_names=source_names,
        current_source_ids=source_ids,
        target_person_ids=[r["target_person_id"] for r in _target_person_records()],
        request_id=request_id,
        processing_selection=selection,
    )


def _log_normalized_selection(request, phase, preview_signature=None):
    print(selection_log_line(request, phase, preview_signature), flush=True)


def _selection_invalidation_for_active_context(selection):
    """Reasons a stored (queued) selection can no longer run as written.

    Reads the ACTIVE target context and the current source gallery; the queue
    runner calls it after activating the job's own target media, so the person
    and reference ids compared are the ones that media owns.
    """
    with _target_context_lock:
        _normalize_target_identity_locked()
        # Legacy clients (BatchSwap) still address people by display rank.
        # Resolve ranks against the active records first; a rank that no
        # longer exists stays unresolved and is reported as removed.
        records = _target_person_records()
        stable = {r["target_person_id"] for r in records}

        def resolve(value):
            if value is None or str(value) in stable:
                return value
            resolved = person_id_for_rank(records, value)
            return resolved if resolved is not None else value

        selection = dict(selection or {})
        selection["target_person_id"] = resolve(selection.get("target_person_id"))
        selection["target_person_ids"] = [
            resolve(value) for value in (selection.get("target_person_ids") or [])]
        selection["target_person_source_mapping"] = {
            str(resolve(person)): source
            for person, source in (selection.get("target_person_source_mapping") or {}).items()}
        return selection_invalidation_reasons(
            selection,
            target_media_ids=[_ensure_target_media_id(entry) for entry in list_files_process],
            target_person_ids=list(getattr(roop_globals, "TARGET_FACE_PERSON_IDS", []) or []),
            reference_face_ids=list(getattr(roop_globals, "TARGET_REFERENCE_FACE_IDS", []) or []),
            source_identity_ids=[str(info.get("id") or "") for info in _get_source_faces_info()],
        )


def _selection_response_fields(request, *, frame=None, fake=None):
    """Diagnostic echo attached to every preview/render response so the client
    can decide whether the response is the one it is still waiting for."""
    selection = request.get("processing_selection") or {}
    signature = selection_signature(
        selection, frame=frame, fake=fake, context=_target_context_signature())
    return {
        "request_id": request.get("request_id"),
        "processing_selection": dict(selection),
        "selection_version": selection.get("selection_version"),
        "preview_signature": signature,
        "frame": frame,
        "diagnostics": selection_diagnostics(selection, preview_signature=signature),
    }


def index_of_no_face_action(text):
    try:
        return no_face_choices.index(text)
    except ValueError:
        return 0


def map_mask_engine(selected_mask_engine, clip_text):
    if selected_mask_engine == "Clip2Seg":
        return "mask_clip2seg" if clip_text else None
    if selected_mask_engine == "DFL XSeg":
        return "mask_xseg"
    if selected_mask_engine == "Face Parser (BiSeNet)":
        return "mask_faceparser"
    if selected_mask_engine == "RealityUX":
        return "mask_realityux"
    if selected_mask_engine == "Face Occluder":
        return "mask_occluder"
    if selected_mask_engine == "Face Occluder v3 (XSeg-3)":
        return "mask_xseg3"
    if selected_mask_engine == "Segment Anything (MobileSAM)":
        return "mask_mobilesam"
    if selected_mask_engine == "Segment Anything (FastSAM)":
        return "mask_fastsam"
    if selected_mask_engine == "Segment Anything 2 (tracked)":
        return "mask_sam2"
    return None


def map_mask_engines(primary, secondary, clip_text):
    """Both occlusion engines, as the list `get_processing_plugins` takes.

    Two rather than one because a single engine failing to recognise a
    particular object is the usual reason a hand, a mug or a microphone ends up
    with a face painted over it. The engines were trained on different data and
    compose as a union of "not face", so a second one can only ever restore MORE
    of the original — it cannot eat into the swap.

    Returns a plain string when there is only one, so the common case is
    byte-for-byte the old call.
    """
    engines = []
    for name in (primary, secondary):
        mapped = map_mask_engine(name, clip_text)
        if mapped and mapped not in engines:
            engines.append(mapped)
    if not engines:
        return None
    return engines[0] if len(engines) == 1 else engines


class ApiProgress:
    """gradio.Progress-compatible shim that records progress into _progress."""
    def __call__(self, value=0, desc="", total=None, unit=None):
        try:
            if isinstance(value, (tuple, list)) and len(value) == 2 and value[1]:
                fraction = float(value[0]) / float(value[1])
            else:
                fraction = float(value)
            base = float(_resume_context.get("base", 0.0) or 0.0)
            _progress["progress"] = max(0.0, min(1.0, base + fraction * (1.0 - base)))
        except Exception as _degrade_error:
            _swallowed("api.py:625", _degrade_error, "fallback continued")
            pass
        if desc:
            _progress["desc"] = desc

        # Dynamic VRAM Safety Guard & Memory Flush
        try:
            import torch
            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_gb = free_bytes / (1024 ** 3)
                if free_gb < 0.8:
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
        except Exception as _degrade_error:
            _swallowed("api.py:640", _degrade_error, "fallback continued")
            pass

    def tqdm(self, iterable=None, *a, **k):
        return iterable if iterable is not None else []


# ── Settings ─────────────────────────────────────────────────────────────────
# NOT a route. When this helper was extracted it was inserted directly beneath
# the `@app.get("/api/settings")` decorator and took it over, leaving the real
# handler below undecorated. FastAPI then read the untyped `cfg` parameter as a
# REQUIRED QUERY STRING, so every GET returned 422 — which the React boot
# reports as "cannot reach backend", i.e. a live server looked dead.
def _public_settings(cfg):
    """`cfg.__dict__` minus Settings' internal bookkeeping.

    Settings keeps private state on the instance (`_hardware_changed`,
    `_loading`, and the `_threads_*` provenance stamps). Serialising `__dict__`
    raw shipped all of it to the UI, where it counts as a setting: it lands in
    the panel's "changed vs default" comparison and comes back on the next
    POST. Filtering here is what lets `save_settings` reject the same keys
    without the UI ever having to know they existed.
    """
    return {k: v for k, v in cfg.__dict__.items() if not k.startswith('_')}


@app.get("/api/settings")
def get_settings():
    if roop_globals.CFG:
        return _public_settings(roop_globals.CFG)
    return {}


@app.get("/api/settings/defaults")
def get_settings_defaults():
    """The values a fresh install would have, for the UI's "changed" markers.

    Settings.load() falls back to its hardcoded default for every key it cannot
    read out of the config file, so pointing a throwaway instance at a path that
    does not exist yields exactly the default set — no duplicated table to drift
    out of step with the real one. Nothing is written: only load() runs.

    A couple of defaults are computed rather than constant (max_threads scales
    with VRAM), which is the right answer here too — "default" means what this
    machine would have started with.
    """
    from settings import Settings
    try:
        return _public_settings(
            Settings(os.path.join(os.path.dirname(__file__), '__nonexistent_defaults__.yaml')))
    except Exception as _degrade_error:
        _swallowed("api.py:690", _degrade_error, "fallback continued")
        return {}


_SETTINGS_INT_RANGES = {
    "max_threads": (1, 128),
    "num_swap_steps": (1, 5),
    "trt_contexts": (1, 4),
    "stabilization_workers": (1, 12),
    "identity_lock_hold": (1, 30),
    "occlusion_grace_frames": (0, 45),
    "distributed_halo_frames": (30, 120),
    "occlusion_gap_bridge_max": (0, 120),
}
_SETTINGS_FLOAT_RANGES = {
    "face_detector_threshold": (0.0, 1.0),
    "face_detector_nms": (0.0, 1.0),
    "max_face_distance": (0.0, 2.0),
    "blend_ratio": (0.0, 1.0),
    "codeformer_fidelity": (0.0, 1.0),
    "ultramax_detail_weight": (0.0, 1.0),
    "ultramax_texture_detail": (0.0, 1.0),
    "ultramax_grain_match": (0.0, 1.0),
    "ultramax_eye_protect": (0.0, 1.0),
    "merger_sharpness_headroom": (0.25, 3.0),
    "pupil_gaze_retention": (0.0, 1.0),
    "micro_expression_restore": (0.0, 1.0),
    "identity_lock_margin": (0.0, 0.5),
    "track_hold_distance": (0.0, 2.0),
    "far_cheek_feather": (0.0, 1.0),
    "occlusion_seam_ema_alpha": (0.0, 1.0),
}
_OCCLUSION_BOOLS = ("occlusion_soft_nms", "occlusion_weighted_alignment", "occlusion_crop_fill",
                    "occlusion_rgba_layers", "occlusion_pose_emb_interp", "occlusion_damped_enhance")
_OCCLUSION_DEPTH_BACKENDS = ("auto", "geometry", "off", "depth_anything_v2")


@functools.lru_cache(maxsize=1)
def _settings_bools():
    with open(os.path.join(os.path.dirname(__file__), "settings.schema.json"), encoding="utf-8") as f:
        return frozenset(k for k, v in json.load(f)["settings"].items() if v.get("type") == "bool")


def _validate_settings_payload(values: dict):
    """Reject malformed numeric/provider settings before CFG is mutated."""
    if not isinstance(values, dict):
        return "settings must be an object"
    provider = values.get("provider")
    if provider is not None and str(provider).lower() not in {
        "auto", "cpu", "cuda", "tensorrt", "rocm", "dml", "directml",
    }:
        return "provider is not supported"
    if "trt_precision" in values:
        from settings import TRT_PRECISION_CHOICES
        if values["trt_precision"] not in TRT_PRECISION_CHOICES:
            return f"trt_precision must be one of {', '.join(TRT_PRECISION_CHOICES)}"
    for key, (lo, hi) in _SETTINGS_INT_RANGES.items():
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            return f"{key} must be an integer between {lo} and {hi}"
    for key, (lo, hi) in _SETTINGS_FLOAT_RANGES.items():
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= float(value) <= hi:
            return f"{key} must be a number between {lo} and {hi}"
    for key in _OCCLUSION_BOOLS:
        if key in values and not isinstance(values[key], bool):
            return f"{key} must be a boolean"
    for key, value in values.items():
        if isinstance(value, str) and key in _settings_bools():      # bool("false") is True
            return f"{key} must be true or false"
    if values.get("occlusion_depth_backend", "auto") not in _OCCLUSION_DEPTH_BACKENDS:
        return f"occlusion_depth_backend must be one of {', '.join(_OCCLUSION_DEPTH_BACKENDS)}"
    if "ultramax_local_color" in values and not isinstance(values["ultramax_local_color"], bool):
        return "ultramax_local_color must be a boolean"
    # Hysteresis (A-tier spec SwapPipelineConfig): the distance that GIVES UP an
    # identity cannot be tighter than the one that CONFIRMS it, or the decision
    # flips with the noise. 0 turns the hold off (ROOP_SELECTED_HOLD=0). Only an
    # explicit hold is refused: raising max_face_distance past the hold is what
    # the engine already reads as "hold off" (ProcessMgr: _ada.scale), and older
    # clients that never send the hold must keep saving.
    if "track_hold_distance" in values:
        cfg = roop_globals.CFG
        hold = values.get("track_hold_distance", getattr(cfg, "track_hold_distance", 0.95) if cfg else 0.95)
        acquire = values.get("max_face_distance", getattr(cfg, "max_face_distance", 0.75) if cfg else 0.75)
        try:
            if float(hold) > 0 and float(hold) < float(acquire):
                return ("track_hold_distance must be >= max_face_distance "
                        "(the hold cannot be tighter than the acquire gate; 0 turns it off)")
        except (TypeError, ValueError):
            pass
    return None


@app.post("/api/settings")
def save_settings(settings: dict = Body(...)):
    validation_error = _validate_settings_payload(settings)
    if validation_error:
        return JSONResponse(status_code=400, content={"message": validation_error})
    if not roop_globals.CFG:
        return JSONResponse(status_code=503, content={"message": "the engine is still starting, so nothing was saved; try again in a moment"})
    _update_mask_offsets_from_payload(settings)
    if roop_globals.CFG:
        for k, v in settings.items():
            # Underscore keys are Settings' own bookkeeping, never user
            # settings. `_threads_auto` in particular records whether the
            # THREAD COUNT IN THIS VERY PAYLOAD was chosen by a person; letting
            # a stale copy of it be written back after max_threads is applied
            # would undo that, and the ordering is dict order, i.e. luck.
            if k.startswith('_') or not hasattr(roop_globals.CFG, k):
                continue
            if k == 'server_share' and bool(v) and not bool(getattr(roop_globals.CFG, k, False)):
                print("[Backend] server_share ENABLED in settings: on the next launch the API"
                      " binds to all interfaces with no password, so anyone who can reach it"
                      " can use the app. Remote access needs a same-host HTTPS reverse"
                      " proxy. It is not active until then.", flush=True)
            setattr(roop_globals.CFG, k, v)
            if hasattr(roop_globals, k):
                setattr(roop_globals, k, v)
        if "provider" in settings:
            try:
                from roop.backend_manager import canonical_provider_decision
                _dec = canonical_provider_decision(roop_globals.CFG.provider)
                roop_globals.CFG.provider_requested = roop_globals.CFG.provider
                roop_globals.CFG.provider_admitted = _dec.admitted
                roop_globals.CFG.degradation_reason = _dec.degradation_reason
                roop_globals.CFG.degradation_stage = _dec.degradation_stage
            except Exception:
                pass
        roop_globals.CFG.save()
        # Flags read per render (batch cap, NVENC preset, GPU warp, pinned
        # buffers, tracking interval) take effect on the next render rather
        # than after a restart. See settings.LIVE_ENV_SETTINGS.
        try:
            import settings as _settings_mod
            _settings_mod.apply_live_env(
                {k: getattr(roop_globals.CFG, k, None)
                 for k in _settings_mod.LIVE_ENV_SETTINGS})
        except Exception as _degrade_error:
            _swallowed("api.py:save_settings live env", _degrade_error,
                       "live flags apply after restart")
    return {"status": "success"}


# ── Hardware benchmark ───────────────────────────────────────────────────────
# The measuring is all in roop/bench.py; this is transport. See that module's
# docstring for what is measured and for what the previous version of this
# endpoint was actually measuring (a batched matmul, reported as "FPS", wired
# into Settings.resolve_threads).
import threading

_benchmark_lock = threading.Lock()
_benchmark_cancel_requested = False
_benchmark_state = {
    "running": False,
    "progress": 0,
    "elapsed_sec": 0,
    "total_sec": 330,
    "profile": "full",
    "phase": "idle",
    "current_mode": "Idle",
    "current_threads": 0,
    "current_fps": 0.0,
    "current_vram_gb": 0.0,
    "status_msg": "Idle",
    "logs": [],
    "result": None,
    "error": "",
}


def _bench_report(**kw):
    """Progress callback handed to roop.bench — the only thing this layer does.

    Keeps the state dict the polling endpoint returns, including a bounded log
    ring so a long full-profile run cannot grow the response without limit.
    """
    with _benchmark_lock:
        if kw.get("status"):
            _benchmark_state["status_msg"] = kw["status"]
        if kw.get("phase"):
            _benchmark_state["phase"] = kw["phase"]
        if kw.get("pct") is not None:
            _benchmark_state["progress"] = max(0, min(99, int(kw["pct"])))
        if kw.get("stage"):
            _benchmark_state["current_mode"] = kw["stage"]
        if kw.get("threads") is not None:
            _benchmark_state["current_threads"] = int(kw["threads"])
        if kw.get("fps") is not None:
            _benchmark_state["current_fps"] = float(kw["fps"])
        if kw.get("vram") is not None:
            _benchmark_state["current_vram_gb"] = float(kw["vram"])
        if kw.get("log"):
            _benchmark_state["logs"].append(
                f"[{time.strftime('%H:%M:%S')}] {kw['log']}")
            if len(_benchmark_state["logs"]) > 400:
                del _benchmark_state["logs"][:-400]
        _benchmark_state["elapsed_sec"] = int(time.time() - _benchmark_started_at[0])


_benchmark_started_at = [0.0]


def _run_benchmark_worker(profile: str, faces: float, runtime_lease=None):
    from roop import bench
    try:
        result = bench.run_benchmark(
            profile=profile,
            faces_per_frame=faces,
            report=_bench_report,
            cancelled=lambda: _benchmark_cancel_requested,
            # A report-only profile (the provider matrix) never writes the config, whatever else changes.
            apply_to_config=not bench.PROFILES.get(profile, {}).get('providers_only'),
        )
        with _benchmark_lock:
            _benchmark_state["result"] = result
            _benchmark_state["progress"] = 100
            _benchmark_state["status_msg"] = "Benchmark complete"
    except bench.Cancelled:
        with _benchmark_lock:
            _benchmark_state["status_msg"] = "Cancelled"
            _benchmark_state["logs"].append("Cancelled by user.")
    except Exception as e:                                  # noqa: BLE001
        import traceback
        traceback.print_exc()
        with _benchmark_lock:
            _benchmark_state["error"] = f"{type(e).__name__}: {e}"
            _benchmark_state["status_msg"] = f"Failed: {type(e).__name__}"
            _benchmark_state["logs"].append(f"ERROR {type(e).__name__}: {e}")
    finally:
        with _benchmark_lock:
            _benchmark_state["running"] = False
            _benchmark_state["elapsed_sec"] = int(time.time() - _benchmark_started_at[0])
        if runtime_lease is not None:
            runtime_lease.release()


@app.get("/api/settings/benchmark_status")
def get_benchmark_status():
    with _benchmark_lock:
        state = dict(_benchmark_state)
        # `logs` has to be COPIED, not aliased. FastAPI serialises the return
        # value after this function has released the lock, and the worker thread
        # appends to that same list roughly once a second — a shallow dict()
        # hands the serialiser a list that is still being mutated, which raises
        # mid-response and shows up as the poll silently failing.
        # Only the tail is sent: the ring holds 400 lines, the panel shows the
        # recent ones, and shipping all of them once a second is pure weight.
        state["logs"] = list(_benchmark_state["logs"][-80:])
        return state


@app.post("/api/settings/benchmark_threads")
def benchmark_threads(payload: dict = Body(default=None)):
    global _benchmark_cancel_requested
    payload = payload or {}
    profile = str(payload.get("profile", "full")).lower()

    from roop import bench
    if profile not in bench.PROFILES:
        profile = "full"

    # Refuse to share the GPU with a render. Both would be wrong: the render
    # slows down, and the benchmark measures a card that is already busy and
    # recommends thread counts for a machine nobody has.
    if _progress["processing"]:
        return JSONResponse(status_code=409, content={
            "message": "A render is in progress — benchmarking now would measure "
                       "a busy GPU and slow the render down."})

    import torch
    if not torch.cuda.is_available():
        return JSONResponse(status_code=400, content={
            "message": "No CUDA device. The benchmark measures GPU stage cost, "
                       "pool scaling and VRAM headroom, none of which exist on CPU."})

    from update_lock import try_acquire_runtime_lease
    try:
        runtime_lease = try_acquire_runtime_lease()
    except Exception as exc:
        _swallowed("api.py:benchmark_threads.runtime_lease", exc, "returning 503", strict=False)
        return JSONResponse(status_code=503, content={
            "message": f"benchmark admission could not verify updater state: {exc}"})
    if runtime_lease is None:
        return JSONResponse(status_code=409, content={
            "message": "An update transaction is active or awaiting recovery."})

    with _benchmark_lock:
        if _benchmark_state["running"]:
            runtime_lease.release()
            return {"status": "running", "message": "Benchmark already in progress."}
        _benchmark_cancel_requested = False
        _benchmark_started_at[0] = time.time()
        _benchmark_state.update({
            "running": True, "progress": 0, "elapsed_sec": 0,
            "total_sec": bench.PROFILES[profile]["est_sec"],
            "profile": profile, "phase": "probe",
            "current_mode": "Initializing", "current_threads": 0,
            "current_fps": 0.0, "current_vram_gb": 0.0,
            "status_msg": "Loading models…", "logs": [], "result": None,
            "error": "",
        })

    requested_faces = float(payload.get(
        "faces_per_frame", bench.PROFILES[profile].get('default_faces', 1.0))
        or 1.0)
    faces = max(requested_faces, float(bench.PROFILES[profile].get('min_faces', 0.1)))
    try:
        threading.Thread(target=_run_benchmark_worker, args=(profile, faces, runtime_lease),
                         daemon=True).start()
    except Exception:
        with _benchmark_lock:
            _benchmark_state["running"] = False
        runtime_lease.release()
        raise
    return {"status": "started", "profile": profile,
            "est_sec": bench.PROFILES[profile]["est_sec"]}


@app.post("/api/settings/benchmark_cancel")
def benchmark_cancel():
    global _benchmark_cancel_requested
    _benchmark_cancel_requested = True
    return {"status": "cancelling", "message": "Cancellation requested"}


def _get_git_version() -> str:
    import subprocess
    try:
        # Get active branch name
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL).decode("ascii").strip()
        # Get tag or short commit
        version = subprocess.check_output(["git", "describe", "--tags", "--always"], stderr=subprocess.DEVNULL).decode("ascii").strip()
        return f"{branch}@{version}"
    except Exception as _degrade_error:
        _swallowed("api.py:880", _degrade_error, "fallback continued")
        try:
            version = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode("ascii").strip()
            return f"main@{version}"
        except Exception as _degrade_error:
            _swallowed("api.py:884", _degrade_error, "fallback continued")
            return "main"


def _get_installed_commit() -> dict:
    """Installed commit hash + date from local git. Never touches the network;
    the remote side lives behind GET /api/update/check, on request only."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%H%n%cI", "HEAD"],
            stderr=subprocess.DEVNULL).decode("ascii").strip().splitlines()
        sha, date = (out + [None, None])[:2]
        return {"sha": sha or None, "short": (sha or "")[:12] or None, "date": date or None}
    except Exception as _degrade_error:
        _swallowed("api.py:_get_installed_commit", _degrade_error, "fallback continued")
        return {"sha": None, "short": None, "date": None}


def _get_provider_meta():
    from roop.core import suggest_execution_providers
    try:
        providers = suggest_execution_providers()
    except Exception as exc:
        # Reported, not silent: a broken GPU probe must not look like a CPU-only machine.
        _swallowed("api.py:_get_provider_meta", exc, "cpu provider reported")
        providers = ["cpu"]

    cfg = getattr(roop_globals, "CFG", None)
    req = getattr(cfg, "provider_requested", getattr(cfg, "provider", "auto")) if cfg else "auto"

    active = "cpu"
    admitted = req
    reason = getattr(cfg, "degradation_reason", None) if cfg else None
    stage = getattr(cfg, "degradation_stage", None) if cfg else None
    trt_avail = False
    trt_session_ok = False
    sub_7gb = False
    allow_small = False
    trt_allowed = True

    try:
        from roop.backend_manager import (
            canonical_provider_decision,
            is_sub_7gb_gpu,
            allow_small_gpu_trt,
            is_trt_allowed_for_device,
        )
        from roop.gpu_preflight import get_preflight_result
        dev_id = getattr(roop_globals, "cuda_device_id", 0)
        sub_7gb = is_sub_7gb_gpu(dev_id)
        allow_small = allow_small_gpu_trt()
        trt_allowed = is_trt_allowed_for_device(dev_id)
        preflight = get_preflight_result()
        trt_avail = bool(preflight.get("tensorrt_available", False))
        trt_session_ok = bool(preflight.get("tensorrt_session_usable", False))
        dec = canonical_provider_decision(req if req != "auto" else None, device_id=dev_id)
        admitted = getattr(cfg, "provider_admitted", dec.admitted)
        if not reason:
            reason = dec.degradation_reason or preflight.get("failure_reason")
        if not stage:
            stage = dec.degradation_stage or preflight.get("failure_stage")

        live_provs = getattr(roop_globals, "execution_providers", None)
        if live_provs:
            first = live_provs[0]
            first_name = first[0] if isinstance(first, (tuple, list)) else first
            active = str(first_name).replace("ExecutionProvider", "").lower()
        elif cfg and hasattr(cfg, "provider_active"):
            active = str(cfg.provider_active).lower()
        else:
            active = dec.active.replace("ExecutionProvider", "").lower()
    except Exception as _e:
        _swallowed("api.py:_get_provider_meta", _e, "fallback continued")

    return {
        "providers": providers,
        "available_providers": providers,
        "requested_provider": req,
        "active_provider": active,
        "admitted_provider": admitted,
        "degradation_reason": reason,
        "degradation_stage": stage,
        "tensorrt_available": trt_avail,
        "tensorrt_allowed": trt_allowed,
        "is_sub_7gb_gpu": sub_7gb,
        "allow_small_gpu_trt": allow_small,
        "tensorrt_session_usable": trt_session_ok,
        "tensorrt_active": active == "tensorrt",
        "provider_status": {
            "requested": req,
            "admitted": admitted,
            "active": active,
            "available": providers,
            "tensorrt_available": trt_avail,
            "tensorrt_allowed": trt_allowed,
            "is_sub_7gb_gpu": sub_7gb,
            "allow_small_gpu_trt": allow_small,
            "degraded": bool(reason) or (req == "tensorrt" and active != "tensorrt"),
            "degradation_reason": reason,
            "degradation_stage": stage,
            "tensorrt_session_usable": trt_session_ok,
        },
    }


def _terms_refusal():
    """403 unless this install has accepted NOTICE.md's intended-use terms."""
    if _intended_use.acknowledged(roop_globals.CFG):
        return None
    return JSONResponse(status_code=403, content={
        "message": "Accept the intended-use terms first (Settings, or the first-run screen).",
        "terms_required": True, "terms_version": _intended_use.terms_version()})


@app.get("/api/terms")
def get_terms():
    """The intended-use terms and whether this install has accepted them."""
    return {"text": _intended_use.terms_text(), "version": _intended_use.terms_version(),
            "acknowledged": _intended_use.acknowledged(roop_globals.CFG),
            "source": os.path.relpath(_intended_use.NOTICE_PATH, os.path.dirname(_intended_use.NOTICE_PATH))}


@app.post("/api/terms/acknowledge")
def acknowledge_terms(payload: dict = Body(default={})):
    """Record acceptance of the CURRENT terms version (the client sends what it showed)."""
    if roop_globals.CFG is None:
        return _configuration_initializing()
    shown = str((payload or {}).get("version", "") or "")
    current = _intended_use.terms_version()
    if shown != current:
        return JSONResponse(status_code=409, content={
            "message": "The terms changed since they were shown; reload and read them again.",
            "terms_version": current})
    if not bool((payload or {}).get("accept")):
        return JSONResponse(status_code=400, content={"message": "accept must be true"})
    _intended_use.acknowledge(roop_globals.CFG)
    return {"acknowledged": True, "version": current}


@app.get("/api/meta")
def get_meta():
    """Choice lists + current galleries for the React UI to render."""
    prov_meta = _get_provider_meta()
    return {
        "git_version": _get_git_version(),
        "installed_commit": _get_installed_commit(),
        "providers": prov_meta["providers"],
        "available_providers": prov_meta["available_providers"],
        "requested_provider": prov_meta["requested_provider"],
        "active_provider": prov_meta["active_provider"],
        "admitted_provider": prov_meta["admitted_provider"],
        "degradation_reason": prov_meta["degradation_reason"],
        "degradation_stage": prov_meta["degradation_stage"],
        "tensorrt_available": prov_meta["tensorrt_available"],
        "tensorrt_allowed": prov_meta["tensorrt_allowed"],
        "is_sub_7gb_gpu": prov_meta["is_sub_7gb_gpu"],
        "allow_small_gpu_trt": prov_meta["allow_small_gpu_trt"],
        "tensorrt_session_usable": prov_meta["tensorrt_session_usable"],
        "tensorrt_active": prov_meta["tensorrt_active"],
        "provider_status": prov_meta["provider_status"],
        "trt_precisions": list(TRT_PRECISION_CHOICES),
        "enhancers": ["None", "Adaptive", "Codeformer", "Codeformer (fp16)", "DMDNet",
                       "GFPGAN", "GPEN 256", "GPEN 256 Pro", "GPEN Realistic", "GPEN", "GPEN Ultimate",
                       "Restoreformer++", "Restore Ultra", "UltraMax", "VQFR v2",
                       "KEEP (sidecar)", "OSDFace (sidecar)", "Tile Diffusion Synthesizer"],
        "restoration_modes": ["Fast / Realtime", "Balanced", "VFX / Master Quality", "Custom"],
        "swap_models": ["realswap", "inswapper", "reswapper", "hyperswap",
                         "hyperswap_1b", "hyperswap_1c", "ghost_1", "ghost_2",
                         "ghost_3", "simswap", "simswap_512", "hififace",
                         "blendswap", "uniface", "instyleswapper_a",
                         "instyleswapper_b", "instyleswapper_c", "cscs",
                         "alpha_256", "alphaface_256",
                         "hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256", "hyperswap_256",
                         "hyperswap_1a_512", "hyperswap_1b_512", "hyperswap_1c_512", "hyperswap_512",
                         "reswapper_128", "reswapper_256"] + _dfm_swap_models(),
        "face_detection_modes": ["First found", "All input faces", "All female",
                                  "All male", "All faces", "Selected face",
                                  "Selected people"],
        "mask_engines": ["None", "Clip2Seg", "DFL XSeg", "Face Parser (BiSeNet)",
                          "RealityUX", "Face Occluder", "Face Occluder v3 (XSeg-3)",
                          "Segment Anything (MobileSAM)", "Segment Anything (FastSAM)",
                          "Segment Anything 2 (tracked)"],
        "sam2_model_sizes": ["tiny", "small", "base_plus", "large"],
        "color_transfer_modes": ["none", "rct", "lct", "mkl", "idt"],
        "detector_engines": ["scrfd", "yoloface", "retinaface", "retinaface_r50", "retinaface_r50_gpu", "yunet"],
        "encoder_presets": ["auto", "ultrafast", "superfast", "veryfast", "faster",
                             "fast", "medium", "slow", "slower", "veryslow"],
        "pool_sizes": ["auto", "1", "2", "3", "4", "5", "6", "7", "8",
                        "10", "12", "16"],
        "tristate": ["auto", "on", "off"],
        # Identity & tracking selects. Kept here rather than hardcoded in the
        # panel for the same reason every other list is: the dropdown and the
        # backend that has to accept the value stay defined in one place.
        "recognizers": ["default", "adaface"],
        "lipsync_models": ["wav2lip", "musetalk"],
        # Exactly the keys keep_awake._PRIORITY_CLASSES accepts. It falls back
        # to 'high' for anything it does not recognise, so an option outside
        # this list would look like a working choice and do nothing.
        "priorities": ["auto", "high", "above_normal", "normal"],
        "no_face_actions": no_face_choices,
        "upscale": ["128px", "256px", "512px"],
        "output_methods": ["File", "Virtual Camera", "Both"],
        "image_formats": ["jpg", "png", "webp"],
        "video_formats": ["avi", "mkv", "mp4", "webm"],
        "video_codecs": _available_video_codecs(),
    }


# The *_qsv encoders (Intel QuickSync, roop/qsv_encode.py) are offered only where this ffmpeg lists them.
_VIDEO_CODECS = ["libx264", "libx265", "libvpx-vp9", "h264_nvenc", "hevc_nvenc",
                 "h264_qsv", "hevc_qsv", "av1_qsv"]
_codec_cache = {"list": None}


def _available_video_codecs():
    """The offered codecs, minus any this ffmpeg build cannot actually encode.

    The bundled ffmpeg here has no libvpx-vp9, so picking VP9 could only ever end
    in "Unknown encoder" — the run does fail fast (core.py probes the selected
    encoder before rendering), but offering a choice that cannot work is a
    trap. `ffmpeg -encoders` is asked once per process and cached; if the query
    itself fails we fall back to the full list rather than hiding everything.
    """
    if _codec_cache["list"] is not None:
        return _codec_cache["list"]
    out = _VIDEO_CODECS
    try:
        from roop.ffmpeg_writer import FFMPEG_BINARY
        kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
        proc = subprocess.run([FFMPEG_BINARY, "-hide_banner", "-encoders"],
                              capture_output=True, timeout=20, **kwargs)
        blob = ((proc.stdout or b"") + (proc.stderr or b"")).decode("utf-8", "replace")
        found = [c for c in _VIDEO_CODECS if f" {c} " in blob]
        if found:
            missing = [c for c in _VIDEO_CODECS if c not in found]
            if missing:
                print(f"[Encoders] not available in this ffmpeg build, hidden from "
                      f"the codec list: {', '.join(missing)}", flush=True)
            out = found
    except Exception as _degrade_error:
        _swallowed("api.py:970", _degrade_error, "fallback continued")
        pass
    _codec_cache["list"] = out
    return out




# ── The source gallery is TWO parallel lists ─────────────────────────────────
# `roop_globals.INPUT_FACESETS` holds what the swap actually uses;
# `ui_globals.ui_input_thumbs` holds the picture of it the gallery draws. They
# are positional — index i in one must be index i in the other — and until now
# every endpoint kept them in step by hand, which is how a face could show in
# the gallery that the backend no longer had: the swap then ran with an empty
# faceset for that person and simply left them un-swapped, with nothing on
# screen to say so. These four helpers are the only supported way to change the
# gallery, so the two lists cannot drift apart one edit at a time.













def _target_faces_info():
    """Per-target-face label (parallel to TARGET_FACES / thumbs)."""
    info = []
    for face in roop_globals.TARGET_FACES:
        raw_b = face.get("bbox") if isinstance(face, dict) else getattr(face, "bbox", None)
        item = {"pose": face_pose_label(face)}
        if raw_b is not None:
            try:
                b = [float(v) for v in raw_b[:4]]
                item["bbox"] = b
                item["width"] = int(round(abs(b[2] - b[0])))
                item["height"] = int(round(abs(b[3] - b[1])))
            except Exception:
                pass
        info.append(item)
    return info


@app.get("/api/state")
def get_state():
    """Rehydrate the UI: current source/target galleries and target queue."""
    _ensure_active_target_context()
    targets = [_target_entry_dict(entry) for entry in list_files_process]
    desync = _sources_desync()
    return {
        **({"desync": desync} if desync else {}),
        "source_faces": _source_thumbs(),
        "source_faces_info": _get_source_faces_info(),
        **_target_context_payload(),
        "targets": targets,
        "selected_target_index": state.selected_target_index,
        "selected_source_index": state.selected_input_face_index,
        "selected_source_id": _selected_source_identity(),
        "faceset_count": len(roop_globals.INPUT_FACESETS),
    }


def _selected_source_identity():
    """Stable id of the selected source faceset, or None."""
    infos = _get_source_faces_info()
    index = getattr(state, "selected_input_face_index", 0)
    try:
        index = int(index)
    except (TypeError, ValueError):
        return None
    if 0 <= index < len(infos):
        return str(infos[index].get("id") or "") or None
    return None


# ── Source faces ─────────────────────────────────────────────────────────────
# ── Why the upload handlers are sync `def`, not `async def` ─────────────────
# FastAPI runs a sync endpoint in its worker threadpool but an async one ON the
# event loop. Every upload handler here does blocking work — writing the file,
# running face detection, and in the Extras case downloading models and doing
# whole-video inference — and awaits nothing at all. Declared `async`, each of
# them therefore held the single event loop for its entire duration, so while a
# file was being ingested NOTHING else async got served: the progress poll, the
# telemetry poll and the log feed all queued up behind it and the UI looked
# frozen. Sync `def` costs a threadpool hop and gives the loop back.
@app.post("/api/source/add")
def source_add(files: list[UploadFile] = File(...)):
    skipped_names = []
    # Structured per-file failures.  A corrupt or empty .fsz used to be
    # swallowed into a traceback and a 200 that looked like "no face detected".
    errors = []
    _safe_paths.check_count(files, ("image", "faceset"))
    for f in files:
        try:
            path = _save_upload(f, kinds=("image", "faceset"))
        except HTTPException as exc:
            errors.append({"file": _safe_paths.sanitize_filename(f.filename),
                           "error": "rejected", "message": str(exc.detail)})
            continue
        try:
            if path.lower().endswith(("fsz", "fsz3d")):
                try:
                    _ingest_faceset(path)
                except ValueError as exc:
                    errors.append({"file": os.path.basename(path),
                                   "error": "invalid_faceset", "message": str(exc)})
                    continue
            elif util.has_image_extension(path):
                try:
                    _check_decode_limits_for_image(path)
                except _safe_paths.UploadRejected as exc:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    errors.append({"file": os.path.basename(path), "error": "rejected",
                                   "message": exc.detail})
                    continue
                roop_globals.source_path = path
                faces_data = extract_face_images(path, (False, 0))
                if not faces_data:
                    errors.append({"file": os.path.basename(path), "error": "no_face",
                                   "message": "no face was found in this picture"})
                for face_index, fd in enumerate(faces_data):
                    fs = FaceSet()
                    fs._source_path = os.path.abspath(path)
                    fs._source_id = f"{os.path.abspath(path)}#face-{face_index}"
                    face = fd[0]
                    face.mask_offsets = _mask_offsets_from_cfg()
                    fs.faces.append(face)
                    _sources_append(fs, util.convert_to_gradio(fd[1]))
            else:
                # Videos, GIFs and other non-image/non-fsz files cannot be
                # used as source references. Report them so the frontend can
                # surface a useful error rather than "no face detected".
                skipped_names.append(os.path.basename(path))
        except Exception as exc:
            traceback.print_exc()
            errors.append({"file": os.path.basename(path),
                           "error": "load_failed", "message": str(exc)})
    payload = _source_faces_payload()
    if skipped_names:
        payload["unsupported"] = skipped_names
    if errors:
        payload["errors"] = errors
    return payload


@app.post("/api/source/add-folder")
def source_add_folder(files: list[UploadFile] = File(...)):
    """Treat a folder or multi-shot picker selection as one source identity."""
    paths = []
    _safe_paths.check_count(files, ("image",))
    for file in files:
        path = _save_upload(file, kinds=("image",))
        if util.has_image_extension(path):
            try:
                _check_decode_limits_for_image(path)
            except _safe_paths.UploadRejected:
                try:
                    os.remove(path)
                except OSError:
                    pass
                raise
            paths.append(path)
    try:
        add_reference_folder(paths)
    except ValueError as exc:
        return {**_source_faces_payload(), "error": str(exc)}
    except Exception:
        traceback.print_exc()
        return {**_source_faces_payload(), "error": "could not build source faceset"}
    return _source_faces_payload()




@app.post("/api/lipsync/audio/add")
def lipsync_audio_add(file: UploadFile = File(...)):
    """Ingest a dub track for lip-sync's 'upload' audio source.

    A separate small endpoint rather than folding this into /api/swap so that
    endpoint stays JSON-only, like every other setting on it — the returned
    path is referenced from the JSON payload afterward via lipsync_audio_path.
    """
    path = _save_upload(file, kinds=("audio",))
    return {"path": path}


@app.post("/api/source/remove")
def source_remove(payload: dict = Body(...)):
    _sources_pop(int(payload.get("index", -1)))
    return _source_faces_payload()


@app.post("/api/source/move")
def source_move(payload: dict = Body(...)):
    idx = int(payload.get("index", -1))
    offset = -1 if payload.get("direction", "right") == "left" else 1
    _sources_move(idx, idx + offset)
    return _source_faces_payload()


@app.post("/api/source/clear")
def source_clear():
    _sources_clear()
    return _source_faces_payload()


@app.post("/api/source/select")
def source_select(payload: dict = Body(...)):
    state.selected_input_face_index = int(payload.get("index", 0))
    state.active_target_selected_source_id = _selected_source_identity()
    with _target_context_lock:
        _save_active_target_context_locked()
    return {"selected": state.selected_input_face_index}


@app.get("/api/source/inventory")
def source_inventory():
    """Versioned source DTO: no path, vector or landmark (docs/FACESET_V2.md, "Source inventory")."""
    from roop import consent_record
    from roop.engine3d.capabilities import bridge_capability

    now = datetime.now(timezone.utc).isoformat()
    authorized = collections.Counter(
        key for project in _project_checkpoint.list_projects()
        for key in {source for record in project.get("consent_records") or []
                    if consent_record.still_valid(record, now=now)
                    for source in (record.get("source_mapping") or {}).values()})
    sources = []
    loaded = zip(list(roop_globals.INPUT_FACESETS), _get_source_faces_info(), list(ui_globals.ui_input_thumbs))
    for index, (fs, info, thumb) in enumerate(loaded):
        local_id = _consent_source_key(info["id"])
        reason = missing_reason(fs)
        if not getattr(fs, "_thumb_token", None):
            fs._thumb_token = secrets.token_urlsafe(16)
        sources.append({
            "index": index,
            "local_id": local_id,
            "name": info["name"],
            "poses": info["poses"],
            # Only a V2 archive measures quality; an empty list means "not measured".
            "quality": [(entry.get("quality") or {}).get("score")
                        for entry in getattr(fs, "face_metadata", None) or []],
            "supported_engines": ["2d"] if info["count"] and reason is None else [],
            "missing_reason": reason,
            "content_pinned": bool(getattr(fs, "_source_sha256", None)),
            "authorization": {"scope": "project", "active_projects": authorized[local_id]},
            "thumbnail": None if thumb is None else f"/api/source/thumb/{fs._thumb_token}",
        })
    bridge = bridge_capability(bool(getattr(roop_globals.CFG, "engine3d_bridge_enabled", False)))
    return {"contract": "roop-source-inventory", "version": 1, "sources": sources,
            # Every archive the loader accepts has geometry_tier "none".
            "geometry": {"tier": "none", "active": bridge.active, "reason": bridge.reason}}


@app.get("/api/source/thumb/{token}")
def source_thumb(token: str):
    """One loaded source's thumbnail. The token lives on the loaded entry, so it dies when that is removed or rebaked."""
    for fs, thumb in zip(list(roop_globals.INPUT_FACESETS), list(ui_globals.ui_input_thumbs)):
        known = getattr(fs, "_thumb_token", None)
        if known and thumb is not None and secrets.compare_digest(known.encode(), token.encode()):
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(_shrink_for_thumb(thumb), cv2.COLOR_RGB2BGR))
            if ok:
                return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    raise HTTPException(status_code=404, detail="no such thumbnail")


@app.post("/api/source/revoke")
def source_revoke(payload: dict = Body(...)):
    revoked_index = payload.get("index")
    result = revoke_source(revoked_index)
    if result.get("status") == "ok":
        _stop_live_camera()
    if result.get("status") == "ok":
        remaining = len(roop_globals.INPUT_FACESETS)
        if remaining == 0:
            state.selected_input_face_index = 0
            state.active_target_selected_source_id = None
        else:
            if (not isinstance(revoked_index, bool) and isinstance(revoked_index, int)
                    and revoked_index < state.selected_input_face_index):
                state.selected_input_face_index -= 1
            if state.selected_input_face_index >= remaining:
                state.selected_input_face_index = remaining - 1
            state.active_target_selected_source_id = _selected_source_identity()
        with _target_context_lock:
            _save_active_target_context_locked()
    return result


@app.post("/api/source/rebake")
def source_rebake(payload: dict = Body(...)):
    return rebake_source(payload.get("index"))


@app.post("/api/source/relink")
def source_relink(payload: dict = Body(...)):
    return relink_source(
        payload.get("index"),
        payload.get("path"),
        share_mode=bool(_api_access.get_policy().share),
    )


@app.post("/api/source/cache/remove")
def source_cache_remove(payload: dict = Body(...)):
    return remove_source_cache(payload.get("index"))


@app.post("/api/source/cancel")
def source_cancel():
    return cancel_source_job()


@app.post("/api/source/refresh_thumbs")
def source_refresh_thumbs():
    """Recompute the gallery thumbnail for each loaded multi-angle faceset to the
    most frontal face, without needing to clear + reload the source."""
    for idx, fs in enumerate(roop_globals.INPUT_FACESETS):
        refs = getattr(fs, "ref_images", None) or []
        if not refs:
            continue
        crop = _frontal_crop_from_images(refs)
        if crop is not None and idx < len(ui_globals.ui_input_thumbs):
            ui_globals.ui_input_thumbs[idx] = util.convert_to_gradio(crop)
    return _source_faces_payload()


# ── Faceset library (persistent, named .fsz facesets) ─────────────────────────
# The library is a real folder on disk holding named `<name>.fsz` facesets plus a
# `<name>.png` thumbnail sidecar for instant previews. Facesets saved here survive
# restarts so sources never need re-uploading, can be renamed/exported/imported,
# and — by pointing the folder at OneDrive/Dropbox/Google Drive (Settings →
# "Faceset library folder") — sync across devices automatically.













































# ── Target media ─────────────────────────────────────────────────────────────
def _is_usable_target(path):
    """Exactly what the pipeline itself will accept as a target.

    Asked of roop.utilities rather than of a list of extensions kept here. A
    private list is guaranteed to drift: it started out missing .ts, .mts and
    .mxf — all of which /api/target/add would have taken happily, because an
    upload is never checked at all — so the path route would have been the
    stricter of the two ways to add the same file.

    is_image() deliberately returns False for animated GIF and WebP, which ARE
    valid targets; _refresh_target_frames makes the same three-way test.
    """
    return (util.is_video(path) or util.is_image(path)
            or path.lower().endswith('.gif') or util.is_animated_webp(path))


def _resolve_user_path(raw):
    """Turn a path the user handed us into the absolute path it MEANT.

    `os.path.abspath` alone resolves a relative path against the working
    directory, which for this backend is `app/` — start_react.js runs
    `python run.py` with `path: "app"`. But everything a person is likely to
    name relatively lives one level UP, at the project root: the launcher
    scripts, `output/`, and `.pinokio-temp/`, the directory Pinokio's own
    browser writes dropped and pasted files into. A path typed or pasted as
    `.pinokio-temp/image_10.png` therefore resolved to `app/.pinokio-temp/...`,
    which does not exist, and came back "not a file on this machine" while the
    file sat on disk a directory away. Confirmed against the running backend.

    NOT the cause of any reported failure. This was written while chasing
    "cannot create a recoverable project" (that was `_json_default`, see
    project_checkpoint.py) on the strength of a path that turned out to be
    Pinokio's name for a SCREENSHOT the user pasted into a chat, not a path
    the UI had ever sent. Whether FileDrop's `onPaths` can produce a relative
    path at all is unverified — Electron's `File.path` is absolute. So: a real
    wrong-root defect on the "add by path" box, with no observed reproduction
    through the drop zone. Do not read the drop zone into it.

    A relative path is tried against each root it could plausibly be relative
    to, most specific claim first — the working directory (a path typed into
    "add by path" means what a shell in that directory would mean), then this
    file's own `app/` directory, then the project root. The same three roots
    /api/file already names for this directory, resolved from __file__ rather
    than from the working directory so they land in the same place however the
    process was started.

    An absolute path is returned untouched. If no candidate exists the plain
    abspath is returned, so the caller's "not a file" rejection still names the
    path in the form the user would recognise.
    """
    text = os.path.expanduser(str(raw).strip().strip('"'))
    if os.path.isabs(text):
        return os.path.abspath(text)
    app_dir = os.path.dirname(os.path.abspath(__file__))
    for root in (os.getcwd(), app_dir, os.path.dirname(app_dir)):
        candidate = os.path.abspath(os.path.join(root, text))
        if os.path.isfile(candidate):
            return candidate
    return os.path.abspath(text)


def _check_decode_limits_for_image(path: str) -> None:
    """Check image headers and animation cost before decoding or frame extraction."""
    from roop import consent_record
    from PIL import Image

    try:
        file_bytes = os.path.getsize(path)
    except OSError:
        file_bytes = None
    if (file_bytes is not None
            and file_bytes > consent_record.DECODE_LIMITS["max_file_bytes"]):
        raise _safe_paths.UploadRejected(f"{os.path.basename(path)!r}: file size exceeds limit")

    try:
        with Image.open(path) as image:
            w, h = image.size
            frames = getattr(image, "n_frames", 1)      # Pillow gives JPEG and BMP no n_frames
            duration_s = 1.0
            if isinstance(frames, bool) or not isinstance(frames, int) or frames <= 0:
                raise ValueError("invalid frame count")
            if frames > 1:
                if frames > consent_record.DECODE_LIMITS["max_frames"]:
                    raise _safe_paths.UploadRejected(
                        f"{os.path.basename(path)!r}: frame count exceeds limit")
                duration_ms = 0.0
                for index in range(frames):
                    image.seek(index)
                    raw_duration = image.info.get("duration")
                    if raw_duration is None:
                        frame_duration_ms = 100.0  # match animated WebP playback fallback
                    else:
                        frame_duration_ms = float(raw_duration)
                        if not math.isfinite(frame_duration_ms) or frame_duration_ms < 0:
                            raise ValueError("invalid frame duration")
                        if frame_duration_ms == 0:
                            frame_duration_ms = 100.0
                    duration_ms += frame_duration_ms
                duration_s = duration_ms / 1000.0
    except _safe_paths.UploadRejected:
        raise
    except Exception as exc:
        raise _safe_paths.UploadRejected(
            f"{os.path.basename(path)!r}: image metadata missing or invalid") from exc
    reason = consent_record.check_decode_limits(
        width=w, height=h, frames=frames, duration_s=duration_s, file_bytes=file_bytes)
    if reason is None and frames > 1 and path.lower().endswith(".webp"):
        reason = consent_record.check_animated_webp_bgr_peak(
            width=w, height=h, frames=frames)
    if reason:
        raise _safe_paths.UploadRejected(f"{os.path.basename(path)!r}: {reason}")


def _check_decode_limits_for_target(path: str) -> None:
    """Refuse image/animation/video metadata above the shared decode ceilings."""
    if not util.is_video(path):
        # Pillow handles static and animated GIF/WebP, while is_image() deliberately
        # returns False for animations. Check the file once through the shared helper.
        if (path.lower().endswith((".gif", ".webp")) or util.is_image(path)):
            _check_decode_limits_for_image(path)
        return
    from roop import consent_record
    from roop.capturer import _probe_video
    info = _probe_video(path) or {}
    w, h, fps, frames = info.get("w"), info.get("h"), info.get("fps"), info.get("frames")
    try:
        duration_s = float(frames) / float(fps)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        duration_s = None
    try:
        file_bytes = os.path.getsize(path)
    except OSError:
        file_bytes = None
    reason = consent_record.check_decode_limits(
        width=w, height=h, frames=frames, duration_s=duration_s, file_bytes=file_bytes)
    if reason:
        raise _safe_paths.UploadRejected(f"{os.path.basename(path)!r}: {reason}")


@app.post("/api/target/add_path")
def target_add_path(payload: dict = Body(...)):
    """Add targets that are ALREADY on this machine, by path — no upload.

    The server runs on 127.0.0.1, on the same disk as the media. Posting a
    4 GB video to it over HTTP and then writing a second 4 GB copy into
    temp/ (which is what /api/target/add does, via _save_upload) is pure
    waste: it costs minutes of transfer and doubles the disk footprint of
    every clip, to arrive at a file the process could simply have opened.

    Referencing the original also means the file is not silently duplicated
    when you re-add it later, and the run history's target name is the real
    one rather than a temp copy.

    On loopback a path may name any regular file on this machine -- that is
    the feature -- but it is resolved with realpath, a UNC path is refused
    (opening one sends the machine's credentials to that server), and the
    content must match the extension. In share mode the caller is on another
    machine, so the path must lie inside the allowed roots like everywhere
    else (safe_paths). The remaining checks catch MISTAKES: a directory, a
    typo, or a .txt would otherwise be appended and fail much later, mid-render.
    """
    raw = payload.get("paths") or []
    if isinstance(raw, str):
        raw = [raw]

    with _target_context_lock:
        _save_active_target_context_locked()
    first_new = len(list_files_process)
    added, rejected = [], []
    share = _api_access.get_policy().share
    for p in raw:
        if not isinstance(p, str) or _safe_paths.is_unc(p):
            rejected.append({"path": p, "why": "network (UNC) paths are not accepted"})
            continue
        path = _resolve_user_path(p)
        if share:
            path = _safe_paths.confine_file(path) or ""
            if not path:
                rejected.append({"path": p, "why": "outside the allowed folders (share mode)"})
                continue
        else:
            path = os.path.realpath(path)
            if _safe_paths.is_unc(path):
                rejected.append({"path": p, "why": "network (UNC) paths are not accepted"})
                continue
        if not os.path.isfile(path):
            rejected.append({"path": p, "why": "not a file on this machine"})
            continue
        if not _is_usable_target(path) or not _safe_paths.check_magic(path):
            rejected.append({"path": p, "why": "not a supported image or video"})
            continue
        try:
            _check_decode_limits_for_target(path)
        except _safe_paths.UploadRejected:
            del list_files_process[first_new:]  # drop this request's earlier entries too
            raise
        entry = ProcessEntry(path, 0, 0, 0)
        _ensure_target_media_id(entry)
        list_files_process.append(entry)
        added.append(path)

    # Nothing landed — leave the selection alone. Unlike the upload route, this
    # one can legitimately add zero entries (every path was a typo), and the
    # expression below would then read `first_new == len(...)` and fall to 0,
    # yanking the user off the target they were working on as the reward for
    # mistyping a path.
    if not added:
        out = _target_list_payload()
        out["added"] = []
        out["rejected"] = rejected
        return out

    for i in range(first_new, len(list_files_process)):
        _refresh_target_frames(i)
    state.selected_target_index = first_new
    _activate_target_media(index=first_new, refresh=False)
    out = _target_list_payload()
    out["added"] = added
    out["rejected"] = rejected
    return out


@app.post("/api/target/add")
def target_add(files: list[UploadFile] = File(...)):
    with _target_context_lock:
        _save_active_target_context_locked()
    first_new = len(list_files_process)
    _safe_paths.check_count(files, ("image", "video"))
    saved = []
    try:
        for f in files:
            saved.append(_save_upload(f, kinds=("image", "video")))
            _check_decode_limits_for_target(saved[-1])
    except (HTTPException, _safe_paths.UploadRejected):      # one refused file refuses the whole drop, so none may stay
        for path in saved:
            try:
                os.remove(path)
            except OSError:
                pass
        raise
    for path in saved:
        entry = ProcessEntry(path, 0, 0, 0)
        _ensure_target_media_id(entry)
        list_files_process.append(entry)
    # Refresh every new entry (not just index 0) so videos report their real
    # frame count/fps immediately — the UI's auto-queue and labels rely on it.
    for i in range(first_new, len(list_files_process)):
        _refresh_target_frames(i)
    state.selected_target_index = first_new if first_new < len(list_files_process) else 0
    if list_files_process:
        _activate_target_media(index=state.selected_target_index, refresh=False)
    return _target_list_payload()


def _refresh_target_frames(idx):
    if idx >= len(list_files_process):
        return
    entry = list_files_process[idx]
    filename = entry.filename
    if util.is_video(filename) or filename.lower().endswith("gif") or util.is_animated_webp(filename):
        total = get_video_frame_total(filename) or 1
        # Animated WebP is detected too: utilities.detect_fps has a PIL path that
        # derives the rate from the frame durations. Skipping it here left a .webp
        # inheriting whatever fps the PREVIOUS target happened to have, so the
        # render came out at the wrong speed.
        try:
            state.current_video_fps = util.detect_fps(filename)
        except Exception as _degrade_error:
            _swallowed("api.py:1375", _degrade_error, "fallback continued")
            state.current_video_fps = 30
        entry.fps = state.current_video_fps
    else:
        total = 1
        entry.fps = 0
    entry.total_frames = total
    entry.width = entry.height = 0
    if os.path.isfile(entry.filename) and not util.is_video(entry.filename):
        try:
            from PIL import Image
            with Image.open(entry.filename) as img:  # the header only
                entry.width, entry.height = img.size
        except Exception as _degrade_error:
            _swallowed("api.py:target_size", _degrade_error, "size unknown")
    if os.path.isfile(entry.filename) and util.is_video(entry.filename):
        try:
            from roop.capturer import _probe_video
            pinfo = _probe_video(entry.filename) or {}
            entry.width, entry.height = int(pinfo.get("w") or 0), int(pinfo.get("h") or 0)
            entry.color_badge = pinfo.get("color_badge", "")
            entry.bit_depth = pinfo.get("bit_depth", 8)
            entry.pix_fmt = pinfo.get("pix_fmt", "")
        except Exception:
            pass
    # Keep the user's trim markers on re-select; only (re)initialise when unset
    # or out of range.
    if not getattr(entry, 'endframe', None) or entry.endframe > total:
        entry.endframe = total
    if getattr(entry, 'startframe', 0) > total:
        entry.startframe = 0


def _target_entry_dict(entry):
    media_id = _ensure_target_media_id(entry)
    total = getattr(entry, "total_frames", 0) or entry.endframe or 1
    # No _target_context_lock here: _run_swap holds it for the whole render,
    # and waiting on it blocked /api/state until the job finished. A render
    # cannot switch the active target, so these two reads stay consistent.
    has_target_faces = (bool(roop_globals.TARGET_FACES) if media_id == state.active_target_media_id
                        else _target_contexts.has_target_faces(media_id))
    return {
        # `media_id` is the identity used by target contexts, queues, and the
        # React key.  The numeric index remains a transport/UI position only.
        "id": media_id,
        "media_id": media_id,
        "name": os.path.basename(entry.filename),
        # A persisted workspace can outlive a removable target file. Expose
        # this cheap availability bit so clients do not deliberately request
        # a thumbnail that the preview endpoint must correctly return as 404.
        "preview_available": os.path.isfile(entry.filename),
        "has_target_faces": has_target_faces,
        # startframe/endframe: the engine's own values - a 0-based seek (CAP_PROP_POS_FRAMES) and an
        # exclusive end; the render covers [startframe, endframe). start_frame/end_frame: the same range
        # in the frames every client shows and /api/preview decodes - 1-based, inclusive - which is also
        # what /api/target/set_frame takes and what a queue job's frame_start/frame_end mean.
        "startframe": entry.startframe,
        "endframe": entry.endframe,
        "start_frame": int(entry.startframe or 0) + 1,
        "end_frame": entry.endframe,
        "frames": total,
        "fps": entry.fps or 0,
        # The media's own size, 0 when unknown. /api/target/frame may send a reduced picture; masks and zones are
        # read in these pixels, so the client needs the real size to place them.
        "width": getattr(entry, "width", 0) or 0,
        "height": getattr(entry, "height", 0) or 0,
        "color_badge": getattr(entry, "color_badge", None) or "",
        "bit_depth": getattr(entry, "bit_depth", 8),
        "pix_fmt": getattr(entry, "pix_fmt", ""),
    }


def _target_list_payload():
    targets = [_target_entry_dict(entry) for entry in list_files_process]
    return {"targets": targets, "selected_target_index": state.selected_target_index,
            "target_media_id": getattr(state, "active_target_media_id", None),
            "fps": state.current_video_fps}


@app.post("/api/target/select")
def target_select(payload: dict = Body(...)):
    with _target_context_lock:
        idx, media_id = _target_index_for_ref(payload)
        if idx is None or media_id is None:
            return JSONResponse(status_code=404, content={
                "message": "target media is no longer loaded",
                "target_media_id": payload.get("target_media_id"),
            })
        try:
            # Refresh before switching the globals.  A missing/corrupt B thus
            # leaves A's active identity context intact.
            _refresh_target_frames(idx)
        except Exception as exc:
            _swallowed("api.py:1882", exc, "target load failed")
            return JSONResponse(status_code=409, content={
                "message": f"could not load target media: {exc}",
                "target_media_id": media_id,
                "target_load_failed": True,
            })
        selected_face = payload.get("selected_target_face_index")
        if selected_face is not None:
            try:
                state.selected_target_face_index = max(0, int(selected_face))
            except (TypeError, ValueError):
                state.selected_target_face_index = 0
        _activate_target_media(index=idx, media_id=media_id, refresh=False)
        _save_active_target_context_locked()
        return {**_target_list_payload(), **_target_context_payload()}


@app.post("/api/target/remove")
def target_remove(payload: dict = Body(...)):
    """Remove a single target media item from the queue."""
    with _target_context_lock:
        idx, media_id = _target_index_for_ref(payload)
        if idx is None or media_id is None:
            return JSONResponse(status_code=404, content={"message": "target media is no longer loaded"})
        _save_active_target_context_locked()
        list_files_process.pop(idx)
        _target_contexts.remove(media_id)
        _selection_versions.pop(str(media_id), None)
        # Do not let the next surviving-target activation save the just-removed
        # active globals back under A's deleted id.  That would resurrect A's
        # context and is especially easy to hit when removing the last/selected
        # item before uploading a replacement into the same array position.
        if media_id == getattr(state, "active_target_media_id", None):
            state.active_target_media_id = None
        if not list_files_process:
            state.selected_target_index = 0
            state.active_target_media_id = None
            state.selected_target_face_index = 0
            _clear_active_target_globals_locked()
            return {**_target_list_payload(), **_target_context_payload()}

        old_selected = state.selected_target_index
        if idx < old_selected:
            new_selected = old_selected - 1
        elif idx == old_selected:
            new_selected = min(old_selected, len(list_files_process) - 1)
        else:
            new_selected = old_selected
        new_selected = max(0, min(new_selected, len(list_files_process) - 1))
        state.selected_target_index = new_selected
        _refresh_target_frames(new_selected)
        # Always activate by the surviving entry's id.  This is deliberately
        # done even when the removed target was not selected, so a stale active
        # id can never survive a queue mutation.
        _activate_target_media(index=new_selected, refresh=False)
        return {**_target_list_payload(), **_target_context_payload()}


@app.post("/api/target/clear")
def target_clear():
    with _target_context_lock:
        _save_active_target_context_locked()
        list_files_process.clear()
        _target_contexts.clear()
        _selection_versions.clear()
        state.selected_target_index = 0
        state.active_target_media_id = None
        state.selected_target_face_index = 0
        _clear_active_target_globals_locked()
        return {**_target_list_payload(), **_target_context_payload()}


@app.post("/api/target/set_frame")
def target_set_frame(payload: dict = Body(...)):
    """Set start/end frame of the selected target (Set as Start / End)."""
    idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    # `frame` is a 1-based, inclusive frame - the one on screen when the user sets In or Out. The engine
    # stores In as a 0-based seek, so In f -> startframe f-1; Out f -> endframe f (exclusive 0-based end).
    # Storing In raw made every render start one frame after the In point the user picked.
    which = payload.get("which", "start")
    try:
        frame = int(payload.get("frame", 1))
    except (TypeError, ValueError):
        return JSONResponse(status_code=400, content={"message": "frame must be an integer"})
    if idx < 0 or idx >= len(list_files_process):
        return _target_list_payload()
    entry = list_files_process[idx]
    total = getattr(entry, "total_frames", 0) or entry.endframe or 0
    frame = max(0, frame)
    if which == "end":
        frame = max(1, frame)
    # A mark set past the other one RELEASES the other one (the NLE convention): In after Out moves Out to
    # the clip's end, Out before In moves In to the start. Clamping instead discarded the mark the user
    # set: with Out at 31, In at 86 stored In 31 and a 1-frame range while the client logged "in = 86".
    if idx < len(list_files_process):
        if which == "start":
            seek = max(0, frame - 1)
            if total:
                seek = min(seek, total - 1)
            if entry.endframe and seek >= entry.endframe:
                entry.endframe = total if total and total > seek else seek + 1
            entry.startframe = seek
        else:
            if total:
                frame = min(frame, total)
            if frame <= entry.startframe:
                entry.startframe = 0
            entry.endframe = frame
    return _target_list_payload()


def _frame_identity(filename: str) -> str:
    """Cheap content identity for a target file — path, size and mtime. Enough to
    build an ETag with, and it costs a stat rather than a decode."""
    try:
        st = os.stat(filename)
        return f"{filename}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return filename


def _frame_etag(filename: str, frame: int, width: int, fmt: str, quality: int) -> str:
    """Identity of one ENCODED still. Covers the file (path, size, mtime) and
    every parameter that changes the bytes, so it doubles as an HTTP validator
    and as the key of the encoded-response cache below."""
    return 'W/"' + hashlib.sha1(
        f"{_frame_identity(filename)}:{frame}:{width}:{fmt}:{quality}".encode("utf-8")
    ).hexdigest() + '"'


# Encoded stills, keyed by their ETag. The capturer caches decoded frames, which
# removes the seek; this removes the resize-and-encode on top of it, so a frame
# the UI has already asked for comes back in about a millisecond instead of
# fifteen.
#
# Bounded by BYTES, not by entry count: a 200px filmstrip still is ~8 KB but a
# full-resolution 4K one is ~1.5 MB, so any fixed number of entries is either
# uselessly small for the first or hundreds of megabytes for the second.
_ENCODED_CACHE_BYTES = 64 * 1024 * 1024
_encoded_cache = OrderedDict()          # tag -> (bytes, media_type)
_encoded_cache_used = 0
_encoded_cache_lock = threading.Lock()


def _encoded_get(tag: str):
    with _encoded_cache_lock:
        hit = _encoded_cache.get(tag)
        if hit is not None:
            _encoded_cache.move_to_end(tag)
        return hit


def _encoded_put(tag: str, data: bytes, media: str):
    global _encoded_cache_used
    if not data or len(data) > _ENCODED_CACHE_BYTES:
        return
    with _encoded_cache_lock:
        old = _encoded_cache.pop(tag, None)
        if old is not None:
            _encoded_cache_used -= len(old[0])
        _encoded_cache[tag] = (data, media)
        _encoded_cache_used += len(data)
        while _encoded_cache_used > _ENCODED_CACHE_BYTES and len(_encoded_cache) > 1:
            _, evicted = _encoded_cache.popitem(last=False)
            _encoded_cache_used -= len(evicted[0])


def _encode_frame(frame_img, width: int, fmt: str, quality: int = 90):
    """Downscale-then-encode used by every raw-frame endpoint. Returns
    (bytes, media_type) or (None, None)."""
    if width and width > 0 and frame_img.shape[1] > width:
        h = max(1, round(frame_img.shape[0] * width / frame_img.shape[1]))
        frame_img = cv2.resize(frame_img, (width, h), interpolation=cv2.INTER_AREA)
    if fmt == "png":
        ok, buf = cv2.imencode(".png", frame_img)
        media = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", frame_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        media = "image/jpeg"
    if not ok:
        return None, None
    return buf.tobytes(), media


def _preview_decode(path: str, frame: int, cancel=None):
    """The provider's decoder. `get_video_frame` is looked up at CALL time, and `cancel` is passed only when
    there is one, so callers (and tests) that replace get_video_frame with a two-argument stand-in work."""
    if cancel is not None:
        return get_video_frame(path, frame, cancel=cancel)
    return get_video_frame(path, frame)


# Interactive HTTP frame requests (#/faceswap and #/extras: raw frame, loupe, split wipe, diff map, filmstrip)
# go through this and never wait longer than its deadline; see roop/preview_provider.py.
_preview_frames = _preview_provider.InteractiveFramePreviewProvider(decode=_preview_decode)


def _preview_timeout_response(exc, **extra):
    """503 Busy for a frame that did not arrive inside the provider's deadline: the same shape as
    `_preview_busy_response`, which the React frame requester reads as "ask again", not as a failure.
    The decode keeps running and lands in the cache, so the retry is normally a hit."""
    ms = int(getattr(exc, "retry_after_ms", _preview_provider.RETRY_AFTER_MS))
    return JSONResponse(status_code=503, headers={"Retry-After": str(max(1, round(ms / 1000))),
                                                  "Cache-Control": "no-store"},
                        content={"status": "busy", "busy": True, "stage": "decode",
                                 "retry_after_ms": ms,
                                 "message": "The frame decoder did not answer in time; retry shortly.", **extra})


def _read_target_frame(filename: str, frame: int, cancel=None, deadline_s=None):
    if util.is_video(filename) or filename.lower().endswith("gif") or util.is_animated_webp(filename):
        return _preview_frames.get_frame(filename, frame, cancel=cancel, deadline_s=deadline_s)
    return get_image_frame(filename)


def _still(filename: str, frame: int, width: int, fmt: str, quality: int, cancel=None, deadline_s=None):
    """One encoded still, from cache when we have it. Returns (tag, data, media);
    data is None when the frame could not be read. Raises FrameSuperseded when
    `cancel` says a newer frame was asked for while this one waited its turn, and
    `preview_provider.PreviewTimeout` when no frame arrived inside the deadline."""
    tag = _frame_etag(filename, frame, width, fmt, quality)
    hit = _encoded_get(tag)
    if hit is not None:
        return tag, hit[0], hit[1]
    args = (filename, frame) if cancel is None else (filename, frame, cancel)
    frame_img = _read_target_frame(*args, **({} if deadline_s is None else {"deadline_s": deadline_s}))
    if frame_img is None:
        return tag, None, None
    data, media = _encode_frame(frame_img, width, fmt, quality)
    if data is not None:
        _encoded_put(tag, data, media)
    return tag, data, media


# ── Scrub-time previews ──────────────────────────────────────────────────────
# While the playhead is being dragged the client asks for `scrubbing=1`: a proxy
# frame (at most 720 px tall) as a binary JPEG at quality 85. The frame it settles
# on is asked for again without the flag, at full size. Both ride the same
# cache-by-ETag path as every other still; the flag only changes the width and the
# quality that go into the key.
_SCRUB_MAX_HEIGHT = 720
_SCRUB_JPEG_QUALITY = 85
# The filmstrip decodes up to 64 stills in ONE request; this is its whole budget (the client gives up at 15 s).
_GRID_BUDGET_S = 8.0

# Newest `frame_seq_id` seen per target index, and when. The client numbers its
# frame requests (wall-clock ms, so two tabs order correctly); a request that
# reaches the decoder after a NEWER one for the same target has arrived is dead
# work -- the client has aborted it and nobody will look at the picture -- so it is
# refused instead of decoded. An entry older than _SEQ_FRESH_S is ignored: a
# client clock that stepped backwards must not be able to wedge previews.
_SEQ_FRESH_S = 2.0
_frame_seq_lock = threading.Lock()
_frame_seq_latest = {}      # target index -> (newest seq, time.monotonic() when seen)


def _note_frame_seq(index: int, seq: int) -> None:
    if seq < 0:
        return
    with _frame_seq_lock:
        seen = _frame_seq_latest.get(index)
        if seen is None or seq >= seen[0] or time.monotonic() - seen[1] > _SEQ_FRESH_S:
            _frame_seq_latest[index] = (seq, time.monotonic())


def _frame_seq_superseded(index: int, seq: int) -> bool:
    """True when a newer frame request for this target has been seen."""
    if seq < 0:
        return False
    with _frame_seq_lock:
        seen = _frame_seq_latest.get(index)
    return seen is not None and seen[0] > seq and time.monotonic() - seen[1] <= _SEQ_FRESH_S


def _scrub_width(filename: str, width: int) -> int:
    """Width that keeps a scrub proxy at most _SCRUB_MAX_HEIGHT tall, never larger than a
    width the caller asked for. 0 (no downscale) when the source is already small enough."""
    if not util.is_video(filename):
        return width
    from roop.capturer import _probe_video
    info = _probe_video(filename)
    if not info or not info.get("w") or not info.get("h") or info["h"] <= _SCRUB_MAX_HEIGHT:
        return width
    cap = max(2, round(_SCRUB_MAX_HEIGHT * info["w"] / info["h"]))
    return min(width, cap) if width and width > 0 else cap


@app.get("/api/target/preview")
def target_preview(request: Request, index: int = 0, frame: int = 1, width: int = 0,
                   fmt: str = "jpg", quality: int = 90, scrubbing: bool = False,
                   frame_seq_id: int = -1):
    """Return the raw target frame (no swap).

    Defaults to JPEG — PNG encode of an HD/4K frame is 5-10x slower and much
    larger, which made timeline scrubbing feel sluggish. Pass fmt=png for a
    lossless frame, width=N for a server-side downscale (storyboard / hover
    thumbnails don't need full-resolution frames).

    Answers conditional requests. A given (file, frame, width, format) is always
    the same picture, so the browser is told it may reuse what it has; scrubbing
    back across frames it has already shown then costs nothing at all, and the
    revalidation that does happen is answered from a stat rather than a decode.
    The validator covers the file's size and mtime, so a target replaced on disk
    (or a different clip landing on the same list index) still re-renders."""
    if index < 0 or index >= len(list_files_process):
        return JSONResponse(status_code=404, content={"message": "no target"})
    filename = list_files_process[index].filename
    quality = max(30, min(int(quality), 100))
    if scrubbing:
        # Proxy frame for a drag: JPEG at 85, at most 720 px tall (see _SCRUB_MAX_HEIGHT).
        fmt, quality = "jpg", _SCRUB_JPEG_QUALITY
        width = _scrub_width(filename, width)
    _note_frame_seq(index, frame_seq_id)

    etag = _frame_etag(filename, frame, width, fmt, quality)
    # `no-cache` (revalidate, don't blind-trust) rather than a max-age: the list
    # index in the URL can come to mean a different file, and a stale first frame
    # of the wrong clip is exactly the kind of bug that reads as "the timeline is
    # broken". The ETag makes the revalidation free.
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)

    busy = _preview_busy_response(cached=_encoded_get(etag) is not None)
    if busy is not None:
        return busy
    superseded = (lambda: _frame_seq_superseded(index, frame_seq_id)) if frame_seq_id >= 0 else None
    if superseded is not None and superseded():
        return JSONResponse(status_code=409, content={"superseded": True, "message": "a newer frame was requested"})
    try:
        _, data, media = _still(filename, frame, width, fmt, quality, superseded)
    except FrameSuperseded:
        return JSONResponse(status_code=409, content={"superseded": True, "message": "a newer frame was requested"})
    except _preview_provider.PreviewTimeout as exc:
        return _preview_timeout_response(exc)
    if data is None:
        return JSONResponse(status_code=404, content={"message": "no frame"})
    if util.is_video(filename):
        from roop.capturer import _probe_video
        vinfo = _probe_video(filename)
        if vinfo:
            headers["X-Video-Sar"] = str(vinfo.get("sar_val", 1.0))
            headers["X-Video-Dar"] = str(vinfo.get("dar_val", 0.0))
            if vinfo.get("color_badge"):
                headers["X-Video-Color-Badge"] = str(vinfo.get("color_badge"))
    return Response(content=data, media_type=media, headers=headers)


@app.get("/api/target/preview_grid")
def target_preview_grid(index: int = 0, frames: str = "", width: int = 200,
                        quality: int = 78):
    """Return an ARBITRARY set of frames in ONE response (the timeline's
    filmstrip).

    The strip is twelve stills spread across the visible range, and it was twelve
    separate GETs — which is not just twelve round trips but twelve requests
    competing for the browser's six connections to this origin, so the filmstrip
    could hold up the one request that matters: the frame the playhead is on.

    Decode order is ascending regardless of the order asked for, because the
    capturer walks forward cheaply but seeks expensively; the response is in the
    order requested. Body is the same length-prefixed stream preview_seq uses:
        [4-byte big-endian JPEG length][JPEG bytes] ... repeated
    A zero length means that frame could not be read — the client keeps its
    place in the sequence rather than shifting every later still onto the wrong
    slot."""
    if index < 0 or index >= len(list_files_process):
        return JSONResponse(status_code=404, content={"message": "no target"})
    filename = list_files_process[index].filename
    wanted = []
    for part in (frames or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            wanted.append(int(part))
        except ValueError:
            continue
    if not wanted:
        return JSONResponse(status_code=400, content={"message": "no frames"})
    wanted = wanted[:64]
    quality = max(30, min(int(quality), 95))
    width = max(16, int(width)) if width else 200
    busy = _preview_busy_response(cached=all(
        _encoded_get(_frame_etag(filename, f, width, "jpg", quality)) is not None for f in set(wanted)))
    if busy is not None:
        return busy

    encoded = {}
    uncached = []
    for f in sorted(set(wanted)):
        tag = _frame_etag(filename, f, width, "jpg", quality)
        hit = _encoded_get(tag)
        if hit is not None:
            encoded[f] = hit[0]
        else:
            uncached.append(f)

    if uncached and util.is_video(filename):
        try:
            from roop.video_io_hw import hw_io_wanted, _load_nvc, require_nvdec_support, telemetry
            if hw_io_wanted():
                nvc, torch = _load_nvc()
                f_to_idx = {f: max(0, f - 1) for f in uncached}
                sorted_indices = sorted(set(f_to_idx.values()))
                require_nvdec_support(filename, nvc)   # an unsupported stream aborts the process
                dec = nvc.CreateSimpleDecoder(
                    str(filename), 0, 0, 0, True, 0, 0, False, 1, nvc.OutputColorType.RGBP
                )
                meta = dec.get_stream_metadata()
                num_frames = int(getattr(meta, "num_frames", 0) or 0)
                if num_frames > 0:
                    sorted_indices = [min(idx, num_frames - 1) for idx in sorted_indices]
                batch_decoded = dec.get_batch_frames_by_index(sorted_indices)

                idx_to_frame = {}
                if len(batch_decoded) == len(sorted_indices):
                    idx_to_frame = {idx: dec_frame for idx, dec_frame in zip(sorted_indices, batch_decoded)}

                for f in uncached:
                    target_idx = f_to_idx[f]
                    if num_frames > 0:
                        target_idx = min(target_idx, num_frames - 1)
                    dec_frame = idx_to_frame.get(target_idx)
                    if dec_frame is not None:
                        t = torch.from_dlpack(dec_frame)
                        h_in, w_in = t.shape[1], t.shape[2]
                        if width and width > 0 and w_in > width:
                            h_out = max(1, round(h_in * width / w_in))
                            t_down = torch.nn.functional.interpolate(
                                t.unsqueeze(0).float(),
                                size=(h_out, width),
                                mode="bilinear",
                                align_corners=False
                            )[0].clamp(0, 255).byte()
                            w_eff = width
                        else:
                            t_down = t
                            h_out = h_in
                            w_eff = w_in
                        bgr = t_down[[2, 1, 0], :, :].permute(1, 2, 0).contiguous().cpu().numpy()
                        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
                        if ok:
                            data = buf.tobytes()
                            encoded[f] = data
                            tag = _frame_etag(filename, f, width, "jpg", quality)
                            _encoded_put(tag, data, "image/jpeg")
                            telemetry.note_decoded(h_out * w_eff * 3, device=True)
        except Exception as exc:
            _swallowed("api.py:target_preview_grid_hw", exc, "HW filmstrip downscale failed; falling back to CPU")

    # One budget for the whole strip, not one deadline per frame: 64 stalled frames at the per-frame deadline
    # would be 128 s against the client's 15 s. What did not arrive in time goes out as a zero-length slot
    # (the client keeps its place); if NOTHING arrived the answer is "busy, ask again", not an empty strip.
    budget_end = time.monotonic() + _GRID_BUDGET_S
    timed_out = None
    for f in uncached:
        if f not in encoded:
            remaining = budget_end - time.monotonic()
            if remaining <= 0:
                break
            try:
                _, data, _media = _still(filename, f, width, "jpg", quality, deadline_s=remaining)
            except _preview_provider.PreviewTimeout as exc:
                timed_out = exc
                break
            if data is not None:
                encoded[f] = data
    if timed_out is not None and not any(encoded.get(f) for f in wanted):
        return _preview_timeout_response(timed_out)

    parts = []
    for f in wanted:
        data = encoded.get(f, b"")
        parts.append(len(data).to_bytes(4, "big"))
        parts.append(data)
    # Whole, never StreamingResponse(BytesIO): that sends one chunk per newline byte, thousands in a JPEG.
    return Response(b"".join(parts), media_type="application/octet-stream")


@app.get("/api/target/scene_cuts")
def target_scene_cuts(index: int = None, media_id: str = None):
    """Return detected scene cut frame numbers for the active (or specified) target."""
    target_index, resolved_id = _target_index_for_ref(index=index, media_id=media_id)
    if target_index is None or target_index < 0 or target_index >= len(list_files_process):
        return JSONResponse(status_code=404, content={"message": "no target"})
    filename = list_files_process[target_index].filename
    scene_cuts = []
    try:
        from roop.face_bank import get_face_bank
        bank = get_face_bank()
        bank_path = getattr(bank, "last_video_path", None)
        if bank_path and os.path.abspath(str(bank_path)) == os.path.abspath(str(filename)):
            scene_cuts = sorted(int(frame) for frame in getattr(bank, "scene_cuts", set()) or set())
    except Exception as exc:
        _swallowed("api.py:target_scene_cuts", exc, "scene_cuts query error")
    return {
        "target_media_id": resolved_id,
        "scene_cuts": scene_cuts,
    }


@app.get("/api/target/timeline_tracks")
def target_timeline_tracks(index: int = None, media_id: str = None, threshold: float = None):
    """Everything the timeline's lanes read for one target, in UI numbering (1-based, absolute).

    ``scene_cuts``  first frame of each new shot, from the Face Bank scan (empty until it has run on
                    THIS video).
    ``presence``    per person, the frame intervals they were seen in - SAMPLED, one look every
                    ``sample_stride`` frames; ``presence_source`` says where it came from.
    ``render``      the last run's Stage 1 face-free ranges and Stage 2 planned smart-skip reuse
                    frames, and whether they belong to this video (``video_matches``).
    ``identity_confidence``  per person, how far inside the match threshold each SAMPLED detection
                    sat (1 = identical, 0 = at the threshold) and which samples are amber - close to
                    the threshold, or barely ahead of the next person. The threshold is the caller's
                    ``threshold`` (the UI sends its current match distance), else the configured one.
                    Measured against the Face Bank's own cluster means, so it is the same SAMPLED
                    estimate as ``presence``, not the render's per-frame matcher.
    Nothing is invented: a lane with no data gets an empty list and a source of ``"none"``.
    """
    target_index, resolved_id = _target_index_for_ref(index=index, media_id=media_id)
    if target_index is None or target_index < 0 or target_index >= len(list_files_process):
        return JSONResponse(status_code=404, content={"message": "no target"})
    entry = list_files_process[target_index]
    filename = entry.filename
    try:
        match_threshold = float(threshold) if threshold is not None else float(
            getattr(roop_globals.CFG, "max_face_distance", 0.75))
    except (TypeError, ValueError):
        match_threshold = 0.75
    if not (match_threshold > 0.0):
        match_threshold = 0.75
    out = {"target_media_id": resolved_id, "scene_cuts": [], "presence": [], "presence_source": "none",
           "sample_stride": 0, "render": _timeline_tracks.render_maps(filename),
           "identity_confidence": [], "identity_confidence_source": "none",
           "identity_threshold": match_threshold}
    try:
        from roop.face_bank import get_face_bank
        bank = get_face_bank()
        bank_path = getattr(bank, "last_video_path", None)
        if bank_path and os.path.abspath(str(bank_path)) == os.path.abspath(str(filename)):
            total = int(getattr(entry, "total_frames", 0) or getattr(bank, "total_frames", 0) or 0)
            samples = sorted(int(f) for f in getattr(bank, "sample_frames", set()) or set())
            # 0-based keyframe index -> the UI's 1-based first frame of the new shot.
            out["scene_cuts"] = sorted({int(f) + 1 for f in getattr(bank, "scene_cuts", set()) or set()})
            out["sample_stride"] = _timeline_tracks.median_stride(samples)
            for rank, ch in enumerate(getattr(bank, "characters", []) or []):
                out["presence"].append({
                    "person_id": ch.get("person_id"),
                    "name": ch.get("name") or f"Actor {rank + 1}",
                    "intervals": _timeline_tracks.presence_intervals(ch.get("frames") or [], samples, total),
                })
            if out["presence"]:
                out["presence_source"] = "face_bank_sampled"
            from roop import identity_lock as _identity_lock
            for rank, ch in enumerate(getattr(bank, "characters", []) or []):
                scores = ch.get("frame_scores") or []
                if not scores:
                    continue
                lane = _identity_lock.confidence_lane(
                    [(s[0], s[1], s[2] if len(s) > 2 else None) for s in scores], match_threshold)
                if lane["points"]:
                    out["identity_confidence"].append({
                        "person_id": ch.get("person_id"),
                        "name": ch.get("name") or f"Actor {rank + 1}", **lane})
            if out["identity_confidence"]:
                out["identity_confidence_source"] = "face_bank_sampled"
    except Exception as exc:
        _swallowed("api.py:target_timeline_tracks", exc, "timeline tracks query error")
    return out


@app.get("/api/target/waveform")
def target_waveform(index: int = None, media_id: str = None, t0: float = 0.0, t1: float = -1.0, bins: int = 2048):
    """Audio amplitude peaks (0-255, square-root scale) for the filmstrip.

    The envelope is built once per file by a background ffmpeg decode, so the first answer is
    usually ``{"ready": false, "state": "building"}`` - ask again. ``state`` is ``"none"`` for a file
    with no audio. ``[t0, t1]`` (seconds; t1 < 0 = to the end) is max-pooled down to ``bins`` values.
    """
    target_index, resolved_id = _target_index_for_ref(index=index, media_id=media_id)
    if target_index is None or target_index < 0 or target_index >= len(list_files_process):
        return JSONResponse(status_code=404, content={"message": "no target"})
    filename = list_files_process[target_index].filename
    if not util.is_video(filename):
        return {"target_media_id": resolved_id, "ready": True, "state": "none", "duration": 0.0, "peaks": ""}
    state_name, env = _timeline_tracks.envelope_state(filename)
    if state_name != "ready" or env is None:
        return {"target_media_id": resolved_id, "ready": state_name == "none", "state": state_name,
                "duration": 0.0, "peaks": ""}
    duration = len(env) / float(_timeline_tracks.ENVELOPE_HZ)
    hi = duration if t1 < 0 else min(float(t1), duration)
    peaks = _timeline_tracks.slice_peaks(env, max(0.0, float(t0)), hi, int(bins))
    return {"target_media_id": resolved_id, "ready": True, "state": "ready", "duration": duration,
            "t0": max(0.0, float(t0)), "t1": hi, "bins": int(len(peaks)),
            "peaks": _timeline_tracks.peaks_b64(peaks)}


@app.get("/api/audio/waveform")
def audio_waveform(path: str = "", t0: float = 0.0, t1: float = -1.0, bins: int = 2048):
    """Stage 17: audio amplitude peaks of an UPLOADED dub / override track, for the timeline's audio track.

    Same envelope and answer shape as ``/api/target/waveform`` (``ready`` / ``state`` / ``duration`` / ``peaks``), keyed by
    the path ``/api/lipsync/audio/add`` returned. Only files in the upload directory are answered: this is a derived-data
    read of a path the client names, so it is confined like the other upload-backed routes.
    """
    confined = _safe_paths.confine_file(path, [API_TEMP])
    if not confined:
        return JSONResponse(status_code=404, content={"message": "no such uploaded audio track"})
    state_name, env = _timeline_tracks.envelope_state(confined)
    if state_name != "ready" or env is None:
        return {"ready": state_name == "none", "state": state_name, "duration": 0.0, "peaks": ""}
    duration = len(env) / float(_timeline_tracks.ENVELOPE_HZ)
    hi = duration if t1 < 0 else min(float(t1), duration)
    peaks = _timeline_tracks.slice_peaks(env, max(0.0, float(t0)), hi, int(bins))
    return {"ready": True, "state": "ready", "duration": duration, "t0": max(0.0, float(t0)), "t1": hi,
            "bins": int(len(peaks)), "peaks": _timeline_tracks.peaks_b64(peaks)}


@app.api_route("/api/audio/audition", methods=["GET", "HEAD"])
def audio_audition(request: Request, media_id: str = "", path: str = ""):
    """The audio of the target clip (`media_id`) or of an uploaded dub track (`path`) as a seekable WAV.

    For the Studio timeline: the viewport shows frames, so sync (and the audio offset) can only be heard with a track
    beside them. `path` is confined to the upload folder, like the dub waveform.
    """
    if path:
        source = _safe_paths.confine_file(path, [API_TEMP])
    else:
        target_index, _resolved = _target_index_for_ref(media_id=media_id or None)
        source = (list_files_process[target_index].filename
                  if target_index is not None and 0 <= target_index < len(list_files_process) else None)
        if source and not util.is_video(source):
            source = None
    if not source or not os.path.isfile(source):
        return JSONResponse(status_code=404, content={"message": "no audio source"})
    from roop.audition import audition_wav
    try:
        wav = audition_wav(source, os.path.join(API_TEMP, "audition"))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": str(exc)})
    if not wav:
        return JSONResponse(status_code=404, content={"message": "no audio track"})
    return _routes_output._stream_file_response(wav, request)


@app.get("/api/target/preview_seq")
def target_preview_seq(index: int = 0, start: int = 1, count: int = 16,
                       width: int = 0, quality: int = 82):
    """Return `count` CONSECUTIVE target frames in ONE response.

    Timeline playback used to fetch frames one at a time, which capped the frame
    rate at 1/round-trip no matter how fast the decode was: the request had to be
    single-flight (parallel requests arrive out of order and break capturer.py's
    sequential fast path, costing a full long-GOP seek per frame), so every frame
    paid a fresh HTTP round trip, a FastAPI dispatch and a lock acquire on top of
    its ~1 ms sequential decode. Batching amortises all of that over `count`
    frames while keeping the decode strictly in order, which is exactly the
    access pattern the capturer is fastest at.

    Body is a length-prefixed stream so the client can slice it without base64:
        [4-byte big-endian JPEG length][JPEG bytes] ... repeated
    A short body simply means the clip ended; the client stops there.
    """
    if index < 0 or index >= len(list_files_process):
        return JSONResponse(status_code=404, content={"message": "no target"})
    filename = list_files_process[index].filename
    if not (util.is_video(filename) or filename.lower().endswith("gif")
            or util.is_animated_webp(filename)):
        return JSONResponse(status_code=400, content={"message": "not a video"})

    count = max(1, min(int(count), 64))
    quality = max(30, min(int(quality), 95))
    busy = _preview_busy_response()
    if busy is not None:
        return busy
    parts = []
    for i in range(count):
        frame_img = get_video_frame(filename, start + i)
        if frame_img is None:
            break
        data, _ = _encode_frame(frame_img, width, "jpg", quality)
        if data is None:
            break
        parts.append(len(data).to_bytes(4, "big"))
        parts.append(data)
    # Whole, never StreamingResponse(BytesIO): that sends one chunk per newline byte, thousands in a JPEG.
    return Response(b"".join(parts), media_type="application/octet-stream")


def _target_groups_ranked():
    """Return a disposable display-rank projection from stable person ids.

    The old implementation sorted raw group integers.  That made a regroup or
    face reorder silently change which person a mapping referred to.  Raw
    groups remain available to legacy callers, but this projection is based on
    first appearance of the stable target-person ids instead.
    """
    _normalize_target_identity_locked()
    faces = roop_globals.TARGET_FACES
    people = list(getattr(roop_globals, "TARGET_FACE_PERSON_IDS", []) or [])
    order = []
    for person in people[:len(faces)]:
        if person not in order:
            order.append(person)
    rank = {person: index for index, person in enumerate(order)}
    return [rank[person] for person in people[:len(faces)]]


def _target_faces_info():
    """Per-target-face pose label (parallel to TARGET_FACES / thumbs), so the UI
    can show what angle each captured face is and compute pose coverage."""
    info = []
    for face in roop_globals.TARGET_FACES:
        pose = face_pose_label(face)
        raw_b = face.get("bbox") if isinstance(face, dict) else getattr(face, "bbox", None)
        item = {"pose": pose}
        if raw_b is not None:
            try:
                b = [float(v) for v in raw_b[:4]]
                item["bbox"] = b
                item["width"] = int(round(abs(b[2] - b[0])))
                item["height"] = int(round(abs(b[3] - b[1])))
            except Exception:
                pass
        info.append(item)
    return info


def _target_names_ranked():
    """Person display names indexed by contiguous rank (parallel to the ranks
    returned by _target_groups_ranked). Empty string when unnamed."""
    _normalize_target_identity_locked()
    records = _target_person_records()
    return [record.get("name", "") for record in records]


def _target_person_records():
    """Stable target-person records with disposable display ranks."""
    people, references, mapping = _normalize_target_identity_locked()
    records = person_records(
        people, references,
        getattr(state, "active_target_person_names", {}) or {},
        mapping,
    )
    # Migrate names saved by pre-Stage13 contexts, where keys were raw groups.
    legacy_names = getattr(roop_globals, "TARGET_FACE_NAMES", {}) or {}
    groups = list(getattr(roop_globals, "TARGET_FACE_GROUP", []) or [])
    for record in records:
        if record.get("name"):
            continue
        indices = record.get("face_indices") or []
        if indices:
            name = legacy_names.get(groups[indices[0]])
            if name:
                record["name"] = str(name)
    return records


def _target_person_id_for_payload(payload, *, legacy_person=None):
    """Resolve a stable person id at an API boundary.

    New callers send ``target_person_id``.  ``person`` is accepted only as a
    legacy display-rank alias and is immediately converted against the active
    records; it is never persisted as identity.
    """
    records = _target_person_records()
    candidate = (payload or {}).get("target_person_id") if isinstance(payload, dict) else None
    if candidate is not None:
        candidate = str(candidate).strip()
        if any(r["target_person_id"] == candidate for r in records):
            return candidate
        return None
    raw = legacy_person if legacy_person is not None else (payload or {}).get("person")
    return person_id_for_rank(records, raw)


def _target_face_indices_for_person(person_id):
    people, _references, _mapping = _normalize_target_identity_locked()
    return [i for i, value in enumerate(people) if value == person_id]


def _target_legacy_mapping_array():
    """Return a runtime-only rank-ordered source index list.

    The durable mapping is the stable dictionary.  ProcessMgr still receives
    this derived list until its old face-set ordering API is retired.
    """
    records = _target_person_records()
    stable = getattr(state, "active_target_person_source_mapping", {}) or {}
    source_ids = [str(info.get("id") or "") for info in _get_source_faces_info()]
    result = []
    for record in records:
        source_id = stable.get(record["target_person_id"])
        try:
            result.append(source_ids.index(str(source_id)))
        except ValueError:
            result.append(-1)
    return result


def _target_faces_payload(extra=None):
    _normalize_target_identity_locked()
    out = _target_context_payload()
    if extra:
        out.update(extra)
    return out


def _save_target_selection_from_payload(payload):
    """Persist the selected target person / reference angle for the active
    target.  Ids are validated against the active context; an unknown id is
    rejected so a deleted person can never be written back as selected."""
    if not isinstance(payload, dict):
        return None
    wants_person = "selected_target_person_id" in payload
    wants_reference = "selected_reference_face_id" in payload
    wants_face = "selected_target_face_index" in payload
    if not (wants_person or wants_reference or wants_face):
        return None
    with _target_context_lock:
        media_id = getattr(state, "active_target_media_id", None)
        if _selection_write_is_stale(payload, media_id):
            return None
        people, references, _mapping = _normalize_target_identity_locked()
        person = payload.get("selected_target_person_id") if wants_person else None
        reference = payload.get("selected_reference_face_id") if wants_reference else None
        person = str(person).strip() if person not in (None, "") else None
        reference = str(reference).strip() if reference not in (None, "") else None
        if person is not None and person not in people:
            return JSONResponse(status_code=422, content={
                "error": "invalid_person_id",
                "message": _SELECTION_MESSAGES["invalid_person_id"],
                "target_media_id": media_id,
                "selected_target_person_id": person,
            })
        if reference is not None and reference not in references:
            return JSONResponse(status_code=422, content={
                "error": "invalid_reference_face_id",
                "message": _SELECTION_MESSAGES["invalid_reference_face_id"],
                "target_media_id": media_id,
                "selected_reference_face_id": reference,
            })
        if wants_face:
            try:
                face_index = max(0, int(payload.get("selected_target_face_index") or 0))
            except (TypeError, ValueError):
                face_index = 0
            state.selected_target_face_index = min(
                face_index, max(0, len(roop_globals.TARGET_FACES) - 1))
        if reference is not None:
            state.selected_reference_face_id = reference
            try:
                state.selected_target_face_index = references.index(reference)
            except ValueError:
                pass
        if person is not None:
            state.selected_target_person_id = person
            if reference is None:
                # Keep the reference angle on the selected person.
                current = getattr(state, "selected_reference_face_id", None)
                owned = [references[i] for i, value in enumerate(people) if value == person]
                if current not in owned and owned:
                    state.selected_reference_face_id = owned[0]
                    state.selected_target_face_index = references.index(owned[0])
        _normalize_target_identity_locked()
        _save_active_target_context_locked()
    return None


def _save_target_mapping_from_payload(payload):
    """Persist a target's source mapping without making it global state."""
    if not isinstance(payload, dict) or (
            "face_mapping" not in payload
            and "target_person_source_mapping" not in payload):
        return None
    if _selection_write_is_stale(payload, getattr(state, "active_target_media_id", None)):
        return None
    mapping = payload.get("target_person_source_mapping")
    if mapping is None:
        mapping = payload.get("face_mapping")
    if not isinstance(mapping, (dict, list, tuple)):
        return None
    with _target_context_lock:
        if isinstance(mapping, dict):
            stable_ids = {r["target_person_id"] for r in _target_person_records()}
            source_ids = {str(info.get("id") or "") for info in _get_source_faces_info()}
            invalid_people = [str(key) for key in mapping
                              if str(key) not in stable_ids]
            invalid_sources = [str(value) for key, value in mapping.items()
                               if str(key) in stable_ids
                               and value not in (None, "", -1, "-1")
                               and str(value) not in source_ids]
            # Numeric keys are legacy rank keys and remain accepted only as a
            # compatibility mirror.  Stable-shaped mappings are strict.
            stable_shaped = bool(mapping) and not all(
                str(key).lstrip("-").isdigit() for key in mapping)
            if stable_shaped and (invalid_people or invalid_sources):
                return JSONResponse(status_code=422, content={
                    "error": "invalid_target_source_mapping",
                    "message": "target_person_id and source_identity_id must belong to the active context",
                    "invalid_target_person_ids": invalid_people,
                    "invalid_source_identity_ids": invalid_sources,
                    "target_media_id": getattr(state, "active_target_media_id", None),
                })
            stable = {
                str(key): value for key, value in mapping.items()
                if str(key) in stable_ids and value not in (None, "", -1, "-1")
            }
            # An explicit null/-1 for a known person is "never swap" (the UI's Exclude).
            # It has to reach the canonical mapping even when it leaves nothing else
            # mapped; `if stable:` alone kept the person's old binding in that case.
            excluded = any(str(key) in stable_ids and value in (None, "", -1, "-1")
                           for key, value in mapping.items())
            if stable or excluded:
                state.active_target_person_source_mapping = stable
            # Keep the submitted object as the compatibility mirror so old
            # clients and Stage 11 callers can round-trip it unchanged.
            state.active_target_source_mapping = dict(mapping)
        else:
            state.active_target_source_mapping = list(mapping)
        _normalize_target_identity_locked()
        _save_active_target_context_locked()
    return None


def _activate_target_from_payload(payload, *, refresh=True, index=None):
    """Resolve and activate the target named by an identity API request."""
    has_explicit_media_id = isinstance(payload, dict) and bool(
        payload.get("target_media_id") or payload.get("media_id"))
    if has_explicit_media_id:
        idx, media_id = _target_index_for_ref(payload)
    elif index is not None:
        idx, media_id = _target_index_for_ref({}, index=index)
    else:
        # Face/person mutations historically used `index` for the face/angle
        # itself.  Without a stable media id, keep those requests scoped to the
        # currently selected target rather than misreading face index 0 as the
        # first target media.
        idx, media_id = _target_index_for_ref({}, index=state.selected_target_index)
    if idx is None or media_id is None:
        return None, None, JSONResponse(status_code=404, content={
            "message": "target media is no longer loaded",
            "target_media_id": payload.get("target_media_id") if isinstance(payload, dict) else None,
        })
    try:
        _activate_target_media(index=idx, media_id=media_id, refresh=refresh)
    except Exception as exc:
        _swallowed("api.py:2279", exc, "target load failed")
        return None, None, JSONResponse(status_code=409, content={
            "message": f"could not load target media: {exc}",
            "target_media_id": media_id,
            "target_load_failed": True,
        })
    return idx, media_id, None


@app.post("/api/target/context")
def target_context(payload: dict = Body(...)):
    """Save UI-only target state that is not part of the legacy face arrays."""
    _target_idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    mapping_error = _save_target_mapping_from_payload(payload)
    if mapping_error:
        return mapping_error
    selection_error = _save_target_selection_from_payload(payload)
    if selection_error:
        return selection_error
    return _target_faces_payload()


_TARGET_FACE_INDEX_ORDER = "get_all_faces:left_to_right:bbox_x1"


class _TargetFaceCaptureError(ValueError):
    def __init__(self, code, message, *, status_code=422, detected_face_count=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detected_face_count = detected_face_count


def _face_bbox_sort_key(face):
    bbox = face.get("bbox") if isinstance(face, dict) else getattr(face, "bbox", None)
    try:
        values = [float(v) for v in bbox[:4]]
        return tuple(values)
    except (TypeError, ValueError, IndexError):
        return (float("inf"), float("inf"), float("inf"), float("inf"))


def _faces_in_target_selection_order(frame):
    """Return the final detection order shared by preview and capture."""
    from roop.face_util import get_all_faces
    # get_all_faces applies confidence/NMS/rescue filtering.  Sorting only this
    # final list keeps the UI index stable and prevents crop filtering from
    # shifting a later selected face.
    return sorted(list(get_all_faces(frame) or []), key=_face_bbox_sort_key)


def _target_face_capture_error(exc, *, media_id=None, frame=None, face_index=None):
    content = {
        "error": exc.code,
        "message": exc.message,
        "target_media_id": media_id,
        "frame": frame,
        "face_index": face_index,
        "face_index_order": _TARGET_FACE_INDEX_ORDER,
    }
    if exc.detected_face_count is not None:
        content["detected_face_count"] = exc.detected_face_count
    return JSONResponse(status_code=exc.status_code, content=content)


def _faces_from_frame(idx, frame):
    """Capture-all helper used only by the explicit ``capture_all`` action."""
    target_path = list_files_process[idx].filename
    roop_globals.target_path = target_path
    if util.is_image(target_path) and not target_path.lower().endswith("gif"):
        return extract_face_images(target_path, (False, 0), expected_count=None)
    return extract_face_images(target_path, (True, frame), expected_count=None)


def _face_data_at_index(idx, frame, fi):
    """Return ``[[face, crop]]`` for the *fi*-th face using the SAME detection
    and ordering (get_all_faces, sorted left-to-right by bbox[0]) that the
    preview overlay draws its numbered boxes from — so clicking box *fi*
    captures exactly that face.

    Why not reuse ``extract_face_images``: it iterates the same get_all_faces
    list but silently *skips* any face whose clamped crop is degenerate
    (``face_temp.size < 1``), which shifts every later index and makes a click
    capture the wrong person. Here we index into get_all_faces directly and
    never drop the selected face (fall back to the whole frame as the crop)."""
    from roop.face_util import _attach_source_crops, clamp_cut_values
    target_path = list_files_process[idx].filename
    roop_globals.target_path = target_path
    if util.is_image(target_path) and not target_path.lower().endswith("gif"):
        img = get_image_frame(target_path)
    else:
        img = get_video_frame(target_path, frame)
    if img is None:
        raise _TargetFaceCaptureError(
            "frame_unavailable", "could not read the requested target frame",
            status_code=404)
    faces = _faces_in_target_selection_order(img)
    if not faces:
        raise _TargetFaceCaptureError(
            "no_faces_detected", "no face was detected in the requested frame",
            status_code=422, detected_face_count=0)
    if not isinstance(fi, int) or isinstance(fi, bool) or not (0 <= fi < len(faces)):
        raise _TargetFaceCaptureError(
            "invalid_face_index",
            f"face_index {fi!r} is outside the {len(faces)} detected face(s)",
            status_code=422, detected_face_count=len(faces))
    face = faces[fi]
    (sx, sy, ex, ey) = face["bbox"].astype("int")
    sx, ex, sy, ey = clamp_cut_values(sx, ex, sy, ey, img)
    crop = img[sy:ey, sx:ex]
    if crop.size < 1:
        crop = img          # never drop the clicked face — fall back to full frame
    _attach_source_crops(face, img)
    return [[face, crop]]


@app.post("/api/target/use_face")
def target_use_face(payload: dict = Body(...)):
    """Capture one explicitly selected face, or all faces via explicit opt-in.

    Omitting ``face_index`` is an error.  The previous omission path called
    ``_faces_from_frame`` and silently captured every detection, so a normal
    single-face capture could create several target people.  ``capture_all`` is
    retained as a separate, deliberate action for callers that need it.
    """
    media_id = payload.get("target_media_id") or payload.get("media_id")
    if not media_id:
        return JSONResponse(status_code=400, content={
            "error": "target_media_id_required",
            "message": "target_media_id is required when capturing a target face",
            "target_media_id": None,
        })
    if "frame" not in payload:
        return JSONResponse(status_code=400, content={
            "error": "frame_required",
            "message": "frame is required when capturing a target face",
            "target_media_id": media_id,
        })
    try:
        frame = int(payload.get("frame"))
    except (TypeError, ValueError):
        return JSONResponse(status_code=400, content={
            "error": "invalid_frame",
            "message": "frame must be an integer",
            "target_media_id": media_id,
            "frame": payload.get("frame"),
        })
    if frame < 1:
        return JSONResponse(status_code=400, content={
            "error": "invalid_frame",
            "message": "frame must be at least 1",
            "target_media_id": media_id,
            "frame": frame,
        })

    capture_all = payload.get("capture_all") is True
    raw_face_index = payload.get("face_index")
    if capture_all and raw_face_index is not None:
        return JSONResponse(status_code=400, content={
            "error": "capture_mode_conflict",
            "message": "face_index and capture_all cannot be used together",
            "target_media_id": media_id,
            "frame": frame,
            "face_index": raw_face_index,
        })
    if not capture_all and raw_face_index is None:
        return JSONResponse(status_code=400, content={
            "error": "face_index_required",
            "message": "select one detected face before capturing, or use the explicit capture-all action",
            "target_media_id": media_id,
            "frame": frame,
            "face_index": None,
            "face_index_order": _TARGET_FACE_INDEX_ORDER,
        })

    face_index = None
    if not capture_all:
        try:
            if isinstance(raw_face_index, bool):
                raise ValueError
            if isinstance(raw_face_index, str):
                if not raw_face_index.strip() or not raw_face_index.strip().lstrip("-").isdigit():
                    raise ValueError
                face_index = int(raw_face_index.strip())
            elif isinstance(raw_face_index, int):
                face_index = raw_face_index
            else:
                raise ValueError
        except (TypeError, ValueError):
            return JSONResponse(status_code=422, content={
                "error": "invalid_face_index",
                "message": "face_index must be a zero-based integer",
                "target_media_id": media_id,
                "frame": frame,
                "face_index": raw_face_index,
                "face_index_order": _TARGET_FACE_INDEX_ORDER,
            })

    with _target_context_lock:
        idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
        if error:
            return error
        try:
            if capture_all:
                faces_data = _faces_from_frame(idx, frame)
                if not faces_data:
                    raise _TargetFaceCaptureError(
                        "no_faces_detected", "no face was detected in the requested frame",
                        status_code=422, detected_face_count=0)
            else:
                # Single-face capture always uses the final detector list in the
                # exact order also used to produce the preview overlay.
                faces_data = _face_data_at_index(idx, frame, face_index)
        except _TargetFaceCaptureError as exc:
            return _target_face_capture_error(
                exc, media_id=_media_id, frame=frame, face_index=face_index)

        next_id = (max(roop_globals.TARGET_FACE_GROUP) + 1) if roop_globals.TARGET_FACE_GROUP else 0
        _normalize_target_identity_locked()
        for fd in faces_data:
            person_id = new_target_person_id()
            roop_globals.TARGET_FACES.append(fd[0])
            roop_globals.TARGET_FACE_GROUP.append(next_id)
            roop_globals.TARGET_FACE_PERSON_IDS.append(person_id)
            roop_globals.TARGET_REFERENCE_FACE_IDS.append(new_target_reference_face_id())
            ui_globals.ui_target_thumbs.append(util.convert_to_gradio(fd[1]))
            next_id += 1
        state.selected_target_face_index = max(0, len(roop_globals.TARGET_FACES) - 1)
        state.selected_target_person_id = person_id if faces_data else None
        state.selected_reference_face_id = (
            roop_globals.TARGET_REFERENCE_FACE_IDS[-1] if faces_data else None)
        _save_active_target_context_locked()
        return _target_faces_payload({
            "count": len(faces_data),
            "face_index": face_index,
            "capture_all": capture_all,
            "face_index_order": _TARGET_FACE_INDEX_ORDER,
        })


@app.post("/api/target/add_angle")
def target_add_angle(payload: dict = Body(...)):
    """Add another angle (lateral/profile/upside-down) of an EXISTING target
    person, picking the face in the current frame closest to that person so
    matching survives pose changes (anti-flicker, multi-angle tracking)."""
    idx, _media_id, error = _activate_target_from_payload(
        payload, index=payload.get("index", state.selected_target_index))
    if error:
        return error
    frame = int(payload.get("frame", 1))
    if idx < 0 or idx >= len(list_files_process):
        return _target_faces_payload({"count": 0})
    person_id = _target_person_id_for_payload(payload)
    if person_id is None:
        return JSONResponse(status_code=422, content={
            "error": "invalid_target_person_id",
            "message": "target_person_id is not present in the active target context",
            "target_media_id": _media_id,
        })
    person_indices = _target_face_indices_for_person(person_id)
    raw_group = (roop_globals.TARGET_FACE_GROUP[person_indices[0]]
                 if person_indices else None)
    if raw_group is None:
        return _target_faces_payload({"count": 0, "message": "no such person"})
    faces_data = _faces_from_frame(idx, frame)
    if not faces_data:
        return _target_faces_payload({"count": 0, "message": "no face in frame"})
    existing = [roop_globals.TARGET_FACES[i] for i, g in enumerate(roop_globals.TARGET_FACE_GROUP) if g == raw_group]
    existing_embs = [getattr(e, 'embedding', None) for e in existing if getattr(e, 'embedding', None) is not None]
    if not existing_embs:
        return _target_faces_payload({"count": 0, "message": "no valid embeddings for this person"})
    best_fd, best_d = None, 1e9
    for fd in faces_data:
        fd_emb = getattr(fd[0], 'embedding', None)
        if fd_emb is None:
            continue
        d = min(util.compute_cosine_distance(ee, fd_emb) for ee in existing_embs)
        if d < best_d:
            best_d, best_fd = d, fd
    if best_fd is not None:
        # Absolute sanity gate for a MANUAL capture. Deliberately loose: the user
        # picked this face on purpose, and a profile/steep-pitch frame of the same
        # person sits 0.7-1.0 from a frontal angle in scipy cosine distance (range
        # 0..2), so a tight gate here rejects exactly the lateral angles the bank
        # exists to collect — and a bank with no profiles is why lateral frames
        # stop being recognised mid-render. The meaningful protection against
        # capturing the wrong person is the RELATIVE check below (is some other
        # captured person a better explanation of this face?), which does not
        # depend on an absolute cutoff.
        if best_d > _ANGLE_MANUAL_MAX:
            return _target_faces_payload({"count": 0, "message": "face does not match this person"})
        other_embeddings = [np.asarray(roop_globals.TARGET_FACES[i].embedding, dtype=np.float32)
                            for i, g in enumerate(roop_globals.TARGET_FACE_GROUP)
                            if g != raw_group and getattr(roop_globals.TARGET_FACES[i], 'embedding', None) is not None]
        if other_embeddings:
            other_d = min(float(util.compute_cosine_distance(oe, best_fd[0].embedding)) for oe in other_embeddings)
            if other_d < best_d:
                return _target_faces_payload({"count": 0, "message": "face belongs to another target person"})
        _normalize_target_identity_locked()
        roop_globals.TARGET_FACES.append(best_fd[0])
        roop_globals.TARGET_FACE_GROUP.append(raw_group)
        roop_globals.TARGET_FACE_PERSON_IDS.append(person_id)
        reference_id = new_target_reference_face_id()
        roop_globals.TARGET_REFERENCE_FACE_IDS.append(reference_id)
        ui_globals.ui_target_thumbs.append(util.convert_to_gradio(best_fd[1]))
        state.selected_target_face_index = len(roop_globals.TARGET_FACES) - 1
        state.selected_target_person_id = person_id
        state.selected_reference_face_id = reference_id
        _save_active_target_context_locked()
    return _target_faces_payload({"count": 1, "distance": round(float(best_d), 3)})


@app.post("/api/target/auto_angles")
def target_auto_angles(payload: dict = Body(...)):
    """Scan the active video target and harvest diverse pose angles of a person."""
    from roop.face_quality import image_quality, blur_outlier
    from roop.head_pose import head_pose_from_kps

    payload = payload if isinstance(payload, dict) else {}
    idx, _media_id, error = _activate_target_from_payload(
        payload, index=payload.get("index", state.selected_target_index))
    if error:
        return error
    if idx < 0 or idx >= len(list_files_process):
        return _target_faces_payload({"count": 0})
    target_path = list_files_process[idx].filename
    if not util.is_video(target_path):
        return _target_faces_payload({"count": 0, "message": "auto-angles needs a video target"})
    person_id = _target_person_id_for_payload(payload)
    if person_id is None:
        return JSONResponse(status_code=422, content={
            "error": "invalid_target_person_id",
            "message": "target_person_id is not present in the active target context",
            "target_media_id": _media_id,
        })
    person_indices = _target_face_indices_for_person(person_id)
    raw_group = (roop_globals.TARGET_FACE_GROUP[person_indices[0]]
                 if person_indices else None)
    if raw_group is None:
        return _target_faces_payload({"count": 0, "message": "no such person"})
    seed_embs = [np.asarray(roop_globals.TARGET_FACES[i].embedding, dtype=np.float32)
                 for i in person_indices
                 if getattr(roop_globals.TARGET_FACES[i], 'embedding', None) is not None]
    if not seed_embs:
        return _target_faces_payload({"count": 0, "message": "no valid embeddings for this person"})
    existing_embs = list(seed_embs)
    other_embeddings = [np.asarray(roop_globals.TARGET_FACES[i].embedding, dtype=np.float32)
                        for i, g in enumerate(roop_globals.TARGET_FACE_GROUP)
                        if g != raw_group and getattr(roop_globals.TARGET_FACES[i], 'embedding', None) is not None]

    BLUR_FRAC = payload.get("blur_frac")
    ACCEPT = float(payload.get("accept", _ANGLE_ACCEPT))
    SEED_MAX = float(payload.get("seed_max", _ANGLE_SEED_MAX))
    LONE_ACCEPT = float(payload.get("lone_accept", _ANGLE_LONE_ACCEPT))
    MIN_QUALITY = float(payload.get("min_quality", _ANGLE_MIN_QUALITY))
    MIN_PX = float(payload.get("min_px", _ANGLE_MIN_PX))
    NOVELTY = float(payload.get("novelty", 0.12))
    PER_BIN_CAP = int(payload.get("per_bin_cap", 2))
    max_frames = max(1, int(payload.get("max_frames", 120)))
    time_budget = float(payload.get("time_budget", 45.0))

    total = int(get_video_frame_total(target_path) or 0)
    if total <= 0:
        return _target_faces_payload({"count": 0, "message": "video has no readable frames"})
    # Spread over the whole clip, last frame included (frames are 1-based). A whole-number step cut off at max_frames
    # never looked at the end: the last fifth of a 300-frame clip, half of a 239-frame one.
    frame_indices = np.unique(np.linspace(1, total, min(total, max_frames)).round().astype(int)).tolist()

    t0 = time.monotonic()
    scanned = 0
    added = 0
    bin_counts = {}
    sharp_samples = []
    rejected = collections.Counter()
    review = []
    accepted_items = []

    def _pose_bin(face):
        pose = getattr(face, "pose", None)
        if pose is not None and len(pose) >= 2:
            pitch, yaw = float(pose[0]), float(pose[1])
        else:
            kps = getattr(face, "kps", None)
            if kps is not None and len(kps) >= 5:
                hp = head_pose_from_kps(kps)
                yaw, pitch = (float(hp[0]), float(hp[1])) if hp is not None else (0.0, 0.0)
            else:
                yaw, pitch = 0.0, 0.0
        yb = -1 if yaw < -20.0 else (1 if yaw > 20.0 else 0)
        pb = -1 if pitch < -15.0 else (1 if pitch > 15.0 else 0)
        return (yb, pb)

    for fi in frame_indices:
        if time.monotonic() - t0 > time_budget:
            break
        frame = get_video_frame(target_path, fi)
        if frame is None:
            continue
        scanned += 1
        faces = get_all_faces(frame) or []
        # Same verdict every other consumer reads: junction detections dropped, each remaining
        # face stamped with how much of its recognition crop belongs to somebody else.
        faces, _merged = face_contact.annotate(faces)
        scored = []
        for f in faces:
            emb = getattr(f, 'embedding', None)
            if emb is None:
                continue
            d = min(float(util.compute_cosine_distance(ee, emb)) for ee in existing_embs)
            scored.append((d, f))
        if not scored:
            continue
        scored.sort(key=lambda item: item[0])
        best_d, best_f = scored[0]
        # A crop shared with the face beside it (kissing, overlap) carries the other person's
        # features, so its embedding must not be banked as another angle of this person.
        if face_contact.unreliable(best_f):
            rejected['contact crop'] += 1
            continue
        if best_d > ACCEPT:
            rejected['far'] += 1
            continue
        if len(scored) > 1 and (scored[1][0] - best_d) < 0.05:
            rejected['ambiguous'] += 1
            continue
        seed_d = min(float(util.compute_cosine_distance(se, best_f.embedding)) for se in seed_embs)
        if seed_d > SEED_MAX:
            rejected['drift'] += 1
            continue
        if other_embeddings:
            other_d = min(float(util.compute_cosine_distance(oe, best_f.embedding)) for oe in other_embeddings)
            if other_d < best_d:
                rejected['other_person'] += 1
                continue
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in best_f.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            rejected['empty_crop'] += 1
            continue
        qual, qbits = image_quality(best_f, crop)
        sharp = float(qbits.get('sharpness', 0.0))
        sharp_samples.append(sharp)
        if blur_outlier(sharp, sharp_samples, frac=BLUR_FRAC):
            rejected['blurred'] += 1
            continue
        if float(qbits.get('face_px', 0)) < MIN_PX:
            rejected['small'] += 1
            continue
        if qual < MIN_QUALITY:
            rejected['quality'] += 1
            continue
        if len(scored) == 1 and not other_embeddings and best_d > LONE_ACCEPT:
            rejected['lone_far'] += 1
            continue
        pose_bin = _pose_bin(best_f)
        if best_d < NOVELTY and bin_counts.get(pose_bin, 0) > 0:
            rejected['duplicate'] += 1
            continue
        if bin_counts.get(pose_bin, 0) >= PER_BIN_CAP:
            rejected['bin_full'] += 1
            continue
        bin_counts[pose_bin] = bin_counts.get(pose_bin, 0) + 1
        existing_embs.append(np.asarray(best_f.embedding, dtype=np.float32))
        accepted_items.append((best_f, crop.copy(), fi, best_d, seed_d, pose_bin))
        if seed_d >= _ANGLE_REVIEW:
            review.append({"frame": fi, "distance": round(seed_d, 3), "pose_bin": list(pose_bin)})

    if accepted_items:
        _normalize_target_identity_locked()
        for best_f, crop_bgr, _fi, _bd, _sd, _pb in accepted_items:
            roop_globals.TARGET_FACES.append(best_f)
            roop_globals.TARGET_FACE_GROUP.append(raw_group)
            roop_globals.TARGET_FACE_PERSON_IDS.append(person_id)
            reference_id = new_target_reference_face_id()
            roop_globals.TARGET_REFERENCE_FACE_IDS.append(reference_id)
            ui_globals.ui_target_thumbs.append(util.convert_to_gradio(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
            added += 1
        _save_active_target_context_locked()

    return _target_faces_payload({
        "count": added,
        "scanned": scanned,
        "bins": len(bin_counts),
        "seconds": round(time.monotonic() - t0, 2),
        "review": review,
        "rejected": dict(rejected),
    })


@app.post("/api/target/auto_capture")
def target_auto_capture(payload: dict = Body(...)):
    """Find each person in the clip and capture them from their own best frame.

    Replaces "scrub to a frame, click the boxes" as the way to get target
    people, because that flow picks the seed frame by whatever the user happens
    to be looking at — and on footage where people interact, the frames that
    obviously show two boxes are the frames where they TOUCH, which is the worst
    possible reference (roop/capture_seed.py has the measurements).

    Additive by default so a user can auto-capture and then keep hand-adding
    angles; pass `replace: true` to clear the existing people first, which is
    what the UI button does since re-running it otherwise duplicates everyone.
    """
    idx, _media_id, error = _activate_target_from_payload(
        payload, index=payload.get("index", state.selected_target_index))
    if error:
        return error
    target_path = list_files_process[idx].filename
    if not util.is_video(target_path):
        return _target_faces_payload({"count": 0, "message": "auto-capture needs a video target"})
    roop_globals.target_path = target_path

    expect = payload.get("people")
    expect = int(expect) if expect else None
    result = capture_seed.auto_capture(
        target_path,
        expect=expect,
        time_budget=float(payload.get("time_budget", 90.0)),
    )
    if not result["targets"]:
        return _target_faces_payload({"count": 0,
                                      "message": "; ".join(result["notes"]) or "found nobody",
                                      "notes": result["notes"]})

    if bool(payload.get("replace", True)):
        roop_globals.TARGET_FACES.clear()
        roop_globals.TARGET_FACE_GROUP.clear()
        roop_globals.TARGET_FACE_PERSON_IDS.clear()
        roop_globals.TARGET_REFERENCE_FACE_IDS.clear()
        if getattr(roop_globals, 'TARGET_FACE_NAMES', None):
            roop_globals.TARGET_FACE_NAMES.clear()
        state.active_target_person_source_mapping = {}
        state.active_target_person_names = {}
        ui_globals.ui_target_thumbs.clear()
        state.selected_target_face_index = 0

    next_id = (max(roop_globals.TARGET_FACE_GROUP) + 1) if roop_globals.TARGET_FACE_GROUP else 0
    group_to_person = {}
    from roop.face_util import _attach_source_crops, clamp_cut_values
    for face, grp, info in zip(result["targets"], result["groups"], result["per_person"]):
        # The scan keeps faces, not frames (487 frames of 1280x632 would be a
        # gigabyte). Re-decode just the handful actually chosen, for the crop the
        # thumbnail needs and for the source crops the image-source swap models
        # consume — both must come from the frame this face's kps belong to.
        #
        # +1 is not slop: capture_seed counts frames the way cv2 does
        # (CAP_PROP_POS_FRAMES, 0-based) while get_video_frame takes the UI's
        # 1-based number and subtracts one itself. Without the conversion every
        # crop comes from the frame BEFORE the face, which on a moving head
        # misplaces the thumbnail and silently warps _attach_source_crops'
        # aligned crops off the actual face.
        img = get_video_frame(target_path, int(info["frame"]) + 1)
        if img is None:
            continue
        sx, sy, ex, ey = face["bbox"].astype("int")
        sx, ex, sy, ey = clamp_cut_values(sx, ex, sy, ey, img)
        crop = img[sy:ey, sx:ex]
        if crop.size < 1:
            crop = img
        _attach_source_crops(face, img)
        person_id = group_to_person.setdefault(grp, new_target_person_id())
        roop_globals.TARGET_FACES.append(face)
        roop_globals.TARGET_FACE_GROUP.append(next_id + grp)
        roop_globals.TARGET_FACE_PERSON_IDS.append(person_id)
        roop_globals.TARGET_REFERENCE_FACE_IDS.append(new_target_reference_face_id())
        ui_globals.ui_target_thumbs.append(util.convert_to_gradio(crop))

    # ── Grow each person into a multi-angle bank ─────────────────────────────
    # Measured on the full d6.mp4, same harness, same 8344 faces, only the
    # capture differing:
    #
    #     hand capture from a contact frame        25.0% not swapped
    #     one best-frontal face per person         27.5%
    #     best-frontal + this enrichment           15.8%
    #
    # So the angles are where the win is, not the seed: the enriched run above
    # used a WORSE seed by every measure this module reports (a frame flagged
    # "no clearly separated faces", one person captured at 40.6 degrees
    # off-axis against 11.1) and still beat the un-enriched one by 12 points,
    # purely from banking 21 more angles over 11 pose bins. "Track matched but
    # has no source" went 21.3% -> 11.7% on that change alone, which is more
    # than any assignment-gate change managed.
    #
    # A single reference face only matches the poses near it, and a person in
    # motion spends most of the clip somewhere else. Capturing one face per
    # person and stopping is the shape of the bug this endpoint was written to
    # fix, one level up.
    #
    # Same handler the UI's per-person "Auto-capture angles" button calls, so
    # this is the button doing for the user what they would otherwise do by
    # hand, not a second implementation of it.
    enriched = 0
    if bool(payload.get("enrich", True)):
        before = len(roop_globals.TARGET_FACES)
        for rank, person_id in enumerate(group_to_person.values()):
            try:
                target_auto_angles({"target_person_id": person_id, "index": idx})
            except Exception as e:
                _swallowed("api.py:2250", e, "fallback continued")
                result["notes"].append(f"angle harvest failed for person {rank + 1}: {e}")
        enriched = len(roop_globals.TARGET_FACES) - before

    if roop_globals.TARGET_FACES:
        state.selected_target_face_index = 0
        state.selected_target_person_id = (
            roop_globals.TARGET_FACE_PERSON_IDS[0] if roop_globals.TARGET_FACE_PERSON_IDS else None)
        state.selected_reference_face_id = (
            roop_globals.TARGET_REFERENCE_FACE_IDS[0] if roop_globals.TARGET_REFERENCE_FACE_IDS else None)
    _save_active_target_context_locked()
    return _target_faces_payload({
        "count": len(result["targets"]),
        "angles_added": enriched,
        "separation": None if result["separation"] is None else round(float(result["separation"]), 3),
        "seed_frame": result["seed_index"],
        "per_person": result["per_person"],
        "scanned": result["scanned"],
        "seconds": result["seconds"],
        "complete": result["complete"],
        "notes": result["notes"],
    })


@app.post("/api/target/remove_face")
def target_remove_face(payload: dict = Body(...)):
    _target_idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    try:
        idx = int(payload.get("face_index", payload.get("index", -1)))
    except (TypeError, ValueError):
        return JSONResponse(status_code=422, content={
            "error": "invalid_target_reference_face",
            "message": "face_index must identify a captured target reference face",
            "target_media_id": _media_id,
        })
    _normalize_target_identity_locked()
    removed_person_id = person_id_for_face_index(
        roop_globals.TARGET_FACE_PERSON_IDS, idx)
    if 0 <= idx < len(roop_globals.TARGET_FACES):
        roop_globals.TARGET_FACES.pop(idx)
    if 0 <= idx < len(roop_globals.TARGET_FACE_GROUP):
        roop_globals.TARGET_FACE_GROUP.pop(idx)
    if 0 <= idx < len(roop_globals.TARGET_FACE_PERSON_IDS):
        roop_globals.TARGET_FACE_PERSON_IDS.pop(idx)
    if 0 <= idx < len(roop_globals.TARGET_REFERENCE_FACE_IDS):
        roop_globals.TARGET_REFERENCE_FACE_IDS.pop(idx)
    if 0 <= idx < len(ui_globals.ui_target_thumbs):
        ui_globals.ui_target_thumbs.pop(idx)
    if roop_globals.TARGET_FACES:
        state.selected_target_face_index = min(
            state.selected_target_face_index, len(roop_globals.TARGET_FACES) - 1)
    else:
        state.selected_target_face_index = 0
    remaining_people = set(roop_globals.TARGET_FACE_PERSON_IDS)
    if removed_person_id and removed_person_id not in remaining_people:
        state.active_target_person_source_mapping.pop(removed_person_id, None)
        state.active_target_person_names.pop(removed_person_id, None)
    if roop_globals.TARGET_FACE_PERSON_IDS:
        selected = min(state.selected_target_face_index,
                       len(roop_globals.TARGET_FACE_PERSON_IDS) - 1)
        state.selected_target_person_id = roop_globals.TARGET_FACE_PERSON_IDS[selected]
        state.selected_reference_face_id = roop_globals.TARGET_REFERENCE_FACE_IDS[selected]
    else:
        state.selected_target_person_id = None
        state.selected_reference_face_id = None
    _save_active_target_context_locked()
    return _target_faces_payload()


@app.post("/api/target/clear_faces")
def target_clear_faces(payload: dict = Body(default={} )):
    """Remove every captured target person/angle, but keep the target media
    queue intact (unlike /api/target/clear which also drops the videos/images).
    Backs the 'Reset' button in the Target Faces panel."""
    # The clear button is scoped to the currently active target media.  Do not
    # clear the process-global arrays before activating that context: doing so
    # would erase A when a stale UI request arrives while B is selected.
    _target_idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    _clear_active_target_globals_locked()
    state.selected_target_face_index = 0
    _save_active_target_context_locked()
    return _target_faces_payload({"count": 0})


@app.post("/api/target/group")
def target_group(payload: dict = Body(...)):
    _target_idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    _normalize_target_identity_locked()
    stable_people = payload.get("target_person_ids")
    groups = payload.get("groups")
    if isinstance(stable_people, list):
        if len(stable_people) != len(roop_globals.TARGET_FACES):
            return JSONResponse(status_code=422, content={
                "error": "target_person_id_count_mismatch",
                "message": "one target_person_id is required for every captured angle",
                "target_media_id": _media_id,
            })
        known = {r["target_person_id"] for r in _target_person_records()}
        requested = [str(value) for value in stable_people]
        if any(value not in known for value in requested):
            return JSONResponse(status_code=422, content={
                "error": "invalid_target_person_id",
                "message": "target_person_id is not present in the active target context",
                "target_media_id": _media_id,
            })
        roop_globals.TARGET_FACE_PERSON_IDS[:] = requested
        # Legacy group ids are only a runtime compatibility projection.  Keep
        # each person's existing raw group and allocate a fresh one if a
        # legacy group is missing, never by rank or array position.
        raw_by_person = {}
        for person, group in zip(roop_globals.TARGET_FACE_PERSON_IDS,
                                 roop_globals.TARGET_FACE_GROUP):
            raw_by_person.setdefault(person, group)
        next_group = max(roop_globals.TARGET_FACE_GROUP or [-1]) + 1
        roop_globals.TARGET_FACE_GROUP[:] = [
            raw_by_person.setdefault(person, next_group + len(raw_by_person))
            for person in requested
        ]
        _save_active_target_context_locked()
    elif isinstance(groups, list):
        # Legacy rank/group input is converted against the current records in
        # one step.  A malformed rank is an error; it must not become person 0.
        records = _target_person_records()
        converted = []
        raw_groups = []
        for value in groups[:len(roop_globals.TARGET_FACES)]:
            try:
                rank = int(value)
            except (ValueError, TypeError):
                return JSONResponse(status_code=422, content={
                    "error": "invalid_target_person_id",
                    "message": "groups must contain valid target-person display ranks",
                    "target_media_id": _media_id,
                })
            person = person_id_for_rank(records, rank)
            if person is None:
                return JSONResponse(status_code=422, content={
                    "error": "invalid_target_person_id",
                    "message": "target person rank is no longer available",
                    "target_media_id": _media_id,
                })
            converted.append(person)
            old_index = records[rank]["face_indices"][0]
            raw_groups.append(roop_globals.TARGET_FACE_GROUP[old_index])
        if len(converted) != len(roop_globals.TARGET_FACES):
            return JSONResponse(status_code=422, content={
                "error": "target_person_id_count_mismatch",
                "message": "one person assignment is required for every captured angle",
                "target_media_id": _media_id,
            })
        roop_globals.TARGET_FACE_PERSON_IDS[:] = converted
        roop_globals.TARGET_FACE_GROUP[:] = raw_groups
        _save_active_target_context_locked()
    return _target_faces_payload()


@app.post("/api/target/name")
def target_name(payload: dict = Body(...)):
    """Give a person (by 0-based rank) a display name, e.g. 'Bride'. Stored by
    the person's stable raw group id so it survives rank shifts."""
    _target_idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    name = str(payload.get("name", "")).strip()[:40]
    person_id = _target_person_id_for_payload(payload)
    if person_id is None:
        return JSONResponse(status_code=422, content={
            "error": "invalid_target_person_id",
            "message": "target_person_id is not present in the active target context",
            "target_media_id": _media_id,
        })
    person_indices = _target_face_indices_for_person(person_id)
    raw_group = (roop_globals.TARGET_FACE_GROUP[person_indices[0]]
                 if person_indices else None)
    if raw_group is not None:
        state.active_target_person_names[person_id] = name
        if not hasattr(roop_globals, 'TARGET_FACE_NAMES') or roop_globals.TARGET_FACE_NAMES is None:
            roop_globals.TARGET_FACE_NAMES = {}
        if name:
            roop_globals.TARGET_FACE_NAMES[raw_group] = name
        else:
            roop_globals.TARGET_FACE_NAMES.pop(raw_group, None)
        _save_active_target_context_locked()
    return _target_faces_payload()


@app.post("/api/target/face_bank")
def target_face_bank(payload: dict = Body(...)):
    """Scan target video across frames/scenes, extract 512-d embeddings, cluster
    all unique faces into distinct physical people using DBSCAN/Agglomerative
    clustering, and build a UI Face Bank with representative thumbnails."""
    idx, _media_id, error = _activate_target_from_payload(
        payload, index=payload.get("index", state.selected_target_index), refresh=False)
    if error:
        return error
    if idx < 0 or idx >= len(list_files_process):
        return _target_faces_payload({"count": 0, "characters": [], "message": "invalid target index"})
    target_path = list_files_process[idx].filename
    if not util.is_video(target_path):
        return _target_faces_payload({"count": 0, "characters": [], "message": "Face Bank scan requires a video target"})
    roop_globals.target_path = target_path

    from roop.face_bank import get_face_bank
    bank = get_face_bank()

    method = payload.get("method", payload.get("clustering_method", "dbscan"))
    time_budget = float(payload.get("time_budget", 90.0))
    eps = float(payload.get("eps", 0.45))
    dist_threshold = float(payload.get("distance_threshold", 0.45))

    characters = bank.scan_video(
        target_path,
        time_budget=time_budget,
        clustering_method=method,
        eps=eps,
        distance_threshold=dist_threshold,
    )

    if not characters:
        return _target_faces_payload({"count": 0, "characters": [], "message": "no faces found in clip"})

    if bool(payload.get("apply", True)):
        bank.apply_to_globals(characters)
        state.active_target_person_source_mapping = {}
        state.active_target_person_names = {ch["person_id"]: ch["name"] for ch in characters}
        state.selected_target_face_index = 0
        _save_active_target_context_locked()

    payload_out = _target_faces_payload({
        "count": len(roop_globals.TARGET_FACES),
        "characters": [
            {
                "person_id": ch["person_id"],
                "display_rank": ch["display_rank"],
                "name": ch["name"],
                "thumbnail": ch["thumbnail"],
                "cluster_size": ch["cluster_size"],
                "best_frame": ch["best_frame"],
                "angles_count": ch["angles_count"],
            }
            for ch in characters
        ],
        "scene_cuts_count": len(bank.scene_cuts),
    })
    return payload_out


@app.post("/api/target/autocluster")
def target_autocluster(payload: dict = Body(...)):
    """Auto-assign every captured target face to a person by clustering their
    recognition embeddings using DBSCAN or Agglomerative Clustering."""
    _target_idx, _media_id, error = _activate_target_from_payload(payload, refresh=False)
    if error:
        return error
    threshold = float(payload.get("threshold", 0.55))
    faces = roop_globals.TARGET_FACES
    if not faces:
        return _target_faces_payload({"people": 0, "mappings_invalidated": False})

    from roop.face_clustering import cluster_face_embeddings, normalize_embedding
    from roop.recognition_registry import RECOGNITION_REGISTRY
    embeddings = []
    spaces = set()
    known_spaces = {spec.embedding_space_id: spec for spec in RECOGNITION_REGISTRY.values()}
    for face in faces:
        emb = getattr(face, 'embedding', None)
        if emb is None and isinstance(face, dict):
            emb = face.get('embedding')
        space_values = []
        for key in ('embedding_space_id', '_normed_embedding_space_id'):
            value = face.get(key) if isinstance(face, dict) else getattr(face, key, None)
            if value is not None:
                space_values.append(value)
        if (not space_values or any(value != space_values[0] for value in space_values)
                or space_values[0] not in known_spaces):
            return JSONResponse(status_code=400, content={
                "message": "target faces need one registered, full recognition namespace before clustering"})
        vector = normalize_embedding(emb)
        if vector is None or vector.size != known_spaces[space_values[0]].output_dim:
            return JSONResponse(status_code=400, content={
                "message": "target face has no usable embedding in its registered recognition namespace"})
        spaces.add(space_values[0])
        embeddings.append(vector)
    if len(spaces) != 1:
        return JSONResponse(status_code=400, content={
            "message": "target faces use mixed recognition namespaces and cannot be clustered together"})

    method = payload.get("method", payload.get("clustering_method", "dbscan"))
    eps = float(payload.get("eps", threshold))
    groups = list(cluster_face_embeddings(embeddings, method=method, eps=eps, distance_threshold=threshold))
    num_people = len(set(groups)) if groups else 0

    group_to_person = {}
    person_ids = []
    for grp in groups:
        if grp not in group_to_person:
            group_to_person[grp] = new_target_person_id()
        person_ids.append(group_to_person[grp])

    old_people = list(getattr(roop_globals, "TARGET_FACE_PERSON_IDS", []))
    roop_globals.TARGET_FACE_GROUP[:] = groups
    roop_globals.TARGET_FACE_PERSON_IDS[:] = person_ids
    roop_globals.TARGET_REFERENCE_FACE_IDS[:] = [
        new_target_reference_face_id() for _ in faces]
    state.active_target_person_source_mapping = {}
    state.active_target_person_names = {}
    if getattr(roop_globals, 'TARGET_FACE_NAMES', None):
        roop_globals.TARGET_FACE_NAMES.clear()
    _save_active_target_context_locked()
    return _target_faces_payload({"people": num_people,
                                  "mappings_invalidated": bool(old_people)})


# ── Run history (settings snapshot per produced output) ──────────────────────
# Every completed swap stores the exact settings payload next to the output
# names it produced, so any file in the Gallery can answer "how was this made?"
# and reload those settings for an A/B re-run.
HISTORY_FILE = "run_history.json"
_HISTORY_MAX = 200
# The positional face mapping is redundant with the stable IDs.
_HISTORY_STRIP = {"face_mapping", "detection", "video_method"}
# The request names some settings differently, and the render reads the request
# name. A run records that value under the setting's own name and drops the
# alias: a client that merges an entry back into its settings must not carry an
# alias that would then override later changes in its payloads.
_HISTORY_ALIASES = {"enhancer": "selected_enhancer", "upscale": "subsample_upscale",
                    "face_distance": "max_face_distance",
                    "autorotate": "autorotate_faces", "clip_text": "mask_clip_text"}


def _load_history() -> list:
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data
    except FileNotFoundError:
        # No history is the normal first-run state.  Do not report a fallback
        # until a history file exists but is unreadable or malformed.
        return []
    except Exception as _degrade_error:
        _swallowed("api.py:2378", _degrade_error, "fallback continued")
        pass
    return []


def _save_history(entries: list):
    try:
        tmp = HISTORY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(entries[:_HISTORY_MAX], fh, indent=1)
        os.replace(tmp, HISTORY_FILE)
    except Exception:
        traceback.print_exc()


def _record_run_history(payload: dict, produced_files: list, *, target: str | None = None):
    """Called after a completed swap run. Never fatal."""
    try:
        if not produced_files:
            return
        snap = {k: v for k, v in payload.items()
                if k not in _HISTORY_STRIP and k not in _HISTORY_ALIASES}
        snap.update({name: payload[alias] for alias, name in _HISTORY_ALIASES.items()
                     if payload.get(alias) is not None})
        # Duration + throughput, best-effort from the run accumulator. Older
        # entries and runs where the status line never showed a frame count
        # simply omit these; the UI treats them as unknown.
        now = time.time()
        started = _run_stats.get("start") or 0.0
        duration_s = round(now - started, 1) if started and now > started else 0.0
        _run_stats["duration_s"] = duration_s
        frames = _run_stats.get("frames_total") or _run_stats.get("frames_done") or 0
        fps = round(frames / duration_s, 1) if duration_s > 0 and frames else 0.0
        entry = {
            "id": int(now * 1000),
            "time": now,
            "outputs": [os.path.basename(f) for f in produced_files],
            "settings": snap,
            "duration_s": duration_s,
            "frames": frames,
            "fps": fps,
        }
        if target:
            entry["target"] = os.path.basename(target)
        # The per-job report (roop/stage_telemetry.build_summary): stage wall clocks, seek counts, passthrough /
        # GPU frames, peak VRAM, Stage 4 verification, speedup estimate. Absent on entries recorded before Phase 9
        # and on runs that never reached the 3-stage pipeline (the UI treats a missing report as unknown).
        _report = _stage_telemetry.summary()
        if _report:
            entry["report"] = _report
        entries = _load_history()
        entries.insert(0, entry)
        _save_history(entries)
    except Exception:
        traceback.print_exc()


@app.get("/api/history")
def get_history():
    # Entries recorded before post_swap._outputs_since skipped the resume journal list
    # journal.json as an output (and as the first one, so the run was named after it).
    from routes_output import _is_internal_output
    entries = _load_history()
    for e in entries:
        outs = e.get("outputs") if isinstance(e, dict) else None
        if isinstance(outs, list):
            e["outputs"] = [o for o in outs if not (isinstance(o, str) and _is_internal_output(o))]
    return {"entries": entries}


@app.post("/api/history/delete")
def delete_history(payload: dict = Body(...)):
    try:
        rid = int(payload.get("id", 0))
    except (TypeError, ValueError):
        rid = 0
    entries = [e for e in _load_history() if e.get("id") != rid]
    _save_history(entries)
    return {"entries": entries}


# ── Profiles (persisted settings presets) ────────────────────────────────────
PROFILES_FILE = "profiles.json"


@app.get("/api/profiles")
def get_profiles():
    try:
        with open(PROFILES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {"profiles": data}
    except FileNotFoundError:
        # Profiles are created only after the user saves one.  A missing file
        # therefore means an empty profile list, not a degraded load.
        return {"profiles": []}
    except Exception as _degrade_error:
        _swallowed("api.py:2450", _degrade_error, "fallback continued")
        pass
    return {"profiles": []}


@app.post("/api/profiles")
def save_profiles(payload: dict = Body(...)):
    profiles = payload.get("profiles", [])
    if not isinstance(profiles, list):
        return JSONResponse(status_code=400, content={"message": "profiles must be a list"})
    try:
        tmp = PROFILES_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(profiles, f, indent=2)
        os.replace(tmp, PROFILES_FILE)
    except Exception as e:
        _swallowed("api.py:2465", e, "fallback continued")
        return JSONResponse(status_code=500, content={"message": str(e)})
    return {"status": "success", "count": len(profiles)}








# ── Person ids for the live-preview overlay ──────────────────────────────────
# The overlay numbers each detected face. To keep those numbers meaningful and
# stable, we bind each detected face to the nearest CAPTURED target person (the
# ones the user assigns sources to), so the box label matches that person's
# number and doesn't drift frame-to-frame. Faces matching no captured person are
# numbered after the known persons; with nothing captured yet we fall back to a
# deterministic left-to-right numbering. Ids are 0-based; the UI shows id + 1.
# Min cosine similarity to bind a detected face to a captured person. Kept low
# (0.20) so the SAME person keeps their number through hard frames (steep
# profile, motion blur, partial occlusion) where the embedding similarity dips —
# arcface same-person stays well above this while different people fall below it,
# so Person 1 remains Person 1 throughout without mislabeling strangers.
_PREVIEW_TARGET_MATCH_THRESH = 0.20


def _face_normed_emb(f):
    """Return a unit-length embedding for a detected face, or None."""
    # InsightFace Face exposes fields as attributes, while a few test and
    # import paths use mappings.  Indexing a Face first raises KeyError for a
    # perfectly valid attribute and used to print one fallback per process.
    e = getattr(f, "normed_embedding", None)
    if e is None and isinstance(f, Mapping):
        e = f.get("normed_embedding")
    if e is None:
        raw = getattr(f, "embedding", None)
        if raw is None and isinstance(f, Mapping):
            raw = f.get("embedding")
        if raw is not None:
            e = raw
    if e is None:
        return None
    e = np.asarray(e, dtype=np.float32).flatten()
    n = float(np.linalg.norm(e))
    return e / n if n > 0 else None


def _target_person_embs():
    """All captured embeddings grouped by person rank (multi-angle aware), so a
    detected face can be matched against each captured angle of a person rather
    than a blurred mean. Empty if nothing captured."""
    by_rank = {}
    try:
        captured = list(roop_globals.TARGET_FACES)
        if not captured:
            return by_rank
        ranks = _target_groups_ranked()
        for face, r in zip(captured, ranks):
            e = _face_normed_emb(face)
            if e is not None:
                by_rank.setdefault(r, []).append(e)
    except Exception as _degrade_error:
        _swallowed("api.py:2527", _degrade_error, "fallback continued")
        return {}
    return by_rank


def _preview_person_ids(idx, faces):
    """Number the detected faces for the overlay.

    Each detected face is bound to the captured target person whose closest
    captured angle best matches it, so the box label equals that person's
    number and stays put across the clip (one person per id per frame) even as
    they turn. Faces matching no captured person are numbered after the known
    persons. With nothing captured yet, fall back to deterministic left-to-right
    numbering. Ids are 0-based; the UI shows id + 1.
    """
    by_rank = _target_person_embs()
    if not by_rank:
        return list(range(len(faces)))          # positional, deterministic

    next_extra = max(by_rank) + 1
    ids, used = [], set()
    for f in faces:
        e = _face_normed_emb(f)
        pid = None
        if e is not None:
            best_r, best_s = None, _PREVIEW_TARGET_MATCH_THRESH
            for r, embs in by_rank.items():
                if r in used:
                    continue
                s = max(float(np.dot(e, b)) for b in embs)   # best-matching angle
                if s > best_s:
                    best_s, best_r = s, r
            if best_r is not None:
                pid = best_r
                used.add(best_r)
        if pid is None:
            pid = next_extra
            next_extra += 1
        ids.append(pid)
    return ids


def _apply_merger_settings(payload):
    """Push the DFL merger post-op knobs from a request onto roop.globals.

    Six numeric settings that /api/preview and /api/swap both need to apply
    identically — a preview that ignored them would be previewing something
    other than what the render produces. One helper rather than the same six
    lines twice, so the two paths cannot drift apart.
    """
    for key, default in (("merger_hist_match", 0.0),
                         ("merger_sharpen", 0.0),
                         ("merger_motion_blur", 0.0),
                         ("merger_grain_match", 0.0),
                         ("merger_degrade", 0.0),
                         ("merger_clarity", 0.0),
                         ("output_face_scale", 0.0)):
        fallback = getattr(roop_globals.CFG, key, default)
        try:
            value = float(payload.get(key, fallback))
        except (TypeError, ValueError):
            value = default
        setattr(roop_globals, key, value)
    # Plate-adaptive limit on sharpen + clarity (see procmgr_merger.plate_sharpness_gate).
    roop_globals.merger_match_sharpness = bool(payload.get(
        "merger_match_sharpness", getattr(roop_globals.CFG, "merger_match_sharpness", True)))
    try:
        roop_globals.merger_sharpness_headroom = float(payload.get(
            "merger_sharpness_headroom", getattr(roop_globals.CFG, "merger_sharpness_headroom", 0.7)))
    except (TypeError, ValueError):
        roop_globals.merger_sharpness_headroom = 0.7


def _apply_eye_restore_settings(payload):
    """Push the eye-restore knobs from a request onto roop.globals.

    Same reasoning as _apply_merger_settings: /api/preview and /api/swap must
    apply them identically or the preview stops predicting the render. Kept off
    the ProcessOptions constructor that `restore_original_mouth` goes through,
    because that parameter is positional all the way down through
    core.batch_process_regular and the frozen Gradio tab.
    """
    fallback = getattr(roop_globals.CFG, "restore_original_eyes", False)
    roop_globals.restore_original_eyes = bool(payload.get("restore_original_eyes", fallback))
    for key, default in (("eyes_blend_amount", 1.0),
                         ("eyes_feather_blend", 25.0),
                         ("eyes_size_factor", 1.0),
                         ("eyes_radius_x", 1.0),
                         ("eyes_radius_y", 1.0)):
        fb = getattr(roop_globals.CFG, key, default)
        try:
            value = float(payload.get(key, fb))
        except (TypeError, ValueError):
            value = default
        setattr(roop_globals, key, value)


def _apply_stage11_settings(payload, preview_frame=None):
    """Stage 11 "Expression & Gaze Fidelity", the identity lock and the per-clip lists, onto roop.globals.

    Same reasoning as _apply_eye_restore_settings: /api/preview and /api/swap must apply these
    identically or the preview stops predicting the render. The two LISTS (identity pins, roto
    zones) are per clip, not settings: they arrive with the request and are CLEARED by any request
    that does not carry them, so a zone drawn for one clip can never leak into the next render.
    `preview_frame` is the UI frame /api/preview is drawing (a preview calls process_frame with no
    frame index), None for a render, whose frame base is set from the clip's start frame.
    """
    from roop import identity_lock as _il
    from roop import roto_polygons as _roto
    cfg = roop_globals.CFG

    def _num(key, default, lo, hi, cast=float):
        try:
            v = cast(payload.get(key, getattr(cfg, key, default)))
        except (TypeError, ValueError):
            v = default
        return min(hi, max(lo, v))

    roop_globals.pupil_gaze_retention = _num("pupil_gaze_retention", 0.0, 0.0, 1.0)
    roop_globals.micro_expression_restore = _num("micro_expression_restore", 0.0, 0.0, 1.0)
    roop_globals.inner_mouth_preserve = bool(payload.get(
        "inner_mouth_preserve", getattr(cfg, "inner_mouth_preserve", False)))
    roop_globals.identity_lock = bool(payload.get("identity_lock", getattr(cfg, "identity_lock", False)))
    roop_globals.identity_lock_margin = _num("identity_lock_margin", 0.08, 0.0, 0.5)
    roop_globals.identity_lock_hold = _num("identity_lock_hold", 3, 1, 30, int)
    roop_globals.identity_pins = _il.sanitize_pins(payload.get("identity_pins"))
    roop_globals.roto_polygons = _roto.sanitize(payload.get("roto_polygons"))
    roop_globals.roto_preview_frame = None if preview_frame is None else int(preview_frame)


def _apply_surgical_settings(payload):
    """Mouth-aperture restore + XSeg occlusion governance onto roop.globals.

    Mask_RealityUX and ProcessMgr read these off roop.globals. Until this helper
    existed only the /enhancer route ever wrote them, so the Settings-panel and
    Face Swap controls were saved to config.yaml and never reached the engine
    that reads them. Same shape as _apply_eye_restore_settings, for the same
    reason: preview and render must apply them identically.
    """
    cfg = roop_globals.CFG
    from roop.stage4_settings import values as stage4_values
    roop_globals.stage4_overrides = stage4_values(payload, cfg)
    roop_globals.restore_original_mouth = bool(payload.get(
        "restore_original_mouth", getattr(cfg, "restore_original_mouth", False)))
    roop_globals.enable_xseg_occlusion = bool(payload.get(
        "enable_xseg_occlusion", getattr(cfg, "enable_xseg_occlusion", False)))
    try:
        roop_globals.mouth_open_threshold = min(0.5, max(0.05, float(payload.get(
            "mouth_open_threshold", getattr(cfg, "mouth_open_threshold", 0.18)))))
    except (TypeError, ValueError):
        roop_globals.mouth_open_threshold = 0.18
    try:
        roop_globals.occlusion_erosion = min(5, max(1, int(payload.get(
            "occlusion_erosion", getattr(cfg, "occlusion_erosion", 3)))))
    except (TypeError, ValueError):
        roop_globals.occlusion_erosion = 3
    # A request value the settings route would refuse is ignored: bool("false") is True, and nothing clamped the numbers.
    for key in (*_OCCLUSION_BOOLS, "occlusion_gap_bridge_max", "occlusion_depth_backend", "occlusion_seam_ema_alpha"):
        value = getattr(cfg, key, getattr(roop_globals, key))
        if key in payload and _validate_settings_payload({key: payload[key]}) is None:
            value = payload[key]
        setattr(roop_globals, key, value)


def _apply_enhancer_settings(payload):
    """Enhancer alignment + the second colour pass + tile diffusion, onto roop.globals.

    Both are opt-in and both change pixels, so preview and run must agree —
    same reason as the other helpers here.
    """
    for key, default in (("enhancer_align", False),
                         ("color_match_after_enhance", False)):
        fallback = getattr(roop_globals.CFG, key, default)
        setattr(roop_globals, key, bool(payload.get(key, fallback)))

    roop_globals.restoration_mode = str(payload.get("restoration_mode", getattr(roop_globals.CFG, "restoration_mode", "balanced")))
    for key, default, caster in (
        ("tile_diffusion_strength", 0.65, float),
        ("tile_diffusion_steps", 2, int),
        ("tile_diffusion_tile_size", 512, int),
        ("tile_diffusion_overlap", 64, int),
    ):
        fallback = getattr(roop_globals.CFG, key, default)
        try:
            val = caster(payload.get(key, fallback))
        except (TypeError, ValueError):
            val = default
        setattr(roop_globals, key, val)

    from roop import render_policy
    realism = render_policy.ultramax_realism_settings(payload, cfg=roop_globals.CFG)
    for key, val in realism.items():
        setattr(roop_globals, key, val)


def _apply_target_appearance_settings(payload):
    """Apply target-conditioned lighting controls consistently to preview/run."""
    cfg = roop_globals.CFG
    roop_globals.target_conditioned_appearance = bool(payload.get(
        "target_conditioned_appearance",
        getattr(cfg, "target_conditioned_appearance", False)))
    for key, default in (("target_conditioned_appearance_strength", 0.75),
                         ("target_conditioned_appearance_temporal_alpha", 0.30),
                         ("target_conditioned_appearance_cache_size", 256)):
        fallback = getattr(cfg, key, default)
        try:
            value = float(payload.get(key, fallback))
            if key.endswith("cache_size"):
                value = int(value)
        except (TypeError, ValueError):
            value = default
        setattr(roop_globals, key, value)


def _apply_adaptive_enhancer_settings(payload):
    """Keep the adaptive profile identical in preview and video runs."""
    allowed = {"FAST", "BALANCED", "REALISTIC", "MAX QUALITY"}
    fallback = getattr(roop_globals.CFG, "adaptive_enhancer_profile", "BALANCED")
    value = str(payload.get("adaptive_enhancer_profile", fallback) or fallback).upper()
    roop_globals.adaptive_enhancer_profile = value if value in allowed else "BALANCED"


def _apply_temporal_compositing_settings(payload):
    """Apply Phase 12 paste-back controls consistently to preview and video."""
    cfg = roop_globals.CFG
    roop_globals.temporal_compositing = bool(payload.get(
        "temporal_compositing",
        getattr(cfg, "temporal_compositing", False)))
    for key, default in (
            ("temporal_compositing_strength", 0.65),
            ("temporal_compositing_mask_alpha", 0.30),
            ("temporal_compositing_cache_size", 256),
            ("temporal_compositing_detail_weight", 0.86),
            ("temporal_compositing_color_strength", 0.55),
            ("temporal_compositing_max_feather", 8)):
        fallback = getattr(cfg, key, default)
        try:
            value = float(payload.get(key, fallback))
            if key.endswith("cache_size") or key.endswith("max_feather"):
                value = int(value)
        except (TypeError, ValueError):
            value = default
        setattr(roop_globals, key, value)


def _apply_temporal_quality_settings(payload):
    """Apply Phase 13 QC controls consistently to preview and video."""
    cfg = roop_globals.CFG
    roop_globals.temporal_quality_control = bool(payload.get(
        "temporal_quality_control",
        getattr(cfg, "temporal_quality_control", False)))
    roop_globals.temporal_quality_logging = bool(payload.get(
        "temporal_quality_logging",
        getattr(cfg, "temporal_quality_logging", False)))
    for key, default in (("temporal_quality_history", 4),
                         ("temporal_quality_cache_size", 256)):
        try:
            value = int(payload.get(key, getattr(cfg, key, default)))
        except (TypeError, ValueError):
            value = default
        setattr(roop_globals, key, max(2 if key.endswith("history") else 1, value))


def _normalize_mouth_custody(payload):
    """Stage 17: make ``mouth_custody_mode`` / ``override_audio_path`` / ``audio_offset_ms`` and the legacy
    ``lipsync_enabled`` / ``restore_original_mouth`` / ``lipsync_audio_*`` keys agree, in place, before anything reads
    either (roop/mouth_custody.py). Idempotent. Returns a 422 response for a request the fields cannot satisfy
    (unknown mode, slip outside +-500 ms, an override track that is not an existing audio file), else None.
    """
    from roop import mouth_custody
    try:
        mouth_custody.normalize_payload(
            payload, lambda key, default: getattr(roop_globals.CFG, key, default))
    except mouth_custody.MouthCustodyError as error:
        return JSONResponse(status_code=422, content={"message": str(error)})
    return None


def _apply_expression_restorer_settings(payload):
    """Stage 5B: the region expression restorer and the second restorer slot, onto roop.globals.

    Raw values; `roop.expression_restorer.ExpressionConfig.from_source` clamps them where they are read."""
    from roop.expression_restorer import ExpressionConfig
    defaults = ExpressionConfig()
    for key, field in ExpressionConfig.KEYS.items():
        setattr(roop_globals, key, payload.get(key, getattr(roop_globals.CFG, key, getattr(defaults, field))))
    roop_globals.restorer_2 = payload.get("restorer_2", getattr(roop_globals.CFG, "restorer_2", "None")) or "None"


def _apply_lipsync_settings(payload):
    """Lip-sync (Wav2Lip / MuseTalk) toggle, model, co-articulation mode,
    oral cavity restoration, onto roop.globals.

    Stage 17 adds the mouth-custody mode, the override track the remux reads, the audio slip and the distributed
    chunk's start frame. ``_normalize_mouth_custody`` has already made the legacy keys below agree with them.
    """
    roop_globals.mouth_custody_mode = str(payload.get("mouth_custody_mode") or "off")
    roop_globals.override_audio_path = payload.get("override_audio_path") or None
    try:
        roop_globals.audio_offset_ms = float(payload.get("audio_offset_ms") or 0.0)
        roop_globals.lipsync_frame_offset = int(payload.get("lipsync_frame_offset") or 0)
    except (TypeError, ValueError):
        roop_globals.audio_offset_ms, roop_globals.lipsync_frame_offset = 0.0, 0
    for key, default in (("lipsync_enabled", False),
                         ("lipsync_audio_source", "original"),
                         ("lipsync_model", "wav2lip"),
                         ("lipsync_coarticulation_mode", "keep_target_lips"),
                         ("oral_cavity_restore", True)):
        fallback = getattr(roop_globals.CFG, key, default)
        value = payload.get(key, fallback)
        if key in ("lipsync_enabled", "oral_cavity_restore"):
            setattr(roop_globals, key, bool(value))
        else:
            setattr(roop_globals, key, str(value) if value is not None else default)
    roop_globals.lipsync_audio_path = payload.get("lipsync_audio_path") or None
    try:
        jaw_str = float(payload.get("jaw_coarticulation_strength", getattr(roop_globals.CFG, "jaw_coarticulation_strength", 0.6)))
    except (TypeError, ValueError):
        jaw_str = 0.6
    roop_globals.jaw_coarticulation_strength = jaw_str



def _apply_lut_grading_settings(payload):
    """Colour grade: every control is composed into ONE .cube (roop/color_grade.py), which the preview
    applies and, with `lut_bake`, the writers bake into the output."""
    from roop import color_grade
    params = color_grade.params_from(payload, roop_globals.CFG)
    user_lut = str(payload.get("lut_path") if "lut_path" in payload
                   else getattr(roop_globals.CFG, "lut_path", "") or "")
    roop_globals.lut_path = color_grade.effective_lut(params, user_lut)
    roop_globals.lut_bake = bool(payload.get("lut_bake", getattr(roop_globals.CFG, "lut_bake", False)))
    for key, value in params.items():
        setattr(roop_globals, key, value)


def _apply_parser_region_settings(payload):
    """Push the Face Parser region selection onto roop.globals.

    Its own helper rather than a tail on the eye one: these are not numbers —
    a list of group names and a {group: grow_px} map — and a helper whose name
    says "eye restore" while it also decides the mask is the kind of thing
    nobody finds until it is wrong.
    """
    regions = payload.get("parser_regions", getattr(roop_globals.CFG, "parser_regions", None))
    roop_globals.parser_regions = list(regions) if isinstance(regions, (list, tuple)) else None
    grow = payload.get("parser_region_grow", getattr(roop_globals.CFG, "parser_region_grow", None))
    roop_globals.parser_region_grow = dict(grow) if isinstance(grow, dict) else None
    gfp = payload.get("glasses_frame_protect",
                      getattr(roop_globals.CFG, "glasses_frame_protect", True))
    roop_globals.glasses_frame_protect = bool(gfp) if gfp is not None else True


# ── Live preview swap ────────────────────────────────────────────────────────
def _missing_model_reason(exc: BaseException):
    """The message of a "the model file is not there" failure (utilities._handle_missing_model, DFM), else None."""
    text = str(exc)
    if "is not available locally" in text or (isinstance(exc, FileNotFoundError) and "model" in text.lower()):
        return text
    return None


@app.post("/api/preview/authorize")
def preview_authorize(payload: dict = Body(...)):
    if not _configuration_ready():
        return _configuration_initializing()
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
        return JSONResponse(status_code=403, content={
            "message": "Confirm project-specific rights and subject consent before swapped previews.",
            "consent_required": True})
    if _render_active():
        return _render_active_response()
    payload = dict(payload)
    with _target_context_lock:
        idx, media_id, target_error = _activate_target_from_payload(
            payload, index=payload.get("index", state.selected_target_index), refresh=False)
        if target_error:
            return target_error
        request = _canonical_processing_request(
            payload, target_media_index=idx, target_media_id=media_id)
        if idx >= len(list_files_process):
            return JSONResponse(status_code=404, content={"message": "no target"})
        try:
            granted, reason = _create_preview_consent_session(
                request, list_files_process[idx].filename)
        except (OSError, TypeError, ValueError) as exc:
            granted, reason = None, f"preview inputs could not be scoped: {exc}"
    if not granted:
        return JSONResponse(status_code=403, content={
            "message": reason, "consent_required": True})
    return granted


@app.post("/api/preview/consent/revoke")
def preview_consent_revoke(payload: dict = Body(default={})):
    token = payload.get("preview_consent_id") if isinstance(payload, dict) else None
    if not _revoke_preview_consent(token):
        return JSONResponse(status_code=404, content={"message": "preview authorization not found"})
    return {"status": "revoked"}


@app.post("/api/preview")
def preview(payload: dict = Body(...)):
    """Render the selected target frame, optionally with a live face swap."""
    if not _configuration_ready():
        return _configuration_initializing()
    refused = _terms_refusal()
    if refused is not None:
        return refused
    # Refused BEFORE any state is touched. Past this point a preview sets the
    # process-global `is_preview` (which narrows the pooled sessions' width for
    # every thread, the render's workers included), runs a swap on the shared
    # GPU, and ends in `torch.cuda.empty_cache()` - none of which a running
    # render should have done to it. The React panel already defers its own
    # previews while processing, but the grid loader, a second tab and a direct
    # API client do not.
    if _render_active():
        return _render_active_response()
    if bool((payload or {}).get("fake_preview")):
        allowed, reason = _check_preview_consent(
            (payload or {}).get("preview_consent_id"), verify_inputs=False)
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": reason, "consent_required": True})
    _mouth_error = _normalize_mouth_custody(payload)
    if _mouth_error is not None:
        return _mouth_error
    _preview_request_lock.acquire()
    target_context_lock_held = False
    try:
        # The preview must read one complete target context.  A target switch
        # cannot replace the process-global compatibility arrays halfway through
        # detection/swap and pair B's media with A's identities.
        _target_context_lock.acquire()
        target_context_lock_held = True
        payload = dict(payload or {})
        solo_stage = payload.get("solo_stage")
        idx, media_id, target_error = _activate_target_from_payload(
            payload, index=payload.get("index", state.selected_target_index), refresh=False)
        if target_error:
            return target_error
        payload["index"] = idx
        payload["target_index"] = idx
        payload["target_media_id"] = media_id
        frame = int(payload.get("frame", 1))
        fake = bool(payload.get("fake_preview", False))
        processing_request = _canonical_processing_request(
            payload, target_media_index=idx, target_media_id=media_id)
        if fake:
            allowed, reason = _check_preview_consent(
                payload.get("preview_consent_id"), processing_request)
            if not allowed:
                return JSONResponse(status_code=403, content={
                    "message": reason, "consent_required": True})

        def revoked_preview_response():
            return (_preview_consent_error(payload.get("preview_consent_id"), processing_request)
                    if fake else None)

        roop_globals.is_preview = True
        roop_globals.solo_stage = solo_stage
        _update_mask_offsets_from_payload(payload)
        _routes_identity.apply_identity_blend_from_payload(payload)
        _save_target_mapping_from_payload(payload)
        # Echoed on EVERY response below (including the diagnostic and error
        # ones) so the client can tell a response for the selection it still
        # wants from one for a selection it has since left.
        echo = _selection_response_fields(processing_request, frame=frame, fake=fake)
        _log_normalized_selection(processing_request, "preview", echo["preview_signature"])

        if idx >= len(list_files_process):
            return JSONResponse(status_code=404, content={"message": "no target", **echo})

        filename = list_files_process[idx].filename
        _check_decode_limits_for_target(filename)
        target_info = None
        if util.is_video(filename) or filename.lower().endswith("gif") or util.is_animated_webp(filename):
            from roop.capturer import _probe_video
            target_info = _probe_video(filename)
            if target_info and "sar_val" in target_info:
                roop_globals.video_sar = float(target_info["sar_val"])
            try:
                current_frame = _preview_frames.get_frame(filename, frame)
            except _preview_provider.PreviewTimeout as exc:
                return _preview_timeout_response(exc, **echo)
        else:
            roop_globals.video_sar = 1.0
            current_frame = get_image_frame(filename)
        if current_frame is None:
            return JSONResponse(status_code=404, content={"message": "no frame", **echo})

        sar_fields = {
            "sar": target_info.get("sar", "1:1") if target_info else "1:1",
            "sar_val": float(target_info.get("sar_val", 1.0)) if target_info else 1.0,
            "dar": target_info.get("dar", "") if target_info else "",
            "dar_val": float(target_info.get("dar_val", 0.0)) if target_info else 0.0,
            "color_badge": target_info.get("color_badge", "sRGB 8-bit") if target_info else "sRGB 8-bit",
        }

        # Apply detection resolution before any detection so the face-box overlay and
        # the swap both use the chosen det_size (640 accurate / 320 fast).
        roop_globals.default_det_size = bool(payload.get("default_det_size", roop_globals.CFG.default_det_size))
        roop_globals.face_detector_size = str(payload.get("face_detector_size", roop_globals.CFG.face_detector_size))
        roop_globals.face_detector_threshold = float(payload.get("face_detector_threshold", roop_globals.CFG.face_detector_threshold))
        roop_globals.face_detector_nms = float(payload.get("face_detector_nms", roop_globals.CFG.face_detector_nms))
        roop_globals.refine_landmarks = bool(payload.get("refine_landmarks", getattr(roop_globals.CFG, "refine_landmarks", False)))
        roop_globals.swap_model_mask_strength = float(payload.get("swap_model_mask_strength", getattr(roop_globals.CFG, "swap_model_mask_strength", 0.0)))
        roop_globals.jaw_reshape = bool(payload.get("jaw_reshape", getattr(roop_globals.CFG, "jaw_reshape", False)))
        roop_globals.jaw_reshape_strength = float(payload.get("jaw_reshape_strength", getattr(roop_globals.CFG, "jaw_reshape_strength", 0.5)))
        roop_globals.detail_transfer_strength = float(payload.get("detail_transfer_strength", getattr(roop_globals.CFG, "detail_transfer_strength", 0.0)))
        roop_globals.light_harmonizer = bool(payload.get("light_harmonizer", getattr(roop_globals.CFG, "light_harmonizer", False)))
        roop_globals.light_harmonizer_key_intensity = float(payload.get("light_harmonizer_key_intensity", getattr(roop_globals.CFG, "light_harmonizer_key_intensity", 1.0)))
        roop_globals.light_harmonizer_ambient_bias = float(payload.get("light_harmonizer_ambient_bias", getattr(roop_globals.CFG, "light_harmonizer_ambient_bias", 0.0)))
        roop_globals.light_harmonizer_eye_specular = float(payload.get("light_harmonizer_eye_specular", getattr(roop_globals.CFG, "light_harmonizer_eye_specular", 0.8)))
        roop_globals.light_harmonizer_shadow_occlusion = float(payload.get("light_harmonizer_shadow_occlusion", getattr(roop_globals.CFG, "light_harmonizer_shadow_occlusion", 0.6)))
        roop_globals.mask_edge_mode = payload.get("mask_edge_mode", getattr(roop_globals.CFG, "mask_edge_mode", "gaussian"))
        roop_globals.mask_guided_filter = bool(payload.get("mask_guided_filter", getattr(roop_globals.CFG, "mask_guided_filter", False)))
        roop_globals.mask_flow_warp = bool(payload.get("mask_flow_warp", getattr(roop_globals.CFG, "mask_flow_warp", False)))
        roop_globals.restore_ultra_frequency_blend = bool(payload.get("restore_ultra_frequency_blend", getattr(roop_globals.CFG, "restore_ultra_frequency_blend", True)))
        roop_globals.restore_ultra_detail_weight = float(payload.get("restore_ultra_detail_weight", getattr(roop_globals.CFG, "restore_ultra_detail_weight", 0.75)))
        roop_globals.ultramax_swap_lowband = bool(payload.get("ultramax_swap_lowband", getattr(roop_globals.CFG, "ultramax_swap_lowband", True)))
        roop_globals.ultramax_detail_weight = float(payload.get("ultramax_detail_weight", getattr(roop_globals.CFG, "ultramax_detail_weight", 0.75)))
        roop_globals.restore_ultra_inner_only = bool(payload.get("restore_ultra_inner_only", getattr(roop_globals.CFG, "restore_ultra_inner_only", False)))
        roop_globals.restore_ultra_profile = str(payload.get("restore_ultra_profile", getattr(roop_globals.CFG, "restore_ultra_profile", "QUALITY")))
        roop_globals.restore_ultra_adaptive_strength = bool(payload.get("restore_ultra_adaptive_strength", getattr(roop_globals.CFG, "restore_ultra_adaptive_strength", True)))
        roop_globals.restore_ultra_identity_guard = bool(payload.get("restore_ultra_identity_guard", getattr(roop_globals.CFG, "restore_ultra_identity_guard", True)))
        roop_globals.mask_erode_dilate_radius = int(payload.get(
            "mask_erode_dilate_radius",
            getattr(roop_globals.CFG, "mask_erode_dilate_radius", 0)))
        roop_globals.boundary_illumination_strength = float(payload.get("boundary_illumination_strength", getattr(roop_globals.CFG, "boundary_illumination_strength", 0.0)))
        roop_globals.identity_detail_strength = float(payload.get("identity_detail_strength", getattr(roop_globals.CFG, "identity_detail_strength", 0.0)))
        roop_globals.expression_restore_strength = float(payload.get("expression_restore_strength", getattr(roop_globals.CFG, "expression_restore_strength", 0.0)))
        roop_globals.expression_restore_region = payload.get("expression_restore_region", getattr(roop_globals.CFG, "expression_restore_region", "all"))
        roop_globals.expression_gaze_follow = float(payload.get("expression_gaze_follow", getattr(roop_globals.CFG, "expression_gaze_follow", 0.0)) or 0.0)
        roop_globals.expression_blink_sync = bool(payload.get("expression_blink_sync", getattr(roop_globals.CFG, "expression_blink_sync", False)))
        _apply_expression_restorer_settings(payload)
        roop_globals.rescue_small_faces = bool(payload.get("rescue_small_faces", getattr(roop_globals.CFG, "rescue_small_faces", False)))
        roop_globals.detector_engine = payload.get("detector_engine", getattr(roop_globals.CFG, "detector_engine", "scrfd"))
        roop_globals.detector_scale_pyramid = payload.get("detector_scale_pyramid", getattr(roop_globals.CFG, "detector_scale_pyramid", "auto"))
        _apply_merger_settings(payload)
        _apply_eye_restore_settings(payload)
        _apply_stage11_settings(payload, preview_frame=frame)
        _apply_surgical_settings(payload)
        _apply_parser_region_settings(payload)
        _apply_enhancer_settings(payload)
        _apply_target_appearance_settings(payload)
        _apply_temporal_compositing_settings(payload)
        _apply_temporal_quality_settings(payload)
        _apply_lipsync_settings(payload)
        _apply_lut_grading_settings(payload)

        roop_globals.face_swap_mode = processing_request["swap_mode"]
        selection_state = processing_request["selection_state"]
        roop_globals.selected_enhancer = payload.get("enhancer", "None")
        _apply_adaptive_enhancer_settings(payload)
        roop_globals.codeformer_fidelity = float(payload.get(
            "codeformer_fidelity", getattr(roop_globals.CFG, "codeformer_fidelity", 0.5)))
        roop_globals.distance_threshold = float(payload.get("face_distance", roop_globals.CFG.max_face_distance))
        roop_globals.blend_ratio = float(payload.get(
            "blend_ratio", getattr(roop_globals.CFG, "blend_ratio", 0.8)))
        roop_globals.no_face_action = index_of_no_face_action(payload.get(
            "no_face_action", roop_globals.CFG.no_face_action))
        roop_globals.vr_mode = bool(payload.get(
            "vr_mode", getattr(roop_globals.CFG, "vr_mode", False)))
        roop_globals.autorotate_faces = bool(payload.get(
            "autorotate", getattr(roop_globals.CFG, "autorotate_faces", True)))
        roop_globals.subsample_size = int(str(payload.get("upscale", "256px"))[:3])
        roop_globals.execution_threads = roop_globals.CFG.max_threads
        roop_globals.color_transfer_mode = payload.get("color_transfer_mode", getattr(roop_globals.CFG, "color_transfer_mode", "rct"))
        roop_globals.skin_tone_warmth = float(payload.get(
            "skin_tone_warmth", getattr(roop_globals.CFG, "skin_tone_warmth", 0.0)))
        roop_globals.saturation_match = float(payload.get(
            "saturation_match", getattr(roop_globals.CFG, "saturation_match", 0.0)))
        roop_globals.specular_highlight_recovery = float(payload.get(
            "specular_highlight_recovery", getattr(roop_globals.CFG, "specular_highlight_recovery", 0.0)))
        roop_globals.ambient_shadow_match = float(payload.get(
            "ambient_shadow_match", getattr(roop_globals.CFG, "ambient_shadow_match", 0.0)))
        roop_globals.subdermal_warmth_match = float(payload.get(
            "subdermal_warmth_match", getattr(roop_globals.CFG, "subdermal_warmth_match", 0.0)))
        roop_globals.sam2_model_size = payload.get("sam2_model_size", getattr(roop_globals.CFG, "sam2_model_size", "tiny"))

        # Pre-align analysis modules so get_all_faces and live_swap build the exact same FaceAnalysis set
        pose_features_need_68 = bool(getattr(roop_globals, 'refine_landmarks', False))
        modules = ["landmark_2d_106", "detection", "recognition"]
        autorotate = bool(getattr(roop_globals, 'autorotate_faces', False))
        if pose_features_need_68 or autorotate:
            modules.insert(0, "landmark_3d_68")
        roop_globals.lm68_lazy = (not pose_features_need_68 and autorotate)
        if roop_globals.face_swap_mode in ("all_female", "all_male"):
            modules.append("genderage")
        roop_globals.g_desired_face_analysis = modules

        faces_list = []
        person_ids = []
        kps_list = []
        anchors_list = []
        pose_list = []
        try:
            faces = _faces_in_target_selection_order(current_frame)
            if faces:
                for f in faces:
                    bbox = f["bbox"].astype(int).tolist()
                    faces_list.append(bbox)
                    # 5-point keypoints, so a mask painted in frame space can carry
                    # ref_kps and be warped into the aligned face crop.
                    k = f.get("kps") if isinstance(f, dict) else getattr(f, "kps", None)
                    kps = np.asarray(k).astype(float).tolist() if k is not None else None
                    kps_list.append(kps)
                    # (nose, chin) a roto zone is pinned to - the SAME function the render
                    # recomputes per frame, so a pin's reference and its tracking agree.
                    from roop import roto_polygons as _roto_anchors
                    _anc = _roto_anchors.face_anchors(f)
                    anchors_list.append([_anc[0].tolist(), _anc[1].tolist()] if _anc else None)
                    pose_list.append(None)
                person_ids = _preview_person_ids(idx, faces)
        except Exception as _degrade_error:
            _swallowed("api.py:2831", _degrade_error, "fallback continued")
            pass

        selection_diagnostic = _selection_diagnostic_for_mode(
            roop_globals.face_swap_mode, selection_state)
        if selection_diagnostic:
            image = _bgr_to_preview_dataurl(current_frame)
            denied = revoked_preview_response()
            if denied is not None:
                return denied
            return {
                "image": image,
                "faces": faces_list,
                "person_ids": person_ids,
                "kps": kps_list, "anchors": anchors_list,
                "pose": pose_list,
                "face_index_order": _TARGET_FACE_INDEX_ORDER,
                **echo,
                **sar_fields,
                "target_index": idx,
                "target_media_id": media_id,
                "selection_state": selection_state,
                "selection_diagnostic": selection_diagnostic,
                "target_required": True if selection_diagnostic == "target_required" else False,
                "message": (_TARGET_REQUIRED_MESSAGE
                             if selection_diagnostic == "target_required"
                             else _selection_message(selection_diagnostic)),
            }

        if not fake or len(roop_globals.INPUT_FACESETS) < 1:
            image = _bgr_to_preview_dataurl(current_frame)
            denied = revoked_preview_response()
            if denied is not None:
                return denied
            return {"image": image, "faces": faces_list, "person_ids": person_ids, "kps": kps_list, "anchors": anchors_list, "pose": pose_list, "face_index_order": _TARGET_FACE_INDEX_ORDER, **echo, **sar_fields, "target_index": idx, "target_media_id": media_id}

        try:
            from roop.core import live_swap, get_processing_plugins
            from roop.ProcessOptions import ProcessOptions

            swap_model = payload.get("swap_model", "inswapper")
            mask_engine = map_mask_engines(payload.get("mask_engine", "None"),
                                           payload.get("mask_engine_2", "None"),
                                           payload.get("clip_text", ""))
            mapped = mapped_facesets(
                processing_request["source_index_mapping"],
                processing_request["swap_mode"],
            )
            face_index = processing_request["source_index"]

            options = ProcessOptions(
                get_processing_plugins(mask_engine, swap_model=swap_model),
                roop_globals.distance_threshold, roop_globals.blend_ratio,
                roop_globals.face_swap_mode, face_index, payload.get("clip_text", ""),
                # Manual brush mask from the preview box. ProcessMgr parses this JSON
                # ({"<faceset>": {exclude, canonical, ref_kps}}); '' means none.
                payload.get("imagemask") or None,
                int(payload.get("num_swap_steps", 1)), roop_globals.subsample_size,
                bool(payload.get("show_mask_offsets", False)),
                bool(payload.get("restore_original_mouth", False)),
                use_3d_recon=bool(payload.get("use_3d_recon", False)),
                use_source_bank=bool(payload.get("use_source_bank", False)),
                use_frontalization=bool(payload.get("use_frontalization", False)),
                frontalization_threshold=float(payload.get("frontalization_threshold", 30.0)),
                swap_model=swap_model,
                stabilize_method=payload.get("stabilize_method", "one_euro"),
                stabilize_face=bool(payload.get("stabilize_face", False)),
                selection_state=selection_state,
                processing_request=processing_request)

            # The swap audit for THIS preview call: which detected faces were
            # routed, swapped, or refused and why.  A routed face that a quality
            # gate then discards used to come back as an unswapped picture with
            # no diagnostic at all (Stage 15 acceptance finding).
            audit_before = dict(_procmgr_runtime._audit)
            # Stage 24: 1-Click Buffer Solo overrides
            if solo_stage in ('detect', 'detect_align', '1'):
                import cv2
                solo_frame = current_frame.copy()
                for f in (faces or []):
                    bbox = f["bbox"].astype(int).tolist()
                    cv2.rectangle(solo_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 128), 2)
                    k = f.get("kps") if isinstance(f, dict) else getattr(f, "kps", None)
                    if k is not None:
                        for pt in k:
                            cv2.circle(solo_frame, (int(pt[0]), int(pt[1])), 4, (0, 255, 255), -1)
                    cv2.putText(solo_frame, "STAGE 1 SOLO: DETECT & ALIGN", (bbox[0], max(24, bbox[1] - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 128), 2)
                image = _bgr_to_preview_dataurl(solo_frame)
                denied = revoked_preview_response()
                if denied is not None:
                    return denied
                return {"image": image, "faces": faces_list, "person_ids": person_ids, "kps": kps_list, "anchors": anchors_list, "pose": pose_list, "face_index_order": _TARGET_FACE_INDEX_ORDER, "solo_stage": solo_stage, **echo, **sar_fields, "target_index": idx, "target_media_id": media_id}

            if solo_stage in ('mask', 'xseg_roto', '4') and faces:
                try:
                    import cv2
                    from roop.face_util import align_crop
                    from roop.core import get_processing_plugins
                    plugins = get_processing_plugins(mask_engine, swap_model=swap_model)
                    mask_procs = [p for p in plugins if getattr(p, 'type', None) == 'mask']
                    if mask_procs:
                        k_solo = faces[0].get("kps") if isinstance(faces[0], dict) else getattr(faces[0], "kps", None)
                        aligned_img, M = align_crop(
                            current_frame, k_solo, roop_globals.subsample_size, mode='arcface')
                        crop_mask = mask_procs[0].Run(aligned_img)
                        if crop_mask is not None:
                            m_arr = np.clip(np.asarray(crop_mask, dtype=np.float32), 0.0, 1.0)
                            if m_arr.mean() < 0.5:
                                m_arr = 1.0 - m_arr
                            m_u8 = (m_arr * 255.0).astype(np.uint8)
                            m_bgr = cv2.cvtColor(m_u8, cv2.COLOR_GRAY2BGR) if m_u8.ndim == 2 else m_u8
                            inv_M = cv2.invertAffineTransform(M)
                            h_f, w_f = current_frame.shape[:2]
                            full_matte = cv2.warpAffine(m_bgr, inv_M, (w_f, h_f), flags=cv2.INTER_LINEAR)
                            image = _bgr_to_preview_dataurl(full_matte)
                            denied = revoked_preview_response()
                            if denied is not None:
                                return denied
                            return {"image": image, "faces": faces_list, "person_ids": person_ids, "kps": kps_list, "anchors": anchors_list, "pose": pose_list, "face_index_order": _TARGET_FACE_INDEX_ORDER, "solo_stage": solo_stage, **echo, **sar_fields, "target_index": idx, "target_media_id": media_id}
                except Exception as _mask_err:
                    _swallowed("api:solo_mask", _mask_err)

            if solo_stage in ('swap', 'hyperswap', '2'):
                # Bypass mask, enhancer, mouth, and relighting for raw unrestored swap
                options.processors = [p for p in options.processors if getattr(p, 'type', None) == 'swap']
                roop_globals.selected_enhancer = "None"
                roop_globals.light_harmonizer = False
                roop_globals.expression_restore_strength = 0.0

            elif solo_stage in ('gaze_mouth', '3'):
                # Swap + expression/mouth, no restorer or relighting
                roop_globals.selected_enhancer = "None"
                roop_globals.light_harmonizer = False

            elif solo_stage in ('restore', 'restore_ultra', '5'):
                # Swap + enhancer, no photometric relighting
                roop_globals.light_harmonizer = False

            _want_diag = bool(payload.get("diagnostics"))
            if _want_diag:
                from roop import preview_diagnostics as _pdiag
                _diag_sink = _pdiag.begin()
            try:
                swapped = live_swap(current_frame, options, input_facesets=mapped,
                                    tracked=_preview_provider.rendered_faces(filename, frame))
            finally:
                if _want_diag:
                    _pdiag.end()
            diagnostics = None
            if _want_diag:
                try:
                    from roop import recognizer_adaface as _ada
                    from roop.procmgr_runtime import selected_hold_dist
                    # The gate's own scale: active_threshold swaps in AdaFace's calibrated
                    # threshold when AdaFace drives identity (ProcessMgr does the same).
                    _w600k = float(roop_globals.distance_threshold)
                    diagnostics = _pdiag.collect(
                        _diag_sink, current_frame.shape, faces_list, kps_list, person_ids,
                        acquire=_ada.active_threshold(_w600k), hold=_ada.scale(selected_hold_dist(), _w600k))
                except Exception as _diag_err:
                    _swallowed("api:preview_diagnostics", _diag_err)
                    diagnostics = {"error": f"{type(_diag_err).__name__}: {_diag_err}"}
            audit_after = _procmgr_runtime._audit
            swap_audit = {key: int(audit_after[key] - audit_before.get(key, 0))
                          for key in list(audit_after.keys())
                          if audit_after[key] - audit_before.get(key, 0)}
            print(f"[Preview] request={processing_request['request_id']} swap_audit={swap_audit}", flush=True)
            if swapped is None:
                image = _bgr_to_preview_dataurl(current_frame)
                allowed, reason = _check_preview_consent(
                    payload.get("preview_consent_id"), processing_request)
                if not allowed or not _remember_preview_output(
                        payload.get("preview_consent_id"), image):
                    return JSONResponse(status_code=403, content={
                        "message": reason or "preview authorization was revoked during processing",
                        "consent_required": True})
                return {"image": image, "faces": faces_list, "person_ids": person_ids, "kps": kps_list, "anchors": anchors_list, "pose": pose_list, "face_index_order": _TARGET_FACE_INDEX_ORDER, "solo_stage": solo_stage, **echo, **sar_fields, "swap_audit": swap_audit, "preview_diagnostics": diagnostics, "target_index": idx, "target_media_id": media_id}
            from roop import color_grade as _color_grade
            swapped = _color_grade.apply_bgr(swapped, roop_globals.lut_path)
            image = _bgr_to_preview_dataurl(swapped)
            allowed, reason = _check_preview_consent(
                payload.get("preview_consent_id"), processing_request)
            if not allowed or not _remember_preview_output(
                    payload.get("preview_consent_id"), image):
                return JSONResponse(status_code=403, content={
                    "message": reason or "preview authorization was revoked during processing",
                    "consent_required": True})
            return {"image": image, "snapshot_seq": _next_snapshot_seq(),
                    # Not "diagnostics": the selection echo (**echo) already owns that key.
                    "preview_diagnostics": diagnostics, "faces": faces_list, "person_ids": person_ids, "kps": kps_list, "anchors": anchors_list, "pose": pose_list, "face_index_order": _TARGET_FACE_INDEX_ORDER, "solo_stage": solo_stage, **echo, **sar_fields, "swap_audit": swap_audit, "target_index": idx, "target_media_id": media_id}
        except Exception as exc:
            denied = revoked_preview_response()
            if denied is not None:
                return denied
            traceback.print_exc()
            missing = _missing_model_reason(exc)
            return JSONResponse(status_code=500, content={
                "message": missing or "preview swap failed",
                "error": "model missing" if missing else "swap failed",
                "model_missing": bool(missing),
                "faces": faces_list,
                "person_ids": person_ids,
                "kps": kps_list, "anchors": anchors_list,
                "pose": pose_list,
                "face_index_order": _TARGET_FACE_INDEX_ORDER,
                **sar_fields,
                **echo,
                "target_index": idx,
                "target_media_id": media_id,
            })
    finally:
        roop_globals.is_preview = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as _degrade_error:
            _swallowed("api.py:2883", _degrade_error, "fallback continued")
            pass
        if target_context_lock_held:
            _target_context_lock.release()
        _preview_request_lock.release()



@app.post("/api/preview/sweep")
def preview_sweep(payload: dict = Body(...)):
    """Evaluate a 3x3 parameter sweep grid on the current frame.
    Reuses face detection and canonical alignment crop once across all 9 tiles.
    """
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if _render_active():
        return _render_active_response()
    allowed, reason = _check_preview_consent(
        (payload or {}).get("preview_consent_id"), verify_inputs=False)
    if not allowed:
        return JSONResponse(status_code=403, content={
            "message": reason, "consent_required": True})
    _preview_request_lock.acquire()
    target_context_lock_held = False
    try:
        _target_context_lock.acquire()
        target_context_lock_held = True
        payload = dict(payload or {})
        idx, media_id, target_error = _activate_target_from_payload(
            payload, index=payload.get("index", state.selected_target_index), refresh=False)
        if target_error:
            return target_error
        payload["index"] = idx
        payload["target_index"] = idx
        payload["target_media_id"] = media_id
        frame = int(payload.get("frame", 1))
        processing_request = _canonical_processing_request(
            payload, target_media_index=idx, target_media_id=media_id)
        allowed, reason = _check_preview_consent(
            payload.get("preview_consent_id"), processing_request)
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": reason, "consent_required": True})
        roop_globals.is_preview = True
        _update_mask_offsets_from_payload(payload)
        _routes_identity.apply_identity_blend_from_payload(payload)

        x_param = str(payload.get("x_param") or "restore_ultra_detail_weight")
        x_values = payload.get("x_values") or [0.25, 0.65, 1.0]
        y_param = str(payload.get("y_param") or "mask_erode_dilate_radius")
        y_values = payload.get("y_values") or [-5, 0, 5]

        if not isinstance(x_values, list) or len(x_values) != 3:
            x_values = [0.25, 0.65, 1.0]
        if not isinstance(y_values, list) or len(y_values) != 3:
            y_values = [-5, 0, 5]

        if idx >= len(list_files_process):
            return JSONResponse(status_code=404, content={"message": "no target"})

        filename = list_files_process[idx].filename
        _check_decode_limits_for_target(filename)
        if util.is_video(filename) or filename.lower().endswith("gif") or util.is_animated_webp(filename):
            try:
                current_frame = _preview_frames.get_frame(filename, frame)
            except _preview_provider.PreviewTimeout as exc:
                return _preview_timeout_response(exc)
        else:
            current_frame = get_image_frame(filename)
        if current_frame is None:
            return JSONResponse(status_code=404, content={"message": "no frame"})

        # Step 1: Detect face once on this frame
        faces = _faces_in_target_selection_order(current_frame)
        if not faces:
            h, w = current_frame.shape[:2]
            crop = current_frame[max(0, h//4):min(h, 3*h//4), max(0, w//4):min(w, 3*w//4)]
            img_data = _bgr_to_preview_dataurl(crop)
            tiles = []
            for yi, yv in enumerate(y_values):
                for xi, xv in enumerate(x_values):
                    tiles.append({
                        "tile_id": f"{yi}_{xi}",
                        "x_index": xi,
                        "y_index": yi,
                        "x_value": xv,
                        "y_value": yv,
                        "image": img_data,
                        "recipe": {x_param: xv, y_param: yv},
                    })
            denied = _preview_consent_error(
                payload.get("preview_consent_id"), processing_request)
            if denied is not None:
                return denied
            return {
                "x_param": x_param,
                "x_values": x_values,
                "y_param": y_param,
                "y_values": y_values,
                "tiles": tiles,
                "face_coordinates": None,
                "count": len(tiles),
            }

        target_face = faces[0]
        k = target_face.get("kps") if isinstance(target_face, dict) else getattr(target_face, "kps", None)
        kps = np.asarray(k).astype(float).tolist() if k is not None else None
        raw_b = target_face.get("bbox") if isinstance(target_face, dict) else getattr(target_face, "bbox", [0, 0, 100, 100])
        bbox = np.asarray(raw_b).astype(int).tolist()

        bx, by, bw, bh = bbox[0], bbox[1], max(10, bbox[2] - bbox[0]), max(10, bbox[3] - bbox[1])
        pad_x = int(bw * 0.35)
        pad_y = int(bh * 0.35)
        cx1 = max(0, bx - pad_x)
        cy1 = max(0, by - pad_y)
        cx2 = min(current_frame.shape[1], bx + bw + pad_x)
        cy2 = min(current_frame.shape[0], by + bh + pad_y)

        face_coords = {
            "bbox": [bx, by, bw, bh],
            "crop_rect": [cx1, cy1, cx2 - cx1, cy2 - cy1],
            "eyes": {
                "left": [kps[0][0] - cx1, kps[0][1] - cy1] if kps else [bw * 0.3, bh * 0.35],
                "right": [kps[1][0] - cx1, kps[1][1] - cy1] if kps else [bw * 0.7, bh * 0.35],
            },
            "mouth": {
                "center": [
                    ((kps[3][0] + kps[4][0]) / 2.0) - cx1,
                    ((kps[3][1] + kps[4][1]) / 2.0) - cy1
                ] if kps and len(kps) >= 5 else [bw * 0.5, bh * 0.7]
            },
            "jawline": {
                "center": [
                    ((kps[3][0] + kps[4][0]) / 2.0) - cx1,
                    by + bh - cy1
                ] if kps and len(kps) >= 5 else [bw * 0.5, bh * 0.9]
            }
        }

        # Step 2: Evaluate 9 variations reusing detection & alignment crop
        from roop.core import live_swap, get_processing_plugins
        from roop.ProcessOptions import ProcessOptions

        mapped = mapped_facesets(
            processing_request["source_index_mapping"],
            processing_request["swap_mode"],
        )
        face_index = processing_request["source_index"]

        tiles = []
        for yi, y_val in enumerate(y_values):
            for xi, x_val in enumerate(x_values):
                tile_payload = dict(payload)
                tile_payload[x_param] = x_val
                tile_payload[y_param] = y_val

                _apply_stage11_settings(tile_payload, preview_frame=frame)
                _apply_merger_settings(tile_payload)
                _apply_enhancer_settings(tile_payload)
                _apply_target_appearance_settings(tile_payload)
                _apply_lut_grading_settings(tile_payload)

                for p_name, p_val in [(x_param, x_val), (y_param, y_val)]:
                    if hasattr(roop_globals, p_name):
                        try:
                            cur_v = getattr(roop_globals, p_name)
                            setattr(roop_globals, p_name, type(cur_v)(p_val) if cur_v is not None else p_val)
                        except Exception:
                            setattr(roop_globals, p_name, p_val)

                swap_m = tile_payload.get("swap_model", payload.get("swap_model", "inswapper"))
                mask_e = map_mask_engines(tile_payload.get("mask_engine", "None"),
                                          tile_payload.get("mask_engine_2", "None"),
                                          tile_payload.get("clip_text", ""))

                options = ProcessOptions(
                    get_processing_plugins(mask_e, swap_model=swap_m),
                    float(tile_payload.get("face_distance", roop_globals.distance_threshold)),
                    float(tile_payload.get("blend_ratio", roop_globals.blend_ratio)),
                    processing_request["swap_mode"], face_index, tile_payload.get("clip_text", ""),
                    tile_payload.get("imagemask") or None,
                    1, roop_globals.subsample_size,
                    False, False,
                    swap_model=swap_m,
                    processing_request=processing_request
                )

                swapped = live_swap(current_frame, options, input_facesets=mapped,
                                    tracked=_preview_provider.rendered_faces(filename, frame))
                if swapped is not None:
                    tile_crop = swapped[cy1:cy2, cx1:cx2]
                else:
                    tile_crop = current_frame[cy1:cy2, cx1:cx2]

                tiles.append({
                    "tile_id": f"{yi}_{xi}",
                    "x_index": xi,
                    "y_index": yi,
                    "x_value": x_val,
                    "y_value": y_val,
                    "image": _bgr_to_preview_dataurl(tile_crop),
                    "recipe": {x_param: x_val, y_param: y_val},
                })

        allowed, reason = _check_preview_consent(
            payload.get("preview_consent_id"), processing_request)
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": reason, "consent_required": True})
        return {
            "x_param": x_param,
            "x_values": x_values,
            "y_param": y_param,
            "y_values": y_values,
            "tiles": tiles,
            "face_coordinates": face_coords,
            "count": len(tiles),
        }
    except _safe_paths.UploadRejected as exc:
        return JSONResponse(status_code=400, content={"detail": exc.detail})
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": f"Sweep failed: {str(exc)}"})
    finally:
        roop_globals.is_preview = False
        roop_globals.solo_stage = None
        if target_context_lock_held:
            _target_context_lock.release()
        _preview_request_lock.release()


@app.post("/api/preview_upscale")
def preview_upscale(payload: dict = Body(...)):
    """AI-upscale a single already-swapped preview frame — a cheap spot-check of
    the final upscale quality on one frame. Operates on the image the client
    currently shows (passed in as a data-URL); it does NOT re-run the swap
    pipeline, so it can't race the live preview's GPU sessions."""
    if not _configuration_ready():
        return _configuration_initializing()
    refused = _terms_refusal()
    if refused is not None:
        return refused
    allowed, reason = _check_preview_consent(
        payload.get("preview_consent_id"), preview_image=payload.get("image", ""),
        verify_inputs=False)
    if not allowed:
        return JSONResponse(status_code=403, content={
            "message": reason, "consent_required": True})
    img = _dataurl_to_bgr(payload.get("image", ""))
    if img is None:
        return JSONResponse(status_code=400, content={"message": "no image to upscale"})

    subtype = payload.get("subtype") or getattr(roop_globals.CFG, "upscale_model_after", "esrganx2")

    # Fast classical upscale (lanczos/fsr/spline/sinc): a plain resize, no model
    # — spot-check it instantly.
    spec = _classical_spec(subtype)
    if spec is not None:
        mode, scale = spec
        out = _classical_image_apply(img, mode, scale)
        oh, ow = out.shape[:2]
        image = _bgr_to_dataurl(out)
        allowed, reason = _check_preview_consent(
            payload.get("preview_consent_id"), preview_image=payload.get("image", ""),
            verify_inputs=False)
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": reason, "consent_required": True})
        return {"image": image, "width": int(ow), "height": int(oh)}

    if subtype == SEEDVR2:
        if _render_active():
            return _render_active_response()
        import tempfile
        try:
            with tempfile.TemporaryDirectory() as folder:
                before, after = os.path.join(folder, "in.png"), os.path.join(folder, "out.png")
                cv2.imwrite(before, img)
                seedvr2_run(before, after, _seedvr2_short_side(img.shape[1], img.shape[0]),
                            lambda: not _render_active())        # a render that starts gets the card
                out = cv2.imread(after)
            if out is None:
                raise RuntimeError("SeedVR2 wrote no picture")
        except Exception as e:
            traceback.print_exc()
            return JSONResponse(status_code=500, content={"message": f"upscale failed: {e}"})
        image = _bgr_to_dataurl(out)
        allowed, reason = _check_preview_consent(
            payload.get("preview_consent_id"), preview_image=payload.get("image", ""),
            verify_inputs=False)
        if not allowed:
            return JSONResponse(status_code=403, content={
                "message": reason, "consent_required": True})
        return {"image": image, "width": int(out.shape[1]), "height": int(out.shape[0])}

    if subtype not in _FRAME_UPSCALERS:
        subtype = "esrganx2"

    from ui.main import prepare_environment
    prepare_environment()   # ensure the Frame/* upscale model is downloaded
    try:
        proc = _make_frame_processor("upscale", subtype)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": f"failed to load model: {e}"})
    try:
        out = proc.Run(img)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": f"upscale failed: {e}"})
    finally:
        try:
            proc.Release()
        except Exception as _degrade_error:
            _swallowed("api.py:2926", _degrade_error, "fallback continued")
            pass

    h, w = out.shape[:2]
    image = _bgr_to_dataurl(out)
    allowed, reason = _check_preview_consent(
        payload.get("preview_consent_id"), preview_image=payload.get("image", ""),
        verify_inputs=False)
    if not allowed:
        return JSONResponse(status_code=403, content={
            "message": reason, "consent_required": True})
    return {"image": image, "width": int(w), "height": int(h)}


# ── Run the swap ─────────────────────────────────────────────────────────────
@app.post("/api/swap")
def trigger_swap(payload: dict = Body(...)):
    if not _configuration_ready():
        return _configuration_initializing()
    _refused = _terms_refusal()
    if _refused is not None:
        return _refused
    if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
        return JSONResponse(status_code=403, content={
            "message": "Confirm project-specific rights and subject consent before rendering.",
            "consent_required": True})
    import command_ledger
    payload = _client_fields(payload)
    return command_ledger.ledger.run("swap", payload, _admit_swap, remember=("status", "project_id"))


def _admit_swap(payload):
    if _progress["processing"]:
        return JSONResponse(status_code=409, content={"message": "already processing"})
    unsigned = _publication_refusal()
    if unsigned is not None:
        return unsigned
    # The benchmark holds several pools of TensorRT contexts and is timing them.
    # Starting a render on top of that gives the render a card that is already
    # busy AND makes the benchmark recommend settings for a machine nobody has —
    # the refusal is mutual (see /api/settings/benchmark_threads).
    if _benchmark_state["running"]:
        return JSONResponse(status_code=409, content={
            "message": "The hardware benchmark is running — cancel it first, or "
                       "wait for it to finish."})
    if len(list_files_process) < 1:
        return JSONResponse(status_code=400, content={"message": "no target media"})
    if len(roop_globals.INPUT_FACESETS) < 1:
        return JSONResponse(status_code=400, content={"message": "no source faces"})
    _mouth_error = _normalize_mouth_custody(payload)
    if _mouth_error is not None:
        return _mouth_error
    target_media_index, target_media_id, target_error = _activate_target_from_payload(
        payload, index=payload.get("target_index", state.selected_target_index), refresh=False)
    if target_error:
        return target_error
    payload["target_index"] = target_media_index
    payload["target_media_id"] = target_media_id
    _save_target_mapping_from_payload(payload)
    processing_request = _canonical_processing_request(
        payload, target_media_index=target_media_index,
        target_media_id=target_media_id)
    swap_mode = processing_request["swap_mode"]
    selection_state = processing_request["selection_state"]
    selection_diagnostic = _selection_diagnostic_for_mode(swap_mode, selection_state)
    if selection_diagnostic:
        return JSONResponse(status_code=409, content={
            "message": (_TARGET_REQUIRED_MESSAGE
                         if selection_diagnostic == "target_required"
                         else _selection_message(selection_diagnostic)),
            "selection_diagnostic": selection_diagnostic,
            "target_required": True if selection_diagnostic == "target_required" else False,
        })
    payload["selection_state"] = selection_state
    payload["normalized_request"] = processing_request

    unavailable = _unavailable_target_entries(payload)
    if unavailable:
        return JSONResponse(status_code=409, content={
            "message": "target media is no longer available; re-add the file before swapping",
            "target_unavailable": True,
            "targets": unavailable,
        })

    # Hold the same process-safe lease as updater activation BEFORE creating a
    # durable project. This prevents an update that won the race from leaving
    # behind a PROCESSING checkpoint for a render that never got admitted.
    from update_lock import try_acquire_runtime_lease
    try:
        runtime_lease = try_acquire_runtime_lease()
    except Exception as exc:
        _swallowed("api.py:trigger_swap.runtime_lease", exc, "returning 503", strict=False)
        return JSONResponse(status_code=503, content={
            "message": f"render admission could not verify updater state: {exc}"})
    if runtime_lease is None:
        return JSONResponse(status_code=409, content={
            "message": "an update transaction is active or awaiting recovery; retry rendering after it finishes"})
    transferred = False
    project = None
    try:
        # Persist the complete input/settings identity while the admission lease
        # is held, so the updater cannot start before the worker claims it.
        project = _create_processing_project(payload)
        payload["_project_id"] = project["id"]

        # Claim the processing flag synchronously — the worker thread also sets
        # it, but only after it starts, so two rapid POSTs cannot both run.
        response = _start_existing_project(project["id"], payload,
                                           runtime_lease=runtime_lease)
        if isinstance(response, dict) and response.get("status") == "started":
            transferred = True
    except Exception as exc:
        _swallowed("api.py:2958", exc, "fallback continued")
        return JSONResponse(status_code=409, content={
            "message": "cannot create or start a recoverable project: " + str(exc),
            "recoverability_error": True})
    finally:
        if not transferred:
            if project is not None:
                _set_processing_project_state(
                    str(project.get("id") or ""), "INTERRUPTED",
                    "render worker did not start after project checkpoint creation")
            runtime_lease.release()
    if isinstance(response, dict):
        # Auto-tune replays exactly this normalized request on a short stretch.
        import routes_autotune
        routes_autotune.remember_payload(payload)
        # The selection this render will use is frozen HERE, in
        # payload["normalized_request"]; the worker never re-reads UI state.
        response.update(_selection_response_fields(processing_request))
    return response


def _commit_output_provenance(paths, payload):
    from roop import provenance
    from roop.provenance_v2 import publish_local_transaction

    if not provenance.is_provenance_enabled():
        raise RuntimeError("Verified output publication requires provenance signing to be enabled.")
    model = str(payload.get("swap_model", getattr(roop_globals.CFG, "swap_model", "unknown")))
    for path in paths:
        if not os.path.isfile(path):
            raise RuntimeError(f"Final output disappeared before provenance commit: {path}")
    from roop.finalize_output import export_receipt
    try:
        exports = {os.path.basename(path): export_receipt(path) for path in paths}
    except ValueError as exc:
        raise RuntimeError(f"Final output failed its last check: {exc}") from exc
    results = publish_local_transaction(
        paths,
        exports=exports,
        disclosure=provenance.get_provenance_disclosure(),
        generator_version="roop-ultimate-v5",
        settings={"swap_model": model},
        hardware="UNKNOWN",
    )
    if len(results) != len(paths):
        raise RuntimeError("Final output provenance transaction returned an incomplete result set.")
    for path, result in zip(paths, results):
        if result.get("status") != "VERIFIED_TRUSTED_KEY_AND_CONTENT":
            raise RuntimeError(f"Final output provenance verification failed: {path}: {result.get('status')}")
    return list(paths)


def _publication_refusal():
    """Refuse a render whose result could not be signed at its last step."""
    blocker = _routes_output.publication_blocker()
    return JSONResponse(status_code=409, content={
        "message": f"A finished render could not be saved: {blocker}."}) if blocker else None


def _run_swap(payload, *, output_directory=None, runtime_lease=None, release_runtime_lease=True, replay_of=""):
    refused = _terms_refusal()
    unsigned = _publication_refusal() if refused is None else None
    if refused is not None or unsigned is not None:
        # This is the shared execution seam for the queue worker and autotune,
        # in addition to the HTTP/CLI admission checks above. A refusal must not
        # leave their synchronous busy flag set or look like a completed run.
        roop_globals.processing = False
        _progress.update({
            "processing": False,
            "progress": 0.0,
            "error": ("Accept the current intended-use terms before processing." if refused is not None
                      else json.loads(unsigned.body)["message"]),
            "desc": "Terms required" if refused is not None else "Cannot sign the output",
        })
        if runtime_lease is not None and release_runtime_lease:
            runtime_lease.release()
        return refused if refused is not None else unsigned
    if runtime_lease is None:
        from update_lock import try_acquire_runtime_lease
        try:
            runtime_lease = try_acquire_runtime_lease()
        except Exception as exc:
            _swallowed("api.py:_run_swap.runtime_lease", exc, "admission refused", strict=False)
            runtime_lease = None
            admission_error = f"render admission could not verify updater state: {exc}"
        else:
            admission_error = "an update transaction is active or awaiting recovery"
    else:
        admission_error = "an update transaction is active or awaiting recovery"
    if runtime_lease is None:
        roop_globals.processing = False
        _progress.update({"processing": False, "progress": 0.0,
                          "error": admission_error, "desc": "Update transaction active"})
        return JSONResponse(status_code=409, content={"message": admission_error})
    try:
        from ui.main import prepare_environment
        from roop.core import batch_process_regular
    except Exception:
        if runtime_lease is not None and release_runtime_lease:
            runtime_lease.release()
        raise

    # THE TRY OPENS HERE, not below the preamble.  _start_existing_project
    # sets _progress["processing"] SYNCHRONOUSLY before spawning this thread,
    # and only the finally at the end of this function clears it -- so any
    # statement that raises above the try leaves the app reporting
    # processing: true, progress: 0.0, error: '' forever, with every later
    # start answering 409.  A checkpoint fault did exactly that and is now
    # guarded at its own call site, but the guard is per-fault: every other
    # statement below (the pause controller, the log and preview resets, the
    # ETA reset) can wedge the app the same way.  Covering the whole preamble
    # is what makes that structural rather than one fault at a time.
    #
    # project_id and pause_state are bound first so the except and finally
    # can always read them, however early the failure lands.
    project_id = ""
    pause_state = {"requested": False, "acknowledged": False}
    target_context_lock_held = False
    try:
        # Queue workers enter here directly, without _start_existing_project.
        # Clear only a stale flag from the previous finished run. stop_swap
        # sets the progress marker and flag together under this same short lock,
        # so a cancellation delivered before this preamble cannot be erased.
        with _run_control_lock:
            if not _progress.get("stop_requested", False):
                _stop_requested["flag"] = False
        # The render owns an immutable target context for its whole lifetime.
        # UI target switches wait until this finally block releases the lock;
        # they cannot replace TARGET_FACES while ProcessMgr is reading them.
        _target_context_lock.acquire()
        target_context_lock_held = True
        _procmgr_runtime.pause_controller.start()
        pause_state = _procmgr_runtime.pause_controller.snapshot()
        roop_globals.pause = bool(pause_state["requested"])
        # Queue and autotune start a render here directly, past the request handlers above: idempotent there, the only
        # normalisation for them. A bad field is raised as this render's error, inside the processing-flag guard.
        from roop import mouth_custody as _mouth_custody
        _mouth_custody.normalize_payload(payload, lambda key, default: getattr(roop_globals.CFG, key, default))

        # Resolve the queued media only after the run's preamble is inside the
        # protected try/finally.  A missing target is still rejected before any
        # processing work, but the failure path cannot wedge the processing flag.
        requested_target_index = payload.get("target_index")
        requested_target_id = payload.get("target_media_id")
        target_index, target_media_id = _target_index_for_ref(
            payload, index=requested_target_index)
        if target_index is None or target_media_id is None:
            raise ValueError("target media is no longer loaded")
        _activate_target_media(index=target_index, media_id=target_media_id,
                               refresh=False)
        payload = dict(payload)
        payload["target_index"] = target_index
        payload["target_media_id"] = target_media_id
        project_id = str(payload.get(_PROJECT_ID_KEY) or "")
        roop_globals._render_plan_hash = ""
        global _active_project_id, _project_autosave
        _active_project_id = project_id
        if project_id:
            # The request that started (or resumed) this run only compared sizes; the digests are
            # filled in / verified here, on the worker, before any file is touched.
            try:
                changed = _project_checkpoint.finalize_inputs(project_id)
            except Exception as exc:
                _swallowed("api.py:finalize_inputs", exc, "render refused")
                changed = [f"project input digests could not be finalized: {exc}"]
            if changed:
                raise ValueError("project inputs changed since the checkpoint: " + "; ".join(changed))
            operation = str(payload.get("_consent_operation") or
                            ("render" if payload.get("consent_attested") is True else "resume"))
            allowed, consent_reason = _authorize_project_consent(project_id, payload, operation)
            if not allowed:
                raise PermissionError("project-specific authorization required: " + consent_reason)
        elif replay_of:
            # Auto-tune's scratch arms: the last render's permission, and nothing written to its record.
            allowed, consent_reason = _replay_consent(replay_of, payload)
            if not allowed:
                raise PermissionError("project-specific authorization required: " + consent_reason)
        else:
            raise PermissionError("a durable project is required for scoped render authorization")
        if project_id:
            roop_globals._checkpoint_segment_callback = (
                lambda writer, frame_idx=None, manager=None: _checkpoint_segment(
                    project_id, writer, frame_idx, manager))
            # Stage 1 / Stage 2 results are recorded under this project the moment each finishes, and a
            # resumed run loads them instead of recomputing (roop/stage_cache.py, stage_checkpoint.py).
            _shared = os.environ.get("ROOP_DISTRIBUTED_TRACKS")
            roop_globals._stage_cache = (_stage_checkpoint.shared_tracks(_shared) if _shared else
                                         _stage_checkpoint.ProjectStageCache(project_id, app_version=_get_git_version()))
            _set_processing_project_state(project_id, "PROCESSING")
        else:
            roop_globals._stage_cache = None
        # Fresh terminal feed for this run.
        _log_lines.clear()
        _log_state.update({"last": "", "last_ts": 0.0, "seq": 0, "last_err": "",
                           "status": "", "parts_seen": 0, "counter_shapes": set()})
        # Parts are per-run: clear now rather than waiting for the writer, which is
        # only constructed once encoding starts (and never, for an image job).
        segment_writer.reset_parts()
        # Likewise the live frame — otherwise a new run opens showing the last
        # frame of the previous one.
        live_preview.reset()
        # And the previous run's "time left", so this one's opening seconds fall back
        # to the UI's own estimate rather than inheriting a finished run's figure.
        _procmgr_runtime.reset_eta()
        _stage_telemetry.reset()     # last run's stage report must not read as this run's
        _video_io_reset()            # ...and its decode/encode backends and PCIe counters
        _last_output.update({"path": "", "kind": ""})
        _last_output.update({"version": "", "source": None})
        _routes_output._output_source.update({"path": "", "url": ""})
        _push_log("▶ Starting job…", force=True)
        try:
            from roop import watchdog
            watchdog.reset()
            watchdog.set_job(job_id=project_id or payload.get("request_id") or "swap_job")
            watchdog.add_log_listener(_push_log)
        except Exception:
            pass
        _resume_context.update({"base": 0.0, "total": 0})
        if project_id:
            try:
                record = _project_checkpoint.load(project_id)
                inputs = record.get("inputs") or {}
                total = max(0, int(inputs.get("frame_end", 0) or 0) -
                            int(inputs.get("frame_start", 0) or 0))
                # `base` is the share of the range this run will NOT redo, and
                # ApiProgress maps the run's own 0..1 onto [base, 1]. So it has
                # to be the prefix that genuinely survives — the frames inside
                # COMMITTED segments — and not `safe_frame`.
                #
                # safe_frame is the furthest frame the previous run was seen at:
                # `_checkpoint_segment` advances it from the frame index alone
                # when no writer exists yet, so it routinely claims a prefix
                # that has nothing on disk behind it. Reading it here produced
                # base = 1.0 for any run interrupted at or past the end of its
                # range — and 1.0 pins `base + fraction * (1 - base)` at 1.0, so
                # the resumed render reported 100% from its first frame to its
                # last while actually re-rendering the entire segment.
                #
                # With no committed segments there is nothing to concatenate
                # onto, the pipeline correctly restarts the range, and base 0.0
                # is what tells the truth about it.
                committed = sum(int(item.get("frames", 0) or 0)
                                for item in ((record.get("checkpoint") or {}).get("segments") or []))
                _resume_context.update({
                    "base": min(1.0, max(0, committed) / total) if total else 0.0,
                    "total": total})
            except Exception as _degrade_error:
                _swallowed("api.py:3044", _degrade_error, "fallback continued")
                pass
        _progress.update({"processing": True,
                          "paused": bool(pause_state["acknowledged"]),
                          "pause_requested": bool(pause_state["requested"]),
                          "progress": _resume_context["base"], "desc": ("Paused" if pause_state["acknowledged"] else "Starting…"),
                          "error": ""})
        _run_stats.update({"start": time.time(), "frames_done": 0, "frames_total": 0, "duration_s": 0.0})
        _update_mask_offsets_from_payload(payload)
        _routes_identity.apply_identity_blend_from_payload(payload)
        processing_request = payload.get("normalized_request")
        if not isinstance(processing_request, dict):
            processing_request = _canonical_processing_request(
                payload, target_media_index=(
                    payload.get("target_index")
                    if payload.get("target_index") is not None
                    else state.selected_target_index),
                target_media_id=payload.get("target_media_id"))
        _log_normalized_selection(processing_request, "render")
        payload["processing_selection"] = processing_request.get("processing_selection")
        prepare_environment()
        if output_directory:
            roop_globals.output_path = output_directory
        # A project with committed segments owns its partial output. Clearing
        # the output directory here would destroy the only safe resume prefix.
        has_checkpoint = False
        if project_id:
            try:
                has_checkpoint = bool((_project_checkpoint.load(project_id).get(
                    "checkpoint") or {}).get("segments"))
            except Exception as _degrade_error:
                _swallowed("api.py:3061", _degrade_error, "fallback continued")
                pass

        enhancer = payload.get("enhancer", roop_globals.CFG.selected_enhancer)
        selection_state = processing_request["selection_state"]
        output_method = payload.get("output_method", roop_globals.CFG.output_method)
        # Phase 12: the pipeline's fixed choices (roop/render_policy.py); none of these is a setting any more.
        render_flags = _render_policy.streaming_render_flags(payload)
        upsample = payload.get("upscale", roop_globals.CFG.subsample_upscale)
        selected_mask_engine = payload.get("mask_engine", roop_globals.CFG.mask_engine)
        selected_mask_engine_2 = payload.get(
            "mask_engine_2", getattr(roop_globals.CFG, "mask_engine_2", "None"))
        clip_text = payload.get("clip_text", roop_globals.CFG.mask_clip_text)

        roop_globals.selected_enhancer = enhancer
        _apply_adaptive_enhancer_settings(payload)
        roop_globals.codeformer_fidelity = float(payload.get("codeformer_fidelity", getattr(roop_globals.CFG, "codeformer_fidelity", 0.5)))
        roop_globals.target_path = None
        roop_globals.distance_threshold = float(payload.get("face_distance", roop_globals.CFG.max_face_distance))
        roop_globals.blend_ratio = float(payload.get("blend_ratio", roop_globals.CFG.blend_ratio))
        roop_globals.keep_frames = render_flags["keep_frames"]
        roop_globals.wait_after_extraction = render_flags["wait_after_extraction"]
        roop_globals.skip_audio = render_flags["skip_audio"]
        roop_globals.face_swap_mode = processing_request["swap_mode"]
        roop_globals.default_det_size = bool(payload.get("default_det_size", roop_globals.CFG.default_det_size))
        roop_globals.face_detector_size = str(payload.get("face_detector_size", roop_globals.CFG.face_detector_size))
        roop_globals.face_detector_threshold = float(payload.get("face_detector_threshold", roop_globals.CFG.face_detector_threshold))
        roop_globals.face_detector_nms = float(payload.get("face_detector_nms", roop_globals.CFG.face_detector_nms))
        roop_globals.sam2_model_size = payload.get("sam2_model_size", getattr(roop_globals.CFG, "sam2_model_size", "tiny"))
        roop_globals.track_identities = bool(payload.get("track_identities", getattr(roop_globals.CFG, "track_identities", False)))
        roop_globals.sparse_auto_range = render_flags["sparse_auto_range"]
        roop_globals.no_face_action = index_of_no_face_action(payload.get("no_face_action", roop_globals.CFG.no_face_action))
        roop_globals.vr_mode = bool(payload.get("vr_mode", roop_globals.CFG.vr_mode))
        roop_globals.autorotate_faces = bool(payload.get("autorotate", roop_globals.CFG.autorotate_faces))
        roop_globals.subsample_size = int(str(upsample)[:3])
        roop_globals.upscale_after_swap = bool(payload.get("upscale_after_swap", getattr(roop_globals.CFG, "upscale_after_swap", True)))
        roop_globals.upscale_model_after = payload.get("upscale_model_after", getattr(roop_globals.CFG, "upscale_model_after", "esrganx2"))
        if getattr(roop_globals.CFG, 'auto_thread_selection', True):
            _mode = 'standard'
            if enhancer and enhancer != 'None':
                _mode = 'enhanced'
            if selected_mask_engine and selected_mask_engine != 'None' and selected_mask_engine != 'DFL XSeg':
                _mode = 'heavy'
            from settings import expression_stage_active
            if expression_stage_active(payload.get) or payload.get('lipsync_enabled'):
                _mode = 'heavy'
            roop_globals.execution_threads = roop_globals.CFG.resolve_threads(_mode)
            _max_t = getattr(roop_globals.CFG, 'max_threads', None)
            print(f"[Auto Thread Selection] Resolved {roop_globals.execution_threads} threads for '{_mode}' workload mode (auto_thread_selection=true overrides max_threads={_max_t}).", flush=True)
        else:
            roop_globals.execution_threads = roop_globals.CFG.max_threads
        roop_globals.color_transfer_mode = payload.get("color_transfer_mode", roop_globals.CFG.color_transfer_mode)
        roop_globals.skin_tone_warmth = float(payload.get(
            "skin_tone_warmth", getattr(roop_globals.CFG, "skin_tone_warmth", 0.0)))
        roop_globals.saturation_match = float(payload.get(
            "saturation_match", getattr(roop_globals.CFG, "saturation_match", 0.0)))
        roop_globals.specular_highlight_recovery = float(payload.get(
            "specular_highlight_recovery", getattr(roop_globals.CFG, "specular_highlight_recovery", 0.0)))
        roop_globals.ambient_shadow_match = float(payload.get(
            "ambient_shadow_match", getattr(roop_globals.CFG, "ambient_shadow_match", 0.0)))
        roop_globals.subdermal_warmth_match = float(payload.get(
            "subdermal_warmth_match", getattr(roop_globals.CFG, "subdermal_warmth_match", 0.0)))
        _apply_target_appearance_settings(payload)
        _apply_temporal_compositing_settings(payload)
        _apply_temporal_quality_settings(payload)
        roop_globals.refine_landmarks = bool(payload.get("refine_landmarks", roop_globals.CFG.refine_landmarks))
        roop_globals.swap_model_mask_strength = float(payload.get("swap_model_mask_strength", getattr(roop_globals.CFG, "swap_model_mask_strength", 0.0)))
        roop_globals.jaw_reshape = bool(payload.get("jaw_reshape", getattr(roop_globals.CFG, "jaw_reshape", False)))
        roop_globals.jaw_reshape_strength = float(payload.get("jaw_reshape_strength", getattr(roop_globals.CFG, "jaw_reshape_strength", 0.5)))
        roop_globals.detail_transfer_strength = float(payload.get("detail_transfer_strength", getattr(roop_globals.CFG, "detail_transfer_strength", 0.0)))
        roop_globals.light_harmonizer = bool(payload.get("light_harmonizer", getattr(roop_globals.CFG, "light_harmonizer", False)))
        roop_globals.light_harmonizer_key_intensity = float(payload.get("light_harmonizer_key_intensity", getattr(roop_globals.CFG, "light_harmonizer_key_intensity", 1.0)))
        roop_globals.light_harmonizer_ambient_bias = float(payload.get("light_harmonizer_ambient_bias", getattr(roop_globals.CFG, "light_harmonizer_ambient_bias", 0.0)))
        roop_globals.light_harmonizer_eye_specular = float(payload.get("light_harmonizer_eye_specular", getattr(roop_globals.CFG, "light_harmonizer_eye_specular", 0.8)))
        roop_globals.light_harmonizer_shadow_occlusion = float(payload.get("light_harmonizer_shadow_occlusion", getattr(roop_globals.CFG, "light_harmonizer_shadow_occlusion", 0.6)))
        roop_globals.mask_edge_mode = payload.get("mask_edge_mode", getattr(roop_globals.CFG, "mask_edge_mode", "gaussian"))
        roop_globals.mask_guided_filter = bool(payload.get("mask_guided_filter", getattr(roop_globals.CFG, "mask_guided_filter", False)))
        roop_globals.mask_flow_warp = bool(payload.get("mask_flow_warp", getattr(roop_globals.CFG, "mask_flow_warp", False)))
        roop_globals.restore_ultra_frequency_blend = bool(payload.get("restore_ultra_frequency_blend", getattr(roop_globals.CFG, "restore_ultra_frequency_blend", True)))
        roop_globals.restore_ultra_detail_weight = float(payload.get("restore_ultra_detail_weight", getattr(roop_globals.CFG, "restore_ultra_detail_weight", 0.75)))
        roop_globals.ultramax_swap_lowband = bool(payload.get("ultramax_swap_lowband", getattr(roop_globals.CFG, "ultramax_swap_lowband", True)))
        roop_globals.ultramax_detail_weight = float(payload.get("ultramax_detail_weight", getattr(roop_globals.CFG, "ultramax_detail_weight", 0.75)))
        roop_globals.restore_ultra_inner_only = bool(payload.get("restore_ultra_inner_only", getattr(roop_globals.CFG, "restore_ultra_inner_only", False)))
        roop_globals.restore_ultra_profile = str(payload.get("restore_ultra_profile", getattr(roop_globals.CFG, "restore_ultra_profile", "QUALITY")))
        roop_globals.restore_ultra_adaptive_strength = bool(payload.get("restore_ultra_adaptive_strength", getattr(roop_globals.CFG, "restore_ultra_adaptive_strength", True)))
        roop_globals.restore_ultra_identity_guard = bool(payload.get("restore_ultra_identity_guard", getattr(roop_globals.CFG, "restore_ultra_identity_guard", True)))
        roop_globals.mask_erode_dilate_radius = int(payload.get(
            "mask_erode_dilate_radius",
            getattr(roop_globals.CFG, "mask_erode_dilate_radius", 0)))
        roop_globals.boundary_illumination_strength = float(payload.get("boundary_illumination_strength", getattr(roop_globals.CFG, "boundary_illumination_strength", 0.0)))
        roop_globals.identity_detail_strength = float(payload.get("identity_detail_strength", getattr(roop_globals.CFG, "identity_detail_strength", 0.0)))
        roop_globals.expression_restore_strength = float(payload.get("expression_restore_strength", getattr(roop_globals.CFG, "expression_restore_strength", 0.0)))
        roop_globals.expression_restore_region = payload.get("expression_restore_region", getattr(roop_globals.CFG, "expression_restore_region", "all"))
        roop_globals.expression_gaze_follow = float(payload.get("expression_gaze_follow", getattr(roop_globals.CFG, "expression_gaze_follow", 0.0)) or 0.0)
        roop_globals.expression_blink_sync = bool(payload.get("expression_blink_sync", getattr(roop_globals.CFG, "expression_blink_sync", False)))
        _apply_expression_restorer_settings(payload)
        roop_globals.rescue_small_faces = bool(payload.get("rescue_small_faces", roop_globals.CFG.rescue_small_faces))
        roop_globals.detector_engine = payload.get("detector_engine", roop_globals.CFG.detector_engine)
        roop_globals.detector_scale_pyramid = payload.get("detector_scale_pyramid", getattr(roop_globals.CFG, "detector_scale_pyramid", "auto"))
        roop_globals.temporal_detection = bool(payload.get("temporal_detection", getattr(roop_globals.CFG, "temporal_detection", False)))
        _apply_merger_settings(payload)
        _apply_eye_restore_settings(payload)
        _apply_stage11_settings(payload)
        _apply_surgical_settings(payload)
        _apply_parser_region_settings(payload)
        _apply_enhancer_settings(payload)
        _apply_lipsync_settings(payload)
        _apply_lut_grading_settings(payload)
        roop_globals.video_encoder = roop_globals.CFG.output_video_codec
        roop_globals.video_quality = roop_globals.CFG.video_quality
        roop_globals.max_memory = roop_globals.CFG.memory_limit if roop_globals.CFG.memory_limit > 0 else None

        mask_engine = map_mask_engines(selected_mask_engine, selected_mask_engine_2, clip_text)

        selection_diagnostic = _selection_diagnostic_for_mode(
            processing_request["swap_mode"], selection_state)
        if selection_diagnostic:
            _progress.update({
                "processing": False,
                "error": (_TARGET_REQUIRED_MESSAGE
                           if selection_diagnostic == "target_required"
                           else _selection_message(selection_diagnostic)),
                "selection_diagnostic": selection_diagnostic,
            })
            return

        # Serialize this last start transition with stop_swap. If stop wins,
        # leave processing false; if start wins, stop immediately flips it back
        # before the pipeline's cooperative frame boundary.
        with _run_control_lock:
            if _stop_requested["flag"]:
                _progress["desc"] = "Stopping…"
                return
            roop_globals.processing = True
        target_idx = payload.get("target_index")
        if target_idx is not None:
            try:
                target_idx = int(target_idx)
                if 0 <= target_idx < len(list_files_process):
                    files_to_process = [list_files_process[target_idx]]
                else:
                    files_to_process = list_files_process
            except Exception as _degrade_error:
                _swallowed("api.py:3153", _degrade_error, "fallback continued")
                files_to_process = list_files_process
        else:
            files_to_process = list_files_process

        # Flush VRAM and Python garbage collector before starting execution to ensure max headroom
        try:
            import torch
            if torch.cuda.is_available():
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        except Exception as _degrade_error:
            _swallowed("api.py:3165", _degrade_error, "fallback continued")
            pass

        # Stash the settings signature so the completion hook (core.py) can
        # record actual ms/frame for the learned runtime estimator, using the
        # same signature the /api/runtime_estimate endpoint predicts from.
        # An auto-tune arm varies batch/provider under one settings signature;
        # folding it into the estimator would teach it noise.
        roop_globals._run_signature = None
        try:
            if not payload.get("_autotune"):
                from roop import runtime_calib
                roop_globals._run_signature = runtime_calib.signature_from_payload(
                    payload, gpu=_gpu_name(),
                    # Auto selection may intentionally choose a narrower worker
                    # count than the configured manual maximum. Calibration keys
                    # must describe the count that actually processed this render.
                    threads=roop_globals.execution_threads,
                    precision=getattr(roop_globals.CFG, 'trt_precision', 'mixed'))
        except Exception as _degrade_error:
            _swallowed("api.py:3180", _degrade_error, "fallback continued")
            roop_globals._run_signature = None

        if project_id:
            _project_checkpoint.update_runtime(
                project_id,
                _project_checkpoint.runtime_identity(
                    _checkpoint_payload(payload), roop_globals.CFG,
                    effective_provider=(roop_globals.execution_providers or
                                        getattr(roop_globals.CFG, "provider", ""))))
            plan_hash, changed = _project_checkpoint.bind_plan(project_id)
            if changed:
                raise ValueError("this project cannot go on: " + "; ".join(changed))
            roop_globals._render_plan_hash = plan_hash
            print(f"[Project] plan {plan_hash[:16] or 'none (begun by an older version)'}", flush=True)
            try:
                if _project_autosave is not None:
                    _project_autosave.save_now()         # the .roop file now has every digest
            except Exception as exc:
                _swallowed("api.py:project_autosave_bound", exc, "the next autosave retries")

        # Snapshot the output dir so we can tell which files THIS run produces
        # (for the optional AI upscale second pass below).
        _pre_swap_outputs = _snapshot_output_mtimes()

        _stages = "analyze → swap"
        if roop_globals.upscale_after_swap:
            _stages += " → upscale → combine"
        print(f"\n===== SWAP PIPELINE: {_stages} =====", flush=True)
        print("[Stage 1/2] ANALYZE + SWAP (per-frame detection & swapping)…", flush=True)

        run_facesets = mapped_facesets(
            processing_request["source_index_mapping"],
            processing_request["swap_mode"],
        )
        roop_globals.is_preview = False
        from roop.face_util import detector_failure_signatures, reset_detector_failures
        reset_detector_failures()      # per job: the console warning prints once per process
        batch_process_regular(
            output_method, files_to_process, mask_engine, clip_text,
            render_flags["use_new_method"],
            # imagemask — the preview box's brush mask. Was hardcoded None, so a
            # painted mask was silently dropped on the way to the render.
            payload.get("imagemask") or None,
            bool(payload.get("restore_original_mouth", roop_globals.CFG.restore_original_mouth)),
            int(payload.get("num_swap_steps", roop_globals.CFG.num_swap_steps)),
            ApiProgress(),
            processing_request["source_index"],
            use_3d_recon=bool(payload.get("use_3d_recon", roop_globals.CFG.use_3d_recon)),
            mask_per_frame_json="",
            use_source_bank=bool(payload.get("use_source_bank", roop_globals.CFG.use_source_bank)),
            use_frontalization=bool(payload.get("use_frontalization", roop_globals.CFG.use_frontalization)),
            frontalization_threshold=float(payload.get("frontalization_threshold", roop_globals.CFG.frontalization_threshold)),
            swap_model=payload.get("swap_model", roop_globals.CFG.swap_model),
            stabilize_face=bool(payload.get("stabilize_face", roop_globals.CFG.stabilize_face)),
            stabilize_method=payload.get("stabilize_method", roop_globals.CFG.stabilize_method),
            stabilize_min_cutoff=float(payload.get("stabilize_min_cutoff", roop_globals.CFG.stabilize_min_cutoff)),
            stabilize_beta=float(payload.get("stabilize_beta", roop_globals.CFG.stabilize_beta)),
            stabilize_enhancer=bool(payload.get("stabilize_enhancer", roop_globals.CFG.stabilize_enhancer)),
            stabilize_enhancer_strength=float(payload.get("stabilize_enhancer_strength", roop_globals.CFG.stabilize_enhancer_strength)),
            stabilize_mask=bool(payload.get("stabilize_mask", roop_globals.CFG.stabilize_mask)),
            stabilize_mask_strength=float(payload.get("stabilize_mask_strength", roop_globals.CFG.stabilize_mask_strength)),
            stabilize_landmarks=bool(payload.get("stabilize_landmarks", roop_globals.CFG.stabilize_landmarks)),
            stabilize_hf_texture=bool(payload.get("stabilize_hf_texture", roop_globals.CFG.stabilize_hf_texture)),
            stabilize_hf_texture_weight=float(payload.get("stabilize_hf_texture_weight", roop_globals.CFG.stabilize_hf_texture_weight)),
            input_facesets=run_facesets,
            selection_state=selection_state,
            processing_request=processing_request,
            # API outputs can be modified by the optional post-swap passes. The final
            # detached receipt is committed only after those passes finish.
            defer_provenance=True,
            # Only now: an engine that cannot load must not cost the user the previous results.
            on_engines_ready=lambda: _clear_output_folder(has_checkpoint),
            cancelled=lambda: bool(_stop_requested["flag"]))

        # batch_process_regular can return at its cancellation guard before
        # core.batch_process resets the per-run finalization list. Handle the
        # stop first so a previous run's stale finalization result is never
        # allowed to turn this canceled start into a failure.
        if _stop_requested["flag"]:
            _progress["desc"] = "Stopped"
            _push_log("⏹ Stopped — partial output was not recorded as completed", force=True)
            return

        # A swallowed detector exception writes frames through unswapped; say so in the job log, not only the console.
        for _kind, _detail in detector_failure_signatures():
            _push_log(f"DETECTOR FAILED on at least one frame, which was left unswapped: {_kind}: {_detail}", force=True)

        for _line in (getattr(roop_globals, "last_needs_review", None) or []):
            _push_log(_line, force=True)

        _dropped_note = _enhancer_dropped(enhancer)
        if _dropped_note:
            _push_log(_dropped_note, force=True)

        # Stage 4 (roop/finalize_output.py): a render whose output failed verification is a FAILED job, not a
        # COMPLETED one. The intermediate video was kept; the post-passes below would run on a missing file.
        for _fin_result in (getattr(roop_globals, "last_finalize", None) or []):
            _stage_telemetry.set_finalize(_fin_result)
        _failed_finalize = [f for f in (getattr(roop_globals, "last_finalize", None) or []) if not f.get("ok")]
        if _failed_finalize:
            _routes_review.record(payload, project=_project_checkpoint.load(project_id) if project_id else None)
            raise RuntimeError("Output verification failed: " + "; ".join(_failed_finalize[0].get("problems") or ["unknown"])
                               + (f" (the intermediate video is kept at {_failed_finalize[0]['kept_intermediate']})"
                                  if _failed_finalize[0].get("kept_intermediate") else ""))

        # The 3-stage pipeline and its Stage 4 finalization are done: build the per-job report now so
        # /ws/telemetry and the history entry carry it (the upscale / interpolation passes below are not part
        # of it). `end_run` in the `finally` is idempotent.
        _stage_telemetry.end_run(ok=True)

        # ── AI upscale second pass (opt-in) ─────────────────────────────────
        # Upscale each finished output in place so the final result is a single
        # file per target (face swap + AI upscale baked in, audio preserved).
        # Skipped when the run was deliberately stopped.
        if getattr(roop_globals, "upscale_after_swap", False) and not _stop_requested["flag"]:
            # CRITICAL: free the swap's GPU memory FIRST. The swap (TensorRT +
            # detection pool + enhancer/mask) leaves ~12GB resident; if the
            # upscale sessions run on top of that they spill into shared system
            # RAM and crawl (26s/frame). release_resources() drops the ProcessMgr
            # + FaceAnalysis pool + empties the CUDA cache, freeing VRAM for the
            # upscale. The next swap re-initialises them (TRT engines are cached).
            # The printed "VRAM freed" line makes it visible whether it worked.
            def _free_gb():
                try:
                    import torch as _t
                    if _t.cuda.is_available():
                        return _t.cuda.mem_get_info(roop_globals.cuda_device_id)[0] / (1024 ** 3)
                except Exception as _degrade_error:
                    _swallowed("api.py:3259", _degrade_error, "fallback continued")
                    pass
                return 0.0
            free_before = _free_gb()
            try:
                from roop.core import release_resources
                release_resources()
                import gc as _gc
                _gc.collect()
                import torch as _t
                if _t.cuda.is_available():
                    with _t.cuda.device(roop_globals.cuda_device_id):
                        _t.cuda.empty_cache()
                        _t.cuda.ipc_collect()
            except Exception:
                traceback.print_exc()
            free_after = _free_gb()
            print(f"[Upscale] freed swap VRAM before upscale: "
                  f"{free_before:.1f} → {free_after:.1f} GB free", flush=True)
            try:
                _run_post_swap_upscale(
                    _outputs_since(_pre_swap_outputs),
                    getattr(roop_globals, "upscale_model_after", "esrganx2"))
            except Exception:
                traceback.print_exc()

        # ── Frame interpolation pass (opt-in) ───────────────────────────────
        # Raises the output frame rate with motion-interpolated in-betweens
        # (RIFE, or ffmpeg minterpolate). Runs after the upscale pass so the
        # heavy AI upscaler only touches the original frame count.
        interp_mode = str(payload.get("interp_after_swap",
                                      getattr(roop_globals.CFG, "interp_after_swap", "off")) or "off")
        if interp_mode != "off" and not _stop_requested["flag"]:
            try:
                _run_post_swap_interp(_outputs_since(_pre_swap_outputs), interp_mode)
            except Exception:
                traceback.print_exc()

        produced = _outputs_since(_pre_swap_outputs)
        media_outputs = [path for path in produced if util.is_image(path) or util.is_video(path)]
        if not media_outputs:
            raise RuntimeError("No final media output was produced; the job cannot be published.")
        _commit_output_provenance(media_outputs, payload)
        _routes_review.record(payload, project=_project_checkpoint.load(project_id) if project_id else None, changed_after=(
            "given more frames" if interp_mode != "off" else "upscaled" if getattr(roop_globals, "upscale_after_swap", False) else ""))

        _progress["progress"] = 1.0
        _progress["desc"] = "Done with detector failures" if detector_failure_signatures() else "Done"
        _push_log(f"✓ {_progress['desc']}", force=True)
        if project_id:
            inputs = _project_checkpoint.load(project_id).get("inputs") or {}
            _project_checkpoint.update_checkpoint(
                project_id,
                safe_frame=int(inputs.get("frame_end", 0) or 0),
                next_frame=int(inputs.get("frame_end", 0) or 0),
                segments=[], manifest="", partial_files=[
                    _project_checkpoint.file_identity(path) for path in produced
                    if os.path.isfile(path)], state="COMPLETED")
            _set_processing_project_state(project_id, "COMPLETED")
        if not payload.get("_autotune") and getattr(roop_globals, "_segment_spec", None) is None:       # a slice is no result yet
            _record_run_history(payload, produced, target=(
                files_to_process[0].filename if len(files_to_process) == 1 else None))
            _record_last_output(
                source_entry=files_to_process[0] if len(files_to_process) == 1 else None)
    except Exception as e:
        traceback.print_exc()
        _progress["error"] = str(e)
        if project_id:
            _set_processing_project_state(project_id, "FAILED", str(e))
        try:
            from roop import crash_autopsy, watchdog
            bcrumb = watchdog.get_active_breadcrumb()
            crash_autopsy.generate_crash_report(
                e,
                job_id=project_id or bcrumb.get("job_id") or "swap_job",
                stage=bcrumb.get("stage", "Stage 3 (Swap Processing)"),
                frame_idx=bcrumb.get("frame_idx"),
                segment_idx=bcrumb.get("segment_idx"),
            )
        except Exception:
            pass
        _push_log("⚠ " + str(e), force=True)
    finally:
        try:
            from roop import watchdog
            watchdog.remove_log_listener(_push_log)
        except Exception:
            pass
        _procmgr_runtime.pause_controller.finish()
        roop_globals.pause = False
        try:
            from roop.core import release_resources
        except ImportError as _degrade_error:
            _swallowed("api.py:_run_swap.release_resources_import", _degrade_error, "cleanup continued")
        else:
            try:
                release_resources()
            except (AttributeError, OSError, RuntimeError, TypeError) as _degrade_error:
                _swallowed("api.py:_run_swap.release_resources", _degrade_error, "cleanup continued")
            else:
                try:
                    import torch as _torch
                    if _torch.cuda.is_available():
                        _free_b, _tot_b = _torch.cuda.mem_get_info()
                        print(f"[Memory] stage=phase3:after-release-resources vram_free={_free_b / 2**30:.4f}GB vram_total={_tot_b / 2**30:.4f}GB", flush=True)
                except Exception:
                    pass
        # Safety net: normally end_processing() clears this, but if batch_process
        # raised before reaching it, clear here so a later terminal Ctrl-C doesn't
        # block in destroy() waiting on a batch that's no longer running.
        roop_globals.batch_active = False
        _stage_telemetry.end_run(ok=not (_progress.get("error") or _stop_requested["flag"]))
        _progress["processing"] = False
        _progress["paused"] = False
        _progress["pause_requested"] = False
        _progress["stop_requested"] = False
        _resume_context.update({"base": 0.0, "total": 0})
        if _run_stats.get("start"):
            _run_stats["duration_s"] = round(max(0.0, time.time() - _run_stats["start"]), 1)
        if project_id:
            roop_globals._checkpoint_segment_callback = None
        roop_globals._stage_cache = None
        if _project_autosave is not None and project_id:
            try:
                _project_autosave.stop(save=True)
            except Exception as _degrade_error:
                _swallowed("api.py:project_autosave_stop", _degrade_error, "fallback continued")
            _project_autosave = None
        _active_project_id = ""
        if target_context_lock_held:
            _target_context_lock.release()
        if runtime_lease is not None and release_runtime_lease:
            runtime_lease.release()


def _sync_pause_progress():
    """Project the controller's acknowledged boundary into API telemetry."""
    state = _procmgr_runtime.pause_controller.snapshot()
    _progress["pause_requested"] = bool(state["requested"])
    _progress["paused"] = bool(state["acknowledged"])
    if state["acknowledged"] and _progress.get("processing"):
        _progress["desc"] = "Paused"
    elif state["requested"] and _progress.get("processing") and not state["acknowledged"]:
        _progress["desc"] = "Pause requested…"
    return state


# ── AI upscale / interpolation second pass ─────────────────────────────────
# Moved to post_swap.py — see that module's docstring. Imported back under
# the original names so every call site in this file is unchanged.
from post_swap import _snapshot_output_mtimes, _outputs_since, _classical_spec, _classical_image_apply, _seedvr2_short_side, seedvr2_run, SEEDVR2, _run_post_swap_upscale, _run_post_swap_interp
import post_swap as _post_swap  # noqa: E402


def _output_source_record(entry, output_version: str):
    """What the client may know about the target an output came from.

    Only for a run with exactly ONE target: with several, "the source of the
    latest file" is a guess, and a compare view that pairs a render with the
    wrong original is worse than none. The absolute path stays server-side
    (routes_output._output_source); the client gets a URL that can serve only
    that file. `start_frame`/`fps` are what the player needs to line the two
    clocks up on a trimmed render -- the same offset restore_audio seeks the
    soundtrack by (start_frame / fps).
    """
    if entry is None:
        return None
    path = getattr(entry, "filename", "") or ""
    if not path or not os.path.isfile(path):
        return None
    try:
        fps = float(getattr(entry, "fps", 0) or 0)
    except (TypeError, ValueError):
        fps = 0.0
    src_version = _routes_output.file_version(path)
    return path, {
        "url": f"/api/output/source?v={src_version}-{output_version}",
        "name": os.path.basename(path),
        "kind": "video" if util.is_video(path) else ("image" if util.is_image(path) else "file"),
        "start_frame": int(getattr(entry, "startframe", 0) or 0),
        "end_frame": int(getattr(entry, "endframe", 0) or 0),
        "fps": fps,
    }


def _record_last_output(source_entry=None):
    out = roop_globals.output_path
    if not out or not os.path.isdir(out):
        return
    files = [os.path.join(out, f) for f in os.listdir(out)
             if not f.startswith(".") and os.path.isfile(os.path.join(out, f))]
    if not files:
        return
    latest = max(files, key=os.path.getmtime)
    kind = "video" if util.is_video(latest) else ("image" if util.is_image(latest) else "file")
    rel_name = os.path.basename(latest)
    web_url = f"/outputs/{rel_name}"
    # Identity of the file's CONTENTS, for the player's cache key: changes when
    # the same name is re-rendered, stays put across remounts and tab switches.
    version = _routes_output.file_version(latest)
    source = _output_source_record(source_entry, version)
    _routes_output._output_source.update({"path": source[0], "url": source[1]["url"]} if source else {"path": "", "url": ""})
    _last_output.update({
        "path": web_url,
        "url": web_url,
        "name": rel_name,
        "absolute_path": latest,
        "kind": kind,
        "version": version,
        "source": source[1] if source else None,
    })


@app.post("/api/stop")
def stop_swap():
    with _run_control_lock:
        if not _progress["processing"]:
            return {"status": "idle"}
        # Publish cancellation and clear the worker's shared processing bit
        # atomically with respect to the API's final pipeline-start transition.
        _stop_requested["flag"] = True
        roop_globals.processing = False
        _progress["paused"] = False
        _progress["pause_requested"] = False
        _progress["stop_requested"] = True
        _progress["desc"] = "Stopping…"
        active_project_id = _active_project_id
    # Clear pause too so a stop while paused fully aborts (wait loop checks both).
    _procmgr_runtime.pause_controller.cancel()
    roop_globals.pause = False
    # The worker's pause scopes and post-passes use this global as their
    # cancellation predicate. Keep the API progress flag true until the worker
    # reaches its finally block, so the UI can show "Stopping…" while the
    # partial output is finalized safely.
    if active_project_id:
        _set_processing_project_state(active_project_id, "INTERRUPTED", "stopped by user")
    return {"status": "stopping", "stop_requested": True}


@app.post("/api/pause")
def pause_swap():
    if not _progress["processing"]:
        # No active job — clicking Pause (e.g. the Pinokio sidebar button) while
        # idle is a harmless no-op, not an error. Returning 200 keeps the sidebar
        # script from surfacing a red failure on a misclick. The React run-bar
        # only shows Pause while processing, so it never relies on the 409.
        return {"status": "idle"}
    state = _procmgr_runtime.pause_controller.request()
    roop_globals.pause = True
    _progress["pause_requested"] = True
    _progress["paused"] = bool(state["acknowledged"])
    _progress["desc"] = "Paused" if state["acknowledged"] else "Pause requested…"
    if state["acknowledged"] and _active_project_id:
        _set_processing_project_state(_active_project_id, "PAUSED")
    return {"status": "paused" if state["acknowledged"] else "pause_requested",
            "pause": state}


@app.post("/api/resume")
def resume_swap(payload: dict = Body(default={})):
    refused = _terms_refusal()
    if refused is not None:
        return refused
    project_id = str(_active_project_id or "")
    if not project_id:
        return JSONResponse(status_code=403, content={
            "message": "a project-scoped authorization is required to resume",
            "consent_required": True})
    try:
        changed = _project_checkpoint.finalize_inputs(project_id)
    except Exception as exc:
        _swallowed("api.py:resume_swap.finalize_inputs", exc, "returning 409", strict=False)
        changed = [f"project inputs could not be verified: {exc}"]
    if changed:
        return JSONResponse(status_code=409, content={
            "message": "project inputs changed or could not be verified",
            "reasons": changed})
    allowed, reason = _authorize_project_consent(
        project_id, payload if isinstance(payload, dict) else {}, "resume")
    if not allowed:
        return JSONResponse(status_code=403, content={
            "message": "project-specific authorization required: " + reason,
            "consent_required": True})
    state = _procmgr_runtime.pause_controller.resume()
    roop_globals.pause = False
    _progress["pause_requested"] = False
    _progress["paused"] = False
    _progress["desc"] = "Resuming…"
    return {"status": "resumed", "pause": state}


# P5A: one process-wide counter stamps every status poll, telemetry frame and preview response. The UI keeps the
# highest seq it has accepted and drops older ones (transactions.js acceptSnapshot). The epoch
# changes on every backend start, so a restart is never mistaken for a stale snapshot.
_snapshot_lock = threading.Lock()
_snapshot_seq = 0
_SNAPSHOT_EPOCH = time.time_ns()
def _next_snapshot_seq():
    global _snapshot_seq
    with _snapshot_lock:
        _snapshot_seq += 1
        return _snapshot_seq


@app.get("/api/progress")
def get_progress():
    _sync_pause_progress()
    # The UI no longer streams live swapped frames into the preview box (it shows
    # a progress bar + elapsed/ETA instead), so we skip the per-poll JPEG encode
    # of the latest frame entirely. The fields are kept (empty) for shape
    # compatibility with any older client.
    # Mirror the current status line into the rolling terminal feed. Doing it here
    # (rather than at every _progress["desc"] = ... site) captures every stage's
    # output — swap, upscale, interpolate, combine — from one place.
    if _progress["processing"]:
        # Dedup the error against its own key — otherwise the desc push below
        # overwrites _log_state["last"] and the same error re-appends every poll.
        err = _progress.get("error")
        if err and err != _log_state.get("last_err"):
            _log_state["last_err"] = err
            _push_log("⚠ " + err, force=True)
        desc = _progress.get("desc", "")
        # The pinned line always mirrors the live status (including stages whose
        # desc carries no counter, e.g. "Analyzing faces", so it never goes
        # stale); the log keeps only the descs that are not per-frame counters.
        if desc:
            _log_state["status"] = desc
        _push_log(desc)
        # Announce each output part as it is finalized. Reported from here rather
        # than from the writer so segment_writer stays free of UI plumbing — and
        # the console is the only place a long run says what is already safe on
        # disk. Tagged with its own part so it lands in that tab.
        try:
            done_parts = [p for p in segment_writer.parts_snapshot() if p.get("done")]
        except Exception as _degrade_error:
            _swallowed("api.py:3441", _degrade_error, "fallback continued")
            done_parts = []
        seen = int(_log_state.get("parts_seen", 0) or 0)
        if len(done_parts) > seen:
            for p in done_parts[seen:]:
                _push_log(f"✓ part {p['index']} written · frames {p['first']}–{p['last']}"
                          f" · {p['bytes'] / 1048576:.0f} MB"
                          + (" (resumed)" if p.get("inherited") else ""),
                          force=True, part=p["index"])
            _log_state["parts_seen"] = len(done_parts)
        # Track the furthest "done / total" seen so the run can be summarised in
        # history. Max (not last) because the count restarts per stage; a stage
        # never has more frames than the source, so the peak total is the real
        # frame count and the peak done is a floor on frames actually processed.
        if _run_stats["start"]:
            m = _FRAME_RE.search(desc)
            if m:
                try:
                    done = int(m.group(1).replace(",", ""))
                    total = int(m.group(2).replace(",", ""))
                    if done > _run_stats["frames_done"]:
                        _run_stats["frames_done"] = done
                    if total > _run_stats["frames_total"]:
                        _run_stats["frames_total"] = total
                except ValueError:
                    pass
    try:
        parts = segment_writer.parts_snapshot()
    except Exception as _degrade_error:
        _swallowed("api.py:3469", _degrade_error, "fallback continued")
        parts = []
    runtime = _runtime_state.snapshot(
        progress=_progress,
        run_stats=_run_stats,
        output=_last_output,
        eta_s=_procmgr_runtime.eta_seconds(),
        live_seq=live_preview.seq(),
        parts=parts,
        log_lines=list(_log_lines))
    # live_seq changes whenever the pipeline publishes a newer frame; the UI
    # uses it as /api/live_frame's cache key, so the image refetches exactly
    # when there is something new and never per poll. live_frame stays empty —
    # inlining a base64 still into every poll is what made this expensive.
    start_time = float(_run_stats.get("start") or 0.0)
    if bool(_progress.get("processing")) and start_time > 0:
        dur_s = max(0.0, time.time() - start_time)
        _run_stats["duration_s"] = dur_s
    else:
        dur_s = float(_run_stats.get("duration_s") or 0.0)
    return {**_progress, "output": _last_output, "live_frame": "",
            "snapshot_seq": _next_snapshot_seq(), "snapshot_epoch": _SNAPSHOT_EPOCH,
            "live_seq": runtime["frame_progress"]["live_seq"],
            # Seconds remaining as the TERMINAL's progress bar is showing them.
            # UNKNOWN between stages (nothing is counting frames during
            # encode/mux) and during start-up; legacy clients treat the
            # non-numeric sentinel as unavailable.
            "eta_s": runtime["eta_s"],
            # Epoch seconds the run started, so elapsed/ETA survive a webview
            # reload (Pinokio reloads it on every tab switch). The UI used to
            # restart its own clock from zero there, which made a 40-minute run
            # read as "0s" and the ETA jump.
            "started_at": start_time,
            "duration_s": dur_s,
            "log_schema_version": 1,
            "log": list(_log_lines), "parts": parts,
            # The counter the console pins and rewrites in place instead of
            # scrolling — `desc` when it IS a counter, else the last one seen.
            "status_line": runtime["status"]["message"],
            "runtime": runtime}


@app.get("/api/jobs/active")
def get_active_job():
    """What is running RIGHT NOW, in the smallest shape a reconnecting client
    needs.

    This exists because the webview is torn down and rebuilt constantly —
    Pinokio reloads it on every tab switch — while a render here routinely runs
    for forty minutes. A fresh client therefore has to answer "is one of my jobs
    still going?" before it can render anything honest, and it has to answer it
    from the SERVER, not from its own localStorage: a remembered job may have
    finished, failed, or belonged to a different window.

    Deliberately NOT /api/progress. That endpoint carries the rolling log, the
    parts list and the whole runtime snapshot — kilobytes per call — because it
    is polled once a second by a client that is already attached and wants all
    of it. This one is polled on mount and then every fifteen seconds by clients
    that may not be attached to anything, so it carries only the identity of the
    run and the queue tail.

    `job_id` is the queue's current job when the run came from the queue, and
    None for a direct /api/swap run — this backend has never issued ids for
    those. A client that remembered a job and finds `processing` true with a
    null id may treat it as its own: only one render can be in flight.
    """
    _sync_pause_progress()
    processing = bool(_progress.get("processing"))
    try:
        queue_snapshot = _routes_queue._snapshot()
    except Exception as _degrade_error:
        _swallowed("api.py:3531", _degrade_error, "fallback continued")
        queue_snapshot = {"jobs": [], "current": None, "running": False, "paused": False}

    current_id = queue_snapshot.get("current")
    # Everything not yet finished, in queue order — what the client shows as
    # "still to run" after a refresh mid-batch.
    pending = [j.get("id") for j in queue_snapshot.get("jobs", [])
               if j.get("state") in ("QUEUED", "RUNNING", "PAUSED", "PAUSE_REQUESTED")]

    return {
        "processing": processing,
        "job_id": current_id if processing else None,
        # The backend's own clock, so a client that loaded ten minutes into a
        # run shows the run's elapsed time and not its own.
        "started_at": float(_run_stats.get("start") or 0.0) or None,
        "label": (_last_output.get("path") or "") if processing else "",
        "desc": _progress.get("desc", "") if processing else "",
        "queued": pending,
        "queue_running": bool(queue_snapshot.get("running")),
        "queue_paused": bool(queue_snapshot.get("paused")),
        "frames_done": int(_run_stats.get("frames_done") or 0),
        "frames_total": int(_run_stats.get("frames_total") or 0),
    }


@app.get("/api/runtime/state")
def get_runtime_state():
    """Return the structured runtime state, as one backend-owned shape.

    This endpoint intentionally has no terminal-text parsing contract.  The
    progress endpoint embeds the same schema so the existing terminal/status
    path and any client observe the same object. The React client normally
    reads it from /api/progress's embedded `runtime` rather than polling here;
    this route exists for a client that wants the state WITHOUT the log and
    progress payload -- the Settings environment-health card is one.
    """
    _sync_pause_progress()
    try:
        parts = segment_writer.parts_snapshot()
    except Exception as _degrade_error:
        _swallowed("api.py:3570", _degrade_error, "fallback continued")
        parts = []
    return _runtime_state.snapshot(
        progress=_progress,
        run_stats=_run_stats,
        output=_last_output,
        eta_s=_procmgr_runtime.eta_seconds(),
        live_seq=live_preview.seq(),
        parts=parts,
        log_lines=list(_log_lines))


@app.get("/api/live_frame")
def live_frame(seq: int = 0):
    """The newest processed frame, as a small JPEG.

    Already encoded by the pipeline (roop/live_preview.py), so this hands back
    bytes — no numpy, no lock held across an encode, and any number of pollers
    cost the same. `seq` is only a cache-buster: the UI puts the live_seq from
    /api/progress in the URL so the browser refetches exactly when a newer frame
    exists. 204 while nothing has been published (before the first frame, or
    with ROOP_LIVE_PREVIEW=0), which the UI reads as "show the still instead".
    """
    # Tells the pipeline someone is actually watching. Without a reader the
    # publish drops to a slow keep-alive cadence, so a run with this tab hidden
    # (or Pinokio parked on the Terminal) stops encoding frames for nobody.
    # Noted even on the 204 path — asking and getting nothing is still watching.
    live_preview.note_fetch()
    data, cur_seq, size = live_preview.snapshot()
    if not data:
        return Response(status_code=204)
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store",
                             "X-Live-Seq": str(cur_seq),
                             "X-Source-Size": f"{size[0]}x{size[1]}"})



# ── Face Manager (faceset builder) ───────────────────────────────────────────
# Valid detector engines the Face Manager may extract with. SCRFD (buffalo_l's
# built-in det_10g) is the default and matches the swap pipeline; the others let
# the user harvest faces tricky footage where a different detector locks on.
_FACEMGR_DETECTORS = ["scrfd", "retinaface", "retinaface_r50", "yoloface", "yunet"]
































def _enhancer_dropped(enhancer):
    """The sentence for the user when this graphics card renders without `enhancer`; '' when it runs."""
    try:
        from roop.runtime_optimizer import shared_hardware_profile, small_card_enhancer_policy
        hardware = shared_hardware_profile(getattr(roop_globals, "cuda_device_id", 0) or 0)
        if not small_card_enhancer_policy(hardware, enhancer)["changed"]:
            return ""
    except Exception as _e:     # only a note: it must never fail a render that is already finished
        _swallowed("api.py:_enhancer_dropped", _e, "note left out")
        return ""
    return f"{enhancer} is left out on this graphics card: it has less than 7 GB of memory. The faces are swapped without it."


@app.post("/api/render/preflight")
def render_preflight(payload: dict = Body(default=None)):
    """Smart Pre-Flight Render Readiness Linter.
    Performs real-time diagnostics before single-video render or Batch Matrix jobs:
      1. Disk Space Custody (free space vs required output + GOP segment footprint)
      2. Hardware Encoder Mismatch (NVIDIA GPU active + CPU libx264)
      3. Precision / TRT Warmth Check ([TRT Ready] vs [Will Compile ~90s])
      4. Pose / Resolution Mismatch (Restore Ultra disabled when face bbox > 256px)
      5. Chosen models that cannot run on this machine, and output that could not be signed
    """
    p = payload or {}

    # Check 1: Disk Space Custody
    output_dir = os.path.abspath(getattr(roop_globals, "output_path", None) or os.path.join(os.path.dirname(__file__), "output"))
    if not os.path.exists(output_dir):
        output_dir = os.path.abspath(os.path.dirname(__file__))
    try:
        total, used, free = shutil.disk_usage(output_dir)
    except Exception as exc:
        _swallowed("api.py:render_preflight_disk", exc, "fallback to default disk quota")
        total, used, free = (100 * 1024**3, 50 * 1024**3, 50 * 1024**3)

    target_size = float(p.get("target_size") or 0)
    batch_count = max(1, int(p.get("batch_count") or 1))
    max_frames = int(p.get("max_frames") or 300)

    if target_size <= 0:
        target_size = max(50 * 1024 * 1024, max_frames * 100 * 1024)

    required_bytes = target_size * 2.5 * batch_count
    ratio = round(free / max(1.0, required_bytes), 2)
    disk_warn = ratio < 1.5
    disk_message = (
        f"Low disk space: estimated {required_bytes / (1024**3):.1f} GB required (output + GOP segment footprint), "
        f"but only {free / (1024**3):.1f} GB free on output drive (<1.5x buffer)."
        if disk_warn else None
    )
    disk_check = {
        "ok": not disk_warn,
        "free_bytes": free,
        "free_gb": round(free / (1024**3), 2),
        "required_bytes": required_bytes,
        "required_gb": round(required_bytes / (1024**3), 2),
        "ratio": ratio,
        "warning": disk_message,
    }

    # Check 2: Hardware Encoder Mismatch
    provider = str(getattr(getattr(roop_globals, "CFG", None), "provider", "") or getattr(roop_globals, "provider", "") or "").lower()
    active_prov = str(getattr(getattr(roop_globals, "CFG", None), "provider_active", "") or "").lower()
    has_nvidia = ("tensorrt" in provider or "cuda" in provider or "tensorrt" in active_prov or "cuda" in active_prov)
    codec = str(p.get("codec") or getattr(getattr(roop_globals, "CFG", None), "output_video_codec", "") or "libx264").lower()
    encoder_mismatch = has_nvidia and (codec in ("libx264", "libx265", "libvpx", "libvpx-vp9") or codec.startswith("libx"))
    encoder_warning = (
        "NVIDIA GPU is active for Stage 3 inference, but video encoder is set to slow CPU libx264 instead of NVENC."
        if encoder_mismatch else None
    )
    encoder_check = {
        "ok": not encoder_mismatch,
        "has_nvidia": has_nvidia,
        "current_codec": codec,
        "recommended_codec": "h264_nvenc" if has_nvidia else codec,
        "warning": encoder_warning,
        "auto_fix": "switch_nvenc" if encoder_mismatch else None,
    }

    # Check 3: Precision / TRT Warmth Check
    is_trt = "tensorrt" in provider or "tensorrt" in active_prov
    trt_ready = True
    trt_status = "[TRT Ready]"
    trt_warning = None
    if is_trt:
        try:
            import routes_trt_cache as _rtc
            snap = _rtc.snapshot()
            status = snap.get("status")
            active_engines = snap.get("active_engines", 0)
            if status == "ready" and active_engines > 0:
                trt_ready = True
                trt_status = "[TRT Ready]"
            else:
                trt_ready = False
                trt_status = "[Will Compile ~90s]"
                trt_warning = "First-run TensorRT engine compile will occur (~90s)."
        except Exception as exc:
            _swallowed("api.py:render_preflight_trt", exc, "trt status probe fallback")
            trt_ready = False
            trt_status = "[Will Compile ~90s]"
            trt_warning = "First-run TensorRT engine compile will occur (~90s)."
    trt_check = {
        "ok": trt_ready,
        "is_trt": is_trt,
        "status": trt_status,
        "warning": trt_warning,
    }

    # Check 4: Pose / Resolution Mismatch
    faces_info = _target_faces_info()
    max_face_px = 0
    for f in faces_info:
        w = f.get("width") or 0
        h = f.get("height") or 0
        max_face_px = max(max_face_px, w, h)

    if max_face_px <= 0 and p.get("max_face_px"):
        max_face_px = int(p.get("max_face_px"))

    enhancer = str(p.get("selected_enhancer") or getattr(getattr(roop_globals, "CFG", None), "selected_enhancer", "") or "")
    freq_blend = getattr(getattr(roop_globals, "CFG", None), "restore_ultra_frequency_blend", False)
    is_restore_ultra = (enhancer == "Restore Ultra") or (enhancer not in ("", "None") and freq_blend)

    # Under 7 GB the render drops the enhancer (small_card_enhancer_policy): say so, and do not suggest one.
    enhancer_dropped = _enhancer_dropped(enhancer)
    resolution_mismatch = (max_face_px > 256) and not is_restore_ultra and not _enhancer_dropped("Restore Ultra")
    resolution_warning = (
        f"Target face bounding box is {max_face_px}×{max_face_px}px (>256px), but Restore Ultra is disabled. "
        f"A 128px raw swap upscaled to {max_face_px}px without restoration will look soft."
        if resolution_mismatch else None
    )
    resolution_check = {
        "ok": not resolution_mismatch,
        "max_face_px": max_face_px,
        "selected_enhancer": enhancer,
        "is_restore_ultra": is_restore_ultra,
        "warning": resolution_warning,
        "auto_fix": "enable_restore_ultra" if resolution_mismatch else None,
    }

    # Check 5: models and signing. The render would refuse or fail on these.
    from roop import engine_inventory
    chosen = dict(vars(roop_globals.CFG)) if getattr(roop_globals, "CFG", None) is not None else {}
    chosen.update({k: p[k] for k in ("swap_model", "selected_enhancer") if p.get(k)})
    blocked_models = engine_inventory.blocked_choices(chosen)
    signing = _routes_output.publication_blocker()

    warnings = []
    auto_fixes = []
    if signing:
        warnings.append({"check": "signing", "message": f"A finished render could not be saved: {signing}."})
    for m in blocked_models:
        warnings.append({"check": "model", "message": f"{m['name']} cannot run on this PC ({m['reason']}). Choose another model."})
    if disk_check["warning"]:
        warnings.append({"check": "disk", "message": disk_check["warning"]})
    if encoder_check["warning"]:
        warnings.append({"check": "encoder", "message": encoder_check["warning"]})
        auto_fixes.append({"action": "switch_nvenc", "label": "Switch to NVENC", "codec": "h264_nvenc"})
    if trt_check["warning"]:
        warnings.append({"check": "trt", "message": trt_check["warning"]})
    if enhancer_dropped:
        warnings.append({"check": "enhancer", "message": enhancer_dropped})
    if resolution_check["warning"]:
        warnings.append({"check": "resolution", "message": resolution_check["warning"]})
        auto_fixes.append({"action": "enable_restore_ultra", "label": "Enable Restore Ultra", "enhancer": "Restore Ultra"})

    status = "ready" if not warnings else "warning"
    return {
        "status": status,
        "checks": {
            "disk": disk_check,
            "encoder": encoder_check,
            "trt": trt_check,
            "resolution": resolution_check,
            "models": {"ok": not blocked_models, "blocked": blocked_models},
            "signing": {"ok": not signing, "warning": signing or None},
        },
        "warnings": warnings,
        "auto_fixes": auto_fixes,
    }


# ── Extras: frame post-processors (AI upscale / colorize / stylize filters) ──
# These reuse the roop frame processors that the swap pipeline never wired in.
_FRAME_FILTERS = ["stylize", "detailenhance", "pencil", "cartoon", "C64"]
_FRAME_UPSCALERS = ["esrganx2", "esrganx4", "esrgan_anime_x4", "ultrasharp_x4", "lsdirx4",
                    "clear_reality_x4", "span_x4", "compact_x4", "nomos8k_x4"]
_FRAME_COLORIZERS = ["deoldify_artistic", "deoldify_stable"]














# ── Live camera (webcam → live swap → optional virtual camera) ───────────────
# Thin wrapper over roop/virtualcam.py (previously only reachable from the
# legacy Gradio UI). The capture/swap loop runs in its own thread and publishes
# each frame to ui_globals.ui_camera_frame; /api/livecam/frame serves that as a
# JPEG for the React panel's ~5fps preview. With stream_obs the swapped feed is
# also pushed to a system virtual camera (OBS etc.) via pyvirtualcam.





















# ── route modules ───────────────────────────────────────────────────────────
# Cohesive groups of endpoints split out of this file. Inclusion order is not
# significant: every /api route is a literal path with no path parameters, so
# none can shadow another.
import source_gallery as _source_gallery
import routes_faceset as _routes_faceset
import routes_facemgr as _routes_facemgr
import routes_output as _routes_output
import routes_angle_scan as _routes_angle_scan
app.include_router(_routes_angle_scan.router)
app.include_router(_routes_faceset.router)
app.include_router(_routes_facemgr.router)
import routes_identity_lab as _routes_identity_lab
app.include_router(_routes_identity_lab.router)
app.include_router(_routes_output.router)
_source_gallery.API_TEMP = API_TEMP
_routes_faceset.API_TEMP = API_TEMP
_routes_facemgr.API_TEMP = API_TEMP
_routes_facemgr._FACEMGR_DETECTORS = _FACEMGR_DETECTORS
_routes_output.API_TEMP = API_TEMP
_routes_output._last_output = _last_output
import api_media as _api_media
import routes_grade as _routes_grade
app.include_router(_routes_grade.router)
import routes_dfm as _routes_dfm
app.include_router(_routes_dfm.router)
import routes_diagnostics as _routes_diagnostics
import routes_livecam as _routes_livecam
import routes_quality as _routes_quality
import routes_extras as _routes_extras
import routes_queue as _routes_queue
import routes_projects as _routes_projects
import routes_review as _routes_review
import routes_export as _routes_export
import routes_storage as _routes_storage
import routes_benchmark as _routes_benchmark
import routes_trt_cache as _routes_trt_cache
import routes_recognition as _routes_recognition
import routes_autotune as _routes_autotune
import routes_telemetry as _routes_telemetry
import routes_pipeline_status as _routes_pipeline_status
import routes_desktop_bridge as _routes_desktop_bridge
import routes_engine3d_preview as _routes_engine3d_preview
import routes_frames as _routes_frames
import routes_models as _routes_models
import routes_model_catalog as _routes_model_catalog
import routes_trajectory as _routes_trajectory
import routes_identity as _routes_identity
import roop.api.enhancer_routes as _enhancer_routes
app.include_router(_routes_diagnostics.router)
app.include_router(_routes_trajectory.router)
app.include_router(_routes_livecam.router)
app.include_router(_routes_quality.router)
app.include_router(_routes_extras.router)
app.include_router(_routes_queue.router)
app.include_router(_routes_projects.router)
app.include_router(_routes_review.router)
app.include_router(_routes_export.router)
app.include_router(_routes_storage.router)
app.include_router(_routes_benchmark.router)
app.include_router(_routes_trt_cache.router)
app.include_router(_routes_recognition.router)
app.include_router(_routes_identity.router)
app.include_router(_routes_autotune.router)
app.include_router(_routes_telemetry.router)
app.include_router(_routes_pipeline_status.router)
app.include_router(_routes_frames.router)
app.include_router(_routes_desktop_bridge.router)
app.include_router(_routes_engine3d_preview.router)
app.include_router(_routes_models.router)
app.include_router(_routes_model_catalog.router)
app.include_router(_enhancer_routes.router)


# ── /ws/angle-scan hooks (routes_angle_scan.py) ──────────────────────────────
def _angle_scan_resolve(payload):
    """The target clip and person an angle scan runs on, and the person's
    captured angle bank as the reference. Same activation and person lookup as
    /api/target/auto_angles. ValueError carries the message the UI shows."""
    payload = payload if isinstance(payload, dict) else {}
    idx, media_id, error = _activate_target_from_payload(
        payload, index=payload.get("index", state.selected_target_index))
    if error is not None:
        try:
            message = json.loads(error.body).get("message")
        except Exception as exc:  # noqa: BLE001 - only the message is wanted
            _swallowed("api.py:_angle_scan_resolve", exc, "generic message used")
            message = None
        raise ValueError(message or "target media is not available")
    if idx < 0 or idx >= len(list_files_process):
        raise ValueError("no target selected")
    target_path = list_files_process[idx].filename
    if util.is_image(target_path) and not target_path.lower().endswith("gif"):
        raise ValueError("angle capture needs a video target")
    person_id = _target_person_id_for_payload(payload)
    if person_id is None:
        raise ValueError("select a target person first")
    bank = []
    for i in _target_face_indices_for_person(person_id):
        emb = getattr(roop_globals.TARGET_FACES[i], "embedding", None)
        if emb is not None:
            bank.append(np.asarray(emb, dtype=np.float32).reshape(-1))
    if not bank:
        raise ValueError("capture this person once first - the scan matches against their captured face")
    return {"media_path": target_path, "media_id": media_id, "person_id": person_id,
            "references": np.stack(bank)}


def _angle_scan_busy():
    return bool(_progress.get("processing"))


def _angle_scan_apply(person_id, media_id, media_path, picks):
    """Append the portfolio's frames to the person's angle bank, exactly as
    auto_angles banks a harvested angle (same five parallel lists, then the
    context save). Each pick is re-detected at its frame so the banked Face is
    a full detector+recogniser Face; a pick whose face is not found again
    (IoU < 0.3) or that is a near-duplicate of a banked angle is skipped."""
    from roop.face_util import get_all_faces, _attach_source_crops, clamp_cut_values
    added, skipped = [], []
    with _target_context_lock:
        active = getattr(state, "active_target_media_id", None)
        if media_id is not None and active is not None and active != media_id:
            raise ValueError("the active target changed since the scan; scan again")
        person_indices = _target_face_indices_for_person(person_id)
        if not person_indices:
            raise ValueError("that person no longer exists")
        raw_group = roop_globals.TARGET_FACE_GROUP[person_indices[0]]

        def _unit(v):
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-9 else None

        bank = [u for u in (_unit(getattr(roop_globals.TARGET_FACES[i], "embedding", None))
                            for i in person_indices
                            if getattr(roop_globals.TARGET_FACES[i], "embedding", None) is not None)
                if u is not None]
        for pick in picks:
            img = get_video_frame(media_path, int(pick["frame_idx"]) + 1)
            if img is None:
                skipped.append({"bin": pick["bin"], "reason": "unreadable frame"})
                continue
            want = [float(v) for v in pick["bbox"]]
            best, best_iou = None, 0.0
            for f in get_all_faces(img) or []:
                box = [float(v) for v in f.bbox]
                ix = max(0.0, min(want[2], box[2]) - max(want[0], box[0]))
                iy = max(0.0, min(want[3], box[3]) - max(want[1], box[1]))
                inter = ix * iy
                union = ((want[2] - want[0]) * (want[3] - want[1])
                         + (box[2] - box[0]) * (box[3] - box[1]) - inter)
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best, best_iou = f, iou
            if best is None or best_iou < 0.3:
                skipped.append({"bin": pick["bin"], "reason": "face not found again at that frame"})
                continue
            e = _unit(getattr(best, "embedding", None)) if getattr(best, "embedding", None) is not None else None
            if e is None:
                skipped.append({"bin": pick["bin"], "reason": "no embedding"})
                continue
            if bank and max(float(b @ e) for b in bank if b.shape == e.shape) > 0.97:
                skipped.append({"bin": pick["bin"], "reason": "already in the angle bank"})
                continue
            (sx, sy, ex, ey) = best["bbox"].astype("int")
            sx, ex, sy, ey = clamp_cut_values(sx, ex, sy, ey, img)
            crop = img[sy:ey, sx:ex]
            if crop.size < 1:
                skipped.append({"bin": pick["bin"], "reason": "empty crop"})
                continue
            _attach_source_crops(best, img)
            roop_globals.TARGET_FACES.append(best)
            roop_globals.TARGET_FACE_GROUP.append(raw_group)
            roop_globals.TARGET_FACE_PERSON_IDS.append(person_id)
            roop_globals.TARGET_REFERENCE_FACE_IDS.append(new_target_reference_face_id())
            ui_globals.ui_target_thumbs.append(util.convert_to_gradio(crop))
            bank.append(e)
            added.append({"bin": pick["bin"], "frame_idx": int(pick["frame_idx"]),
                          "index": len(roop_globals.TARGET_FACES) - 1})
        if added:
            print(f"[AngleScan] +{len(added)} angle(s) for {person_id}: "
                  + ", ".join(a["bin"] for a in added)
                  + (f"; skipped {len(skipped)}" if skipped else ""), flush=True)
        _save_active_target_context_locked()
        return _target_faces_payload({"added": len(added), "added_bins": added, "skipped": skipped})


_routes_angle_scan.resolve_target = _angle_scan_resolve
_routes_angle_scan.is_busy = _angle_scan_busy
_routes_angle_scan.apply_to_person = _angle_scan_apply
_routes_angle_scan.get_source_faceset = lambda index: roop_globals.INPUT_FACESETS[index]


def _ws_frame_source(index: int, frame: int, width: int, quality: int):
    """One target frame for a /ws/frames PLAY stream: (jpeg, w, h) or None.

    The same decode and encode /api/target/preview_seq does per frame --
    get_video_frame (capture lock + frame cache) then _encode_frame -- so a
    socket stream and an HTTP chunk cost the server exactly the same.
    ValueError for a target that is not a clip, which ends the stream with the
    error flag instead of looping on a still."""
    if index < 0 or index >= len(list_files_process):
        raise ValueError("no target")
    filename = list_files_process[index].filename
    if not (util.is_video(filename) or filename.lower().endswith("gif")
            or util.is_animated_webp(filename)):
        raise ValueError("not a video")
    frame_img = get_video_frame(filename, frame)
    if frame_img is None:
        return None
    data, _media = _encode_frame(frame_img, width, "jpg", quality)
    if data is None:
        return None
    h, w = frame_img.shape[:2]
    if width and width > 0 and w > width:
        h, w = max(1, round(h * width / w)), width
    return data, int(w), int(h)


_routes_frames.frame_source = _ws_frame_source


# Backwards-compatible Python imports for callers that used these handlers
# directly. Route ownership stays in routes_output.router, so these aliases do
# not register duplicate FastAPI paths.
list_output = _routes_output.list_output
delete_output = _routes_output.delete_output
reveal_output = _routes_output.reveal_output
_open_shared = _routes_output._open_shared
get_file = _routes_output.get_file

# Shared objects the route modules read. All are mutated in place and never
# rebound here, so these bind one object rather than copying a value.
_api_media.API_TEMP = API_TEMP
_routes_diagnostics._progress = _progress
_routes_benchmark.bind_progress(_progress)
_routes_trt_cache.bind_progress(_progress)
_routes_recognition.bind_progress(_progress)
_routes_autotune.bind(_progress, _run_swap)
_routes_desktop_bridge.bind(source_add)
_routes_diagnostics.list_files_process = list_files_process
_routes_livecam._progress = _progress
_routes_quality._last_output = _last_output
_routes_extras._FRAME_COLORIZERS = _FRAME_COLORIZERS
_routes_extras._FRAME_FILTERS = _FRAME_FILTERS
_routes_extras._FRAME_UPSCALERS = _FRAME_UPSCALERS
# The queue runner drives the same single-run entry point the /api/swap handler
# does, so a queued job and a hand-started one are the identical code path.
# _run_swap and stop_swap are functions defined in this module (never rebound),
# so binding them here is a stable reference, not a copied value.
_routes_queue._progress = _progress
_routes_queue.list_files_process = list_files_process
_routes_queue._run_swap = _run_swap
_routes_queue._stop_current = stop_swap
_routes_queue._snapshot_outputs = _snapshot_output_mtimes
_routes_queue._outputs_since = _outputs_since
_routes_queue._create_project = _create_processing_project
_routes_queue._validate_project = _validate_processing_project
_routes_queue._set_project_state = _set_processing_project_state
_routes_queue._project_source_list = list_files_process
_routes_queue._activate_target = _activate_target_media
_routes_queue._ensure_target_media_id = _ensure_target_media_id
_routes_queue._benchmark_running = lambda: bool(_benchmark_state["running"])
_routes_queue._selection_invalidation = _selection_invalidation_for_active_context
_routes_queue._source_digests = source_digests
_routes_queue._restore_original = _routes_review.restore_original
_routes_queue._finish_repair = _routes_review.finish_repair
_routes_review.list_files_process = list_files_process
_routes_review._ensure_target_media_id = _ensure_target_media_id
_routes_review._sign = _commit_output_provenance
_routes_review._note_output = _record_last_output
_routes_queue.load()

# Helpers that left with their route groups but are still called by code that
# stayed here. Imported at the bottom rather than the top because these modules
# import back from this one; by the time any of these is *called* (all uses are
# inside request handlers or the run path) every module is fully initialised.
#
#   _make_frame_processor    -> the post_swap wiring just below
#   _gpu_name                -> _run_swap(), recording GPU in the run history
#   _faceset_library_dir     -> get_file(), resolving a served path
#   _frontal_crop_from_images -> source_refresh_thumbs()
from routes_extras import _make_frame_processor  # noqa: E402
from routes_diagnostics import _gpu_name  # noqa: E402
from routes_faceset import (  # noqa: E402
    _faceset_library_dir,
    _frontal_crop_from_images,
)

# ── post_swap shared-state wiring ────────────────────────────────────────────
# post_swap.py holds the upscale/interpolation machinery that used to live here.
# Two names it uses are owned by this module: the progress dict it writes into,
# and the frame-processor factory defined below its old position. Bind the SAME
# objects — never copies, since _progress is mutated in place and both modules
# must observe one dict — now that the whole module exists.
_post_swap._progress = _progress
_post_swap._make_frame_processor = _make_frame_processor

# ── WebSocket telemetry wiring ───────────────────────────────────────────────
# routes_telemetry pushes live run state to attached clients instead of having
# them poll /api/progress once a second (measured: 17.4 KB per poll mid-render
# against a 108-byte telemetry frame -- see app/tests/probe_progress_cost.py).
#
# The snapshot below is deliberately NOT get_progress(). That endpoint is not a
# pure read: it syncs pause state, appends to the rolling log, announces
# finalized parts and advances _run_stats. Sampling it 4x a second would run
# those side effects 4x a second and multiply log churn. This reads the same
# state and derives only the numbers that change, with no side effects at all,
# so /api/progress remains the single writer and the single source of truth.
def _telemetry_snapshot():
    """Side-effect-free view of the live run, for the telemetry sampler."""
    desc = _progress.get('desc', '') or ''
    done = total = 0
    m = _FRAME_RE.search(desc)
    if m:
        try:
            done = int(m.group(1).replace(',', ''))
            total = int(m.group(2).replace(',', ''))
        except ValueError:
            done = total = 0
    # Fall back to the run accumulator between stages, where the status line
    # carries no counter (encode/mux) and the frame numbers would otherwise
    # drop to zero mid-render.
    if not total:
        done = int(_run_stats.get('frames_done') or 0)
        total = int(_run_stats.get('frames_total') or 0)
    started = float(_run_stats.get('start') or 0.0)
    elapsed = (time.time() - started) if started else 0.0
    # Average fps over the run. The per-frame instantaneous rate lives in the
    # status line; this is the number the UI actually displays.
    fps = (done / elapsed) if (done and elapsed > 0) else 0.0
    try:
        eta = _procmgr_runtime.eta_seconds()
    except Exception as _degrade_error:
        _swallowed('api.py:_telemetry_snapshot', _degrade_error,
                   'telemetry frame sent without an ETA')
        eta = None
    processing = bool(_progress.get('processing'))
    # The CURRENT rate, beside the run average above. Idle clears the window
    # and reports None, so an idle backend's frames stay identical and the
    # change-only sampler keeps sending nothing.
    if processing and not _progress.get('paused'):
        fps_now = _telemetry_rate.add(time.time(), done)
    else:
        _telemetry_rate.reset()
        fps_now = None
    # Prefer the progress bar's own rates: the current STAGE's average and the
    # terminal's 30 s window. The job-wide average above charges the pre-pass
    # and model loads to the render's frame counter (~10 fps shown vs a real 17).
    try:
        _bar_rates = _procmgr_runtime.rate_snapshot() if processing else None
    except Exception as _degrade_error:
        _swallowed('api.py:_telemetry_snapshot', _degrade_error,
                   'telemetry frame sent with the job-wide rate')
        _bar_rates = None
    if _bar_rates:
        _now_r, _avg_r = _bar_rates
        if _avg_r:
            fps = _avg_r
        if _now_r and not _progress.get('paused'):
            fps_now = _now_r
    # Stage 3's headline counter and rates are RETIRED frames (accepted by the output writer), not the bar's
    # processed frames: the parallel-stabilization path ticks the bar when a frame lands in its result dict, up to a
    # chunk before it is written. Until the writer has accepted one frame (or on a path that never reports writes)
    # the bar's numbers stay, and `fps_basis` says so.
    fps_basis = 'processed'
    if processing and desc.startswith('Processing frame'):
        _retired = _stage_telemetry.retired_view()
        if _retired is not None and _retired['avg_fps']:
            done, fps, fps_basis = _retired['frames'], _retired['avg_fps'], 'retired'
            if not _progress.get('paused'):
                fps_now = _retired['now_fps']
    # The three-stage view (roop/stage_telemetry.py). Stage 3's counter is the one above, folded in
    # here so the frame loop never writes it; constant while idle, so the change-only sampler stays quiet.
    # Only the swap pass's own line ("Processing frame n / total ...") counts as Stage 3: the stage
    # before it writes other text, and the fallback counters above are the previous stage's.
    if processing and desc.startswith('Processing frame'):
        _stage_telemetry.set_main_progress(done, total, eta)
    _dashboard_frame = _terminal_dashboard.telemetry_frame()
    return {
        'processing': processing,
        'paused': bool(_progress.get('paused')),
        'progress': round(float(_progress.get('progress') or 0.0), 4),
        'desc': desc,
        'error': _progress.get('error', '') or '',
        'current_frame': done,
        'total_frames': total,
        'fps': round(fps, 1),
        # What `fps`, `fps_now` and `current_frame` count: 'retired' (frames the output writer accepted) while
        # Stage 3 reports writes, else 'processed' (the progress bar's finished-frame tick).
        'fps_basis': fps_basis,
        # Recent frames/s and its reciprocal, the wall-clock time one frame is
        # currently taking end to end (all workers together, so NOT a model's
        # inference latency -- ROOP_PROFILE measures that). None until two
        # samples exist or while the counter is not moving.
        'fps_now': round(fps_now, 2) if fps_now else None,
        'frame_ms': round(1000.0 / fps_now, 1) if fps_now else None,
        'eta_s': eta,
        'started_at': started,
        'live_seq': live_preview.seq(),
        **_stage_telemetry.snapshot(),
        # The terminal dashboard's snapshot (roop/terminal_dashboard.py): the four-stage view, the per-frame latency
        # split, the bottleneck and the optimizer hit rates, exactly as the console printed them. Idle it is the constant
        # {"schema": 1, "active": False}, so the change-only sampler stays quiet; the profile is on the REST route.
        'dashboard': _dashboard_frame,
        **_mouth_custody_flat(_dashboard_frame, processing),
        **_video_io_flat(),
        # "Compiling TensorRT Engine..." / canary state (roop/pipeline_status.py), flat and non-ticking
        # so the change-only sampler stays quiet between stages. Present while idle too (engine_state
        # IDLE): a client that missed the closing frame is corrected by the next one.
        **_pipeline_status.telemetry_fields(),
    }


def _mouth_custody_flat(dashboard: dict, processing: bool) -> dict:
    """Stage 17: the Viseme Mouth Custody fields of the telemetry frame. Flat and constant while idle (the change-only
    sampler stays quiet); ``lipsync_ms`` is the Lip-Sync column of the dashboard's latency split, so the terminal block,
    the React console mirror and this key are one number. None until the lip-sync section has been timed."""
    ms = ((dashboard or {}).get('telemetry') or {}).get('latency_ms', {}).get('lipsync') if processing else None
    return {
        'lipsync_ms': round(float(ms), 2) if isinstance(ms, (int, float)) else None,
        'mouth_mode': str(getattr(roop_globals, 'mouth_custody_mode', 'off') or 'off') if processing else '',
        'mouth_fallback': str(getattr(roop_globals, 'mouth_custody_fallback', '') or '') if processing else '',
        'audio_offset_ms': float(getattr(roop_globals, 'audio_offset_ms', 0.0) or 0.0) if processing else 0.0,
    }


def _video_io_flat() -> dict:
    """io_decode / io_encode / io_pcie_saved_mb / io_queue_sat / io_fallbacks / io_fallback for the telemetry frame.
    Constant (empty) until a job registers a backend, so the change-only sampler stays quiet while idle."""
    mod = sys.modules.get('roop.video_io_hw')
    if mod is None:
        return {'io_decode': '', 'io_encode': '', 'io_pcie_saved_mb': 0, 'io_queue_sat': None,
                'io_fallbacks': 0, 'io_fallback': ''}
    return mod.telemetry.flat()


def _video_io_reset() -> None:
    mod = sys.modules.get('roop.video_io_hw')
    if mod is not None:
        mod.telemetry.reset()


_telemetry_rate = _routes_telemetry.RateWindow(30.0)


_routes_telemetry.progress_snapshot = _telemetry_snapshot
_routes_telemetry.snapshot_stamp = lambda: {"snapshot_seq": _next_snapshot_seq(), "snapshot_epoch": _SNAPSHOT_EPOCH}


@contextlib.asynccontextmanager
async def _telemetry_lifespan(_app):
    """Start/stop the telemetry sampler with the server.

    The event loop has to be captured from INSIDE it. The swap pipeline is a
    plain threading.Thread with no loop of its own, so a worker thread can only
    reach a connected client via run_coroutine_threadsafe against this loop
    (verified end to end in app/tests/probe_ws_feasibility.py).

    lifespan rather than @app.on_event: on_event is deprecated in this FastAPI
    version and warns on import.
    """
    _routes_telemetry.hub.bind_loop(asyncio.get_running_loop())
    _routes_telemetry.hub.start_sampler(_telemetry_snapshot)
    try:
        yield
    finally:
        await _routes_telemetry.hub.stop_sampler()


# The app was constructed far above, so `lifespan=` could not be passed to the
# constructor; assigning the context here is exactly what that argument sets.
app.router.lifespan_context = _telemetry_lifespan


# ---------------------------------------------------------------------------
# Serve the built React UI from THIS server.
#
# The launcher used to run `vite preview` as a second process and point the
# webview at it, with a Vite proxy forwarding /api and /ws back here. That works
# on the machine the UI was built on and is fragile everywhere else, because it
# puts a Node toolchain on the RUNTIME path of a Python app:
#
#   * `vite preview` refuses to start at all when `react-ui/dist` is missing
#     ("The directory "dist" does not exist. Did you build your project?").
#     dist/ is gitignored, so on a fresh clone it exists only if `npm run build`
#     succeeded moments earlier -- and if that build fails for ANY reason the
#     preview server dies with it, the launcher's URL matcher never fires, and
#     the user is left looking at a Vite error with no UI.
#   * Vite 8 requires Node ^20.19 || >=22.12, and rolldown/oxlint ship
#     per-platform native binaries resolved at install time. A device with an
#     older or differently-architected Node gets a build failure, not a
#     degraded UI.
#   * Two servers means two ports plus a proxy hop for every request and for
#     the telemetry WebSocket upgrade.
#
# None of that buys anything at runtime: the output of `vite build` is plain
# static files. Serving them here takes Node off the runtime path entirely, so
# the UI opens on any machine that can run the backend at all. Same-origin also
# means /api and /ws/telemetry need no proxy -- window.location.origin (see
# react-ui/src/api.js) already points at this server.
#
# NOTE ON ORDERING. The obvious implementation, `app.mount("/", StaticFiles())`,
# is a trap: a mount at "/" matches every path, so it permanently shadows any
# route registered after it. That is a landmine for anything that adds a route
# later -- a test driver, a plugin, a future module imported below this line --
# and it fails as a silent 404 on an endpoint that plainly exists in the source.
#
# So the SPA is attached in a way that does not depend on registration order:
#   * /assets is a real subpath mount. Nothing else serves from there, so it
#     cannot shadow an API route no matter when it is registered.
#   * Everything else is served from the 404 handler, which by definition only
#     runs once the router has already failed to match a real route. A route
#     registered after this block still wins.
_UI_DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "react-ui", "dist")


# React UI 2.0 is the default and also has an explicit /v2/ URL.
# It is built with Vite `base: '/v2/'`, so every asset URL it emits starts with /v2/ and is served
# from the 404 handler below exactly like 1.0's - nothing is mounted, nothing can shadow a route.
_UI2_PREFIX = "/v2"
_UI2_DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "react-ui-v2", "dist")
_UI2_INDEX = os.path.join(_UI2_DIST, "index.html")

# React UI 3.0: optional, additive, at /v3/ (Vite `base: '/v3/'`). It only takes over "/" when
# ROOP_UI_DEFAULT=v3 is set and it is built; 2.0 stays the default.
_UI3_PREFIX = "/v3"
_UI3_DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "react-ui-v3", "dist")
_UI3_INDEX = os.path.join(_UI3_DIST, "index.html")


def ui_dist_ready():
    """Whether a usable production build of the React UI is on disk."""
    return os.path.isfile(os.path.join(_UI_DIST, "index.html"))


def ui2_dist_ready():
    """Whether React UI 2.0 has a production build on disk."""
    return os.path.isfile(_UI2_INDEX)


def ui3_dist_ready():
    """Whether React UI 3.0 has a production build on disk."""
    return os.path.isfile(_UI3_INDEX)


def _ui3_is_default():
    return os.environ.get("ROOP_UI_DEFAULT", "").strip().lower() == "v3" and ui3_dist_ready()


@app.get("/api/ui/status")
def ui_status():
    """Lets the launcher and support tooling tell 'not built' from 'not running'."""
    return {"dist": _UI_DIST, "built": ui_dist_ready(),
            "default": "v3" if _ui3_is_default() else "v2" if ui2_dist_ready() else "v1",
            "v2": {"dist": _UI2_DIST, "built": ui2_dist_ready(), "path": _UI2_PREFIX + "/"},
            "v3": {"dist": _UI3_DIST, "built": ui3_dist_ready(), "path": _UI3_PREFIX + "/"}}


import mimetypes as _mimetypes
from fastapi.responses import FileResponse as _FileResponse, HTMLResponse as _HTMLResponse
from fastapi.staticfiles import StaticFiles as _StaticFiles
from starlette.exceptions import HTTPException as _StarletteHTTPException

# Ensure critical web asset MIME types are explicitly registered regardless of Windows registry state
_mimetypes.add_type("application/javascript", ".js")
_mimetypes.add_type("text/css", ".css")
_mimetypes.add_type("image/svg+xml", ".svg")
_mimetypes.add_type("font/woff2", ".woff2")
_mimetypes.add_type("font/woff", ".woff")

_STATIC_EXTENSIONS = (
    ".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg",
    ".ico", ".woff", ".woff2", ".ttf", ".eot", ".map", ".json", ".webp"
)

# Hashed build output. Safe to mount: it is a dedicated subpath.
_UI_ASSETS = os.path.join(_UI_DIST, "assets")
if os.path.isdir(_UI_ASSETS):
    app.mount("/assets", _StaticFiles(directory=_UI_ASSETS), name="ui_assets")

_UI_INDEX = os.path.join(_UI_DIST, "index.html")

def _dist_file(dist, request_path):
    """Resolve a URL path to a file inside `dist`, or None.

    Rejects anything that escapes dist/ (`..`, absolute paths, symlinked
    parents) by resolving both sides and comparing prefixes, so this cannot
    be used to read arbitrary files off the machine.
    """
    candidate = os.path.normpath(os.path.join(dist, request_path.lstrip("/")))
    root = os.path.realpath(dist)
    resolved = os.path.realpath(candidate)
    if resolved != root and not resolved.startswith(root + os.sep):
        return None
    return resolved if os.path.isfile(resolved) else None


def _ui_file(request_path):
    """Resolve a URL path to a file inside 1.0's dist/, or None (see _dist_file)."""
    return _dist_file(_UI_DIST, request_path)

def _serve_index(index=None):
    """index.html of one of the two UIs."""
    index = index or _UI_INDEX
    # `no-cache` = revalidate on every load (the ETag answers 304 when nothing changed). Without it a
    # browser kept index.html by heuristic freshness after an Update rebuilt the UI and showed the
    # previous version until a hard refresh (2026-12-12). The hashed /assets files keep their default
    # caching: a rebuild gives them new names.
    nocache = {"Cache-Control": "no-cache"}
    return _FileResponse(index, headers=nocache)


def _serve_ui2(request, path):
    """React UI 2.0 under /v2/: a real file in react-ui-v2/dist, else (for an in-app path) its
    index.html behind the same share-mode gate as 1.0. A missing asset is a 404, never HTML."""
    if not ui2_dist_ready():
        return _HTMLResponse(
            status_code=503,
            content=("<!DOCTYPE html><html><head><title>React UI 2.0 Not Built</title></head>"
                     "<body style='font-family:sans-serif;background:#000;color:#eee;padding:40px'>"
                     "<h1>React UI 2.0 build missing</h1><p>Expected <code>react-ui-v2/dist/index.html</code>."
                     " Build it with <code>cd react-ui-v2 &amp;&amp; npm run build</code>, or restart through"
                     " Pinokio. React UI 1.0 is unaffected at <a style='color:#f84fcc' href='/'>/</a>.</p>"
                     "</body></html>"))
    return _serve_under_prefix(request, path, _UI2_PREFIX, _UI2_DIST)


def _serve_ui3(request, path):
    """React UI 3.0 under /v3/, by the same rules as 2.0."""
    if not ui3_dist_ready():
        return _HTMLResponse(
            status_code=503,
            content=("<!DOCTYPE html><html><head><title>React UI 3.0 Not Built</title></head>"
                     "<body style='font-family:sans-serif;background:#0e0e0f;color:#ecece8;padding:40px'>"
                     "<h1>React UI 3.0 is not built</h1><p>Build it with <code>cd react-ui-v3 &amp;&amp; npm ci"
                     " &amp;&amp; npm run build</code>, then reload. React UI 2.0 is at"
                     " <a style='color:#e8c33c' href='/v2/'>/v2/</a>.</p></body></html>"))
    return _serve_under_prefix(request, path, _UI3_PREFIX, _UI3_DIST)


def _serve_under_prefix(request, path, prefix, dist):
    """A real file in `dist`, else (for an in-app path) its index.html. A missing asset is a 404, never HTML."""
    from fastapi.responses import RedirectResponse as _RedirectResponse
    if path == prefix:
        query = f"?{request.url.query}" if request.url.query else ""
        return _RedirectResponse(url=prefix + "/" + query, status_code=307)
    rel = path[len(prefix) + 1:]
    found = _dist_file(dist, rel) if rel else None
    index = os.path.join(dist, "index.html")
    if found is not None and found != os.path.realpath(index):
        return _FileResponse(found)
    _, ext = os.path.splitext(rel)
    if found is None and (rel.startswith("assets/") or ext.lower() in _STATIC_EXTENSIONS):
        return JSONResponse(status_code=404, content={"detail": "Asset not found"})
    return _serve_index(index)



# ── Stage 22: NLE Timeline Interchange & Provenance ──────────────────────────

@app.post("/api/timeline/catalog")
async def timeline_catalog(request: Request):
    from roop import nle_interchange
    data = await request.json() if request.headers.get("content-type") == "application/json" else {}
    video_path = str(data.get("video_path") or "")
    fps = float(data.get("fps") or 30.0)
    min_run_length = int(data.get("min_run_length") or 1)
    drop_frame = bool(data.get("drop_frame", False))

    ranges = nle_interchange.catalog_active_face_timecodes(
        video_path,
        fps=fps,
        drop_frame=drop_frame,
        min_run_length=min_run_length,
    )
    return {"status": "ok", "ranges": ranges, "total_ranges": len(ranges)}


@app.post("/api/timeline/export_edl")
async def timeline_export_edl(request: Request):
    from roop import nle_interchange
    data = await request.json() if request.headers.get("content-type") == "application/json" else {}
    doc = data.get("document") or data
    fps = float(data.get("fps") or doc.get("fps") or 30.0)
    drop_frame = bool(data.get("drop_frame", False))

    edl_str = nle_interchange.export_cmx3600_edl(doc, fps=fps, drop_frame=drop_frame)
    title = str(doc.get("name") or "timeline").replace(" ", "_")
    return {"status": "ok", "edl": edl_str, "filename": f"{title}.edl"}


@app.post("/api/timeline/export_otio")
async def timeline_export_otio(request: Request):
    from roop import nle_interchange
    data = await request.json() if request.headers.get("content-type") == "application/json" else {}
    doc = data.get("document") or data
    fps = float(data.get("fps") or doc.get("fps") or 30.0)

    otio_str = nle_interchange.export_otio_json(doc, fps=fps)
    title = str(doc.get("name") or "timeline").replace(" ", "_")
    return {"status": "ok", "otio": otio_str, "filename": f"{title}.otio"}


@app.post("/api/timeline/import_edl")
async def timeline_import_edl(request: Request):
    from roop import nle_interchange
    data = await request.json() if request.headers.get("content-type") == "application/json" else {}
    edl_text = str(data.get("edl_text") or "")
    fps = float(data.get("fps") or 30.0)
    drop_frame = bool(data.get("drop_frame", False))

    cuts = nle_interchange.parse_cmx3600_edl(edl_text, fps=fps, drop_frame=drop_frame)
    return {"status": "ok", "cuts": cuts, "count": len(cuts)}


@app.post("/api/timeline/import_otio")
async def timeline_import_otio(request: Request):
    from roop import nle_interchange
    data = await request.json() if request.headers.get("content-type") == "application/json" else {}
    otio_data = data.get("otio_json") or data.get("otio") or {}
    fps = float(data.get("fps") or 30.0)

    try:
        cuts = nle_interchange.parse_otio_json(otio_data, fps=fps)
    except (AttributeError, TypeError, ValueError):
        return JSONResponse(status_code=400, content={"message": "this file is not a valid OTIO cut list"})
    return {"status": "ok", "cuts": cuts, "count": len(cuts)}


@app.post("/api/provenance/verify")
async def provenance_verify(request: Request):
    data = await request.json() if request.headers.get("content-type") == "application/json" else {}
    file_path = str(data.get("file_path") or "")

    # A request must not turn this local endpoint into a file-reading oracle.
    # Provenance checks are limited to app-generated outputs; uploads, facesets
    # and arbitrary local paths are not verification targets here.
    output_root = getattr(roop_globals, "output_path", None)
    confined_path = (
        _safe_paths.confine_file(file_path, roots=[output_root])
        if output_root and os.path.isdir(output_root) else None
    )
    if not confined_path:
        return JSONResponse(status_code=403, content={
            "status": "error",
            "verified": False,
            "manifest": None,
            "reason": "provenance verification is limited to the configured output folder",
        })

    result = _routes_output.verify_output_provenance(confined_path)
    status = result.get("status", "INVALID_SIGNATURE")
    content_verified = status in {"VERIFIED_TRUSTED_KEY_AND_CONTENT", "VERIFIED_UNTRUSTED_KEY_CONTENT"}
    return {
        "status": status,
        "verified": status == "VERIFIED_TRUSTED_KEY_AND_CONTENT",
        "content_verified": content_verified,
        "trusted": status == "VERIFIED_TRUSTED_KEY_AND_CONTENT",
        "manifest": result.get("manifest"),
        "reason": result.get("reason", ""),
        "origin_claim": result.get("origin_claim", ""),
        "media": _routes_output.media_facts(confined_path),
    }


@app.get("/api/provenance/receipt")
def provenance_receipt():
    from roop import provenance
    blocker = _routes_output.publication_blocker()
    if blocker:
        return {"status": "unavailable", "reason": blocker}
    from roop import provenance_v2
    return {
        "status": "ok",
        "schema": provenance_v2.RECEIPT_SCHEMA,
        "algorithm": provenance_v2.ALG,
        "legacy_schema": provenance.PROVENANCE_SCHEMA,
        "disclosure": provenance.get_provenance_disclosure(),
        "enabled": provenance.is_provenance_enabled(),
        "watermark_enabled": provenance.is_watermark_enabled(),
    }


@app.exception_handler(404)
async def _spa_fallback(request, exc):
    """Serve the SPA for anything the API did not claim.

    Runs only after the router has failed to match, so it never shadows a
    real endpoint. Three outcomes:

      * a real file in dist/ (favicon.svg, icons.svg, ...) -> that file
      * any other in-app path -> index.html, so a deep link or a reload on
        a client-side route boots the app and lets it route the URL itself.
        Plain 404 there shows the user a blank page.
      * /api, /ws, /assets or missing static asset files -> 404. Handing those
        index.html would turn missing endpoints/chunks into 200 HTML, which
        reaches the browser as SyntaxError / JSON parse errors.
    """
    path = request.url.path
    if path.startswith("/api") or path.startswith("/ws"):
        return JSONResponse(status_code=404, content={"detail": getattr(exc, "detail", "Not Found")})
    # Only GET/HEAD can sensibly return a document.
    if request.method not in ("GET", "HEAD"):
        return JSONResponse(status_code=404, content={"detail": getattr(exc, "detail", "Not Found")})
    if path == _UI2_PREFIX or path.startswith(_UI2_PREFIX + "/"):
        return _serve_ui2(request, path)
    if path == _UI3_PREFIX or path.startswith(_UI3_PREFIX + "/"):
        return _serve_ui3(request, path)
    if path in ("/v1", "/v1/") and ui_dist_ready():
        return _serve_index()
    if path in ("/", "/index.html") and _ui3_is_default():
        return _serve_index(_UI3_INDEX)
    if path in ("/", "/index.html") and ui2_dist_ready():
        return _serve_index(_UI2_INDEX)
    if ui_dist_ready():
        found = _ui_file(path)
        if found is not None:
            return _FileResponse(found)
        _, ext = os.path.splitext(path)
        if path.startswith("/assets/") or ext.lower() in _STATIC_EXTENSIONS:
            return JSONResponse(status_code=404, content={"detail": "Asset not found"})
        return _serve_index()
    return _HTMLResponse(
        status_code=503,
        content=(
            "<!DOCTYPE html><html><head><title>React UI Not Built</title>"
            "<style>body{font-family:sans-serif;background:#111;color:#eee;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;}"
            ".card{background:#222;padding:32px;border-radius:12px;border:1px solid #333;max-width:560px;text-align:center;}"
            "h1{color:#e94560;margin-top:0;}code{background:#333;padding:2px 6px;border-radius:4px;color:#50a070;}</style></head>"
            "<body><div class='card'><h1>React UI Build Missing</h1>"
            "<p>The production React UI build was not found at <code>react-ui-v2/dist/index.html</code>.</p>"
            "<p>To build the UI, run: <code>cd react-ui-v2 &amp;&amp; npm run build</code> or launch via Pinokio (<code>start.js</code>).</p>"
            "</div></body></html>"
        )
    )


def run_api():
    # Pin FastAPI uvicorn loopback server thread strictly to Efficiency Cores (E-Cores)
    try:
        from core.cpu_topology import pin_current_thread_to_e_cores
        pin_current_thread_to_e_cores()
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass
    # A Chromium pre-connect that is aborted mid-accept used to CLOSE the
    # listening socket on Windows (WinError 64 in the proactor's accept
    # callback), leaving the process alive and the UI unreachable. See
    # roop/win_asyncio_compat.py; installed here so every entry point that
    # starts the server gets it, not only run.py.
    from roop.win_asyncio_compat import install as _install_win_asyncio_compat
    _install_win_asyncio_compat()
    try:
        port = int(os.environ.get("ROOP_API_PORT", 8001))
    except ValueError:
        port = 8001
    # Loopback unless share mode was asked for explicitly; then every
    # interface, announced, with HTTPS-only remote access. Trust forwarded HTTPS only from the same-host loopback proxy.
    policy = _api_access.get_policy()
    if policy.share:
        print(policy.banner(port), flush=True)
    uvicorn.run(app, host=policy.host, port=port, log_level="error", proxy_headers=True,
                forwarded_allow_ips="127.0.0.1,::1")
