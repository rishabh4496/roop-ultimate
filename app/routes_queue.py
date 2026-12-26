"""Server-side batch queue.

The queue used to live entirely in the browser: a `useState([])` in FaceSwap.jsx
whose runner effect POSTed /api/swap job by job. That meant the queue was only
as durable as the tab. A reload, a Pinokio tab switch, or a closed window lost
every remaining job — silently, mid-batch, after possibly hours of rendering.
Every other piece of long-lived UI state (timeline markers, profiles, grid
selections) already survived a reload; the queue, the longest-lived state in the
app, was the one thing that did not.

So the queue lives here instead:

  * the job list is persisted to app/queue.json after every mutation, so it
    survives a browser reload AND an app restart;
  * the runner is a daemon thread in this process, so a batch keeps going with
    no browser attached at all.

The browser is now a view onto this: it polls /api/queue and renders what it
finds. It no longer decides anything.

WHAT A JOB CARRIES
------------------
`payload` is the exact body the client would have POSTed to /api/swap. Keeping
it verbatim rather than re-deriving it here means the queue path and the single
-run path send byte-identical requests, so a new setting cannot reach one and
miss the other — the drift that hand-maintained payload copies always produce.

The runner supplies only what it alone knows: `target_index`, resolved from
`target_name` at dispatch time. Resolving by NAME is deliberate — a stored index
goes stale as soon as a target is removed after queueing, and the job then
silently swaps the wrong file.

STAGE 14 — THE SELECTION IS FROZEN AT QUEUE TIME
------------------------------------------------
`processing_selection` is the canonical target selection (target media id,
target person id(s), source identity id, person->source mapping, detection
mode, selection version) serialized when the job is CREATED.  At dispatch the
runner hands exactly that object to the worker and validates every identity in
it against what is currently loaded.  A person or source that has since been
removed FAILS the job with a reason — it is never silently re-resolved to a
different person, a skip, or whatever the UI happens to show at that moment.
"""
from roop import queue_transitions, stage_telemetry
from roop.degrade import swallowed as _swallowed

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse

import copy
import json
import os
import shutil
import threading
import time
import uuid

import roop.globals as roop_globals
import api_state as state
from roop.procmgr_runtime import pause_controller
from roop.processing_selection import (
    build_processing_selection,
    selection_diagnostics,
)


router = APIRouter()

# ── Injected by api.py at import time ────────────────────────────────────────
# All mutated in place and never rebound there, so binding the same objects here
# keeps one shared value rather than two that drift.
_progress = None            # the live run's progress dict
list_files_process = None   # loaded target ProcessEntry list
_run_swap = None            # api.py's blocking single-run entry point
_stop_current = None        # api.py's stop_swap(), to abort the in-flight job
_snapshot_outputs = None    # post_swap._snapshot_output_mtimes
_outputs_since = None       # post_swap._outputs_since
_create_project = None      # api.py's durable project creator
_validate_project = None    # api.py's environment/checkpoint validator
_set_project_state = None   # api.py's project lifecycle projection
_project_source_list = None # api.py's canonical target list; protects test/fake bindings
_activate_target = None      # api.py's stable target-context loader
_ensure_target_media_id = None  # api.py's id allocator for legacy entries
# True while the hardware benchmark holds the GPU. /api/swap refuses to start a
# render then and the benchmark refuses to start during one, but the queue is a
# THIRD way into `_run_swap` that neither guard covers: it calls it directly, so
# a batch dispatching its next job would run alongside a benchmark that is
# holding several pools of TensorRT contexts — an OOM on a 12GB card, and a
# benchmark measuring a card that is busy rendering. Injected as a predicate
# rather than imported to keep the one-way api.py -> routes_queue dependency.
_benchmark_running = lambda: False           # noqa: E731
# api.py's dispatch-time validator: (processing_selection) -> [reason, ...].
# Called AFTER the job's target is activated, so the person/reference ids it
# compares against belong to that media.  None (tests) skips validation.
_selection_invalidation = None
_restore_original = None    # routes_review.restore_original
_finish_repair = None       # routes_review.finish_repair
# api.py's () -> {source id: SHA-256 of the loaded archive}. None (tests) skips the content check.
_source_digests = None


def _terms_refusal():
    """Use the same intended-use gate as `/api/swap` without an import cycle.

    `api.py` imports this router before it finishes registering routes, so the
    shared helper is resolved only when a request reaches the queue start
    handler. At that point `api` is fully initialized.
    """
    from api import _terms_refusal as refuse
    return refuse()


def _project_consent_refusal(project_id, payload, operation):
    from api import _authorize_project_consent
    allowed, reason = _authorize_project_consent(project_id, payload, operation)
    if allowed:
        return None
    return JSONResponse(status_code=403, content={
        "message": f"Project authorization required: {reason}",
        "consent_required": True})

QUEUE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "queue.json")

# Canonical job lifecycle.  `status` below is retained as a compatibility
# projection for the existing V1 queue consumer; new clients should use state.
JOB_STATES = (
    "QUEUED", "PREPARING", "PROCESSING", "PAUSE_REQUESTED", "PAUSED", "CANCEL_REQUESTED", "VERIFYING", "COMPLETED",
    "FAILED", "CANCELLED", "INTERRUPTED", "RECOVERABLE",
)
SCHEMA_VERSION = 2
_LEGACY_STATUS = {
    "QUEUED": "pending",
    "PREPARING": "running",
    "PROCESSING": "running",
    "PAUSE_REQUESTED": "running",
    "PAUSED": "running",
    "CANCEL_REQUESTED": "running",
    "VERIFYING": "running",
    "COMPLETED": "finished",
    "FAILED": "failed",
    "CANCELLED": "stopped",
    "INTERRUPTED": "stopped",
    "RECOVERABLE": "pending",
}
_LEGACY_STATE = {
    "pending": "QUEUED",
    "running": "PROCESSING",
    "finished": "COMPLETED",
    "failed": "FAILED",
    "stopped": "CANCELLED",
}
RUNNABLE_STATES = ("QUEUED", "RECOVERABLE")
ACTIVE_STATES = ("PREPARING", "PROCESSING", "PAUSE_REQUESTED", "PAUSED", "CANCEL_REQUESTED", "VERIFYING")
KEEP_ATTEMPTS = 10
DONE = ("finished", "failed", "stopped")

_lock = threading.RLock()
_queue = {"jobs": [], "running": False, "paused": False, "current": None}
_runner = None
# Bumped by every queue_start. A runner only keeps going while its own token is
# still the current one, so a thread that outlives the batch it was started for
# retires instead of dispatching into the next one — see _loop.
_generation = 0
_cancel_requested = set()
# Jobs this batch already tried and could not resume. They stay RECOVERABLE, and are not picked again until the next start.
_held = set()
# Orders snapshots within one run of the engine; a restarted engine has another generation and counts from 1 again.
_snapshot_generation = str(time.time_ns())
_snapshot_seq = 0
# A queue-start checkbox applies to this live process and these jobs only. Never
# persist this set: a consent_attested bit from queue.json is not a new action.
_fresh_attested_job_ids = set()


def _empty_progress():
    return {
        "fraction": 0.0,
        "frames_done": None,
        "frames_total": None,
        "fps": None,
        "eta_s": None,
        "phase": "QUEUED",
        "updated_at": time.time(),
    }


def _state(job):
    """Read canonical state, accepting old tests/clients that edit status."""
    current = job.get("state")
    legacy = _LEGACY_STATE.get(job.get("status"))
    if current not in JOB_STATES:
        return legacy or "QUEUED"
    # This compatibility case matters for persisted V1 records and for V1's
    # edit/retry calls, which only know about status.
    if current == "QUEUED" and legacy and legacy != "QUEUED":
        return legacy
    return current


# Queue state -> the P6B lifecycle table's state. PREPARING and PROCESSING are both RUNNING there.
_LIFECYCLE = {
    "QUEUED": "QUEUED", "PREPARING": "RUNNING", "PROCESSING": "RUNNING",
    "PAUSE_REQUESTED": "PAUSE_REQUESTED", "PAUSED": "PAUSED", "COMPLETED": "COMPLETED",
    "CANCEL_REQUESTED": "CANCEL_REQUESTED", "VERIFYING": "VERIFYING",
    "FAILED": "FAILED", "CANCELLED": "CANCELLED", "INTERRUPTED": "RECOVERY_REQUIRED",
    "RECOVERABLE": "RECOVERY_REQUIRED",
}


def _audit_transition(job, new_state):
    """Report (never block) a queue edge that the P6B lifecycle table does not allow.

    A retry is a new attempt (`_requeue`) and starts at QUEUED without an edge from the old one.
    shortcut: observe-only, because refusing an edge here would stop the batch; enforce it once a release has run
    without this report."""
    old, new = _LIFECYCLE.get(job.get("state")), _LIFECYCLE[new_state]
    if old is None or old == new:
        return
    try:
        queue_transitions.transition(old, new)
    except ValueError as exc:
        _swallowed("routes_queue.py:_set_state", exc,
                   f"queue edge {job.get('state')} -> {new_state} is outside the P6B lifecycle table; allowed")


def _set_state(job, new_state, persist=False):
    """Move `job` to `new_state`. `persist=True` also writes the queue file, for the
    transitions no caller saves right after (PROCESSING, PAUSED / PAUSE_REQUESTED):
    a crash in any of the ten states must find that state on disk, not the previous one."""
    if new_state not in JOB_STATES:
        raise ValueError(f"unknown queue state: {new_state}")
    _audit_transition(job, new_state)
    job["state"] = new_state
    job["status"] = _LEGACY_STATUS[new_state]
    job["recoverable"] = new_state == "RECOVERABLE"
    progress = job.setdefault("progress", _empty_progress())
    progress["phase"] = new_state
    progress["updated_at"] = time.time()
    if persist:
        with _lock:
            _save()


def _requeue(job):
    """Queue `job` again. A run that already happened stays on record and this one gets its own id. Call with `_lock` held."""
    if job.get("started"):
        job["attempts"] = [*(job.get("attempts") or []), {
            "attempt": job.get("attempt", 1), "attempt_id": job.get("attempt_id", ""), "state": _state(job),
            "error": job.get("error", ""), "started": job["started"], "finished": job.get("finished", 0.0),
            "outputs": job.get("outputs") or [], "project_id": job.get("project_id", "")}][-KEEP_ATTEMPTS:]
        job["attempt"], job["attempt_id"] = job.get("attempt", 1) + 1, uuid.uuid4().hex[:12]
        job["outputs"] = []
        if _state(job) == "COMPLETED":
            job["project_id"] = ""              # its project is finished; running it again is another one
    job["state"] = "QUEUED"
    _set_state(job, "QUEUED")
    job.update({"error": "", "started": 0.0, "finished": 0.0, "progress": _empty_progress(), "cancel_requested": False})
    _cancel_requested.discard(job["id"])
    _held.discard(job["id"])


def _progress_snapshot():
    live = _progress or {}
    pause = pause_controller.snapshot()
    fraction = live.get("progress", 0.0)
    try:
        fraction = max(0.0, min(1.0, float(fraction)))
    except (TypeError, ValueError):
        fraction = 0.0
    pause_requested = bool(pause["requested"] or live.get("pause_requested"))
    paused = bool(pause["acknowledged"] or live.get("paused"))
    phase = live.get("desc") or "UNKNOWN"
    if paused:
        phase = "Paused"
    elif pause_requested:
        phase = "Pause requested..."
    return {
        "fraction": fraction,
        "frames_done": live.get("frames_done", live.get("frame_done")),
        "frames_total": live.get("frames_total", live.get("frame_total")),
        "fps": live.get("fps", live.get("current_fps")),
        "eta_s": live.get("eta_s"),
        "phase": phase,
        "pause_requested": pause_requested,
        "paused": paused,
        "updated_at": time.time(),
    }


def _normalize_loaded_job(job):
    """Migrate V1 records without making an interrupted render look complete."""
    state_value = job.get("state")
    legacy = job.get("status")
    if state_value not in JOB_STATES:
        state_value = _LEGACY_STATE.get(legacy, "QUEUED")
    if state_value == "CANCEL_REQUESTED":
        state_value = job["state"] = "CANCELLED"
        job.update({"status": "stopped", "error": "cancelled by user", "cancel_requested": False})
    elif state_value in ACTIVE_STATES or legacy == "running":
        state_value = "RECOVERABLE"
        job["error"] = "interrupted by an app restart; start the queue to retry"
        job["interrupted_at"] = time.time()
    job.setdefault("schema_version", SCHEMA_VERSION)
    job.setdefault("progress", _empty_progress())
    job.setdefault("outputs", [])
    job.setdefault("cancel_requested", False)
    job.setdefault("recoverable", state_value == "RECOVERABLE")
    job.setdefault("error", "")
    job.setdefault("started", 0.0)
    job.setdefault("finished", 0.0)
    job.setdefault("attempt", 1)
    job.setdefault("attempt_id", uuid.uuid4().hex[:12])
    # Old queue files may contain this bit from a prior UI action. It is not a
    # durable consent record and must never authorize a recovered worker.
    payload = job.get("payload")
    if isinstance(payload, dict):
        payload.pop("consent_attested", None)
    _set_state(job, state_value)
    return job


# ── Persistence ──────────────────────────────────────────────────────────────
def _save() -> bool:
    """False when the list could not be written. Write the job list out. Runner flags are deliberately NOT persisted: a
    queue that was running when the app died must come back idle, or the runner
    would start swapping the moment the process comes up, with no one watching."""
    try:
        from project_checkpoint import _atomic_write
        _atomic_write(QUEUE_FILE, {"jobs": _queue["jobs"]})      # a crash mid-write keeps the old file
        return True
    except Exception as e:
        _swallowed("routes_queue.py:209", e, "fallback continued")
        _say(f"[Queue] could not save {QUEUE_FILE}: {e}")
        return False


def _keep_damaged(copy=False):
    """Put an unreadable queue file aside before the next save replaces it."""
    kept = f"{QUEUE_FILE}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        (shutil.copy2 if copy else os.replace)(QUEUE_FILE, kept)
        _say(f"[Queue] queue.json is damaged; it was kept as {os.path.basename(kept)}")
    except OSError as exc:
        _swallowed("routes_queue.py:keep_damaged", exc, "the damaged queue file could not be put aside")


def load():
    """Restore the persisted queue at startup. Any job left marked 'running' was
    interrupted by whatever ended the last process, so it is put back to pending
    — it never finished, and the alternative is a job that can never run again."""
    try:
        if not os.path.exists(QUEUE_FILE):
            return
        with open(QUEUE_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        jobs = []
        for job in data.get("jobs") or []:
            try:
                if not job["id"]:
                    raise ValueError("a job without an id")
                jobs.append(_normalize_loaded_job(job))
            except Exception as exc:
                _swallowed("routes_queue.py:load_job", exc, "one damaged job was left out of the queue")
        if len(jobs) < len(data.get("jobs") or []):
            _keep_damaged(copy=True)
        for job in jobs:
            if job.get("status") == "running":
                job["status"] = "pending"
                job["error"] = "interrupted by an app restart — re-queued"
        with _lock:
            _queue["jobs"] = jobs
        if jobs:
            pending = sum(1 for j in jobs if _state(j) in RUNNABLE_STATES)
            _say(f"[Queue] restored {len(jobs)} job(s) from queue.json "
                 f"({pending} still to run)")
    except Exception as e:
        _swallowed("routes_queue.py:233", e, "fallback continued")
        _say(f"[Queue] could not load {QUEUE_FILE}: {e}")
        _keep_damaged()


def _snapshot():
    global _snapshot_seq
    with _lock:
        _snapshot_seq += 1
        jobs = []
        for original in _queue["jobs"]:
            job = dict(original)
            job["state"] = _state(original)
            job["status"] = _LEGACY_STATUS[job["state"]]
            job["position"] = len(jobs) + 1
            if job["id"] == _queue["current"]:
                job["progress"] = _progress_snapshot()
                pause = pause_controller.snapshot()
                if job["state"] in ("CANCEL_REQUESTED", "VERIFYING"):
                    pass
                elif pause["requested"] and not pause["acknowledged"]:
                    job["state"] = "PAUSE_REQUESTED"
                    job["status"] = _LEGACY_STATUS[job["state"]]
                elif pause["acknowledged"]:
                    job["state"] = "PAUSED"
                    job["status"] = _LEGACY_STATUS[job["state"]]
            else:
                job["progress"] = dict(original.get("progress") or _empty_progress())
            jobs.append(job)
        return {
            "schema_version": SCHEMA_VERSION,
            "generation": _snapshot_generation,
            "seq": _snapshot_seq,
            "job_states": list(JOB_STATES),
            "jobs": jobs,
            "running": _queue["running"],
            "paused": _queue["paused"],
            "current": _queue["current"],
        }


def _find(job_id):
    for job in _queue["jobs"]:
        if job["id"] == job_id:
            return job
    return None


# ── Mutations ────────────────────────────────────────────────────────────────
@router.get("/api/queue")
def queue_list():
    return _snapshot()


def _job_selection(payload: dict) -> dict:
    """Freeze the canonical selection for a job at creation/edit time.

    The client sends it at the top level of the job and again inside the swap
    payload; the top-level one wins, then the payload's, then the flat legacy
    fields (older clients).  `target_media_id` on the job is the media the job
    was created for and always overrides a stale one inside the payload.
    """
    body = dict(payload.get("payload") or {})
    top = payload.get("processing_selection")
    if isinstance(top, dict):
        body["processing_selection"] = top
    if payload.get("selection_version") is not None and "selection_version" not in body:
        body["selection_version"] = payload.get("selection_version")
    if payload.get("source_id") and not body.get("selected_source_id"):
        body["selected_source_id"] = payload.get("source_id")
    selection = build_processing_selection(
        body,
        target_media_id=str(payload.get("target_media_id") or "") or None,
        request_id=payload.get("request_id") or body.get("request_id"))
    return selection


def _selected_source_digests(selection: dict) -> dict:
    """Content of the sources a selection uses. Ids are paths, so an id alone does not pin the face."""
    loaded = _source_digests() if _source_digests is not None else {}
    used = {selection.get("source_identity_id"),
            *(selection.get("target_person_source_mapping") or {}).values()}
    return {source: loaded[source] for source in used if source in loaded}


def _picks(selection):
    """Who a selection swaps with whom, without the ids that are new on every edit."""
    return {key: value for key, value in (selection or {}).items()
            if key not in ("request_id", "selection_version", "mapping_version")}


_REPAIR_FIXED = "a repair belongs to one range of one finished video; make a new one from its review"


def _clean_segment(value):
    """A well-formed segment marker or None. Never raises: a bad marker is an ordinary job."""
    if not isinstance(value, dict):
        return None
    try:
        group = str(value.get("group") or "").strip()
        index, count = int(value.get("index")), int(value.get("count"))
    except (TypeError, ValueError):
        return None
    if not group or index < 1 or count < 2 or index > count:
        return None
    return {"group": group, "index": index, "count": count}


def _normalize_job(payload: dict) -> dict:
    selection = _job_selection(payload)
    return {
        "schema_version": SCHEMA_VERSION,
        "id": uuid.uuid4().hex[:12],
        "target_name": str(payload.get("target_name") or ""),
        "target_media_id": str(payload.get("target_media_id") or selection.get("target_media_id") or ""),
        "source_index": int(payload.get("source_index") or 0),
        "source_name": str(payload.get("source_name") or ""),
        "source_id": str(payload.get("source_id") or selection.get("source_identity_id") or ""),
        "payload": copy.deepcopy(payload.get("payload") or {}),
        # Immutable from here on. queue_update replaces it wholesale when the
        # client explicitly edits the job; nothing else touches it.
        "processing_selection": selection,
        "source_sha256": _selected_source_digests(selection),
        "selection_version": selection.get("selection_version"),
        "request_id": selection.get("request_id"),
        "frame_start": payload.get("frame_start"),
        "frame_end": payload.get("frame_end"),
        # {"group", "index", "count"} when this job is one slice of a split render
        # (Batch Matrix "split into N"); None for an ordinary job.
        "segment": _clean_segment(payload.get("segment")),
        "label": str(payload.get("label") or ""),
        "status": "pending",
        "error": "",
        "added": time.time(),
        "started": 0.0,
        "finished": 0.0,
        "state": "QUEUED",
        "progress": _empty_progress(),
        "outputs": [],
        "cancel_requested": False,
        "recoverable": False,
        "project_id": str(payload.get("project_id") or ""),
        "attempt": 1,
        "attempt_id": uuid.uuid4().hex[:12],
    }


def _validate_job_payload(payload) -> str | None:
    if not isinstance(payload, dict):
        return "job must be an object"
    if payload.get("payload") is not None and not isinstance(payload.get("payload"), dict):
        return "job payload must be an object"
    try:
        source_index = int(payload.get("source_index") or 0)
    except (TypeError, ValueError):
        return "source_index must be a non-negative integer"
    if source_index < 0:
        return "source_index must be a non-negative integer"
    starts = payload.get("frame_start")
    ends = payload.get("frame_end")
    try:
        if starts is not None:
            starts = int(starts)
        if ends is not None:
            ends = int(ends)
    except (TypeError, ValueError):
        return "frame_start and frame_end must be integers"
    if starts is not None and starts < 0:
        return "frame_start must be non-negative"
    if ends is not None and ends < 0:
        return "frame_end must be non-negative"
    if starts is not None and ends is not None and ends < starts:
        return "frame_end must not be before frame_start"
    return None


@router.post("/api/queue/add")
def queue_add(payload: dict = Body(...)):
    """Append a job. `payload.payload` is the /api/swap body to replay."""
    return _once("queue_add", payload, _add_job)


def _once(action, payload, execute):
    import command_ledger
    answer = command_ledger.ledger.run(action, payload, execute)
    return {**_snapshot(), **answer} if isinstance(answer, dict) and answer.get("replayed") else answer


def _add_job(payload):
    error = _validate_job_payload(payload)
    if error:
        return JSONResponse(status_code=400, content={"message": error})
    return _accept([_normalize_job(payload)])


def _accept(new_jobs):
    """Queue the jobs, or none of them when they cannot be written down."""
    with _lock:
        return _replace_jobs([*_queue["jobs"], *new_jobs])


def _replace_jobs(jobs):
    """Make `jobs` the queue, or change nothing when it cannot be written down. Call with `_lock` held."""
    before = _queue["jobs"]
    _queue["jobs"] = jobs
    if not _save():
        _queue["jobs"] = before
        return JSONResponse(status_code=507, content={
            "message": "the queue could not be saved (is the disk full?), so nothing was changed"})
    return _snapshot()


@router.post("/api/queue/add_batch")
def queue_add_batch(payload: dict = Body(...)):
    """Append multiple jobs in one atomic transaction."""
    return _once("queue_add_batch", payload, _add_jobs)


def _add_jobs(payload):
    raw_jobs = payload.get("jobs")
    if not isinstance(raw_jobs, list):
        return JSONResponse(status_code=400, content={"message": "jobs must be a list"})
    errors = [error for error in (_validate_job_payload(item) for item in raw_jobs) if error]
    if errors:
        return JSONResponse(status_code=400, content={"message": errors[0]})
    return _accept([_normalize_job(j) for j in raw_jobs])


@router.post("/api/queue/remove")
def queue_remove(payload: dict = Body(...)):
    job_id = str(payload.get("id") or "")
    with _lock:
        if _queue["current"] == job_id:
            return JSONResponse(status_code=409,
                                content={"message": "that job is running — stop it first"})
        return _replace_jobs([j for j in _queue["jobs"] if j["id"] != job_id])


@router.post("/api/queue/clear")
def queue_clear(payload: dict = Body(default={})):
    """Empty the queue. `keep_running` leaves the in-flight job in place so
    clearing during a batch does not orphan the job that is mid-render."""
    with _lock:
        cur = _queue["current"]
        keep = bool(cur and payload.get("keep_running", True))
        running = _queue["running"]
        _queue["running"] = running and keep
        response = _replace_jobs([j for j in _queue["jobs"] if keep and j["id"] == cur])
        if isinstance(response, JSONResponse):
            _queue["running"] = running
        return response


@router.post("/api/queue/reorder")
def queue_reorder(payload: dict = Body(...)):
    """Reorder to match `ids`. Any job not named is appended in its existing
    order, so a stale client list can only mis-order — never drop a job."""
    ids = [str(i) for i in (payload.get("ids") or [])]
    with _lock:
        by_id = {j["id"]: j for j in _queue["jobs"]}
        ordered = [by_id.pop(i) for i in ids if i in by_id]
        ordered.extend(j for j in _queue["jobs"] if j["id"] in by_id)
        return _replace_jobs(ordered)


@router.post("/api/queue/update")
def queue_update(payload: dict = Body(...)):
    """Edit a job that has not started. Running/finished jobs are refused rather
    than silently ignored: editing the settings of a job that already rendered
    would leave the queue describing something the output does not match."""
    from command_ledger import _without_volatile
    job_id = str(payload.get("id") or "")
    with _lock:
        job = _find(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"message": "no such job"})
        if _state(job) in ACTIVE_STATES:
            return JSONResponse(status_code=409, content={"message": "job is running"})
        if job.get("repair"):
            return JSONResponse(status_code=409, content={"message": _REPAIR_FIXED})
        for key in ("payload", "target_name", "target_media_id", "source_index", "source_name",
                    "source_id", "label", "frame_start", "frame_end"):
            if key in payload:
                if key != "label" and _without_volatile(payload[key]) != _without_volatile(job.get(key)):
                    job["project_id"] = ""      # another render: its plan, consent and parts are not the old one's
                job[key] = payload[key]
        # An explicit edit re-freezes the selection from what the client sent;
        # the old snapshot is never merged with the new one.
        if "payload" in payload or "processing_selection" in payload:
            merged = {**job, **payload}
            selection = _job_selection(merged)
            if _picks(selection) != _picks(job.get("processing_selection")):
                job["project_id"] = ""
            job["processing_selection"] = selection
            job["source_sha256"] = _selected_source_digests(selection)
            job["selection_version"] = selection.get("selection_version")
            job["request_id"] = selection.get("request_id")
        # An edited job is worth running again even if it already ran.
        if payload.get("requeue") or _state(job) in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            _requeue(job)
        _save()
    return _snapshot()


@router.post("/api/queue/duplicate")
def queue_duplicate(payload: dict = Body(...)):
    """Copy a job in as pending, directly after the original."""
    job_id = str(payload.get("id") or "")
    with _lock:
        job = _find(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"message": "no such job"})
        if job.get("repair"):
            return JSONResponse(status_code=409, content={"message": _REPAIR_FIXED})
        clone = dict(job)
        clone.update({"id": uuid.uuid4().hex[:12], "state": "QUEUED", "status": "pending", "error": "",
                      "added": time.time(), "started": 0.0, "finished": 0.0})
        clone["payload"] = dict(job.get("payload") or {})
        clone["progress"] = _empty_progress()
        clone["outputs"] = []
        clone["cancel_requested"] = False
        clone["recoverable"] = False
        # A copy is its own render: sharing the project would let either job overwrite the other's record.
        clone.update({"project_id": "", "attempt": 1, "attempt_id": uuid.uuid4().hex[:12]})
        for key in ("attempts", "telemetry", "resume_pending", "consent_revoked", "fallback", "interrupted_at"):
            clone.pop(key, None)
        _queue["jobs"].insert(_queue["jobs"].index(job) + 1, clone)
        _save()
    return _snapshot()


@router.post("/api/queue/retry")
def queue_retry(payload: dict = Body(default={})):
    """Put failed/stopped jobs back to pending (one by id, or all of them)."""
    refused = _terms_refusal()
    if refused is not None:
        return refused
    job_id = payload.get("id")
    with _lock:
        targets = ([_find(str(job_id))] if job_id
                   else [j for j in _queue["jobs"]
                         if _state(j) in ("FAILED", "CANCELLED", "INTERRUPTED")])
        for job in targets:
            if job is not None and _state(job) not in ACTIVE_STATES:
                _requeue(job)
        _save()
    return _snapshot()


# ── Runner ───────────────────────────────────────────────────────────────────
def _apply_segment(entry, job):
    """Point the target's trim range at this job's segment, when it has one.

    The range lives on the ProcessEntry rather than in the swap payload (see
    /api/target/set_frame), which is exactly why a multi-segment render has to
    be several jobs: each one sets the range it wants, immediately before it
    runs, instead of every job inheriting whatever the UI last left there."""
    fs, fe = job.get("frame_start"), job.get("frame_end")
    if fs is None and fe is None:
        return
    total = getattr(entry, "total_frames", 0) or entry.endframe or 0
    # A job's range is in the UI's numbering: 1-based, both ends inclusive (`stageSegments` writes
    # (1,200), (201,400), (401,600); `get_video_frame` maps UI frame n to index n-1). A ProcessEntry's
    # is the pipeline's: 0-based start, EXCLUSIVE end. The end already agrees (UI 200 = index 199
    # inclusive = 200 exclusive); the start did not - it was passed through, so every job queued from
    # the UI dropped its first frame and a 3-way split of 600 frames joined to 597 (0, 200 and 400 never
    # rendered; `tests/verify_three_stage_pipeline.py`, invariant 5).
    if fs is not None:
        entry.startframe = max(0, int(fs) - 1)
    if fe is not None:
        entry.endframe = min(int(fe), total) if total else int(fe)
    if entry.endframe and entry.startframe > entry.endframe:
        entry.startframe, entry.endframe = entry.endframe, entry.startframe


def _segment_spec_for(job):
    """The `SegmentSpec` for a job that is one slice of a split render, else None.

    Marked jobs (Batch Matrix stamps `segment`) use their marker. An unmarked job with an
    explicit frame range that shares its target with other ranged jobs is treated as a slice
    too, so a hand-built or older queue cannot overwrite itself either; its index is its
    position by `frame_start`. Call with `_lock` held."""
    from roop.segment_output import SegmentSpec
    fs, fe = job.get("frame_start"), job.get("frame_end")
    if fs is None or fe is None:
        return None
    seg = job.get("segment")
    if seg:
        return SegmentSpec(seg["group"], seg["index"], seg["count"], int(fs), int(fe), tuple(seg.get("cuts") or ()))
    key = job.get("target_media_id") or job.get("target_name")
    peers = sorted((j for j in _queue["jobs"]
                    if (j.get("target_media_id") or j.get("target_name")) == key
                    and j.get("frame_start") is not None and j.get("frame_end") is not None and not j.get("repair")),
                   key=lambda j: (int(j["frame_start"]), j.get("added", 0)))
    if len(peers) < 2:
        return None
    index = next((i for i, j in enumerate(peers, 1) if j["id"] == job["id"]), None)
    if index is None:
        return None
    return SegmentSpec("auto:%s" % key, index, len(peers), int(fs), int(fe))


def _announce_segment(job, spec, state, **detail):
    try:
        from roop import pipeline_status
        pipeline_status.segment_update(spec.group, spec.index, spec.count, state,
                                       start_frame=spec.start_frame, end_frame=spec.end_frame,
                                       job_id=job.get("id"), **detail)
    except Exception as exc:
        _swallowed("routes_queue.py:announce_segment", exc, "status event dropped")


def _segment_path(job, spec):
    from roop.segment_output import segment_destination
    ext = "." + str(getattr(roop_globals.CFG, "output_video_format", "mp4") or "mp4")
    return segment_destination(roop_globals.output_path or "", spec, ext)


def _group_pairs_locked(group_id):
    """[(job, SegmentSpec)] of one split in slice order. Call with `_lock` held."""
    pairs = []
    for j in _queue["jobs"]:
        spec = _segment_spec_for(j)
        if spec is not None and spec.group == group_id:
            pairs.append((j, spec))
    pairs.sort(key=lambda t: t[1].index)
    return pairs


def _target_entry_for(job):
    """(source video path, total frames, fps) of the job's target, from the loaded target list."""
    media_id = job.get("target_media_id")
    for entry in list_files_process:
        if str(getattr(entry, "media_id", "") or "") == str(media_id or "__none__") or \
                os.path.basename(getattr(entry, "filename", "") or "") == job.get("target_name"):
            return (getattr(entry, "filename", None), int(getattr(entry, "total_frames", 0) or 0),
                    float(getattr(entry, "fps", 0) or 0))
    return None, 0, 0.0


def _join_group(group_id, *, automatic=False):
    """Join the finished slices of one split (stream copy) and VERIFY the result.

    The numbered segments stay on disk; the join is `<stem>_joined.mp4` beside them with its
    `<stem>_concat_list.txt`. Every slice must be COMPLETED and present. When the slices cover the whole
    source its own audio rides along (copied when mp4 can hold it), and the joined video's duration is
    checked against the source's (else against the summed ranges), the answer stored as `verify`.
    A failed join is recorded on the jobs and announced, never raised: the slices are finished work.
    Returns the result dict, or `{"skipped": reason}` when it was not the moment to join."""
    from roop import segment_output
    with _lock:
        pairs = _group_pairs_locked(group_id)
        if not pairs:
            return {"ok": False, "skipped": "unknown_group", "error": "no such segment group"}
        group = [p[0] for p in pairs]
        specs = [p[1] for p in pairs]
        waiting = [s.index for j, s in pairs if _state(j) != "COMPLETED"]
        if len(pairs) < specs[0].count or waiting:
            why = (f"slice(s) {waiting} not finished" if waiting
                   else f"only {len(pairs)} of {specs[0].count} slices are in the queue")
            return {"ok": False, "skipped": "incomplete", "error": why, "waiting": waiting}
        paths = [_segment_path(j, s) for j, s in zip(group, specs)]
        stem = segment_output.safe_stem(group[0].get("target_name") or "output")
        ext = os.path.splitext(paths[0])[1]
        ranges = [(s.start_frame, s.end_frame) for s in specs]
        source, total, fps = _target_entry_for(group[0])
        out_dir = roop_globals.output_path
    covers = bool(source and segment_output.covers_whole_source(ranges, total))
    use_source_audio = bool(covers and not getattr(roop_globals, "skip_audio", False))
    try:
        # Exact frame-count parity assertion across segments before Batch Matrix concatenation
        for p, s in zip(paths, specs):
            expected = int(s.end_frame) - int(s.start_frame) + 1
            if os.path.exists(p):
                from roop.finalize_output import probe_container, _frames_of
                probe = probe_container(p)
                if probe and probe.get("video"):
                    actual = _frames_of(probe["video"])
                    if actual is not None and actual != expected:
                        raise ValueError(
                            f"Segment frame count mismatch for {os.path.basename(p)}: "
                            f"has {actual} frames, expected {expected} [{s.start_frame}, {s.end_frame}]"
                        )
        from routes_output import sign_derived, unverified_source
        reason = unverified_source(paths)
        if reason:
            raise ValueError(reason)
        joined = segment_output.join_segments(
            paths, segment_output.joined_path(out_dir, stem, ext),
            segment_output.concat_list_path(out_dir, stem),
            source_media=source, source_audio=use_source_audio)
        sign_derived([joined], str((group[0].get("payload") or {}).get("swap_model") or "unknown"), sources=paths)
        rate = fps or segment_output.probe_fps(paths[0])
        verify = segment_output.verify_joined(
            joined, segment_output.expected_join_duration(ranges, rate, source, covers), rate)
        result = {"ok": True, "output": joined, "segments": paths, "source_audio": use_source_audio,
                  "audio": segment_output.audio_codec_for_join(source) if use_source_audio else "segments",
                  "verify": verify, "automatic": automatic}
        _say(f"[Queue] joined {len(paths)} segments -> {os.path.basename(joined)}"
             + ("" if verify.get("ok") is not False else f" (DURATION CHECK FAILED: {verify.get('reason')})"))
    except Exception as exc:
        _swallowed("routes_queue.py:join_segments", exc, "segments kept, join failed")
        result = {"ok": False, "error": str(exc), "segments": paths, "automatic": automatic}
        _say(f"[Queue] segments kept but NOT joined: {exc}")
    with _lock:
        for j in group:
            j["group_join"] = result
        _save()
    try:
        from roop import pipeline_status
        pipeline_status.segments_joined(group_id, result["ok"],
                                        **{k: v for k, v in result.items() if k != "ok"})
    except Exception as exc:
        _swallowed("routes_queue.py:segments_joined", exc, "status event dropped")
    return result


def _join_if_group_done(job_id):
    """When every slice of `job_id`'s split is COMPLETED, join them (see `_join_group`)."""
    with _lock:
        seg = (_find(job_id) or {}).get("segment")
        if not seg:
            return
        group = [j for j in _queue["jobs"] if (j.get("segment") or {}).get("group") == seg["group"]]
        if len(group) < seg["count"] or any(_state(j) != "COMPLETED" for j in group):
            return
    _join_group(seg["group"], automatic=True)


def _next_pending():
    for job in _queue["jobs"]:
        if _state(job) in RUNNABLE_STATES and job["id"] not in _held:
            return job
    return None


def _is_terms_refusal(response) -> bool:
    """Recognize the shared API's structured 403 without trusting its prose."""
    if getattr(response, "status_code", None) != 403:
        return False
    try:
        body = json.loads(response.body)
    except (AttributeError, TypeError, ValueError):
        return False
    return bool(isinstance(body, dict) and body.get("terms_required"))


def queue_repair(job, *, attested):
    """Queue a job routes_review built, and start it when nothing else is waiting: the confirmation is for this job alone."""
    answer = _accept([job])
    if isinstance(answer, JSONResponse):
        return answer
    with _lock:
        if attested:
            _fresh_attested_job_ids.add(job["id"])
        alone = not _queue["running"] and not any(_state(j) in RUNNABLE_STATES and j["id"] != job["id"] for j in _queue["jobs"])
        if alone:       # under the lock, so no other job can slip in unconfirmed
            alone = not isinstance(_start_queue(None, consent_checked=True), JSONResponse)
    return {"job": job["id"], "started": alone}


def _run_original(job):
    """A repair that puts original frames back renders nothing, so it needs no source, person or engine."""
    pause_controller.start()
    with _lock:
        if job.get("cancel_requested"):
            return "CANCELLED", "cancelled before processing"
        _set_state(job, "PROCESSING", persist=True)
        job.update(processing_started=True, progress=_empty_progress())
        _progress.update({"processing": True, "paused": False, "pause_requested": False, "progress": 0.0,
                          "desc": "Putting original frames back…", "error": ""})
        roop_globals.processing = True

    def keep_going(share):
        _progress["progress"] = share
        return roop_globals.processing and not job.get("cancel_requested")

    try:
        piece = _restore_original(job, keep_going)
        if piece is None:
            return ("CANCELLED", "cancelled by user") if job.get("cancel_requested") else ("INTERRUPTED", "processing stopped before completion")
        return _publish_repair(job, piece)
    finally:
        roop_globals.processing = False
        _progress.update({"processing": False, "stop_requested": False})


def _publish_repair(job, piece):
    with _lock:
        if job.get("cancel_requested"):
            return "CANCELLED", "cancelled by user"
        _set_state(job, "VERIFYING", persist=True)
    output = _finish_repair(job, piece, lambda: bool(job.get("cancel_requested")))
    if output is None:
        return "CANCELLED", "cancelled by user"
    job["outputs"] = [output]
    _progress["progress"] = 1.0
    return "COMPLETED", ""


def _run_one(job, runtime_lease=None):
    """Dispatch one job and block until it finishes. Returns (state, error)."""
    refused = _terms_refusal()
    if refused is not None:
        return "QUEUED", "accept current intended-use terms before this queued job can run"
    with _lock:
        if job.get("consent_revoked"):
            return "FAILED", "project consent was revoked; explicitly attest again to restart this job"
    job["processing_started"] = False
    if job.get("cancel_requested") or job["id"] in _cancel_requested:
        return "CANCELLED", "cancelled before processing"
    media_id = str(job.get("target_media_id") or "").strip()
    idx = None
    if media_id:
        for candidate_index, entry in enumerate(list_files_process):
            entry_id = getattr(entry, "media_id", "") or ""
            if not entry_id and _ensure_target_media_id is not None:
                entry_id = _ensure_target_media_id(entry)
            if str(entry_id) == media_id:
                idx = candidate_index
                break
        if idx is None:
            return "FAILED", f'target media "{media_id}" is no longer loaded'
    else:
        # Compatibility for jobs written before Stage 11. New jobs always use
        # target_media_id, so duplicate filenames cannot select the wrong file.
        names = [os.path.basename(getattr(e, "filename", "") or "") for e in list_files_process]
        legacy_name = os.path.basename(job["target_name"])
        matches = [candidate_index for candidate_index, name in enumerate(names)
                   if name == legacy_name]
        if not matches:
            return "FAILED", f'target "{job["target_name"]}" is no longer loaded'
        if len(matches) > 1:
            return "FAILED", f'legacy target "{job["target_name"]}" is ambiguous; requeue it'
        idx = matches[0]

    if (job.get("repair") or {}).get("mode") == "original":
        return _run_original(job)
    state.selected_target_index = idx
    if (_activate_target is not None and
            (_project_source_list is None or list_files_process is _project_source_list)):
        try:
            _activate_target(index=idx, media_id=media_id or None, refresh=False)
        except Exception as exc:
            _swallowed("routes_queue.py:533", exc, "target context activation failed")
            return "FAILED", f"target context is no longer available: {exc}"

    # Stage 14: validate the FROZEN selection against what is loaded now.  An
    # identity that disappeared after queueing fails the job explicitly; the
    # worker is never handed a selection it would have to reinterpret.
    selection = job.get("processing_selection")
    if not isinstance(selection, dict):
        selection = _job_selection(job)
        job["processing_selection"] = selection
    if _selection_invalidation is not None:
        try:
            reasons = list(_selection_invalidation(selection) or [])
        except Exception as exc:
            _swallowed("routes_queue.py:selection_invalidation", exc, "treated as invalid")
            reasons = [f"selection could not be validated: {exc}"]
        if reasons:
            diag = selection_diagnostics(selection)
            _say(f"[Queue] job {job['id']} selection invalidated: {'; '.join(reasons)} "
                 f"request_id={diag['request_id']} target_media_id={diag['target_media_id']} "
                 f"target_person_id={diag['target_person_id']} "
                 f"source_identity_id={diag['source_identity_id']} "
                 f"selection_version={diag['selection_version']}")
            return "FAILED", "selection invalidated: " + "; ".join(reasons)
    current = _selected_source_digests(selection)
    changed = [source for source, digest in (job.get("source_sha256") or {}).items()
               if current.get(source) != digest]
    if changed:
        return "FAILED", ("source content changed since this job was queued; edit or re-add the job: "
                          + ", ".join(os.path.basename(source) for source in changed))

    # Dynamically re-resolve source_index by source_name if faceset list shifted.
    # The queue stores the source name alongside the numeric index because the
    # gallery is mutable; source_gallery exposes the current names from the
    # faceset's originating path.  Numeric source indices remain only a legacy
    # fallback for jobs created before that metadata existed.
    raw_source_index = job.get("source_index")
    try:
        src_idx = int(raw_source_index) if raw_source_index is not None else 0
    except (TypeError, ValueError):
        src_idx = -1
    target_src_id = str(selection.get("source_identity_id") or job.get("source_id") or "").strip()
    target_src_name = str(job.get("source_name") or "").strip()
    source_infos = getattr(state, "source_faces_info", None)
    if not source_infos:
        try:
            from source_gallery import _get_source_faces_info
            source_infos = _get_source_faces_info()
        except Exception as _degrade_error:
            _swallowed("routes_queue.py:526", _degrade_error, "fallback continued")
            source_infos = []
    if target_src_id and source_infos:
        for i, info in enumerate(source_infos):
            info_id = str(info.get("id") or "").strip()
            if info_id and info_id.casefold() == target_src_id.casefold():
                src_idx = i
                break
    elif target_src_name and source_infos:
        for i, info in enumerate(source_infos):
            info_name = str(info.get("name") or "").strip()
            if info_name and info_name.lower() == target_src_name.lower():
                src_idx = i
                break
    state.selected_input_face_index = src_idx

    _apply_segment(list_files_process[idx], job)

    # "_" keys are the server's own decisions; a queued request body cannot bring them.
    payload = {k: v for k, v in (job.get("payload") or {}).items() if not str(k).startswith("_")}
    # Treat the persisted bit as stale. A fresh checkbox is represented only by
    # the process-local job id set below; turn it into a saved project record
    # before the API render path and then pass the worker a validation-only
    # payload. Revocation and this authorization use the same queue->checkpoint
    # lock order, so revoke cannot race a late implicit grant.
    payload.pop("consent_attested", None)
    payload["target_index"] = idx
    actual_media_id = getattr(list_files_process[idx], "media_id", "") or ""
    if not actual_media_id and _ensure_target_media_id is not None:
        actual_media_id = _ensure_target_media_id(list_files_process[idx])
    payload["target_media_id"] = media_id or actual_media_id
    payload["source_index"] = src_idx
    # The worker consumes the job's frozen selection, not whatever selection
    # the UI has moved on to.  Any flat field the payload still carries is
    # overridden by the canonical object in _canonical_processing_request.
    payload["processing_selection"] = dict(selection)
    payload["request_id"] = selection.get("request_id")
    if selection.get("selection_version") is not None:
        payload["selection_version"] = selection.get("selection_version")

    project_id = str(job.get("project_id") or "")
    if project_id and job.pop("fallback", None):        # the last attempt ended without the restorer; this one has it
        import project_checkpoint
        project_checkpoint.restart(project_id, {"enhancer": payload.get("enhancer")})
    if project_id and _validate_project is not None:
        try:
            reasons = list(_validate_project(project_id, payload) or [])
        except Exception as exc:
            _swallowed("routes_queue.py:492", exc, "fallback continued")
            reasons = [f"checkpoint validation failed: {exc}"]
        if reasons:
            return "RECOVERABLE", "cannot safely resume: " + "; ".join(reasons)
    elif (_create_project is not None and
          (_project_source_list is None or list_files_process is _project_source_list)):
        try:
            project = _create_project(payload, job_id=job["id"])
            project_id = str(project.get("id") or "")
            job["project_id"] = project_id
            with _lock:
                _save()
        except Exception as exc:
            _swallowed("routes_queue.py:504", exc, "fallback continued")
            return "FAILED", f"could not create processing checkpoint: {exc}"
    if project_id:
        with _lock:
            live = _find(job["id"])
            if live is None or live.get("consent_revoked"):
                return "FAILED", "project consent was revoked; explicitly attest again to restart this job"
            fresh_attestation = job["id"] in _fresh_attested_job_ids
            allowed = _project_consent_refusal(
                project_id,
                {"consent_attested": True} if fresh_attestation else {},
                "render" if fresh_attestation else "resume")
            if allowed is not None:
                _fresh_attested_job_ids.discard(job["id"])
                return "FAILED", "project authorization required before queued render"
            _fresh_attested_job_ids.discard(job["id"])
            payload["_consent_operation"] = "render" if fresh_attestation else "resume"
            job_payload = dict(job.get("payload") or {})
            job_payload.pop("consent_attested", None)
            job["payload"] = job_payload
            job.pop("resume_pending", None)
            job.pop("consent_revoked", None)
            _save()
        payload["_project_id"] = project_id

    pause_controller.start()
    with _lock:         # a cancel lands either before this, and nothing renders, or after it, and the render sees it
        if job.get("cancel_requested"):
            return "CANCELLED", "cancelled before processing"
        _set_state(job, "PROCESSING", persist=True)
        job["processing_started"] = True
        job["progress"] = _empty_progress()
        _progress.update({"processing": True, "paused": False, "pause_requested": False, "progress": 0.0,
                          "desc": "Starting queued job…", "error": ""})
    before = _snapshot_outputs() if _snapshot_outputs else None
    # A slice of a split render is named by its position and range and never clears
    # the output folder (core.batch_process_regular / api._run_swap read this).
    with _lock:
        spec = _segment_spec_for(job)
    roop_globals._segment_spec = spec
    # The terminal dashboard's Swap Profile names the job and its place in the queue (roop/terminal_dashboard.py).
    with _lock:
        _queue_ids = [j["id"] for j in _queue["jobs"]]
    roop_globals._dashboard_job = {
        "job_id": job["id"],
        "batch_index": (_queue_ids.index(job["id"]) + 1) if job["id"] in _queue_ids else 1,
        "batch_count": max(1, len(_queue_ids))}
    if spec is not None:
        _announce_segment(job, spec, "PROCESSING")
    run_started = time.time()
    try:
        run_result = _invoke_run_swap(payload, runtime_lease=runtime_lease)
        if _is_terms_refusal(run_result):
            return "QUEUED", "accept current intended-use terms before this queued job can run"

        # Auto-Fallback Enhancer Retry on Error
        if _progress.get("error") and (payload.get("auto_fallback") or job.get("auto_fallback")):
            err_msg = str(_progress["error"])
            if payload.get("enhancer") != "None":
                _progress.update({"error": "", "desc": f"Auto-retrying with enhancer=None due to error: {err_msg}"})
                payload["enhancer"] = "None"
                if project_id:
                    import project_checkpoint
                    project_checkpoint.restart(project_id, {"enhancer": "None"})
                    job["fallback"] = True
                _invoke_run_swap(payload, runtime_lease=runtime_lease)
        if before is not None and _outputs_since:       # while `_segment_spec` says where a slice went
            try:
                job["outputs"] = list(_outputs_since(before))
            except Exception as _degrade_error:
                _swallowed("routes_queue.py:534", _degrade_error, "the job is not reported as finished")
                job["outputs"] = []
    finally:
        roop_globals._segment_spec = None
        roop_globals._dashboard_job = None

    # The finished run's A-tier numbers (roop/stage_telemetry.py). `finished_at` rules out the
    # previous job's report when this one failed before the pipeline started.
    report = stage_telemetry.summary()
    job["telemetry"] = (dict(report["telemetry"])
                        if report.get("telemetry") and report.get("finished_at", 0) >= run_started else None)

    if job.get("cancel_requested") or job["id"] in _cancel_requested:
        return "CANCELLED", "cancelled by user"
    if _progress.get("error"):
        return "FAILED", str(_progress["error"])
    # A deliberate Stop leaves no error but did not finish the job. Report it as
    # its own state so "I stopped this one" is distinguishable from "it crashed"
    # — they want different things from the Retry button.
    if not roop_globals.processing and _progress.get("progress", 0.0) < 1.0:
        return "INTERRUPTED", "processing stopped before completion"
    # The render checked, decoded and signed its file; what is left is that this job really has one.
    with _lock:         # from here on a cancel is refused: there is nothing left to stop
        if job.get("cancel_requested"):
            return "CANCELLED", "cancelled by user"
        _set_state(job, "VERIFYING", persist=True)
    if before is not None and _outputs_since:
        missing = [path for path in job["outputs"] if not os.path.isfile(path)]
        if missing or not job["outputs"]:
            return "FAILED", ("the finished video is not on disk: " + ", ".join(os.path.basename(p) for p in missing)
                              if missing else "the render ended without a finished video")
    if job.get("repair"):
        return _publish_repair(job, _segment_path(job, spec))
    return "COMPLETED", ""


def _invoke_run_swap(payload, *, runtime_lease=None):
    """Pass the queue-owned lease to the real API seam, preserving small test doubles."""
    if runtime_lease is None:
        return _run_swap(payload)
    try:
        import inspect
        parameters = inspect.signature(_run_swap).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "runtime_lease" in parameters:
        return _run_swap(payload, runtime_lease=runtime_lease,
                         release_runtime_lease=False)
    return _run_swap(payload)


def _try_runtime_lease():
    """Import the shared updater fence lazily to keep the queue harness light."""
    from update_lock import try_acquire_runtime_lease
    return try_acquire_runtime_lease()


def _say(msg):
    """Console line for the queue.

    Deliberately ASCII and deliberately swallowing its own errors. This runs on
    the runner thread, and stdout here is a cp1252 console: a single non-ASCII
    character (a '->' arrow was enough) raises UnicodeEncodeError out of print,
    out of the loop, and kills the batch — after the job that just finished had
    already been saved, so the only symptom is a queue that silently stops."""
    try:
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)
    except Exception as _degrade_error:
        _swallowed("routes_queue.py:559", _degrade_error, "fallback continued")
        pass


def _loop(gen):
    """Run jobs until the queue empties or is stopped.

    `gen` is this runner's generation token. Stop → Start opens a window where a
    second runner is legitimately started while this one is still alive: Stop
    only sets flags and returns, and `_run_swap` clears `_progress[processing]`
    in its own `finally` — so by the time this thread reaches the bookkeeping
    below, both of queue_start's guards ("not running", "nothing else
    processing") already pass. Without the token this thread would then come
    round the loop, see running=True again, and dispatch the NEXT pending job
    alongside the new runner: two renders into one output directory, through one
    set of ProcessMgr globals.
    """
    finished_all = False
    while True:
        terms_refused = False
        lease_refused = False
        runtime_lease = None
        with _lock:
            if not _queue["running"] or gen != _generation:
                break
            if _queue["paused"] or _benchmark_running():
                # Held, not failed. The benchmark refuses to start while a
                # render is processing, but BETWEEN two jobs nothing is
                # processing, so it can legitimately start there and this thread
                # would otherwise dispatch the next job straight into it. The
                # batch resumes on its own when the benchmark finishes.
                job = None
            else:
                job = _next_pending()
                if job is None:
                    _queue["running"] = False
                    _queue["current"] = None
                    _save()
                    _say("[Queue] all jobs finished")
                    finished_all = True
                    break
                refused = _terms_refusal()
                if refused is not None:
                    # Leave the job runnable. The operator can acknowledge the
                    # current terms and start this same queue again.
                    job["error"] = "accept current intended-use terms to continue this queue"
                    _queue["running"] = False
                    _queue["paused"] = False
                    _queue["current"] = None
                    _save()
                    terms_refused = True
                else:
                    try:
                        runtime_lease = _try_runtime_lease()
                    except Exception as exc:
                        _swallowed("routes_queue.py:_loop.runtime_lease", exc, "admission refused", strict=False)
                        lease_error = f"render admission could not verify updater state: {exc}"
                        runtime_lease = None
                    else:
                        lease_error = "an update transaction is active or awaiting recovery"
                    if runtime_lease is None:
                        # Keep the job queued and do not persist PREPARING or
                        # PROCESSING. The updater owns the same lease, so this
                        # is a normal admission refusal, not a failed render.
                        job["error"] = lease_error
                        _queue["running"] = False
                        _queue["paused"] = False
                        _queue["current"] = None
                        _save()
                        lease_refused = True
                    else:
                        if job.get("started") and _state(job) == "RECOVERABLE":
                            _requeue(job)
                        _set_state(job, "PREPARING")
                        job["started"] = time.time()
                        job["error"] = ""
                        job["cancel_requested"] = False
                        _queue["current"] = job["id"]
                        _save()
        if terms_refused:
            _say("[Queue] stopped before the next job: accept current intended-use terms; pending jobs remain queued")
            break
        if lease_refused:
            _say("[Queue] update transaction active or awaiting recovery; pending jobs remain queued")
            break
        if job is None:
            time.sleep(0.25)     # paused — hold without burning the CPU
            continue

        _say(f'[Queue] running "{job["target_name"]}"')
        try:
            status, error = _run_one(job, runtime_lease=runtime_lease)
        except Exception as e:          # a crashed job must not kill the batch
            import traceback
            traceback.print_exc()
            try:
                from roop import crash_autopsy
                crash_autopsy.generate_crash_report(e, job_id=job.get("id"), stage="Stage 3 (Queue Runner)")
            except Exception as _ce:
                _swallowed("routes_queue:crash_autopsy", _ce)
            status, error = "FAILED", str(e)
        finally:
            if runtime_lease is not None:
                try:
                    runtime_lease.release()
                except Exception as exc:
                    _swallowed("routes_queue.py:runtime_lease_release", exc,
                               "queue status bookkeeping continued")

        try:
            with _lock:
                live = _find(job["id"])   # it may have been edited or removed meanwhile
                _fresh_attested_job_ids.discard(job["id"])
                if live is not None:
                    _set_state(live, status)
                    if status == "RECOVERABLE":
                        _held.add(live["id"])
                    live["error"] = error
                    live["finished"] = time.time()
                    # A target-resolution or pre-dispatch failure must not
                    # inherit the previous job's shared progress snapshot.
                    if status in ("FAILED", "CANCELLED") and not job.get("processing_started"):
                        live["progress"] = dict(job.get("progress") or _empty_progress())
                    else:
                        live["progress"] = _progress_snapshot()
                    if status == "COMPLETED":
                        live["progress"]["fraction"] = 1.0
                    live["cancel_requested"] = False
                    live.pop("processing_started", None)
                    if _set_project_state and live.get("project_id"):
                        try:
                            _set_project_state(live["project_id"], status, error)
                        except Exception as _degrade_error:
                            _swallowed("routes_queue.py:633", _degrade_error, "fallback continued")
                            pass
                _cancel_requested.discard(job["id"])
                _queue["current"] = None
                _save()
            _say(f'[Queue] "{job["target_name"]}" -> {status}' + (f" ({error})" if error else ""))
            with _lock:
                final_job = _find(job["id"])
                spec = _segment_spec_for(final_job) if final_job and not final_job.get("repair") else None
            if spec is not None:
                if status == "COMPLETED":
                    try:
                        from roop import segment_output
                        seg_path = _segment_path(final_job, spec)
                        exp_frames = int(spec.end_frame) - int(spec.start_frame) + 1
                        segment_output.audit_segment_custody(seg_path, expected_frames=exp_frames)
                    except Exception as _se:
                        _swallowed("routes_queue:audit_segment_custody", _se)
                _announce_segment(final_job, spec, status, error=error)
                if status == "COMPLETED":
                    _join_if_group_done(job["id"])
        except Exception:
            # Bookkeeping must never end the batch either — the job itself is
            # over, and the remaining jobs are the whole point of a queue.
            import traceback
            traceback.print_exc()
    with _lock:
        if gen == _generation and not _queue["running"]:
            _fresh_attested_job_ids.clear()
    if finished_all:
        _print_batch_summary()


# ── Terminal batch panel (roop/terminal_dashboard.py) ────────────────────────
def _job_frames(job):
    try:
        a, b = job.get("frame_start"), job.get("frame_end")
        if a is not None and b is not None and int(b) > int(a):
            return int(b) - int(a)
    except (TypeError, ValueError):
        pass
    return None


def _display_basename(path) -> str:
    """Basename of a queued Windows or POSIX path, regardless of host OS."""
    return os.path.basename(str(path or "").replace("\\", "/"))


def _dashboard_batch_source(include_idle=False):
    """The job list for the terminal dashboard's batch panel, read WITHOUT waiting.

    The dashboard ticks on its own thread several times a second, mid-render. A blocking
    acquire here would let a slow _save() (or anything else holding the queue lock) stall
    that thread, so a busy lock answers {"busy": True} and the panel keeps its last list.
    None while the queue is not running: a single /api/swap run is not a batch."""
    if not _lock.acquire(blocking=False):
        return {"busy": True}
    try:
        if not (_queue["running"] or include_idle):
            return None
        jobs = []
        for j in _queue["jobs"]:
            outputs = j.get("outputs") or []
            jobs.append({
                "id": j.get("id"),
                "name": j.get("label") or _display_basename(j.get("target_name")) or j.get("id"),
                "state": _state(j),
                "started": j.get("started") or None,
                "finished": j.get("finished") or None,
                "error": j.get("error") or "",
                "segment": j.get("segment"),
                "frames_total": _job_frames(j),
                "output": _display_basename(outputs[-1]) if outputs else "",
            })
        return {"source": "queue", "jobs": jobs, "current": _queue["current"],
                "paused": bool(_queue["paused"]), "run_started": _queue.get("run_started")}
    finally:
        _lock.release()


def _print_batch_summary():
    """The whole queue's table, once, when the last job is done. Never fatal."""
    try:
        from roop import terminal_dashboard
        terminal_dashboard.print_batch_summary(_dashboard_batch_source(include_idle=True))
    except Exception as exc:
        _swallowed("routes_queue.py:batch_summary", exc, "batch summary not printed")


try:
    from roop import terminal_dashboard as _terminal_dashboard
    _terminal_dashboard.set_batch_source(_dashboard_batch_source)
except Exception as _exc:          # the queue works without the dashboard
    _swallowed("routes_queue.py:batch_source", _exc, "terminal batch panel unavailable")


@router.post("/api/queue/start")
def queue_start(payload: dict = Body(default={})):
    refused = _terms_refusal()
    if refused is not None:
        return refused
    with _lock:
        if _queue["running"]:
            return _snapshot()
        if not any(_state(j) in RUNNABLE_STATES or j.get("consent_revoked")
                   for j in _queue["jobs"]):
            return JSONResponse(status_code=400,
                                content={"message": "nothing left to run — retry or add a job"})
        if _progress["processing"]:
            return JSONResponse(status_code=409,
                                content={"message": "a single run is already processing"})
        if _benchmark_running():
            return JSONResponse(status_code=409,
                                content={"message": "the hardware benchmark is running — "
                                                    "cancel it first, or wait for it to finish"})
        if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
            return JSONResponse(status_code=403, content={
                "message": "Confirm authorization for every queued target, person and source before starting.",
                "consent_required": True})
    return _start_queue(consent_attested=True)


def _start_queue(consent_attested, *, consent_checked=False):
    """Start dispatch after an HTTP attestation or a successful project-scope check."""
    global _runner, _generation
    with _lock:
        if _queue["running"]:
            return _snapshot()
        if _progress["processing"]:
            return JSONResponse(status_code=409,
                                content={"message": "a single run is already processing"})
        if _benchmark_running():
            return JSONResponse(status_code=409,
                                content={"message": "the hardware benchmark is running — "
                                                    "cancel it first, or wait for it to finish"})
        if not consent_checked and consent_attested is not True:
            return JSONResponse(status_code=403, content={
                "message": "Confirm authorization for every queued target, person and source before starting.",
                "consent_required": True})
        if consent_attested is True and not consent_checked:
            # The request grants a process-local, one-dispatch authorization. Do
            # not serialize the checkbox into queue.json where a later process
            # could mistake it for fresh consent.
            _fresh_attested_job_ids.clear()
            for job in _queue["jobs"]:
                if _state(job) in RUNNABLE_STATES or job.get("consent_revoked"):
                    if job.get("consent_revoked"):
                        job.pop("consent_revoked", None)
                        _requeue(job)
                    job.pop("resume_pending", None)
                    payload = dict(job.get("payload") or {})
                    payload.pop("consent_attested", None)
                    job["payload"] = payload
                    _fresh_attested_job_ids.add(job["id"])
            _save()
        if not any(_state(j) in RUNNABLE_STATES for j in _queue["jobs"]):
            return JSONResponse(status_code=400,
                                content={"message": "nothing left to run — retry or add a job"})
        pause_controller.cancel()
        _queue["running"] = True
        _queue["paused"] = False
        _held.clear()
        # Not persisted (_save writes jobs only): the terminal batch panel's "elapsed" and "this run" boundary.
        _queue["run_started"] = time.time()
        _generation += 1
        gen = _generation
    _runner = threading.Thread(target=_loop, args=(gen,), name="queue-runner", daemon=True)
    _runner.start()
    return _snapshot()


def revoke_project_jobs(project_id: str):
    """Invalidate pending queue authority for a project after consent revocation.

    The queue lock is intentionally acquired before the checkpoint consent lock
    used by the worker. This serializes revoke with worker authorization. Active
    workers are marked so the project route can also stop the in-flight render.
    """
    project_id = str(project_id or "")
    if not project_id:
        return 0
    disabled = 0
    with _lock:
        for job in _queue["jobs"]:
            if str(job.get("project_id") or "") != project_id:
                continue
            payload = dict(job.get("payload") or {})
            payload.pop("consent_attested", None)
            job["payload"] = payload
            _fresh_attested_job_ids.discard(job.get("id"))
            state_value = _state(job)
            if state_value in RUNNABLE_STATES or state_value in ACTIVE_STATES:
                job["consent_revoked"] = True
                if state_value in RUNNABLE_STATES:
                    _set_state(job, "FAILED")
                    job["error"] = "project consent revoked; fresh attestation required"
                    job["finished"] = time.time()
                disabled += 1
        _save()
    return disabled


@router.post("/api/queue/pause")
def queue_pause():
    """Request a pause and report PAUSED only after output is safe."""
    pause = pause_controller.request() if _progress["processing"] else pause_controller.snapshot()
    with _lock:
        _queue["paused"] = True
        current = _find(_queue["current"]) if _queue["current"] else None
    if _progress["processing"]:
        roop_globals.pause = True
        _progress["pause_requested"] = True
        _progress["paused"] = bool(pause["acknowledged"])
        _progress["desc"] = "Paused" if pause["acknowledged"] else "Pause requested..."
    with _lock:
        current = _find(_queue["current"]) if _queue["current"] else None
        if current is not None and _state(current) not in ("CANCEL_REQUESTED", "VERIFYING"):
            _set_state(current, "PAUSED" if pause["acknowledged"] else "PAUSE_REQUESTED", persist=True)
            if pause["acknowledged"] and _set_project_state and current.get("project_id"):
                try:
                    _set_project_state(current["project_id"], "PAUSED")
                except Exception as _degrade_error:
                    _swallowed("routes_queue.py:691", _degrade_error, "fallback continued")
                    pass
        _save()
    return _snapshot()


@router.post("/api/queue/resume")
def queue_resume(payload: dict | None = Body(default=None)):
    refused = _terms_refusal()
    if refused is not None:
        return refused
    # A recovered project must pass the same identity/environment validation as
    # the Projects screen. Never turn a stale queue entry into a silent new run.
    payload = payload if isinstance(payload, dict) else {}
    job_id = str(payload.get("id") or "")
    if job_id:
        with _lock:
            selected = _find(job_id)
            project_id = str(selected.get("project_id") or "") if selected else ""
            selected_state = _state(selected) if selected else ""
        if selected is None:
            return JSONResponse(status_code=404, content={"message": "no such job"})
        attested = payload.get("consent_attested") is True
        consent_checked = False
        if selected_state == "RECOVERABLE" and project_id:
            refused = _project_consent_refusal(
                project_id, payload if attested else {}, "resume")
            if refused is not None:
                return refused
            consent_checked = True
        elif selected_state == "RECOVERABLE" and not attested:
            return JSONResponse(status_code=403, content={
                "message": "Confirm authorization for this recovered job before resuming.",
                "consent_required": True})
        if selected_state == "RECOVERABLE" and project_id and _validate_project is not None:
            try:
                reasons = list(_validate_project(project_id, selected.get("payload") or {},
                                                quick=True) or [])
            except Exception as exc:
                _swallowed("routes_queue.py:713", exc, "fallback continued")
                reasons = [f"checkpoint validation failed: {exc}"]
            if reasons:
                if _set_project_state:
                    _set_project_state(project_id, "RECOVERABLE", "; ".join(reasons))
                return JSONResponse(status_code=409, content={
                    "message": "cannot safely resume this project: " + "; ".join(reasons),
                    "recoverability_error": True,
                    "reasons": reasons,
                })
        if selected_state == "RECOVERABLE":
            return (resume_project_job(project_id, consent_attested=attested,
                                       consent_checked=consent_checked)
                    if project_id and consent_checked else
                    _resume_job(job_id, consent_attested=attested))
    pause_controller.resume()
    with _lock:
        _queue["paused"] = False
        current = _find(_queue["current"]) if _queue["current"] else None
        if current is not None and _state(current) in ("PAUSE_REQUESTED", "PAUSED"):
            _set_state(current, "PROCESSING")
        _save()
    roop_globals.pause = False
    _progress["pause_requested"] = False
    _progress["paused"] = False
    if _progress["processing"]:
        _progress["desc"] = "Resuming..."
    return _snapshot()


def _resume_job(job_id, *, consent_attested=False):
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if consent_attested is not True:
        return JSONResponse(status_code=403, content={
            "message": "Confirm authorization for this recovered job before resuming.",
            "consent_required": True})
    with _lock:
        job = _find(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"message": "no such job"})
        if _state(job) not in RUNNABLE_STATES:
            return JSONResponse(status_code=409, content={"message": "job is not recoverable"})
        _requeue(job)
        _save()
    return _start_queue(consent_attested=consent_attested is True)


def resume_project_job(project_id: str, *, consent_attested=False, consent_checked=False):
    """Make one validated persisted project runnable, without auto-resuming it."""
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if not consent_checked:
        refused = _project_consent_refusal(
            project_id, {"consent_attested": True} if consent_attested is True else {}, "resume")
        if refused is not None:
            return refused
        consent_checked = True
    try:
        import project_checkpoint as pc
        from roop.journal import verify_and_recover_segments
        record = pc.load(project_id)
        checkpoint_data = record.get("checkpoint") or {}
        segs = list(checkpoint_data.get("segments") or [])
        output_dir = (record.get("output") or {}).get("directory") or pc.PROJECTS_DIR
        verified, done, discarded = verify_and_recover_segments(output_dir, segs, discard_truncated_tail=True)
        if discarded:
            checkpoint_data["segments"] = verified
            record["checkpoint"] = checkpoint_data
            pc.save(record)
    except Exception as _re:
        _swallowed("routes_queue:resume_project_job", _re)
    with _lock:
        job = next((item for item in _queue["jobs"]
                    if str(item.get("project_id") or "") == str(project_id)), None)
        if job is None:
            return JSONResponse(status_code=404, content={"message": "project job not found"})
        if _state(job) in ACTIVE_STATES:
            return JSONResponse(status_code=409, content={"message": "project is already processing"})
        _requeue(job)
        job["resume_pending"] = True
        _save()
    return _start_queue(consent_attested=consent_attested is True, consent_checked=True)


def project_is_running(project_id: str) -> bool:
    with _lock:
        return any(str(j.get("project_id") or "") == str(project_id) and _state(j) in ACTIVE_STATES
                   for j in _queue["jobs"])


def mark_project_checkpoint(project_id: str, state_value: str):
    """Persist the queue projection when a writer reaches a safe boundary. A report that arrives after the job was
    cancelled or ended is dropped."""
    with _lock:
        job = next((item for item in _queue["jobs"]
                    if str(item.get("project_id") or "") == str(project_id)), None)
        if job is not None and state_value in JOB_STATES and _state(job) in (
                "PREPARING", "PROCESSING", "PAUSE_REQUESTED", "PAUSED"):
            _set_state(job, state_value)
            _save()


@router.post("/api/queue/cancel")
def queue_cancel(payload: dict = Body(...)):
    """Cancel one queued job, or request cooperative cancellation of the
    current job without changing the state of unrelated jobs."""
    job_id = str(payload.get("id") or "")
    if not job_id:
        return JSONResponse(status_code=400, content={"message": "job id is required"})
    stop_current = False
    with _lock:
        job = _find(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"message": "no such job"})
        current_state = _state(job)
        if current_state in ("COMPLETED", "FAILED", "CANCELLED"):
            return JSONResponse(status_code=409,
                                content={"message": f"job is already {current_state.lower()}"})
        if _state(job) == "VERIFYING":
            return JSONResponse(status_code=409, content={"message": "this job has already finished rendering"})
        job["cancel_requested"] = True
        if _queue["current"] == job_id:
            _cancel_requested.add(job_id)
            _set_state(job, "CANCEL_REQUESTED")
            stop_current = True
        else:
            _set_state(job, "CANCELLED")
            job["error"] = "cancelled before processing"
            job["finished"] = time.time()
        _save()
    if stop_current and _stop_current is not None:
        _stop_current()
    return _snapshot()


@router.post("/api/queue/join")
def queue_join(payload: dict = Body(...)):
    """Concatenate the outputs of several finished jobs into one file.

    This is what makes multi-segment rendering a single deliverable rather than
    N clips: each segment is its own run (the trim range lives on the target,
    so it has to be), and this puts them back together in the order given.

    Stream copy, via the concat demuxer. That is safe precisely BECAUSE the
    segments came from one source through one settings set — same codec, same
    resolution, same rate — which is the one case concat-copy is reliable in. A
    copy that fails is reported rather than silently re-encoded: re-encoding
    would quietly halve the quality of a finished render.
    """
    import subprocess
    from roop.ffmpeg_writer import FFMPEG_BINARY

    ids = [str(i) for i in (payload.get("ids") or [])]
    with _lock:
        jobs = [j for j in (_find(i) for i in ids) if j is not None]
    files = [f for job in jobs for f in (job.get("outputs") or []) if os.path.exists(f)]
    if len(files) < 2:
        return JSONResponse(status_code=400, content={
            "message": "need at least two finished segment outputs to join"})

    exts = {os.path.splitext(f)[1].lower() for f in files}
    if len(exts) > 1:
        return JSONResponse(status_code=400, content={
            "message": f"segments have different formats ({', '.join(sorted(exts))}) "
                       f"— re-render them with one output format"})

    from routes_output import sign_derived, unverified_source
    reason = unverified_source(files)
    if reason:
        return JSONResponse(status_code=409, content={"message": reason})

    out_dir = os.path.dirname(files[0])
    ext = exts.pop()
    stem = str(payload.get("name") or "").strip() or (
        os.path.splitext(os.path.basename(files[0]))[0] + "_joined")
    stem = os.path.basename(stem)                       # never escape the output dir
    dest = os.path.join(out_dir, stem + ext)
    n = 1
    while os.path.exists(dest):                         # never overwrite a render
        dest = os.path.join(out_dir, f"{stem}_{n}{ext}")
        n += 1

    listing = os.path.join(out_dir, f".concat_{uuid.uuid4().hex[:8]}.txt")
    try:
        with open(listing, "w", encoding="utf-8") as fh:
            for f in files:
                # The concat demuxer takes a quoted path with ' escaped.
                fh.write("file '%s'\n" % f.replace("'", r"'\''"))
        cmd = [FFMPEG_BINARY, "-hide_banner", "-y", "-f", "concat", "-safe", "0",
               "-i", listing, "-c", "copy"]
        if dest.lower().endswith((".mp4", ".mov", ".m4v")):
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(dest)
        kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **kwargs)
        if proc.returncode != 0 or not os.path.exists(dest):
            err = (proc.stderr or b"").decode("utf-8", "replace").strip()
            print(f"[Queue Error] ffmpeg concat failed (exit {proc.returncode}):\n{err}", flush=True)
            return JSONResponse(status_code=500, content={
                "message": f"ffmpeg concat failed (exit {proc.returncode}): {err[:200]}"})
    except Exception as e:
        _swallowed("routes_queue.py:863", e, "fallback continued")
        return JSONResponse(status_code=500, content={"message": str(e)})
    finally:
        try:
            os.remove(listing)
        except OSError:
            pass

    try:
        sign_derived([dest], str((jobs[0].get("payload") or {}).get("swap_model") or "unknown"), sources=files)
    except RuntimeError as exc:
        return JSONResponse(status_code=500, content={"message": f"joined, but it could not be signed: {exc}"})

    _say(f"[Queue] joined {len(files)} segment(s) -> {os.path.basename(dest)}")
    url = f"/outputs/{os.path.basename(dest)}"; return {"path": url, "url": url, "name": os.path.basename(dest), "absolute_path": dest, "segments": len(files)}


# ── Segment custody: chunk matrix, per-chunk re-render, join now ─────────────
# A split render is N jobs (see `_segment_spec_for`); these three routes are the user's handle on the
# set: what every slice is doing and where its file is, a way to redo ONE slice (it overwrites only
# its own `.segments/<group>/seg_NNNN_*.mp4`, never a sibling), and a join that can be asked for at
# any time and that checks what it produced.

_RERENDERABLE = ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED", "RECOVERABLE")


def _segment_groups_snapshot():
    from roop import segment_output
    out_dir = roop_globals.output_path or ""      # unset until startup picks one
    with _lock:
        groups = {}
        for job in _queue["jobs"]:
            spec = _segment_spec_for(job)
            if spec is None or job.get("repair"):
                continue
            path = _segment_path(job, spec)
            try:
                size = os.path.getsize(path) if os.path.isfile(path) else 0
            except OSError:
                size = 0
            g = groups.setdefault(spec.group, {
                "group": spec.group, "target_name": job.get("target_name") or "",
                "target_media_id": job.get("target_media_id") or "", "count": spec.count,
                "segments": [], "_job": job, "_ext": os.path.splitext(path)[1]})
            progress = job.get("progress") or {}
            g["segments"].append({
                "index": spec.index, "job_id": job["id"], "state": _state(job),
                "label": job.get("label") or "", "start_frame": spec.start_frame, "end_frame": spec.end_frame,
                "frames": spec.end_frame - spec.start_frame + 1, "name": os.path.basename(path),
                "exists": size > 0, "bytes": size, "error": job.get("error") or "",
                "fraction": float(progress.get("fraction") or 0.0)})
        result = []
        for g in groups.values():
            g["segments"].sort(key=lambda s: s["index"])
            job, ext = g.pop("_job"), g.pop("_ext")
            stem = segment_output.safe_stem(g["target_name"] or "output")
            joined = segment_output.joined_path(out_dir, stem, ext or ".mp4")
            segs = g["segments"]
            complete = len(segs) >= g["count"] and all(s["state"] == "COMPLETED" and s["exists"] for s in segs)
            gj = job.get("group_join")
            g.update({
                "completed": sum(1 for s in segs if s["state"] == "COMPLETED"),
                "present": len(segs),
                "can_join": complete,
                "join_blocked": None if complete else (
                    f"{g['count'] - len(segs)} slice(s) missing from the queue" if len(segs) < g["count"]
                    else "slice(s) " + ", ".join(str(s["index"]) for s in segs
                                                 if not (s["state"] == "COMPLETED" and s["exists"]))
                    + " not finished"),
                "joined": {"name": os.path.basename(joined), "exists": os.path.isfile(joined),
                           "url": f"/outputs/{os.path.basename(joined)}" if os.path.isfile(joined) else "",
                           "result": gj},
            })
            result.append(g)
        return result


@router.get("/api/queue/segments")
def queue_segments():
    return {"groups": _segment_groups_snapshot()}


def _orphan_segment_dirs():
    """`.segments/<folder>` entries no queued split refers to (its jobs were removed or cleared).
    Nothing can join them from the app any more; they only take disk space."""
    from roop import segment_output
    root = os.path.join(roop_globals.output_path or "", segment_output.SEGMENTS_DIRNAME)
    if not roop_globals.output_path or not os.path.isdir(root):
        return []
    with _lock:
        live = set()
        for job in _queue["jobs"]:
            spec = _segment_spec_for(job)
            if spec is not None:
                live.add(segment_output.safe_group_id(spec.group))
    out = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if name in live or not os.path.isdir(path) or os.path.islink(path):
            continue
        files = [os.path.join(base, f) for base, _, names in os.walk(path) for f in names]
        out.append({"name": name, "files": len(files), "bytes": sum(os.path.getsize(f) for f in files),
                    "modified": os.path.getmtime(path)})
    return out


@router.get("/api/queue/segments/orphans")
def queue_segment_orphans():
    return {"orphans": _orphan_segment_dirs()}


@router.post("/api/queue/segments/orphans/delete")
def queue_segment_orphans_delete(payload: dict = Body(...)):
    """Delete the named leftover slice folders. Only names the listing currently reports are touched."""
    from roop import segment_output
    if _queue["running"]:
        return JSONResponse(status_code=409, content={"message": "stop the queue before deleting slice files"})
    wanted = {str(n) for n in (payload.get("names") or [])}
    removed, failed = [], []
    for row in _orphan_segment_dirs():
        if row["name"] not in wanted:
            continue
        path = os.path.join(roop_globals.output_path, segment_output.SEGMENTS_DIRNAME, row["name"])
        shutil.rmtree(path, ignore_errors=True)
        (failed if os.path.exists(path) else removed).append(row["name"])
    return {"removed": removed, "failed": failed, "orphans": _orphan_segment_dirs()}


@router.post("/api/queue/segments/rerender")
def queue_segment_rerender(payload: dict = Body(...)):
    """Queue ONE slice again. Its file is replaced when it finishes, no other slice is touched, and
    when the whole split is complete again it is re-joined (`_join_if_group_done`). `start: true`
    also starts the runner if it is idle."""
    start_requested = bool(payload.get("start"))
    with _lock:
        queue_running = bool(_queue["running"])
    if start_requested or queue_running:
        if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
            return JSONResponse(status_code=403, content={
                "message": "Confirm authorization for this slice and its target, person and source before re-rendering.",
                "consent_required": True})
        refused = _terms_refusal()
        if refused is not None:
            return refused

    job_id = str(payload.get("id") or "")
    with _lock:
        job = _find(job_id)
        if job is None or _segment_spec_for(job) is None:
            return JSONResponse(status_code=404, content={"message": "no such segment job"})
        if job_id == _queue["current"] or _state(job) not in _RERENDERABLE:
            return JSONResponse(status_code=409, content={
                "message": f"slice is {_state(job).lower()}; it can be re-rendered once it has finished or failed"})
        spec = _segment_spec_for(job)
        group = [j for j in _queue["jobs"] if (_segment_spec_for(j) or spec).group == spec.group
                 and _segment_spec_for(j) is not None]
        _set_state(job, "QUEUED")
        job.update({"error": "", "started": 0.0, "finished": 0.0, "progress": _empty_progress(),
                    "cancel_requested": False, "outputs": []})
        for j in group:
            j.pop("group_join", None)           # the old join no longer describes the set
        _save()
    if start_requested and not _queue["running"]:
        start_result = queue_start({"consent_attested": True})
        if getattr(start_result, "status_code", None) is not None:
            return start_result
    return {"queue": _snapshot(), "groups": _segment_groups_snapshot()}


@router.post("/api/queue/segments/join")
def queue_segments_join(payload: dict = Body(...)):
    """Join a split's slices now: lossless concat, the source's own audio stream when the slices cover
    the whole source, then a duration check of the joined video (reported in `verify`)."""
    group = str(payload.get("group") or "")
    result = _join_group(group)
    if result.get("skipped") == "unknown_group":
        return JSONResponse(status_code=404, content={"message": result["error"]})
    if result.get("skipped"):
        return JSONResponse(status_code=409, content={"message": result["error"], "waiting": result.get("waiting")})
    if not result.get("ok"):
        return JSONResponse(status_code=500, content={"message": result.get("error", "join failed"),
                                                      "segments": result.get("segments")})
    name = os.path.basename(result["output"])
    return {**result, "name": name, "url": f"/outputs/{name}", "groups": _segment_groups_snapshot()}


@router.post("/api/queue/stop")
def queue_stop():
    """Stop the batch AND whatever it is rendering. Without the second half the
    runner would sit blocked in _run_swap until the current job finished on its
    own, so 'Stop queue' would appear to do nothing for the next hour."""
    current_id = None
    with _lock:
        _queue["running"] = False
        _queue["paused"] = False
        current_id = _queue["current"]
        if current_id:
            current = _find(current_id)
            if current is not None:
                current["cancel_requested"] = True
                _cancel_requested.add(current_id)
        _save()
    if _progress["processing"] and _stop_current is not None:
        _stop_current()
    return _snapshot()
