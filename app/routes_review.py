"""The review workbench: what finished renders left open, what a person decided, and putting one range right.

A repair never touches the finished file it repairs. It renders (or restores) the range as an ordinary queue job and joins it
into a new file, in which every frame outside the range is proven to be the old one (roop/range_repair.py).
"""
from __future__ import annotations

import os
import shutil

import cv2
from fastapi import APIRouter, Body, Response
from fastapi.responses import JSONResponse
import numpy as np

from project_checkpoint import file_identity
import review_store as store
from review_store import ReviewError
import routes_queue
from roop import range_repair, segment_output, trajectory_cache
from roop.degrade import swallowed as _swallowed
import roop.globals as roop_globals
from roop.range_repair import RepairError

router = APIRouter()

# Injected by api.py
list_files_process = None
_ensure_target_media_id = None
_sign = None                # api._commit_output_provenance
_note_output = None         # api._record_last_output

SETTINGS_LEFT_OUT = ("path", "mask", "request", "selection", "generation", "index", "consent", "project", "_id")


def _answered(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except ReviewError as exc:
        return JSONResponse(status_code=exc.status, content={"message": str(exc)})
    except RepairError as exc:
        return JSONResponse(status_code=409, content={"message": str(exc)})


def _settings(payload):
    return {key: value for key, value in (payload or {}).items()
            if isinstance(value, (str, int, float, bool)) and not key.startswith("_") and not any(w in key for w in SETTINGS_LEFT_OUT)}


# -- what a render leaves here
def record(payload, *, project=None, changed_after=""):
    """Store what the render that just ended left open. Called by api._run_swap; never fails a finished render."""
    if str(getattr(getattr(roop_globals, "_segment_spec", None), "group", "")).startswith("repair-"):
        return              # finish_repair reads it
    for entry in getattr(roop_globals, "last_face_ledgers", None) or []:
        try:
            _record(entry, payload, project or {}, changed_after)
        except Exception as exc:
            _swallowed("routes_review.py:record", exc, "this video has no review")


def _record(entry, payload, project, changed_after):
    if "output" not in entry:
        return              # stopped before its file was finished
    ledger, report, path = entry["ledger"], entry["report"], entry["output"]
    first, frames = entry["frame_start"] + 1, report["frames"]
    target = (project.get("inputs") or {}).get("target") or {}
    if not target.get("sha256") or os.path.normcase(os.path.abspath(target.get("path") or "")) != os.path.normcase(os.path.abspath(entry["source"])):
        target = file_identity(entry["source"])
    items = store.items_of(ledger, first, frames)
    why = ""
    if not path:
        items.append(("qc", "export_failure", "the finished file did not pass its check", None, first, first))
        why = "there is no finished file"
    elif getattr(roop_globals, "_segment_spec", None) is not None:
        why = "this is one slice of a split render; render the slice again under Segments"
    elif changed_after:
        why = f"the finished file was {changed_after} after the swap"
    elif os.path.splitext(path)[1].lower() not in range_repair.CONTAINERS:
        why = "only mp4 and mov files can be repaired"
    stream = range_repair.stream_of(entry["source"])
    store.create(
        size=[stream["width"], stream["height"]], job_id=str(project.get("id") or "") or "render", generation=int(ledger.generation or 0),
        target={key: target.get(key) for key in ("path", "name", "size", "mtime_ns", "sha256")},
        output=file_identity(path) if path else {"path": "", "name": report["video"]},
        first_frame=first, frames=frames, fps=entry["fps"], items=items, boxes=store.boxes_of(ledger, first),
        not_selected=store._not_selected(ledger), unrepairable=why, plan_hash=str(getattr(roop_globals, "_render_plan_hash", "") or ""),
        encoder={"codec": roop_globals.video_encoder, "quality": roop_globals.video_quality,
                 "lut": bool(getattr(roop_globals, "lut_path", None))},
        settings=_settings(payload))


# -- reading
@router.get("/api/reviews")
def reviews(id: str = ""):
    if id:
        return _answered(lambda: store.public(store.load(id)))
    return {"reviews": [store.public(r, events=False) for r in store.records()], "keep": store.KEEP}


@router.get("/api/reviews/faces")
def review_faces(id: str, frame: int):
    return _answered(lambda: {"faces": [dict(zip(("track", "status", "x0", "y0", "x1", "y1", "protected"), row))
                                        for row in store.faces(id).get(str(frame), [])]})


@router.get("/api/reviews/frame")
def review_frame(id: str, frame: int, view: str = "output", width: int = 960):
    """One frame of the source clip or of the finished file as a JPEG, or where the two differ. Read from the files, never stored."""
    return _answered(_frame, id, frame, view, width)


def _frame(review_id, frame, view, width):
    review = store.load(review_id)
    if view not in ("original", "output", "diff") or not review["first_frame"] <= frame < review["first_frame"] + review["frames"]:
        raise ReviewError(400, "no such frame or view")
    if view != "original" and "more frames" in review["unrepairable"]:
        raise ReviewError(409, "the finished file has other frames than the clip, so they cannot be compared one by one")
    before = _picture(review["target"], frame) if view != "output" else None
    after = _picture(review["output"], frame - review["first_frame"] + 1) if view != "original" else None
    picture = before if after is None else after if before is None else _difference(before, after)
    height, full = picture.shape[:2]
    width = max(160, min(int(width), full, 1920))
    if width < full:
        picture = cv2.resize(picture, (width, max(1, round(height * width / full))), interpolation=cv2.INTER_AREA)
    done, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not done:
        raise ReviewError(500, "the frame could not be shown")
    return Response(jpeg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _picture(identity, number):
    from roop.capturer import get_video_frame
    if not identity.get("path") or not store.same_file(identity):
        raise ReviewError(410, f"{identity.get('name') or 'the file'} is gone or was changed since this render")
    picture = get_video_frame(identity["path"], number)
    if picture is None:
        raise ReviewError(500, "the frame could not be read")
    return picture


def _difference(before, after):
    """The original in dim grey with every changed pixel in magenta; small changes are the encoder's."""
    if before.shape != after.shape:
        before = cv2.resize(before, (after.shape[1], after.shape[0]), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)[..., None] * 0.35
    amount = np.clip((cv2.absdiff(before, after).max(axis=2, keepdims=True).astype(np.float32) - 6) / 24, 0, 1)
    return (grey * (1 - amount) + np.float32([255, 60, 255]) * amount).astype(np.uint8)


# -- deciding
@router.post("/api/reviews/resolve")
def review_resolve(payload: dict = Body(...)):
    return _answered(lambda: store.public(store.resolve(str(payload.get("id") or ""), payload.get("revision"), payload.get("seqs"),
                                                        payload.get("resolution"))))


@router.get("/api/reviews/export")
def review_export(id: str):
    return _answered(lambda: store.export(store.load(id)))


@router.post("/api/reviews/delete")
def review_delete(payload: dict = Body(...)):
    if payload.get("all") is True:
        return {"deleted": store.delete()}
    return _answered(lambda: {"deleted": store.delete(str(payload.get("id") or ""))})


# -- repairing one range
def _prepare(review_id, revision, seq):
    """(record, what to do, what to replace and render), or why it cannot be done."""
    review = store.load(review_id)
    if type(revision) is not int or revision != review["revision"]:
        raise ReviewError(409, "this review changed since it was opened; look at it again")
    log = store.log_of(review)
    if type(seq) is not int or not 1 <= seq <= len(log) or log[seq - 1].kind == "correction":
        raise ReviewError(400, "no such item in this review")
    event, answer = log[seq - 1], store.answers(log).get(seq)
    mode = {"approved_selection": "swap", "original": "original"}.get(answer)
    if mode is None:
        raise ReviewError(409, "decide first whether this range should be swapped or put back to the original")
    if review["unrepairable"]:
        raise ReviewError(409, f"This video cannot be repaired: {review['unrepairable']}.")
    if mode == "original" and review["encoder"].get("lut"):
        raise ReviewError(409, "This video was graded with a LUT, so original frames would not match their neighbours.")
    for identity, what in ((review["output"], "The finished video"), (review["target"], "The source clip")):
        if not store.same_file(identity):
            raise ReviewError(409, f"{what} is gone or was changed since this render, so nothing can be put into it.")
    first = review["first_frame"]
    count, keys = range_repair.keyframes(review["output"]["path"])
    if count != review["frames"]:
        raise ReviewError(409, "The finished video has other frames than the render wrote.")
    ranges = range_repair.plan(count, keys, event.frame - first, event.last_frame - first)
    if mode == "original":
        ranges["render"] = ranges["owned"]
    return review, event, mode, ranges


def _loaded(review, chosen=""):
    """The id of the loaded clip this review is about, `chosen` if that is one. By content: ids are given out anew after every load."""
    same = [str(_ensure_target_media_id(entry)) for entry in list_files_process or [] if store.same_file({**review["target"], "path": entry.filename})]
    if not same:
        raise ReviewError(409, f"Load “{review['target']['name']}” in the Studio first.")
    return chosen if chosen in same else same[0]


def _describe(review, mode, ranges, payload=None):
    first = review["first_frame"]
    shown = {key: [first + a, first + b - 1] for key, (a, b) in ranges.items()}
    changed = []
    if mode == "swap" and payload is not None:
        now = _settings(payload)
        changed = sorted(key for key in now.keys() & review["settings"].keys() if now[key] != review["settings"][key])
    return {"mode": mode, **shown, "whole": ranges["owned"] == (0, review["frames"]), "changed_settings": changed}


@router.post("/api/reviews/plan")
def review_plan(payload: dict = Body(...)):
    """What a repair of this item would replace and render. Nothing is started."""
    def plan():
        review, _, mode, ranges = _prepare(str(payload.get("id") or ""), payload.get("revision"), payload.get("seq"))
        _loaded(review)
        return _describe(review, mode, ranges, ((payload.get("job") or {}).get("payload")))
    return _answered(plan)


@router.post("/api/reviews/repair")
def review_repair(payload: dict = Body(...)):
    """Queue the repair of one answered item. A swap uses the job the Studio builds now, and needs the person's own confirmation."""
    return routes_queue._once("review_repair", payload, lambda body: _answered(_repair, body))


def _repair(payload):
    review, event, mode, ranges = _prepare(str(payload.get("id") or ""), payload.get("revision"), payload.get("seq"))
    job = payload.get("job") if mode == "swap" else {}
    chosen = str(job.get("target_media_id") or "") if isinstance(job, dict) else ""
    media = _loaded(review, chosen)
    if mode == "swap":
        if payload.get("consent_attested") is not True:
            return JSONResponse(status_code=403, content={
                "message": "Confirm authorization for this target, person and source before rendering the range again.", "consent_required": True})
        refused = routes_queue._terms_refusal()
        if refused is not None:
            return refused
        error = routes_queue._validate_job_payload(job) or (None if (job or {}).get("payload") else "nothing is chosen in the Studio")
        if error:
            raise ReviewError(400, error)
        if chosen != media:
            raise ReviewError(409, f"The Studio has another clip open. Open “{review['target']['name']}” there first.")
    first, (lo, hi), (start, end) = review["first_frame"], ranges["owned"], ranges["render"]
    queued = routes_queue._normalize_job({
        **job, "target_name": review["target"]["name"], "target_media_id": media, "frame_start": first + start, "frame_end": first + end - 1,
        "project_id": "", "label": f"Repair of frames {event.frame}–{event.last_frame}"})
    queued["segment"] = {"group": f"repair-{queued['id']}", "index": 1, "count": 1, "cuts": [lo - start, hi - start]}
    queued["repair"] = {"review": review["id"], "mode": mode, "owned": [lo, hi], "skip": lo - start,
                        "wanted": [event.frame - first, event.last_frame - first + 1]}
    answer = routes_queue.queue_repair(queued, attested=mode == "swap")
    return answer if isinstance(answer, JSONResponse) else {**_describe(review, mode, ranges, queued["payload"]), **answer}


def restore_original(job, keep_going):
    """Queue worker: encode the range with the original frames where they were asked for and the finished video's own beside them."""
    review, repair = _still_valid(job), job["repair"]
    path = segment_output.segment_destination(roop_globals.output_path, routes_queue._segment_spec_for(job), ".mp4")
    encoder = review["encoder"]
    return path if range_repair.original_range(
        review["target"]["path"], review["output"]["path"], review["first_frame"] - 1, tuple(repair["owned"]), tuple(repair["wanted"]),
        path, review["fps"], encoder["codec"], encoder["quality"], keep_going) else None


def _still_valid(job):
    review = store.load(job["repair"]["review"])
    if not store.same_file(review["output"]) or not store.same_file(review["target"]):
        raise ReviewError(409, "the finished video or its clip changed since this repair was queued")
    return review


def finish_repair(job, piece, stopped):
    """Queue worker: put the new range in, sign the new file, and open a review for it. Returns its path, or None when `stopped()`."""
    review, repair = _still_valid(job), job["repair"]
    lo, hi = repair["owned"]
    stem, ext = os.path.splitext(review["output"]["path"])
    number, output = 1, f"{stem}_repaired{ext}"
    while os.path.exists(output):
        number += 1
        output = f"{stem}_repaired{number}{ext}"
    range_repair.splice(review["output"]["path"], piece, output, (lo, hi), repair["skip"])
    settings = _settings(job.get("payload")) if repair["mode"] == "swap" else review["settings"]
    signed = False
    try:
        if not stopped():
            _sign([output], {"swap_model": settings.get("swap_model", "unknown")})
            signed = not stopped()
    finally:
        if not signed:          # unsigned or stopped: nothing is published; the finished video is still there
            for path in (output, output + ".provenance.json"):
                if os.path.exists(path):
                    os.remove(path)
    if not signed:
        return None
    if repair["mode"] == "swap":
        at = review["first_frame"] - 1          # counted from 1 here, from 0 by the decoder
        trajectory_cache.patch_active(at + lo, at + hi)
    try:
        _record_repair(review, repair, output, settings, job)
    except Exception as exc:
        _swallowed("routes_review.py:finish_repair", exc, "the repaired video has no review")
    shutil.rmtree(segment_output.segments_dir(roop_globals.output_path, job["segment"]["group"]), ignore_errors=True)
    if _note_output is not None and os.path.samefile(os.path.dirname(output), roop_globals.output_path):
        _note_output()
    return output


def _record_repair(review, repair, output, settings, job):
    first = review["first_frame"]
    lo, hi = (first + at for at in (repair["owned"] if repair["mode"] == "swap" else repair["wanted"]))
    log = store.log_of(review)
    given = store.answers(log)
    # An item that reaches into the range keeps what lies outside it, with its answer.
    items = [(e.kind, e.reason, e.detail, None if e.track == "untracked" else e.track, a, b, given.get(e.seq, ""))
             for e in log if e.kind != "correction" and e.reason != "export_failure"
             for a, b in ((e.frame, min(e.last_frame, lo - 1)), (max(e.frame, hi), e.last_frame)) if a <= b]
    boxes = {frame: rows for frame, rows in store.faces(review["id"]).items() if not lo <= int(frame) < hi}
    entries = getattr(roop_globals, "last_face_ledgers", None) or [] if repair["mode"] == "swap" else []
    generation = review["generation"]
    if entries:
        ledger, begin, count = entries[-1]["ledger"], entries[-1]["frame_start"] + 1, entries[-1]["report"]["frames"]
        generation = max(generation, int(ledger.generation or 0))
        items += [(kind, reason, detail, track, max(a, lo), min(b, hi - 1))
                  for kind, reason, detail, track, a, b in store.items_of(ledger, begin, count) if max(a, lo) <= min(b, hi - 1)]
        boxes.update({frame: rows for frame, rows in store.boxes_of(ledger, begin).items() if lo <= int(frame) < hi})
    items.sort(key=lambda item: (item[0] == "qc", item[4], str(item[3])))
    store.create(job_id=str(job.get("project_id") or "") or review["job_id"], generation=generation, target=review["target"],
                 output=file_identity(output), first_frame=first, frames=review["frames"], fps=review["fps"], items=items, boxes=boxes,
                 not_selected=review.get("not_selected", 0), parent=review["id"], encoder=review["encoder"], settings=settings,
                 size=review.get("size"), plan_hash="", replaced=[lo, hi - 1])
