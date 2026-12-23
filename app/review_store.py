"""What each finished render left open and what a person decided about it, kept until it is deleted.

One JSON record per rendered video in app/reviews/, plus the face boxes the render saw. No picture, embedding or person's name
is stored. The local paths in a record never leave this module's callers; `export` leaves names out as well.
Frames are 1-based frames of the source clip, as everywhere in the UI.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
import json
import os
import re
import threading
import time
import uuid

from project_checkpoint import _atomic_write, file_identity
from roop import face_ledger
from roop.degrade import swallowed as _swallowed
from roop.quality_event import QualityStatus as S
from roop.review_events import append_event, make_event, review_queue
from roop.timeline_tracks import frames_to_ranges

SCHEMA = "roop.review.v1"
REVIEWS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reviews")
KEEP = 50               # records; the oldest go first
MAX_EVENTS = 2000       # per render; what does not fit is counted, never dropped silently
NOT_RECORDED = "rendered before a restart, so nothing is known about its faces"
_ID = re.compile(r"[0-9a-f]{12}")
_REASON = {S.OCCLUSION: "protected_occlusion", S.AMBIGUOUS_ID: "target_ambiguity", S.STALE_GENERATION: "track_reset",
           S.UNQUALIFIED_ALIGNMENT: "observation_uncertainty", S.INVALID_OUTPUT: "candidate_reference_diff"}
_UNSEEN = {"coasted", "imputed", "unknown", "visibility_state_unavailable"}     # nothing covered the face; it was not observed
ANSWERS = {"qc": ("approved_selection", "original", "reopened"), "review": ("approved_selection", "abstain", "reopened")}
_lock = threading.RLock()


class ReviewError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _path(review_id, suffix=".json"):
    if not isinstance(review_id, str) or not _ID.fullmatch(review_id):
        raise ReviewError(404, "no such review")
    return os.path.join(REVIEWS_DIR, review_id + suffix)


def _read(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise ReviewError(404, "no such review") from None
    except (OSError, ValueError) as exc:
        raise ReviewError(500, f"the review could not be read: {exc}") from exc


def load(review_id):
    record = _read(_path(review_id))
    if record.get("schema") != SCHEMA:
        raise ReviewError(409, "this review was written by another version")
    return record


def faces(review_id):
    """{frame: [[track, status, x0, y0, x1, y1, protected pixels]]} of every face the render saw."""
    return _read(_path(review_id, ".faces.json"))


def log_of(record):
    log = ()
    for event in record["events"]:
        log = append_event(log, make_event(**{**event, "timebase": Fraction(event["timebase"])}))
    return log


def _dump(log):
    return [{**asdict(event), "timebase": str(event.timebase)} for event in log]


def answers(log):
    """{seq of an item: its latest answer}; an item that was opened again has none."""
    given = {e.ref_seq: e.resolution for e in log if e.kind == "correction"}
    return {seq: answer for seq, answer in given.items() if answer != "reopened"}


def _reason(row):
    return "observation_uncertainty" if row.reason in _UNSEEN else _REASON.get(row.status, "missed_eligible_frame")


def items_of(ledger, first, count):
    """[(kind, reason, detail, track, first frame, last frame)]: what was left alone and may be wrong, then every swapped span."""
    left, swapped = {}, {}
    for frame, row in face_ledger._review_rows(ledger.frames):
        left.setdefault((_reason(row), row.reason, row.track), set()).add(frame)
    for frame, rows in ledger.frames.items():
        for row in rows:
            if row.status is S.APPLIED_UNVERIFIED:
                swapped.setdefault((row.track, row.source), set()).add(frame)
    unknown = [frame for frame in range(count) if frame not in ledger.frames]
    if unknown:
        left["observation_uncertainty", NOT_RECORDED, None] = unknown
    out = []
    for kind, groups in (("review", left), ("qc", {("candidate_reference_diff", source, track): hits
                                                   for (track, source), hits in swapped.items()})):
        for (reason, detail, track), hits in groups.items():
            if kind == "qc":
                detail = "swapped" if detail is None else f"swapped with source {detail + 1}"
            out += [(kind, reason, detail, track, first + a, first + b) for a, b in frames_to_ranges(hits)]
    return sorted(out, key=lambda item: (item[0] == "qc", item[4], str(item[3])))


def boxes_of(ledger, first):
    return {str(first + frame): [[row.track, row.status.value, *map(int, row.box), int(row.protected)] for row in rows if len(row.box) == 4]
            for frame, rows in sorted(ledger.frames.items()) if any(len(row.box) == 4 for row in rows)}


def _not_selected(ledger):
    """Faces of people nobody chose, left alone as they should be."""
    flagged = {(frame, row.track, row.box) for frame, row in face_ledger._review_rows(ledger.frames)}
    return sum(row.status is S.NO_TARGET and row.reason != face_ledger.DUPLICATE and (frame, row.track, row.box) not in flagged
               for frame, rows in ledger.frames.items() for row in rows)


def create(*, job_id, generation, target, output, first_frame, frames, fps, items, boxes, not_selected=0, **facts):
    """Store the record of one rendered video. `items` as from `items_of`; an answer may follow as a seventh value."""
    rate = Fraction(float(fps or 30)).limit_denominator(1001)
    kept, log = items[:MAX_EVENTS], ()
    for kind, reason, detail, track, start, end, *_ in kept:
        log = append_event(log, make_event(len(log) + 1, kind, job_id, generation, start, 1 / rate, _track(track), reason,
                                           last_frame=end, detail=detail))
    for ref, item in enumerate(kept, 1):
        if len(item) > 6 and item[6]:
            log = append_event(log, _answer(log, log[ref - 1], item[6]))
    record = {"schema": SCHEMA, "id": uuid.uuid4().hex[:12], "created": time.time(), "revision": 1, "job_id": job_id,
              "generation": generation, "target": target, "output": output, "first_frame": first_frame, "frames": frames,
              "fps": float(rate), "not_selected": not_selected, "left_out": len(items) - len(kept), "parent": "", "unrepairable": "",
              **facts, "events": _dump(log)}
    with _lock:
        os.makedirs(REVIEWS_DIR, exist_ok=True)
        _atomic_write(_path(record["id"], ".faces.json"), boxes)
        _atomic_write(_path(record["id"]), record)
        for old in _records()[KEEP:]:
            delete(old["id"])
    return record


def _track(track):
    return "untracked" if track is None else str(track)


def _answer(log, event, resolution):
    return make_event(len(log) + 1, "correction", event.job_id, event.generation, event.frame, event.timebase, event.track,
                      event.reason, resolution, event.seq)


def resolve(review_id, revision, seqs, resolution):
    """Write down what a person decided. Refused when the record is no longer the one they were looking at."""
    with _lock:
        record = load(review_id)
        if type(revision) is not int or revision != record["revision"]:
            raise ReviewError(409, "this review changed since it was opened; look at it again")
        log = log_of(record)
        if not isinstance(seqs, list) or not seqs or len(set(map(str, seqs))) != len(seqs):
            raise ReviewError(400, "choose at least one item, each once")
        for seq in seqs:
            if type(seq) is not int or not 1 <= seq <= len(record["events"]) or log[seq - 1].kind == "correction":
                raise ReviewError(400, "no such item in this review")
            if resolution not in ANSWERS[log[seq - 1].kind] or log[seq - 1].reason == "export_failure":
                raise ReviewError(400, "that answer does not fit this item")
            log = append_event(log, _answer(log, log[seq - 1], resolution))
        record.update(events=_dump(log), revision=record["revision"] + 1)
        _atomic_write(_path(review_id), record)
        return record


def _records():
    found = []
    for name in os.listdir(REVIEWS_DIR) if os.path.isdir(REVIEWS_DIR) else []:
        if name.endswith(".json") and _ID.fullmatch(name[:-5]):
            try:
                found.append(load(name[:-5]))
            except ReviewError as exc:
                _swallowed("review_store.py:records", exc, "one unreadable review is not listed")
    return sorted(found, key=lambda record: -record["created"])


def records():
    with _lock:
        return _records()


def delete(review_id=None):
    """Forget one review, or all of them. The videos stay."""
    with _lock:
        ids = [review_id] if review_id is not None else [
            name[:-5] for name in (os.listdir(REVIEWS_DIR) if os.path.isdir(REVIEWS_DIR) else [])
            if name.endswith(".json") and _ID.fullmatch(name[:-5])]
        gone = 0
        for one in ids:
            path = _path(one)
            if os.path.isfile(path):
                os.remove(path)
                gone += 1
            if os.path.isfile(_path(one, ".faces.json")):
                os.remove(_path(one, ".faces.json"))
        if review_id is not None and not gone:
            raise ReviewError(404, "no such review")
        return gone


def _share(part, whole):
    return round(part / whole, 4) if whole else None


def metrics(record, log=None):
    """Counts of faces times frames. Only faces the render saw can be counted; None means there was nothing to divide by."""
    log = log if log is not None else log_of(record)
    given = answers(log)
    n = dict.fromkeys(("accepted", "wrong", "swapped", "missed", "rightly_left", "unknown"), 0)
    items = [e for e in log if e.kind != "correction" and e.reason != "export_failure"]
    for event in items:
        size, answer = event.last_frame - event.frame + 1, given.get(event.seq)
        if event.kind == "qc":
            n["swapped"] += size
            n["accepted"] += size * (answer == "approved_selection")
            n["wrong"] += size * (answer == "original")
        elif event.detail == NOT_RECORDED:
            n["unknown"] += size
        else:
            n["rightly_left" if answer == "abstain" else "missed"] += size
    eligible = n["swapped"] - n["wrong"] + n["missed"]
    ineligible = record.get("not_selected", 0) + n["rightly_left"] + n["wrong"]
    return {"items": len(items), "answered": sum(e.seq in given for e in items),
            "eligible": eligible, "accepted": n["accepted"], "coverage": _share(n["accepted"], eligible),
            "left_alone_eligible": n["missed"], "abstention_eligible": _share(n["missed"], eligible),
            "ineligible": ineligible, "abstention_ineligible": _share(ineligible - n["wrong"], ineligible),
            "false_additions": n["wrong"], "unknown_frames": n["unknown"]}


def public(record, events=True):
    """A record as the UI sees it: names, no folders."""
    log = log_of(record)
    given = answers(log)
    output = record["output"]
    view = {key: record[key] for key in ("id", "created", "revision", "generation", "first_frame", "frames", "fps", "parent",
                                         "unrepairable", "left_out")}
    view.update(size=record.get("size") or [0, 0], target={"name": record["target"].get("name", "")},
                output={"name": output["name"], "exists": bool(output["path"]) and os.path.isfile(output["path"])},
                open=len(review_queue(tuple(e for e in log if e.kind != "qc" or e.reason == "export_failure"))),
                metrics=metrics(record, log))
    if events:
        view["events"] = [{"seq": e.seq, "kind": e.kind, "frame": e.frame, "last_frame": e.last_frame, "track": e.track,
                           "reason": e.reason, "detail": e.detail, "seconds": float((e.frame - 1) * e.timebase),
                           "answer": given.get(e.seq, ""), "answers": [] if e.reason == "export_failure" else ANSWERS[e.kind][:2]}
                          for e in log if e.kind != "correction"]
    return view


def export(record):
    """What a person can hand to someone else: decisions, counts and hashes, without a name, a folder or a picture."""
    return {"schema": SCHEMA, "review": record["id"], "revision": record["revision"], "created": record["created"],
            "output_sha256": record["output"].get("sha256"), "source_clip_sha256": record["target"].get("sha256"),
            "plan_hash": record.get("plan_hash", ""), "frames": record["frames"], "fps": record["fps"],
            "events": [{**e, "job_id": ""} for e in record["events"]], "left_out": record["left_out"], "metrics": metrics(record),
            "identity_verified": False}


def same_file(identity):
    """Whether the file on disk still is the one written down. Hashed only when its size or time say it may not be."""
    try:
        stat = os.stat(identity["path"])
        if (stat.st_size, stat.st_mtime_ns) == (identity["size"], identity.get("mtime_ns")):
            return True
        return stat.st_size == identity["size"] and file_identity(identity["path"])["sha256"] == identity["sha256"]
    except (OSError, KeyError):
        return False
