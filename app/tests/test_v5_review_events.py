"""P6C: what a render left open can be found, judged and repaired later, and a repair changes only its own range."""
import os
import subprocess
import sys

import numpy as np
import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP not in sys.path:
    sys.path.insert(0, APP)

import roop.globals  # noqa: E402
from roop import mp4_timing, range_repair, segment_output, segment_writer  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary, ffprobe_binary  # noqa: E402
from tests.test_p6b_job_recovery import SIZE, frames_of, picture  # noqa: E402

COUNT = 200         # of the finished video, a keyframe every 50


def encode(path, numbers, *options, audio=True):
    """A clip whose frame says its number, with B-frames as x264 writes them."""
    silent = ["-map", "0:v"] if not audio else ["-map", "0:v", "-map", "1:a", "-c:a", "aac"]
    subprocess.run([ffmpeg_binary(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "64x48", "-r", "30", "-i", "-",
                    "-f", "lavfi", "-t", str(len(numbers) / 30), "-i", "sine=frequency=440", *silent, "-c:v", "libx264", "-crf", "14",
                    "-pix_fmt", "yuv420p", "-g", "50", "-sc_threshold", "0", *options, str(path)],
                   input=b"".join(picture(n).tobytes() for n in numbers), check=True)
    return str(path)


@pytest.fixture
def clips(tmp_path):
    """The finished video, and frames 40-160 rendered again with 50-149 as the range (its frames read 50 higher)."""
    finished = encode(tmp_path / "done.mp4", range(COUNT), "-metadata", "synthetic_media=true", "-movflags", "+use_metadata_tags")
    again = encode(tmp_path / "again.mp4", [n + 50 for n in range(40, 160)],
                   "-force_key_frames", "expr:eq(n,0)+eq(n,10)+eq(n,110)", audio=False)
    return finished, again, str(tmp_path / "fixed.mp4")


# -- putting a range back
def test_only_the_range_changes(clips):
    finished, again, output = clips
    before = open(finished, "rb").read()
    range_repair.splice(finished, again, output, (50, 150), 10)
    assert frames_of(output) == [*range(50), *range(100, 200), *range(150, 200)]
    old, new = range_repair._frame_hashes(finished), range_repair._frame_hashes(output)
    assert new[:50] == old[:50] and new[150:] == old[150:]
    assert mp4_timing.presentation_seconds(output) == mp4_timing.presentation_seconds(finished)
    assert range_repair._audio_hash(output) == range_repair._audio_hash(finished) != []
    assert open(finished, "rb").read() == before
    tags = subprocess.run([ffprobe_binary(), "-v", "error", "-show_entries", "format_tags", str(output)], capture_output=True, text=True).stdout
    assert "synthetic_media=true" in tags
    assert sorted(os.listdir(os.path.dirname(output))) == ["again.mp4", "done.mp4", "fixed.mp4"]


@pytest.mark.parametrize("owned, skip", [((0, 100), 0), ((100, 200), 60)])
def test_a_range_at_either_end(tmp_path, owned, skip):
    finished = encode(tmp_path / "done.mp4", range(COUNT))
    again = encode(tmp_path / "again.mp4", [7] * (skip + 100), "-force_key_frames", f"expr:eq(n,{skip})", audio=False)
    range_repair.splice(finished, again, str(tmp_path / "fixed.mp4"), owned, skip)
    expected = list(range(COUNT))
    expected[slice(*owned)] = [7] * 100
    assert frames_of(tmp_path / "fixed.mp4") == expected


def test_uneven_frame_times_survive(tmp_path, clips):
    finished, again, output = clips
    uneven = str(tmp_path / "uneven.mp4")
    times = [t + (0 if i < 70 else 2) for i, t in enumerate(mp4_timing.presentation_seconds(finished))]
    mp4_timing.retime(finished, uneven, times)
    range_repair.splice(uneven, again, output, (50, 150), 10)
    assert mp4_timing.presentation_seconds(output) == mp4_timing.presentation_seconds(uneven)
    old, new = range_repair._frame_hashes(uneven), range_repair._frame_hashes(again)
    assert range_repair._frame_hashes(output) == old[:50] + new[10:110] + old[150:]


@pytest.mark.parametrize("fault", ["other encoding", "no keyframe", "too short", "not a video"])
def test_a_range_that_does_not_fit_writes_nothing(tmp_path, clips, fault):
    finished, again, output = clips
    if fault == "other encoding":
        again = encode(tmp_path / "again.mp4", range(120), "-pix_fmt", "yuv444p", "-force_key_frames", "expr:eq(n,10)+eq(n,110)", audio=False)
    elif fault == "no keyframe":
        again = encode(tmp_path / "again.mp4", range(120), audio=False)
    elif fault == "too short":
        again = encode(tmp_path / "again.mp4", range(60), "-force_key_frames", "expr:eq(n,10)", audio=False)
    else:
        open(again, "wb").write(b"no video")
    with pytest.raises(range_repair.RepairError):
        range_repair.splice(finished, again, output, (50, 150), 10)
    assert not os.path.exists(output) and not [n for n in os.listdir(tmp_path) if n.startswith(".repair")]


def test_the_range_is_widened_to_keyframes_and_the_render_gets_its_run_up():
    keys = [0, 250, 500, 750]
    assert range_repair.plan(900, keys, 300, 310) == {"owned": (250, 500), "render": (10, 740)}
    assert range_repair.plan(900, keys, 880, 899) == {"owned": (750, 900), "render": (510, 900)}
    for first, last in ((-1, 5), (5, 4), (0, 900)):
        with pytest.raises(range_repair.RepairError):
            range_repair.plan(900, keys, first, last)


def test_the_writer_starts_a_part_where_the_range_begins_and_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(roop.globals, "processing", True)
    monkeypatch.setattr(roop.globals, "_segment_spec", segment_output.SegmentSpec("repair-x", 1, 1, 41, 160, cuts=(10, 110)), raising=False)
    writer = segment_writer.SegmentedVideoWriter(str(tmp_path / "slice__temp.mp4"), SIZE, 30, frame_start=40, frame_end=160, signature="x")
    for index in range(120):
        writer.write_frame(picture(index))
    writer.close()
    count, keys = range_repair.keyframes(tmp_path / "slice__temp.mp4")
    assert count == 120 and {0, 10, 110} <= set(keys)
    assert frames_of(tmp_path / "slice__temp.mp4") == list(range(120))


# -- slices
def test_a_file_without_frame_times_is_refused_with_a_reason(monkeypatch):
    monkeypatch.setattr(range_repair, "_run", lambda command, timeout=0: "N/A,K_\n")
    with pytest.raises(range_repair.RepairError):
        range_repair.keyframes("x.mp4")


def test_a_slice_counts_as_the_file_its_job_made(tmp_path, monkeypatch):
    import post_swap
    monkeypatch.setattr(roop.globals, "output_path", str(tmp_path))
    spec = segment_output.SegmentSpec("G", 1, 2, 1, 50)
    monkeypatch.setattr(roop.globals, "_segment_spec", spec, raising=False)
    before = post_swap._snapshot_output_mtimes()
    path = segment_output.segment_destination(str(tmp_path), spec)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(b"slice")
    assert post_swap._outputs_since(before) == [path]
    monkeypatch.setattr(roop.globals, "_segment_spec", None)
    assert post_swap._outputs_since(before) == []


# -- the review list
import json  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import cv2  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

import review_store as store  # noqa: E402
import routes_queue as q  # noqa: E402
import routes_review as routes  # noqa: E402
from roop.face_ledger import EMPTY_SOURCE, FaceLedger, FaceRow, build_report  # noqa: E402
from roop.quality_event import QualityStatus as S  # noqa: E402
from tests.test_queue import QueueTestBase  # noqa: E402

BOX = (8, 8, 40, 40)


def row(track, status=S.APPLIED_UNVERIFIED, reason="", source=0):
    return FaceRow(track, source if status is S.APPLIED_UNVERIFIED else None, status, reason, BOX, 0.5, 3)


def ledger_of(first, count, miss=(), blocked=()):
    """Person 1 is swapped except where missed, person 2 was not chosen, and frame 3 was never written down."""
    ledger = FaceLedger(generation=4, mode="selected")
    for frame in range(count):
        at = first + frame
        mine = (row(1, S.NO_TARGET, "fallback missed (over match threshold)") if at in miss
                else row(1, S.OCCLUSION, "occluded") if at in blocked else row(1))
        ledger.put(frame, [mine, row(2, S.NO_TARGET, "no_source_assignment")])
    return ledger


def write_video(path, numbers, first=0, source=""):
    writer = segment_writer.SegmentedVideoWriter(str(path), SIZE, 30, codec="libx264", crf=14, source_video=source, frame_start=first,
                                                 frame_end=first + len(numbers), signature=str(path))
    for n in numbers:
        writer.write_frame(picture(n))
    writer.close()
    segment_writer.forget_merged(str(path))
    return str(path)


class Bench(QueueTestBase):
    """A loaded clip (frame n reads n), a finished render of it (frame n reads 255 - n) and its review."""

    def setUp(self):
        super().setUp()
        self.patch = pytest.MonkeyPatch()
        self.patch.setenv("ROOP_RESUME_CHUNK", "50")
        g = roop.globals
        for name, value in (("processing", True), ("output_path", self._tmp), ("video_encoder", "libx264"), ("video_quality", 14),
                            ("_segment_spec", None), ("last_face_ledgers", []), ("lut_path", None), ("_render_plan_hash", "p" * 64),
                            ("CFG", types.SimpleNamespace(output_video_format="mp4", output_video_codec="libx264", video_quality=14))):
            self.patch.setattr(g, name, value, raising=False)
        self.patch.setattr(store, "REVIEWS_DIR", os.path.join(self._tmp, "reviews"))
        self.clip = write_video(os.path.join(self._tmp, "clip.mp4"), range(COUNT))
        self.done = write_video(os.path.join(self._tmp, "clip_out.mp4"), [255 - n for n in range(COUNT)])
        self.entries.append(types.SimpleNamespace(filename=self.clip, media_id="m1", total_frames=COUNT, endframe=COUNT, startframe=0, fps=30))
        self.signed = []
        self.patch.setattr(routes, "list_files_process", self.entries)
        self.patch.setattr(routes, "_ensure_target_media_id", lambda e: e.media_id)
        self.patch.setattr(routes, "_sign", lambda paths, payload: self.signed.append((paths, payload)))
        self.noted = []
        self.patch.setattr(routes, "_note_output", lambda: self.noted.append(1))
        self.patch.setattr(q, "_restore_original", routes.restore_original)
        self.patch.setattr(q, "_finish_repair", routes.finish_repair)
        self.review = self.record(ledger_of(1, COUNT, miss=range(61, 71), blocked=(101, 102)))

    def tearDown(self):
        super().tearDown()
        self.patch.undo()

    def record(self, ledger, **kwargs):
        report = build_report(ledger, self.clip, 0, COUNT, 30)
        roop.globals.last_face_ledgers = [{"report": report, "ledger": ledger, "frame_start": 0, "fps": 30, "times": None,
                                           "output": self.done, "source": self.clip}]
        routes.record({"swap_model": "inswapper", "lut_path": "C:/x"}, **kwargs)
        return routes.reviews(store.records()[0]["id"])

    def item(self, review, **want):
        return next(e for e in review["events"] if all(e[k] == v for k, v in want.items()))

    def answer(self, review, event, resolution):
        return routes.review_resolve({"id": review["id"], "revision": review["revision"], "seqs": [event["seq"]], "resolution": resolution})

    def job(self, **extra):
        return {"target_name": "clip.mp4", "target_media_id": "m1", "source_index": 0, "payload": {"swap_model": "inswapper"}, **extra}

    def wait(self):
        deadline = time.time() + 40
        while time.time() < deadline and (q._queue["running"] or q._queue["jobs"][-1]["state"] in ("PROCESSING", "VERIFYING")):
            time.sleep(0.02)        # Stop ends the queue before its job
        return q._queue["jobs"][-1]


def refused(answer, status):
    assert isinstance(answer, JSONResponse) and answer.status_code == status, answer
    return json.loads(answer.body)["message"]


class ReviewList(Bench):
    def test_every_open_question_becomes_an_item_with_its_place_and_reason(self):
        left = [(e["reason"], e["track"], e["frame"], e["last_frame"]) for e in self.review["events"] if e["kind"] == "review"]
        assert left == [("target_ambiguity", "1", 61, 70), ("protected_occlusion", "1", 101, 102)]
        swapped = [(e["frame"], e["last_frame"], e["detail"]) for e in self.review["events"] if e["kind"] == "qc"]
        assert swapped == [(1, 60, "swapped with source 1"), (71, 100, "swapped with source 1"), (103, 200, "swapped with source 1")]
        assert self.review["open"] == 2 and self.review["generation"] == 4
        assert self.review["events"][0]["seconds"] == pytest.approx(2.0)
        assert routes.review_faces(self.review["id"], 61)["faces"][0] == {
            "track": 1, "status": "NO_TARGET", "x0": 8, "y0": 8, "x1": 40, "y1": 40, "protected": 3}

    def test_frames_nobody_saw_are_unknown_and_not_fine(self):
        ledger = ledger_of(1, COUNT)
        for frame in range(50):
            del ledger.frames[frame]
        review = self.record(ledger)
        assert self.item(review, detail=store.NOT_RECORDED)["last_frame"] == 50
        assert review["metrics"]["unknown_frames"] == 50 and review["metrics"]["eligible"] == 150

    def test_other_reasons(self):
        ledger = FaceLedger(1, "selected")
        for frame, (status, reason) in enumerate(((S.STALE_GENERATION, "x"), (S.INVALID_OUTPUT, EMPTY_SOURCE), (S.RESOURCE_LIMIT, "memory"),
                                                  (S.OCCLUSION, "coasted"), (S.UNQUALIFIED_ALIGNMENT, "y"))):
            ledger.put(frame, [row(frame, status, reason)])
        assert [i[1] for i in store.items_of(ledger, 1, 5)] == ["track_reset", "candidate_reference_diff", "missed_eligible_frame",
                                                                "observation_uncertainty", "observation_uncertainty"]

    def test_a_file_that_failed_its_check_is_on_the_list_and_cannot_be_repaired(self):
        roop.globals.last_face_ledgers[0]["output"] = ""
        routes.record({})
        review = routes.reviews(store.records()[0]["id"])
        event = self.item(review, reason="export_failure")
        assert review["output"] == {"name": "clip.mp4", "exists": False} and review["open"] == 3
        refused(self.answer(review, event, "approved_selection"), 400)

    def test_nothing_private_leaves(self):
        for shown in (self.review, routes.reviews(), routes.review_export(self.review["id"])):
            assert self._tmp.replace("\\", "/") not in json.dumps(shown).replace("\\\\", "/")
        assert "clip.mp4" not in json.dumps(routes.review_export(self.review["id"]))

    def test_an_answer_needs_the_list_that_is_on_screen(self):
        miss = self.item(self.review, reason="target_ambiguity")
        after = self.answer(self.review, miss, "approved_selection")
        assert after["revision"] == 2 and after["open"] == 1 and self.item(after, seq=miss["seq"])["answer"] == "approved_selection"
        assert "changed" in refused(self.answer(self.review, miss, "abstain"), 409)
        again = self.answer(after, miss, "reopened")
        assert again["open"] == 2 and self.item(again, seq=miss["seq"])["answer"] == ""
        for seqs, resolution in (([], "abstain"), ([miss["seq"]] * 2, "abstain"), ([999], "abstain"), ([True], "abstain"),
                                 ([miss["seq"]], "original"), ([miss["seq"]], "force")):
            refused(routes.review_resolve({"id": again["id"], "revision": 3, "seqs": seqs, "resolution": resolution}), 400)
        assert store.load(again["id"])["revision"] == 3

    def test_counts(self):
        review = self.review
        assert review["metrics"]["coverage"] == 0 and review["metrics"]["eligible"] == 200 and review["metrics"]["ineligible"] == 200
        review = self.answer(review, self.item(review, frame=1), "approved_selection")          # 60 right
        review = self.answer(review, self.item(review, frame=71), "original")                   # 30 on somebody who should not have it
        review = self.answer(review, self.item(review, frame=101), "abstain")                   # 2 rightly left alone
        m = review["metrics"]
        assert (m["eligible"], m["accepted"], m["false_additions"], m["left_alone_eligible"], m["ineligible"]) == (168, 60, 30, 10, 232)
        assert m["coverage"] == round(60 / 168, 4) and m["abstention_eligible"] == round(10 / 168, 4)
        assert m["abstention_ineligible"] == round(202 / 232, 4) and (m["answered"], m["items"]) == (3, 5)
        empty = store.metrics({}, ())
        assert empty["coverage"] is empty["abstention_eligible"] is empty["abstention_ineligible"] is None

    def test_kept_for_a_while_and_deleted_on_request(self):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(store, "KEEP", 2)
            ids = [self.record(ledger_of(1, COUNT))["id"] for _ in range(3)]
        assert [r["id"] for r in store.records()] == ids[:0:-1] and len(os.listdir(store.REVIEWS_DIR)) == 4
        assert routes.review_delete({"id": ids[2]}) == {"deleted": 1}
        refused(routes.review_delete({"id": ids[2]}), 404)
        refused(routes.review_delete({"id": "../clip"}), 404)
        refused(routes.review_delete({}), 404)
        assert routes.review_delete({"all": True}) == {"deleted": 1} and store.records() == []
        assert os.path.isfile(self.done) and os.path.isfile(self.clip)

    def test_an_edited_record_is_refused(self):
        path = store._path(self.review["id"])
        record = json.load(open(path, encoding="utf-8"))
        record["events"].reverse()
        json.dump(record, open(path, "w", encoding="utf-8"))
        with pytest.raises(ValueError):
            store.resolve(self.review["id"], 1, [1], "abstain")

    def test_the_pictures_are_the_files(self):
        def seen(view, frame=61):
            answer = routes.review_frame(self.review["id"], frame, view)
            return cv2.imdecode(np.frombuffer(answer.body, np.uint8), cv2.IMREAD_COLOR)
        number = lambda image: sum(1 << bit for bit, on in enumerate(image[24, 4::8, 1] > 127) if on)  # noqa: E731
        assert number(seen("original")) == 60 and number(seen("output")) == 255 - 60
        assert seen("diff")[24, 4, 2] > 200         # everything changed here
        for frame, view in ((0, "output"), (COUNT + 1, "output"), (5, "mask")):
            refused(routes.review_frame(self.review["id"], frame, view), 400)
        from roop.capturer import release_video
        release_video()
        write_video(self.done, [1] * COUNT)
        refused(routes.review_frame(self.review["id"], 61, "output"), 410)


class Repair(Bench):
    def ask(self, review, event, **extra):
        return routes.review_repair({"id": review["id"], "revision": review["revision"], "seq": event["seq"], **extra})

    def test_only_a_decision_about_this_file_and_this_clip_starts_one(self):
        miss = self.item(self.review, reason="target_ambiguity")
        assert "decide first" in refused(self.ask(self.review, miss, job=self.job(), consent_attested=True), 409)
        review = self.answer(self.review, miss, "approved_selection")
        assert "changed" in refused(self.ask(self.review, miss, job=self.job(), consent_attested=True), 409)
        assert "authorization" in refused(self.ask(review, miss, job=self.job()), 403)
        refused(self.ask(review, miss, consent_attested=True), 400)
        assert "another clip" in refused(self.ask(review, miss, job=self.job(target_media_id="m2"), consent_attested=True), 409)
        self.entries[0].filename = self.done
        assert "Load" in refused(self.ask(review, miss, job=self.job(), consent_attested=True), 409)
        self.entries[0].filename = self.clip
        self.entries[0].media_id = "m9"             # ids are given out anew after a restart or a reload; the content decides
        assert routes.review_plan({"id": review["id"], "revision": review["revision"], "seq": miss["seq"]})["mode"] == "swap"
        self.entries[0].media_id = "m1"
        q._terms_refusal = lambda: JSONResponse(status_code=403, content={"message": "terms", "terms_required": True})
        refused(self.ask(review, miss, job=self.job(), consent_attested=True), 403)
        q._terms_refusal = lambda: None
        write_video(self.done, [1] * COUNT)
        assert "gone or was changed" in refused(self.ask(review, miss, job=self.job(), consent_attested=True), 409)
        assert q._queue["jobs"] == []

    def test_original_frames_go_back_and_nothing_else_moves(self):
        wrong = self.item(self.review, frame=71)
        review = self.answer(self.review, wrong, "original")
        planned = routes.review_plan({"id": review["id"], "revision": 2, "seq": wrong["seq"]})
        assert planned == {"mode": "original", "owned": [51, 100], "render": [51, 100], "whole": False, "changed_settings": []}
        before = open(self.done, "rb").read()
        assert self.ask(review, wrong)["started"] is True
        job = self.wait()
        assert (job["state"], job["error"]) == ("COMPLETED", "")
        fixed = job["outputs"][0]
        assert os.path.basename(fixed) == "clip_out_repaired.mp4" and self.signed == [([fixed], {"swap_model": "inswapper"})]
        assert frames_of(fixed) == [n if 70 <= n < 100 else 255 - n for n in range(COUNT)]
        assert open(self.done, "rb").read() == before and self.ran == [] and self.noted == [1]
        assert not os.listdir(os.path.join(self._tmp, ".segments"))
        new = routes.reviews(store.records()[0]["id"])
        assert new["parent"] == review["id"] and new["output"]["name"] == "clip_out_repaired.mp4"
        assert [(e["frame"], e["last_frame"]) for e in new["events"] if e["kind"] == "qc"] == [(1, 60), (103, 200)]
        assert routes.review_faces(new["id"], 80)["faces"] == [] and routes.review_faces(new["id"], 101)["faces"]
        assert store.load(review["id"])["revision"] == 2

    def test_a_missed_range_is_rendered_with_a_run_up_and_only_the_range_is_used(self):
        def render(payload):
            self.ran.append(dict(payload))
            spec, entry = roop.globals._segment_spec, self.entries[0]
            assert (entry.startframe, entry.endframe) == (0, 200) and spec.cuts == (50, 80)
            path = segment_output.segment_destination(self._tmp, spec)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_video(path, [n ^ 1 for n in range(entry.startframe, entry.endframe)], entry.startframe)
            ledger = ledger_of(1, COUNT)
            ledger.generation = 5
            roop.globals.last_face_ledgers = [{"report": build_report(ledger, self.clip, 0, COUNT, 30), "ledger": ledger, "frame_start": 0,
                                               "fps": 30, "times": None, "output": path, "source": self.clip}]
            routes.record(payload)
            self.progress.update(progress=1.0, processing=False)

        import post_swap
        q._run_swap, q._snapshot_outputs, q._outputs_since = render, post_swap._snapshot_output_mtimes, post_swap._outputs_since
        miss = self.item(self.review, reason="target_ambiguity")
        review = self.answer(self.review, miss, "approved_selection")
        body = self.job(frame_start=1, frame_end=3)
        body["payload"]["swap_model"] = "other"
        answer = self.ask(review, miss, job=body, consent_attested=True)
        body["payload"]["swap_model"] = "changed later"         # the Studio moves on; the queued repair does not
        self.answer(review, miss, "abstain")
        assert answer["started"] and answer["owned"] == [51, 80] and answer["changed_settings"] == ["swap_model"]
        job = self.wait()
        assert (job["state"], job["error"]) == ("COMPLETED", "")
        assert [p["swap_model"] for p in self.ran] == ["other"] and self.signed[0][1] == {"swap_model": "other"}
        assert frames_of(job["outputs"][0]) == [n ^ 1 if 50 <= n < 80 else 255 - n for n in range(COUNT)]
        assert len(store.records()) == 2                        # the run-up is nobody's result
        new = routes.reviews(store.records()[0]["id"])
        assert [(e["kind"], e["frame"], e["last_frame"]) for e in new["events"]] == [
            ("review", 101, 102), ("qc", 1, 50), ("qc", 51, 80), ("qc", 81, 100), ("qc", 103, 200)] and new["generation"] == 5
        refused(q.queue_duplicate({"id": job["id"]}), 409)
        refused(q.queue_update({"id": job["id"], "label": "x"}), 409)
        assert q._segment_groups_snapshot() == []

    def test_a_file_that_changes_while_the_repair_waits_is_left_alone(self):
        wrong = self.item(self.review, frame=71)
        review = self.answer(self.review, wrong, "original")
        q._queue["running"] = True                              # something else is rendering
        assert self.ask(review, wrong)["started"] is False
        q._queue["running"] = False
        write_video(self.done, [1] * COUNT)
        before = open(self.done, "rb").read()
        q._start_queue(None, consent_checked=True)
        job = self.wait()
        assert job["state"] == "FAILED" and "changed since" in job["error"]
        assert open(self.done, "rb").read() == before and not os.path.exists(os.path.join(self._tmp, "clip_out_repaired.mp4"))

    def test_an_unsigned_repair_is_not_published(self):
        def fail(paths, payload):
            raise RuntimeError("no key")
        self.patch.setattr(routes, "_sign", fail)
        wrong = self.item(self.review, frame=71)
        self.ask(self.answer(self.review, wrong, "original"), wrong)
        job = self.wait()
        assert job["state"] == "FAILED" and "no key" in job["error"] and job["outputs"] == []
        assert not os.path.exists(os.path.join(self._tmp, "clip_out_repaired.mp4"))

    def test_a_stop_while_the_file_is_put_together_publishes_nothing(self):
        wrong = self.item(self.review, frame=71)
        review = self.answer(self.review, wrong, "original")

        def sign(paths, payload):
            open(paths[0] + ".provenance.json", "w").close()
            q.queue_stop()

        self.patch.setattr(routes, "_sign", sign)
        self.ask(review, wrong)
        assert self.wait()["state"] == "CANCELLED"
        assert not [name for name in os.listdir(self._tmp) if "_repaired" in name] and len(store.records()) == 1

    def test_what_cannot_be_repaired_says_why(self):
        for why, answer in ((dict(changed_after="given more frames"), "more frames"), (dict(changed_after="upscaled"), "upscaled")):
            review = self.record(ledger_of(1, COUNT), **why)
            event = self.item(review, frame=1)
            review = self.answer(review, event, "original")
            assert answer in refused(self.ask(review, event), 409)
        refused(routes.review_frame(store.records()[1]["id"], 5, "output"), 409)

    def test_a_slice_of_a_split_render_finishes(self):
        import post_swap
        q._snapshot_outputs, q._outputs_since = post_swap._snapshot_output_mtimes, post_swap._outputs_since

        def render(payload):
            path = segment_output.segment_destination(self._tmp, roop.globals._segment_spec)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_video(path, range(100))
            self.progress.update(progress=1.0, processing=False)
        q._run_swap = render
        q.queue_add(self.job(frame_start=1, frame_end=100, segment={"group": "G", "index": 1, "count": 2}))
        q._start_queue(True)
        job = self.wait()
        assert (job["state"], job["error"]) == ("COMPLETED", "") and os.path.basename(job["outputs"][0]) == "seg_0001_1_100.mp4"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
