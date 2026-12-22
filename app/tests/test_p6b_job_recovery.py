"""P6B: a stopped, crashed or edited job goes on from what is really on disk, once, and is finished only when its file is."""
import json
import os
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP not in sys.path:
    sys.path.insert(0, APP)

import project_checkpoint as checkpoints  # noqa: E402
import roop.globals  # noqa: E402
import routes_queue as q  # noqa: E402
from roop import segment_writer  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary  # noqa: E402
from tests.test_queue import QueueTestBase, _Entry  # noqa: E402

CFG = types.SimpleNamespace(provider="cuda", trt_precision="fp16", hardware={}, swap_model="inswapper",
                            selected_enhancer="None", mask_engine="None")
SIZE = (64, 48)
FRAMES = 120        # two parts of 50 and one of 20


def picture(index):
    """Frame `index` as eight black or white columns, so a decoded frame says which one it is."""
    bits = [255 * (index >> bit & 1) for bit in range(8)]
    return np.repeat(np.repeat(np.uint8([bits]), 8, axis=1), 48, axis=0)[..., None].repeat(3, axis=2)


def frames_of(path):
    raw = subprocess.run([ffmpeg_binary(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    shown = np.frombuffer(raw, np.uint8).reshape(-1, 48, 64)[:, 24, 4::8] > 127
    return [int(sum(1 << bit for bit, on in enumerate(row) if on)) for row in shown]


@pytest.fixture
def render(tmp_path, monkeypatch):
    """One project and the writer its render would open."""
    monkeypatch.setattr(checkpoints, "PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("ROOP_RESUME_CHUNK", "50")
    monkeypatch.setattr(roop.globals, "processing", True)
    source, target, out = tmp_path / "face.png", tmp_path / "clip.mp4", tmp_path / "out"
    source.write_bytes(b"source"), target.write_bytes(b"target"), out.mkdir()
    record = checkpoints.new_project(
        job_id="job-1", name="clip", sources=[checkpoints.file_identity(str(source))],
        target=checkpoints.file_identity(str(target)), frame_start=0, frame_end=FRAMES, cfg=CFG,
        payload={"swap_model": "inswapper", "enhancer": "GFPGAN"},
        output={"directory": str(out), "format": "mp4", "codec": "libx264", "quality": 14})
    import api
    made = []

    def start(record_commits=True, plan=None, output=str(out / "clip__temp.mp4")):
        pid = record["id"]
        assert checkpoints.finalize_inputs(pid) == []
        plan = plan or checkpoints.bind_plan(pid)[0]
        assert plan
        callback = (lambda writer: api._checkpoint_segment(pid, writer)) if record_commits else None
        made.append(segment_writer.SegmentedVideoWriter(output, SIZE, 30, frame_start=0, frame_end=FRAMES,
                                                        signature=plan, checkpoint_callback=callback))
        return made[-1]

    def write(writer, count):
        for index in range(writer.total_encoded, writer.total_encoded + count):
            writer.write_frame(picture(index))

    def die(writer):
        """What a killed program leaves: its finished parts and nothing else."""
        writer.abort()
    yield types.SimpleNamespace(id=record["id"], start=start, write=write, die=die, out=out, api=api,
                                output=out / "clip__temp.mp4",
                                record=lambda: checkpoints.load(record["id"]))
    for writer in made:
        writer.abort()


def finish(render, writer):
    render.write(writer, FRAMES - writer.total_encoded)
    writer.close()
    assert frames_of(render.output) == list(range(FRAMES))


# -- what a resume finds on disk ---------------------------------------------------------------------------

def test_a_stopped_render_can_be_tried_again(render, monkeypatch):
    writer = render.start()
    render.write(writer, 60)
    monkeypatch.setattr(roop.globals, "processing", False)
    writer.close()                                             # Stop: one short file, the parts are gone
    assert frames_of(render.output) == list(range(60))
    monkeypatch.setattr(roop.globals, "processing", True)
    assert checkpoints.finalize_inputs(render.id) == []
    assert render.record()["checkpoint"]["segments"] == []     # and the record does not promise them
    finish(render, render.start())


def test_a_crash_between_the_part_list_and_the_project_record(render):
    writer = render.start()
    render.write(writer, 50)
    writer._checkpoint_callback = None                         # died before the second part reached the record
    render.write(writer, 50)
    render.die(writer)
    again = render.start()
    assert again.resume_frames == 100
    assert len(render.record()["checkpoint"]["segments"]) == 2
    finish(render, again)


def test_a_second_crash_right_after_a_resume(render):
    writer = render.start()
    render.write(writer, 70)
    render.die(writer)
    render.die(render.start())
    again = render.start()
    assert again.resume_frames == 50
    assert again.segments[0]["sha256"], "a part keeps its digest across resumes"
    finish(render, again)


@pytest.mark.parametrize("damage", ["cut short", "missing", "other bytes"])
def test_only_the_damaged_part_is_rendered_again(render, damage):
    writer = render.start()
    render.write(writer, 100)
    part = os.path.join(render.out, writer.segments[1]["file"])
    render.die(writer)
    if damage == "missing":
        os.remove(part)
    else:
        data = open(part, "rb").read()
        with open(part, "wb") as fh:
            fh.write(data[:len(data) // 2] if damage == "cut short" else data[:-1] + bytes([data[-1] ^ 1]))
    again = render.start()
    assert again.resume_frames == 50
    finish(render, again)


def test_a_part_with_another_frame_count_than_listed_is_not_used(render):
    writer = render.start()
    render.write(writer, 100)
    render.die(writer)
    listed = json.loads(open(writer.manifest, encoding="utf-8").read())
    listed["segments"][1]["frames"] = 49
    with open(writer.manifest, "w", encoding="utf-8") as fh:
        json.dump(listed, fh)
    assert render.start().resume_frames == 50


def test_a_crash_after_the_merge_does_not_render_again(render):
    writer = render.start()
    render.write(writer, FRAMES)
    writer.close()                                             # merged; the sound was not added yet
    again = render.start()
    assert again.resume_frames == FRAMES
    finish(render, again)


def test_another_job_on_the_same_clip_leaves_these_parts_alone(render):
    writer = render.start()
    render.write(writer, 70)
    render.die(writer)
    other = render.start(record_commits=False, plan="b" * 64)
    assert other.resume_frames == 0
    finish(render, other)
    assert render.start().resume_frames == 50


def test_two_renders_cannot_write_the_same_output(render):
    writer = render.start()
    render.write(writer, 10)
    with pytest.raises(OSError, match="already being written"):
        render.start(record_commits=False, plan="b" * 64)
    finish(render, writer)


def test_deleting_finished_parts_leaves_everything_else(render):
    writer = render.start()
    render.write(writer, 70)
    render.die(writer)
    keep = render.out / "earlier.mp4"
    keep.write_bytes(b"earlier")
    freed = checkpoints.discard_parts(render.id)
    assert freed["files"] == 1 and freed["bytes"] > 0
    assert os.listdir(render.out) and sorted(p for p in os.listdir(render.out) if p != "journal.json") == ["earlier.mp4"]
    assert all(os.path.isfile(item["path"]) for item in
               [*render.record()["inputs"]["sources"], render.record()["inputs"]["target"]])
    assert render.start().resume_frames == 0


def test_deleting_finished_parts_spares_a_file_that_took_the_name(render):
    writer = render.start()
    render.write(writer, 70)
    render.die(writer)
    part = render.out / render.record()["checkpoint"]["segments"][0]["file"]
    part.write_bytes(b"another render")
    assert checkpoints.discard_parts(render.id)["files"] == 0
    assert part.read_bytes() == b"another render"


def test_parts_are_not_deleted_under_a_running_render(render, monkeypatch):
    import routes_projects
    writer = render.start()
    render.write(writer, 70)
    monkeypatch.setitem(render.api._progress, "processing", True)
    monkeypatch.setattr(render.api, "_active_project_id", render.id)
    assert routes_projects.project_discard(render.id).status_code == 409
    monkeypatch.setitem(render.api._progress, "processing", False)
    render.die(writer)
    assert routes_projects.project_discard(render.id)["files"] == 1
    assert routes_projects.project_discard("no-such-project").status_code == 404


# -- the program dies at every write -----------------------------------------------------------------------

CHILD = r"""
import os, sys
sys.path[:0] = [sys.argv[1], os.path.dirname(sys.argv[1])]
import roop.globals; roop.globals.processing = True
from roop import segment_writer as sw
from tests.test_p6b_job_recovery import picture, SIZE, FRAMES
where, count = sys.argv[3], [0]
def die_at(name, when, nth=1):
    real = getattr(sw.SegmentedVideoWriter, name)
    def step(self, *a, **k):
        count[0] += 1
        if when == "before" and count[0] == nth: os._exit(9)
        out = real(self, *a, **k)
        if when == "after" and count[0] == nth: os._exit(9)
        return out
    setattr(sw.SegmentedVideoWriter, name, step)
real_replace, real_remove = os.replace, os.remove
if where == "part not listed": die_at("_write_manifest", "before", 3)
if where == "part listed": die_at("_write_manifest", "after", 3)
if where == "list half written":
    def replace(a, b):
        count[0] += str(b).endswith(".resume.json")
        if count[0] == 3: os._exit(9)
        real_replace(a, b)
    sw.os.replace = replace
if where == "before the merge": die_at("_concat", "before")
if where == "merge half written":
    def concat(self):
        with open(self.target_video, "wb") as fh: fh.write(b"half a file")
        os._exit(9)
    sw.SegmentedVideoWriter._concat = concat
if where == "merge not listed": die_at("_concat", "after")
if where == "parts half deleted":
    def remove(path):
        real_remove(path)
        if ".seg0000" in str(path): os._exit(9)
    sw.os.remove = remove
w = sw.SegmentedVideoWriter(sys.argv[2], SIZE, 30, frame_start=0, frame_end=FRAMES, signature="a" * 64)
print("resume", w.resume_frames, flush=True)
for i in range(w.resume_frames, FRAMES): w.write_frame(picture(i))
w.close()
"""


KILLS = {"part not listed": 50, "list half written": 50, "part listed": 100, "before the merge": FRAMES,
         "merge half written": FRAMES, "merge not listed": FRAMES, "parts half deleted": FRAMES}


@pytest.fixture(scope="module")
def kills(tmp_path_factory):
    """Every kill and the start after it, four at a time: each is two programs that load the app."""
    env, folder = {**os.environ, "ROOP_RESUME_CHUNK": "50"}, tmp_path_factory.mktemp("kills")

    def both(where):
        output = folder / where / "clip__temp.mp4"
        output.parent.mkdir()
        return output, *(subprocess.run([sys.executable, "-c", CHILD, APP, str(output), at], env=env,
                                        capture_output=True, text=True) for at in (where, ""))
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(KILLS, pool.map(both, KILLS)))


@pytest.mark.parametrize("where, kept", KILLS.items())
def test_killed_at_a_write_and_started_again(kills, where, kept):
    output, killed, again = kills[where]
    assert killed.returncode == 9, killed.stderr
    assert again.returncode == 0, again.stderr
    assert f"resume {kept}" in again.stdout
    assert frames_of(output) == list(range(FRAMES))
    assert not [name for name in os.listdir(output.parent) if ".seg" in name], "no part is left behind"


# -- the queue ---------------------------------------------------------------------------------------------

class Jobs(QueueTestBase):
    def setUp(self):
        super().setUp()
        self.entries += [_Entry("a.mp4"), _Entry("b.mp4")]
        hooks = {name: getattr(q, name) for name in (
            "_validate_project", "_create_project", "_project_consent_refusal", "_set_project_state",
            "_project_source_list", "_activate_target")}
        self.addCleanup(lambda: [setattr(q, name, value) for name, value in hooks.items()])
        q._validate_project = q._create_project = q._set_project_state = q._activate_target = None
        q._project_consent_refusal = lambda *_: None

    def job(self, index=0):
        return q._queue["jobs"][index]

    def test_a_job_that_cannot_resume_does_not_hold_up_the_rest(self):
        self._add("a.mp4", project_id="p1")
        self._add("b.mp4")
        tried = []
        q._validate_project = lambda pid, _payload: tried.append(pid) or ["target changed"]
        self._drain(3)
        assert tried == ["p1"]
        assert [j["state"] for j in q._queue["jobs"]] == ["RECOVERABLE", "COMPLETED"]
        assert "target changed" in self.job()["error"]

    def test_an_edited_job_is_a_new_render(self):
        self._add("a.mp4", project_id="p1")
        q._set_state(self.job(), "FAILED")
        q.queue_update({"id": self.job()["id"], "label": "only the name"})
        assert self.job()["project_id"] == "p1"
        q.queue_update({"id": self.job()["id"], "payload": {"swap_model": "hyperswap_1a_256"}})
        assert self.job()["project_id"] == ""

    def test_a_copy_does_not_share_the_originals_project_or_results(self):
        self._add("a.mp4", project_id="p1")
        self._drain()
        q.queue_duplicate({"id": self.job()["id"]})
        assert self.job(1)["project_id"] == "" and self.job(1)["attempt"] == 1 and not self.job(1).get("attempts")

    def test_a_retry_is_a_new_attempt_and_keeps_the_old_result(self):
        self._add("a.mp4")
        first = self.job()["attempt_id"]
        q._run_swap = lambda _payload: self.progress.update(error="out of memory")
        self._drain()
        q.queue_retry({"id": self.job()["id"]})
        assert self.job()["attempt"] == 2 and self.job()["attempt_id"] != first
        assert [(a["attempt"], a["state"], a["error"]) for a in self.job()["attempts"]] == [(1, "FAILED", "out of memory")]

    def test_a_job_is_finished_only_with_its_file(self):
        self._add("a.mp4")
        q._snapshot_outputs, q._outputs_since = dict, lambda _before: [os.path.join(self._tmp, "gone.mp4")]
        self._drain()
        assert self.job()["state"] == "FAILED" and "gone.mp4" in self.job()["error"]

    def test_the_states_of_a_finished_and_a_cancelled_job(self):
        self._add("a.mp4")
        seen, real = [], q._set_state
        with mock.patch.object(q, "_set_state", lambda job, state, **k: seen.append(state) or real(job, state, **k)):
            self._drain()
        assert seen == ["PREPARING", "PROCESSING", "VERIFYING", "COMPLETED"]
        self._add("b.mp4")
        states = []

        def run(_payload):
            q.queue_cancel({"id": self.job(1)["id"]})
            states.append(q._snapshot()["jobs"][1]["state"])
        q._run_swap = run
        self._drain()
        assert states == ["CANCEL_REQUESTED"] and self.job(1)["state"] == "CANCELLED"

    def test_a_job_cancelled_while_it_is_prepared_never_renders(self):
        self._add("a.mp4", project_id="p1")
        q._validate_project = lambda *_: q.queue_cancel({"id": self.job()["id"]}) and []
        self._drain()
        assert self.ran == [] and self.job()["state"] == "CANCELLED"

    def test_a_cancel_after_the_render_is_refused(self):
        self._add("a.mp4")
        q._queue["current"] = self.job()["id"]
        q._set_state(self.job(), "VERIFYING")
        assert q.queue_cancel({"id": self.job()["id"]}).status_code == 409
        assert self.job()["state"] == "VERIFYING" and not self.job().get("cancel_requested")
        q._queue["current"] = None

    def test_a_late_event_does_not_revive_a_finished_job(self):
        self._add("a.mp4", project_id="p1")
        for state in ("CANCELLED", "FAILED"):
            self.job()["state"], self.job()["status"] = state, q._LEGACY_STATUS[state]
            q.mark_project_checkpoint("p1", "PROCESSING")
            assert self.job()["state"] == state

    def test_a_damaged_queue_file_is_kept(self):
        with open(q.QUEUE_FILE, "w", encoding="utf-8") as fh:
            fh.write('{"jobs": [{"id": "x"')
        q.load()
        self._add("a.mp4")
        kept = [name for name in os.listdir(self._tmp) if "damaged" in name]
        assert len(kept) == 1 and open(os.path.join(self._tmp, kept[0]), encoding="utf-8").read().startswith('{"jobs"')

    def test_one_unreadable_job_does_not_lose_the_others(self):
        self._add("a.mp4")
        with open(q.QUEUE_FILE, encoding="utf-8") as fh:
            stored = json.load(fh)
        with open(q.QUEUE_FILE, "w", encoding="utf-8") as fh:
            json.dump({"jobs": [None, *stored["jobs"]]}, fh)
        q._queue["jobs"] = []
        q.load()
        assert [j["target_name"] for j in q._queue["jobs"]] == ["a.mp4"]

    def test_a_job_that_cannot_be_saved_is_not_accepted(self):
        with mock.patch.object(checkpoints, "_atomic_write", side_effect=OSError(28, "No space left on device")), \
                mock.patch("json.dump", side_effect=OSError(28, "No space left on device")):
            answer = self._add("a.mp4")
        assert getattr(answer, "status_code", 200) == 507 and q._queue["jobs"] == []

    def test_snapshots_are_ordered_within_one_engine_run(self):
        first, second = q._snapshot(), q._snapshot()
        assert second["seq"] > first["seq"] and second["generation"] == first["generation"]


def test_a_fallback_without_the_restorer_does_not_reuse_restored_parts(render):
    """Auto fallback renders the same project with other settings: another plan."""
    writer = render.start()
    render.write(writer, 70)
    render.die(writer)
    before = render.record()["plan"]["hash"]
    checkpoints.restart(render.id, {"swap_model": "inswapper", "enhancer": "None"})
    again = render.start()
    assert again.resume_frames == 0 and render.record()["plan"]["hash"] != before


def test_a_stop_is_not_overwritten_by_the_last_part(render, monkeypatch):
    writer = render.start()
    render.write(writer, 60)
    checkpoints.update_state(render.id, "INTERRUPTED", "stopped by user")
    monkeypatch.setitem(render.api._stop_requested, "flag", True)
    monkeypatch.setattr(roop.globals, "processing", False)
    writer.close()
    assert render.record()["state"] == "INTERRUPTED"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
