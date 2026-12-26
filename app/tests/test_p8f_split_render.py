"""P8F: one video split over several render processes: nothing lost, nothing twice, and the finished file is checked.

Real FFmpeg, real files and real child processes. Only the swap is replaced: the child re-encodes its slice.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (APP, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import project_checkpoint as checkpoints  # noqa: E402
import update_lock  # noqa: E402
from roop import consent_record, distributed_render as dist, project_io, project_render  # noqa: E402
from roop.ffmpeg_path import ffmpeg_binary  # noqa: E402
from test_p6a_project_plan import CFG, studio  # noqa: E402,F401

NOW = datetime.now(timezone.utc) - timedelta(minutes=1)
UNTIL = (NOW + timedelta(days=9)).isoformat()
FRAMES = 120        # four chunks of 30

CHILD = """
import os, subprocess, sys, time
from pathlib import Path
ffmpeg, project, output, plan = sys.argv[1:5]
source = str(Path(project).with_suffix("")) + "_source.mp4"
name = Path(project).name.split(".")[0]
Path(plan + ".started." + name + "." + os.environ["CUDA_VISIBLE_DEVICES"] + "." +
     Path(output).name + "." + str(os.getpid())).write_text(
    f"{name} {os.environ['CUDA_VISIBLE_DEVICES']}\\n", encoding="utf-8")
orders = dict(line.split("=") for line in Path(plan).read_text().split())
order = orders.get(name + "@" + os.environ["CUDA_VISIBLE_DEVICES"]) or orders.get(name) or ""
once = Path(plan + "." + name + ".once")
if order.endswith("-once") and once.exists():
    order = ""
once.touch()
order = order.replace("-once", "")
if order == "fail":
    sys.exit("the card gave up")
if order == "refuse":
    print("project render refused"); sys.exit(2)
if order == "hang":
    print("[Project]  10.00% x", flush=True); time.sleep(600)
first, last = map(int, os.environ.get("ROOP_DISTRIBUTED_EMIT", "0:100000").split(":"))
if order == "short":
    last -= 1
subprocess.run([ffmpeg, "-v", "error", "-y", "-i", source, "-vf",
                f"select=between(n\\\\,{first}\\\\,{last - 1}),setpts=N/30/TB", "-r", "30", "-c:v", "libx264", "-bf", "0", output], check=True)
if order == "junk":
    Path(output).write_bytes(b"x" * 2000)
"""


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "4", "-c:v", "libx264", "-g", "30",
                    "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0", "-c:a", "aac", str(path)], check=True)
    return path


@pytest.fixture
def split(tmp_path, monkeypatch, clip):
    """A project on a real clip and everything around it that is not under test."""
    source = tmp_path / "target.mp4"
    shutil.copyfile(clip, source)
    child, plan = tmp_path / "child.py", tmp_path / "orders.txt"
    child.write_text(CHILD, encoding="utf-8"), plan.write_text("")
    document = {"media": {"target": {}, "sources": []}, "timeline": {}, "settings": {"temporal_detection": False}}
    cfg = types.SimpleNamespace(output_video_codec="libx264", output_video_format="mp4", clear_output=False,
                                video_swapping_method="In-Memory processing", distributed_halo_frames=6,
                                synthetic_label=True, synthetic_label_text="")
    monkeypatch.setitem(sys.modules, "settings", types.SimpleNamespace(Settings=lambda path: cfg))
    monkeypatch.setattr(dist.project_io, "load_project", lambda p, **k: document)
    monkeypatch.setattr(dist.project_io, "resolve_media", lambda ref, p: str(source))
    monkeypatch.setattr(dist, "_available_ram_gb", lambda: 200.0)
    monkeypatch.setattr(checkpoints, "PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(dist, "_project_for_chunk",
                        lambda doc, path, src, chunk, out, dest: Path(dest).write_text(json.dumps({"id": "c"})))
    monkeypatch.setattr(dist, "_child_command", lambda project, output: [
        sys.executable, str(child), ffmpeg_binary(), project, output, str(plan)])
    monkeypatch.setattr(dist, "RETRY_WAIT_S", 0.05)
    state = types.SimpleNamespace(plan="a" * 64, allowed=True, permits=[])

    def permit(record, project, cfg):
        state.permits.append(project)
        if not state.allowed:
            raise PermissionError("consent revoked")
    monkeypatch.setattr(project_render, "authorize_split",
                        lambda *a, **k: ({"id": "parent", "inputs": {}}, state.plan))
    monkeypatch.setattr(project_render, "authorize_chunk", permit)
    lock = tmp_path / "lock"
    monkeypatch.setattr(update_lock, "try_acquire_runtime_lease", lambda: update_lock.try_acquire_activity_lease(path=lock))

    def run(gpus=("GPU-a",), **kwargs):
        monkeypatch.setattr(dist, "detect_gpus", lambda: list(gpus))
        kwargs.setdefault("target_seconds", 1.0)
        return dist.render_distributed(str(tmp_path / "job.roop"), str(tmp_path / "final.mp4"),
                                       work_dir=str(tmp_path / "work"), **kwargs)

    def started():
        log = Path(str(plan) + ".started")
        records = sorted(log.parent.glob(log.name + ".*"))
        lines = [fields for path in records for line in path.read_text(encoding="utf-8").splitlines()
                 if (fields := line.split())]
        for path in records:
            path.unlink(missing_ok=True)
        return lines
    return types.SimpleNamespace(run=run, started=started, orders=lambda text: plan.write_text(text), root=tmp_path,
                                 work=tmp_path / "work", final=tmp_path / "final.mp4", source=source, state=state,
                                 cfg=cfg, document=document, lock=lock)


def pictures(path):
    """A hash per decoded frame."""
    out = subprocess.run([ffmpeg_binary(), "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", "scale=16:12,format=gray",
                          "-f", "framemd5", "-"], capture_output=True, text=True, check=True).stdout
    return [line.split(",")[-1].strip() for line in out.splitlines() if not line.startswith("#")]


def names(started):
    return sorted(name for name, _ in started)


ALL = [f"chunk_{i:05d}" for i in range(4)]


# -- the finished file -----------------------------------------------------------------------------------

def test_the_finished_file_is_whole_verified_and_signed(split):
    split.run()
    assert names(split.started()) == ALL
    assert len(pictures(split.final)) == FRAMES
    receipt = json.loads(Path(str(split.final) + ".provenance.json").read_text(encoding="utf-8"))
    from roop.provenance_v2 import file_sha256
    assert file_sha256(str(split.final)) in json.dumps(receipt)
    assert not list(split.root.glob(".*tmp*")), "no staged file stays behind"


def test_a_file_that_appears_meanwhile_is_not_overwritten(split, monkeypatch):
    finalize = dist.finalize_output.finalize_render

    def someone_saves(*args, **kwargs):
        split.final.write_bytes(b"another file")
        return finalize(*args, **kwargs)
    monkeypatch.setattr(dist.finalize_output, "finalize_render", someone_saves)
    with pytest.raises(FileExistsError):
        split.run()
    assert split.final.read_bytes() == b"another file"


def test_a_file_that_fails_the_last_check_is_not_published(split, monkeypatch):
    real = dist.finalize_output.verify_full_decode
    monkeypatch.setattr(dist.finalize_output, "verify_full_decode",
                        lambda *a, **k: {"ok": False, "problem": "broken picture", "frames": 0, "elapsed_s": 0})
    with pytest.raises(RuntimeError, match="broken picture"):
        split.run()
    assert not split.final.exists()
    split.started()
    monkeypatch.setattr(dist.finalize_output, "verify_full_decode", real)
    split.run()
    assert split.started() == [], "the finished chunks are used again"
    assert len(pictures(split.final)) == FRAMES


# -- crash, stop and start again ---------------------------------------------------------------------------

def interrupted(split, order="chunk_00002=fail"):
    split.orders(order)
    with pytest.raises(RuntimeError):
        split.run()
    split.orders("")
    return names(split.started())


def test_finished_chunks_are_not_rendered_again(split):
    interrupted(split)
    split.run()
    assert set(names(split.started())) <= {"chunk_00002", "chunk_00003"}
    assert len(pictures(split.final)) == FRAMES


@pytest.mark.parametrize("damage", ["gone", "short", "changed"])
def test_only_a_damaged_chunk_is_rendered_again(split, damage):
    interrupted(split, "chunk_00003=fail")
    listed = json.loads((split.work / "journal.json").read_text(encoding="utf-8"))["chunks"]["1"]
    path = split.work / listed["file"]
    data = path.read_bytes()
    if damage == "gone":
        path.unlink()
    else:
        path.write_bytes(data[:len(data) // 2] if damage == "short" else data[:-1] + bytes([data[-1] ^ 1]))
    split.run()
    assert names(split.started()) == ["chunk_00001", "chunk_00003"]
    assert len(pictures(split.final)) == FRAMES


@pytest.mark.parametrize("where", ["before", "after"])
def test_killed_around_the_commit(split, monkeypatch, where):
    """The list of finished chunks is replaced in one step: a chunk is in it or is rendered again."""
    real, seen = dist.write_journal, []

    def dies(folder, data):
        if len(data["chunks"]) == 2:
            if where == "after":
                real(folder, data)
            seen.append(1)
            raise SystemExit("killed")
        return real(folder, data)
    with monkeypatch.context() as killed:
        killed.setattr(dist, "write_journal", dies)
        killed.setattr(dist, "_discard", lambda path: None)      # a killed program tidies nothing up
        with pytest.raises(RuntimeError, match="of 4 chunks"):
            split.run()
    assert seen
    split.started()
    split.run()
    assert names(split.started()) == (ALL[1:] if where == "before" else ALL[2:])
    assert len(pictures(split.final)) == FRAMES


def test_a_full_disk_at_the_commit_costs_one_try(split, monkeypatch):
    real, full = dist.write_journal, [1]

    def once(folder, data):
        if data["chunks"] and full:
            full.pop()
            raise OSError(28, "No space left on device")
        return real(folder, data)
    monkeypatch.setattr(dist, "write_journal", once)
    split.run()
    assert names(split.started()) == sorted(ALL + ["chunk_00000"])
    assert len(pictures(split.final)) == FRAMES


@pytest.mark.parametrize("change", ["plan", "config", "source"])
def test_chunks_of_another_setup_are_never_used(split, change):
    interrupted(split)
    before = sorted(p.name for p in split.work.iterdir())
    if change == "plan":
        split.state.plan = "b" * 64
    elif change == "config":
        split.cfg.distributed_halo_frames = 4
    else:
        split.state.plan = "c" * 64
        split.source.write_bytes(split.source.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="changed"):
        split.run()
    assert split.started() == [] and sorted(p.name for p in split.work.iterdir()) == before


def test_a_folder_that_is_not_ours_is_left_alone(split):
    split.work.mkdir()
    (split.work / "holiday.mp4").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        split.run()
    assert [p.name for p in split.work.iterdir()] == ["holiday.mp4"]


def test_what_a_killed_render_left_is_cleared_and_never_in_the_way(split):
    interrupted(split)
    for name in ("chunk_00002.g1a1_render__temp.mp4", ".chunk_00002.g1a1_render__temp.mp4.seg0000.mp4"):
        (split.work / name).write_bytes(b"half a part")
    (split.work / "chunk_00002.notes").mkdir()
    split.run()
    left = [p.name for p in split.work.iterdir() if "chunk_00002" in p.name and p.suffix != ".log"]
    assert sorted(left) == ["chunk_00002.g2a1_render.mp4", "chunk_00002.notes"]
    assert len(pictures(split.final)) == FRAMES


def test_the_video_may_not_change_under_the_render(split, monkeypatch):
    real = dist.copy_slice

    def touched(source, chunk, codec, output):
        real(source, chunk, codec, output)
        os.utime(source, ns=(1, 1))
    monkeypatch.setattr(dist, "copy_slice", touched)
    with pytest.raises(RuntimeError, match="changed"):
        split.run()


# -- a card that fails -------------------------------------------------------------------------------------

@pytest.mark.parametrize("order", ["fail-once", "short-once", "junk-once"])
def test_a_failed_chunk_is_tried_once_more(split, order):
    split.orders(f"chunk_00001={order}")
    split.run()
    assert names(split.started()) == sorted(ALL + ["chunk_00001"])
    assert len(pictures(split.final)) == FRAMES


def test_the_second_try_goes_to_the_other_card(split):
    split.orders(" ".join(f"{name}@GPU-bad=fail" for name in ALL))
    split.run(gpus=("GPU-bad", "GPU-good"))
    started = split.started()
    failed = {name for name, card in started if card == "GPU-bad"}
    assert failed and {name for name, card in started if card == "GPU-good"} == set(ALL)
    assert len(pictures(split.final)) == FRAMES


def test_a_chunk_that_keeps_failing_stops_the_job(split):
    split.orders("chunk_00000=fail")
    with pytest.raises(RuntimeError, match="gave up"):
        split.run()
    assert names(split.started()).count("chunk_00000") == 2
    assert not split.final.exists()


def test_a_refusal_is_not_tried_again(split):
    split.orders("chunk_00000=refuse")
    with pytest.raises(RuntimeError, match="refused"):
        split.run()
    assert names(split.started()) == ["chunk_00000"]


def test_a_chunk_that_hangs_is_ended_and_tried_again(split, monkeypatch):
    monkeypatch.setattr(dist, "CHUNK_STALL_S", 1.5)
    split.orders("chunk_00001=hang-once")
    t0 = time.monotonic()
    split.run()
    assert time.monotonic() - t0 < 60
    assert names(split.started()).count("chunk_00001") == 2


def test_stopping_ends_the_children_and_keeps_what_is_done(split, monkeypatch):
    split.orders("chunk_00001=hang")
    alive = []
    popen = subprocess.Popen

    class Watched(popen):
        def __init__(self, command, *args, **kwargs):
            super().__init__(command, *args, **kwargs)
            if "child.py" in " ".join(map(str, command)):
                alive.append(self)
    monkeypatch.setattr(dist.subprocess, "Popen", Watched)

    def stop(_seconds):
        if len(alive) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(dist, "_wait_tick", lambda event: (event.wait(0.05), stop(0)))
    with pytest.raises(KeyboardInterrupt):
        split.run()
    assert all(child.poll() is not None for child in alive), "no render may go on without its owner"
    split.orders("")
    split.started()
    monkeypatch.setattr(dist, "_wait_tick", lambda event: event.wait(0.05))
    split.run()
    assert names(split.started()) == ALL[1:]


# -- who gets which chunk ------------------------------------------------------------------------------------

def test_a_slow_card_waits_when_the_fast_one_will_finish_first():
    chunks = [dist.Chunk(i, i * 100, i * 100 + 100, 0, 0) for i in range(4)]
    now = [0.0]
    work = dist._Dispatch(chunks, ["fast", "slow"], clock=lambda: now[0])
    work.take(0), work.take(1)
    now[0] = 1.0
    work.done(0, chunks[0])                         # 100 frames/s
    assert work.take(0).index == 2
    now[0] = 20.0
    work.done(1, chunks[1])                         # 5 frames/s: 20 s for the last chunk
    work.started[0] = 19.5                          # the fast card is half way through a 1 s chunk
    assert work.offer(1) is None                    # 1.5 s on the fast card
    now[0] = 60.0                                   # ...which has been stuck for 40 s
    assert work.offer(1).index == 3


def test_nothing_is_handed_out_after_a_stop():
    chunks = [dist.Chunk(i, i * 100, i * 100 + 100, 0, 0) for i in range(3)]
    work = dist._Dispatch(chunks, ["a", "b"])
    work.take(0), work.take(1)
    waiting = []
    thread = threading.Thread(target=lambda: waiting.append(work.take(1)))
    work.done(1, chunks[1])
    work.take(1)
    thread.start()                                  # nothing left to do, but one chunk could still come back
    work.halt()
    work.failed(0, chunks[0], RuntimeError("stopped"))
    thread.join(5)
    assert waiting == [None] and work.take(0) is None


# -- permission and the update lock --------------------------------------------------------------------------

def test_every_chunk_asks_and_a_withdrawn_permission_stops_the_job(split):
    split.run()
    assert len(split.state.permits) == 4
    split.final.unlink(), shutil.rmtree(split.work)
    split.started()
    split.state.allowed = False
    with pytest.raises(RuntimeError, match="revoked"):
        split.run()
    assert split.started() == [] and not split.final.exists()


def _consent(studio, **changes):
    import api
    scope = api._project_consent_scopes(studio.record)[0][0]
    fields = {"project_id": studio.record["id"], "subject_id": scope["subject_id"], "target_ids": [scope["target_id"]],
              "source_mapping": scope["source_mapping"], "input_sha256": scope["input_sha256"],
              "operations": ["render", "resume"], "terms_version": api._intended_use.terms_version(),
              "granted_at": NOW.isoformat(), "expires_at": UNTIL, **changes}
    studio.record["consent_records"] = [consent_record.create_record(**fields)]
    checkpoints.save(studio.record)


@pytest.fixture
def chunked(studio, monkeypatch):  # noqa: F811
    import api
    monkeypatch.setattr(api, "_terms_refusal", lambda: None)
    document = project_io.from_checkpoint(studio.record, studio.path)
    Path(studio.path).write_text(json.dumps(document), encoding="utf-8")
    slice_, project = studio.root / "chunk_source.mp4", str(studio.root / "chunk.roop")
    slice_.write_bytes(b"a slice of the target")
    dist._project_for_chunk(document, studio.path, str(slice_), dist.Chunk(0, 10, 50, 0, 1),
                            str(studio.root / "chunk_render.mp4"), project)
    chunk_id = json.loads(Path(project).read_text(encoding="utf-8"))["id"]
    return types.SimpleNamespace(api=api, document=document, project=project, id=chunk_id, studio=studio)


def _split(chunked):
    return project_render.authorize_split(chunked.document, chunked.studio.path, CFG)[0]


def test_a_chunk_renders_under_its_projects_permission_and_no_wider(chunked):
    _consent(chunked.studio)
    project_render.authorize_chunk(_split(chunked), chunked.project, CFG)
    assert chunked.api._authorize_project_consent(chunked.id, {}, "render") == (True, "ok")
    assert not chunked.api._authorize_project_consent(chunked.id, {}, "export")[0]
    given = checkpoints.load(chunked.id)["consent_records"]
    assert [g["expires_at"] for g in given] == [UNTIL]


def test_no_permission_no_split(chunked):
    with pytest.raises(PermissionError):
        _split(chunked)


def test_a_permission_withdrawn_meanwhile_stops_the_next_chunk(chunked):
    _consent(chunked.studio)
    record = _split(chunked)
    stored = checkpoints.load(record["id"])
    stored["consent_records"] = [consent_record.revoke(r, NOW.isoformat()) for r in stored["consent_records"]]
    checkpoints.save(stored)
    with pytest.raises(PermissionError):
        project_render.authorize_chunk(record, chunked.project, CFG)


@pytest.mark.parametrize("change", ["face", "person"])
def test_a_chunk_with_another_face_or_person_gets_nothing(chunked, change):
    _consent(chunked.studio)
    record = _split(chunked)
    if change == "face":
        chunked.studio.source.write_bytes(b"somebody else")
    else:
        document = json.loads(Path(chunked.project).read_text(encoding="utf-8"))
        document["face_bank"]["target_to_source"] = {"p2": "src-1"}
        document["face_bank"].get("selection", {}).update(
            target_person_source_mapping={"p2": "src-1"}, target_person_ids=["p2"], selected_target_person_id="p2")
        document["face_bank"]["target_person_ids"] = ["p2"]
        Path(chunked.project).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises((PermissionError, project_io.MediaMismatchError)):
        project_render.authorize_chunk(record, chunked.project, CFG)


def test_a_child_renders_under_its_owners_lock_and_nobody_else_does(tmp_path, monkeypatch):
    lock = tmp_path / ".update-snapshots" / ".transaction.lock"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import update_lock; from pathlib import Path; "
            "l = update_lock.render_lease(Path(sys.argv[2])); print(type(l).__name__); l and l.release()")

    def child(holder):
        env = {**os.environ, "ROOP_RUNTIME_LEASE_HOLDER": str(holder)}
        return subprocess.run([sys.executable, "-c", code, APP, str(tmp_path)], env=env, capture_output=True, text=True,
                              check=True).stdout.strip()
    held = update_lock.try_acquire_activity_lease(tmp_path)
    try:
        assert lock.exists()
        assert child(os.getpid()) == "BorrowedLease"
        assert child(4) == "NoneType", "not our parent"
        assert child("") == "NoneType"
    finally:
        held.release()
    assert child(os.getpid()) == "ActivityLease", "nobody holds it: the child takes its own"


def test_two_split_renders_do_not_run_at_once(split):
    held = update_lock.try_acquire_activity_lease(path=split.lock)
    try:
        with pytest.raises(RuntimeError, match="another render or an update"):
            split.run()
    finally:
        held.release()


def test_the_documented_command_finds_everything_it_needs():
    """`cd app; python -m roop.distributed_render` does not put the repository root on the path; signing lives there."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                                        if p and not os.path.isdir(os.path.join(p, "face_engine")))
    code = "import runpy, sys; sys.argv = ['x', '--help']\ntry: runpy.run_module('roop.distributed_render', run_name='__main__')\nexcept SystemExit: pass\nfrom roop import provenance; print('ready')"
    result = subprocess.run([sys.executable, "-c", code], cwd=APP, env=env, capture_output=True, text=True)
    assert result.stdout.strip().endswith("ready"), result.stderr[-800:]


# -- many jobs -----------------------------------------------------------------------------------------------

def test_thirty_jobs_in_a_row_leave_nothing_behind(split):
    threads = threading.active_count()
    for _ in range(30):
        split.run(target_seconds=4.0)
        assert dist._count(str(split.final)) == FRAMES
        shutil.rmtree(split.work)
        split.final.unlink(), Path(str(split.final) + ".provenance.json").unlink()
    assert threading.active_count() <= threads + 1
    assert not list(split.root.glob(".*tmp*"))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
