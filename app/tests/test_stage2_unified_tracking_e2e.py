"""Stage 5 of tracking, end to end: default settings only, from the finder's faces to the painted picture.

The first part runs everywhere: a hug between Anna, who is swapped, and Ben, who is not, with stand-ins for the three
networks and the real code between, behind and after them. The last test is a real render with the real networks, on a
local clip that ROOP_TRACKING_CLIP names."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from insightface.app.common import Face  # noqa: E402
from roop import foreground_cutout as fc, stage_cache as sc, tracking_config as tc  # noqa: E402
from roop.samurai_sentry import BYSTANDER, TARGET, TrackedFace, rle_encode  # noqa: E402
from roop.stage2_plan import build_stage2_plan  # noqa: E402
from roop.temporal_state_machine import SwapState  # noqa: E402
from roop.track_lock import RAW, STATE  # noqa: E402

N, H, W = 120, 720, 1280
HUG, LOST = range(50, 80), range(60, 66)          # Ben's head is in front of Anna's; the finder's gap is filled
GONE = range(67, 79)                              # and here nothing filled it
ANNA, BEN = np.eye(8, dtype=np.float32)[:2]
SOURCES = {1: (0, ANNA), 2: (None, BEN)}
FIVE = np.array([[0.3, 0.38], [0.7, 0.38], [0.5, 0.56], [0.34, 0.76], [0.66, 0.76]])


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def ben_x(f):
    return 540 if f in HUG else 900


def record(tid, x, look, **more):
    box = np.array([x, 200, x + 200, 460], np.float32)
    kps = (box[:2] + FIVE * (box[2:] - box[:2])).astype(np.float32)
    return Face(bbox=box, kps=kps, det_score=0.9, embedding=look, normed_embedding_seen=True, _track_id=tid,
                **{RAW: (kps.copy(), None, box.copy())}, **more)


def found_by_the_finder():
    found = {f: [record(1, 400, ANNA, **({"_interpolated": True} if f in LOST else {})), record(2, ben_x(f), BEN)]
             for f in range(N)}
    for f in GONE:
        del found[f][0]
    return found


def shape_of(x0, x1):
    mask = np.zeros((H // 2, W // 2), bool)
    mask[100:230, x0 // 2:x1 // 2] = True
    return rle_encode(mask)


class People:
    """SAM 2's stand-in: sees Anna up to Ben's cheek and all of Ben."""
    asked = []

    def __init__(self, size):
        self.size, self.device = 512, SimpleNamespace(type="cpu")
        self.stats = {"frames": 0, "seconds": 1.0, "admitted": 0, "refused": {}, "rejected_jumps": 0}
        People.asked, People.closed = [], False

    def track_shots(self, feed, shots):
        for first, last, people, _ in shots:
            People.asked.append((first, last, [p.role for p in people]))
            for f in range(first, last + 1):
                seen = {}
                for p in people:
                    x0, x1 = (400, 540 if f in HUG else 600) if p.role == TARGET else (ben_x(f), ben_x(f) + 200)
                    seen[p.id] = TrackedFace(f, p.id, p.role, p.source_face_id, np.array([x0, 200, x1, 460.0]), 0.9,
                                             False, False, shape_of(x0, x1))
                yield f, seen

    def close(self):
        People.closed = True


@pytest.fixture
def solved(monkeypatch):
    """Stage 2 after the finder, with nothing set: the defaults decide."""
    import roop.globals
    from roop import point_tracker, samurai_sentry, shot_feed, vram_governor
    from roop.procmgr_tracking import TrackingMixin
    for name in tc.ENV.values():
        monkeypatch.delenv(name, raising=False)

    class Feed:
        shape = (H, W)

        def __init__(self, *a, **k):
            pass

        def close(self):
            pass
    monkeypatch.setattr(roop.globals, "processing", True)
    monkeypatch.setattr(roop.globals, "_stage_cache", None, raising=False)
    monkeypatch.setattr(shot_feed, "VideoFeed", Feed)
    monkeypatch.setattr(samurai_sentry, "SamuraiSentryTracker", People)
    monkeypatch.setattr(samurai_sentry, "usable_size", lambda size: (size, None))
    monkeypatch.setattr(point_tracker, "unavailable_reason", lambda: "a stand-in run")
    monkeypatch.setattr(vram_governor, "admit_transient", lambda *a, **k: True)
    pm = TrackingMixin.__new__(type("Manager", (TrackingMixin,), {}))
    pm.processors, pm._video_fps = [], 30.0
    pm._temporal_faces, pm._track_source_map, pm._shot_boundaries = found_by_the_finder(), SOURCES, set()
    pm._temporal_covered, pm._track_assignments = N, {}
    pm.stage2_frame_plan = build_stage2_plan(pm._temporal_faces, SOURCES)[0]
    pm._solve_tracks("clip.mp4", 0, N, N)
    return pm


def swapped_everywhere(pm, f):
    """The painted picture of frame `f`, with a swap that runs over all it can reach."""
    from roop.ProcessMgr import ProcessMgr
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls, mgr._dispatch_epoch = SimpleNamespace(frame_idx=f, withheld=0), 1

    def paint(_i, face, frame, plate=None, region=None):
        x0, y0, x1, y1 = (int(v) for v in face["bbox"])
        frame[y0:y1, x0:x1] = 200
        return frame
    mgr.process_face = paint
    plate = np.full((H, W, 3), 50, np.uint8)
    anna, ben = pm._temporal_faces[f]
    return mgr._composite_faces([(0, anna)], plate, plate.copy(), [ben])


def test_the_defaults_follow_people_only_where_they_touch_and_smooth_both_ways(solved, capsys):
    (first, last, roles), = People.asked
    assert first <= HUG[0] and last >= HUG[-1] and last - first + 1 < N and sorted(roles) == [BYSTANDER, TARGET]
    anna = [solved._temporal_faces[f][0] for f in range(N)]
    assert all(x["_stage2_geometry"] for x in anna) and not any(RAW in x for x in anna)
    assert [f for f in range(N) if fc.CUTOUT in anna[f]] == list(HUG)
    assert solved._sam2_ran == "tiny"
    told = solved._trajectory.meta["tracking"]
    assert told["lock"] == "on" and told["people"] == "tiny" and told["people_frames"] == last - first + 1
    assert told["cutouts"] == len(HUG) and told["points"] == "off" and told["swapped_faces"] == N
    assert told["found_again"] == len(GONE)


def test_anna_stays_swapped_and_ben_stays_himself_through_the_hug(solved):
    for f in HUG:
        face = solved._temporal_faces[f][0]
        assert face[STATE] in (SwapState.LOCKED_CLEAN.value, SwapState.LOCKED_OCCLUDED.value)
        assert face.get("swap_weight", 1.0) == 1.0
        row = swapped_everywhere(solved, f)[330, :, 0]
        assert (row[540:740] == 50).all(), f                     # every pixel of Ben
        assert (row[402:532] == 200).all(), f                    # Anna up to two cells of border
        assert (np.diff(row[402:541].astype(int)) <= 0).all(), f    # and one soft step from her to him


def test_a_resumed_project_gets_the_same_faces_bit_for_bit_and_runs_no_network(solved, tmp_path, monkeypatch):
    path = str(tmp_path / "stage2.npz")
    sc.write_stage2(path, solved, frame_start=0, frame_count=N, ranges_abs=None, plan=solved.stage2_frame_plan)
    monkeypatch.setattr(People, "__init__", lambda *a: pytest.fail("SAM 2 was loaded again"))

    def back(start, count, points="adaptive_fast", sam2="tiny"):
        pm = SimpleNamespace()
        sc.restore_stage2(path, pm, new_start=start, new_count=count, current_ranges_abs=None,
                          build_plan=build_stage2_plan, points_mode=points, sam2=sam2)
        return pm
    solved_mode = solved._points_mode
    whole, part = back(0, N, solved_mode), back(55, 20, solved_mode)              # a chunk of a distributed render
    for pm, shift in ((whole, 0), (part, 55)):
        for f, faces in pm._temporal_faces.items():
            for new, old in zip(faces, solved._temporal_faces[f + shift], strict=True):
                assert sorted(new) == sorted(old)
                for key in old:
                    a, b = np.asarray(new[key]), np.asarray(old[key])
                    assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), key
    assert sorted(part._temporal_faces) == list(range(20))
    with pytest.raises(sc.Unserializable, match="SAM 2"):
        back(0, N, solved_mode, sam2=None)
    monkeypatch.setenv(tc.ENV["bystander_foreground_cutout"], "0")
    with pytest.raises(sc.Unserializable, match="tracking settings"):
        back(0, N, solved_mode)


def test_the_chunks_of_a_distributed_render_read_one_solved_clip(solved, tmp_path):
    import stage_checkpoint
    solved._active_ranges = [(0, N - 1)]
    whole = stage_checkpoint.shared_tracks(f"write:0:{tmp_path}")
    assert whole.tracks_only and whole.save_stage1(frame_start=0, frame_count=N, ranges=solved._active_ranges,
                                                   stats={"mode": "sparse_auto_range", "scene_cuts_canonical": [90]})
    assert whole.save_stage2(solved, frame_start=0, frame_count=N) and not whole.save_trajectory(None)
    for start in (0, 45, 85):                                    # each chunk child counts from its own frame 0
        chunk = stage_checkpoint.shared_tracks(f"read:{start}:{tmp_path}")
        ranges, _, stats = chunk.restore_stage1(frame_start=0, frame_count=35)
        assert ranges == [(0, 34)] and stats["scene_cuts_canonical"] == ([5] if start == 85 else [])
        pm = SimpleNamespace(_active_ranges=ranges)
        assert not chunk.tracks_only and chunk.restore_stage2(pm, frame_start=0, frame_count=35)
        for f in range(35):
            assert pm._temporal_faces[f][0]["kps"].tobytes() == solved._temporal_faces[f + start][0]["kps"].tobytes()
    (tmp_path / "tracks.stage2.npz").write_bytes(b"damaged")
    broken = stage_checkpoint.shared_tracks(f"read:0:{tmp_path}")
    assert not broken.restore_stage2(SimpleNamespace(_active_ranges=ranges), frame_start=0, frame_count=35)


# ── one source of truth, one process, and live mode left alone ───────────────────────────────────────────────
def test_every_model_is_gone_before_the_swap_models_load(solved, monkeypatch):
    from roop import model_lifecycle, vram_governor
    order = []
    monkeypatch.setattr(model_lifecycle, "end_stage", lambda stage: order.append(stage) or [])
    solved._temporal_faces = found_by_the_finder()
    solved._solve_tracks("clip.mp4", 0, N, N)
    assert People.closed and order[-1] == "stage2" and not vram_governor._transient
    batch = (APP / "roop" / "procmgr_batch.py").read_text(encoding="utf-8")
    assert batch.index("self._solve_tracks(") < batch.index("_st.enter(_st.STAGE_3_MAIN_SWAP") < batch.index(
        "ThreadPoolExecutor(", batch.index("_st.enter(_st.STAGE_3_MAIN_SWAP"))


def test_the_render_does_not_smooth_a_solved_face_again(solved):
    from roop.ProcessMgr import ProcessMgr
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls = SimpleNamespace()                                 # any filter it reached for would be missing here
    mgr.options = SimpleNamespace(stabilize_method="one_euro", stabilize_landmarks=True)
    face = solved._temporal_faces[10][0]
    before = {k: np.copy(face[k]) for k in ("kps", "bbox")}
    mgr._apply_stab(face)
    assert all(np.array_equal(face[k], v) for k, v in before.items())
    # the other smoothers of the repository are not on the way to a frame
    for part in (APP / "roop").glob("procmgr_*.py"), [APP / "roop" / "ProcessMgr.py"]:
        for path in part:
            text = path.read_text(encoding="utf-8")
            for other in ("processors.frame.temporal_stabilizer", "vectorized_pipeline", "optimized_processor",
                          "face_engine.pipeline.temporal"):
                assert other not in text, (path.name, other)


def test_live_mode_loads_nothing_of_the_two_way_solver():
    code = ("import sys, roop.live_mode; bad = [m for m in ('sam2_runs', 'samurai_sentry', 'point_tracker', "
            "'point_stage', 'hard_spans', 'track_lock', 'foreground_cutout', 'trajectory_cache', 'stage_cache') "
            "if 'roop.' + m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=APP, check=True, timeout=120)
    callers = [p.name for p in (APP / "roop").rglob("*.py") if "self._solve_tracks(" in p.read_text(encoding="utf-8")]
    assert callers == ["procmgr_batch.py"]                       # only a file render reaches it


def test_without_the_model_the_render_goes_on_and_says_why(solved, monkeypatch, capsys):
    from roop import samurai_sentry
    monkeypatch.setattr(samurai_sentry, "usable_size", lambda size: (None, "not approved here"))
    solved._temporal_faces = found_by_the_finder()
    solved._solve_tracks("clip.mp4", 0, N, N)
    assert solved._sam2_ran is None and "not approved here" in capsys.readouterr().out
    assert solved._temporal_faces[64][0]["_stage2_geometry"] and fc.CUTOUT not in solved._temporal_faces[64][0]


@pytest.mark.skipif(not os.environ.get("ROOP_TRACKING_CLIP"), reason="ROOP_TRACKING_CLIP names no local clip")
def test_a_real_render_with_the_defaults_and_its_resume(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in tc.ENV.values()}
    done = subprocess.run([sys.executable, str(APP / "tests" / "verify_tracking_render.py"),
                           os.environ["ROOP_TRACKING_CLIP"], str(tmp_path)], cwd=APP, env=env, timeout=600,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    report = tmp_path / "report.json"
    assert report.is_file(), done.stdout[-3000:] + done.stderr[-3000:]
    told = json.loads(report.read_text(encoding="utf-8"))
    first, again = told["first"]["frames"], told["again"]["frames"]
    frames = [int(f) for f in first]
    assert told["first"]["file"] and told["again"]["file"] and frames
    assert frames == list(range(frames[0], frames[-1] + 1))                      # swapped without a gap
    assert all(x["changed"] for x in first.values() if x["opacity"] == 1.0)
    assert any(x["cut"] for x in first.values()) and not any(x["touched"] for x in first.values())
    assert again == first                                                        # and nothing was tracked again
    assert "Stage 2 restored" in done.stdout
