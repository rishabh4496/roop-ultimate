import json
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roop import distributed_render as dist


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def test_plan_gop_boundaries_and_stream_copy(tmp_path):
    source = tmp_path / "source.mp4"
    dist._run([dist.ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i",
               "testsrc2=size=256x256:rate=20:duration=2", "-c:v", "libx264",
               "-g", "10", "-keyint_min", "10", "-sc_threshold", "0",
               "-bf", "2", str(source)])
    chunks, codec, rate = dist.plan_chunks(str(source), 0.49)
    assert codec == "h264"
    assert rate == 20
    assert [(c.start_frame, c.end_frame) for c in chunks] == [
        (0, 10), (10, 20), (20, 30), (30, 40)]
    for chunk in chunks:
        sliced = tmp_path / f"slice{chunk.index}.mp4"
        dist.copy_slice(str(source), chunk, codec, str(sliced))
        assert dist._count(str(sliced)) == chunk.frames
        assert dist._first_nal_is_idr(str(sliced), codec)
    listing = tmp_path / "concat.txt"
    listing.write_text("".join(f"file 'slice{i}.mp4'\n" for i in range(4)),
                       encoding="utf-8")
    joined = tmp_path / "joined.mp4"
    dist._run([dist.ffmpeg_binary(), "-v", "error", "-f", "concat", "-safe", "0",
               "-i", str(listing), "-c", "copy", str(joined)])
    assert dist._count(str(joined)) == 40


def test_non_keyframe_trim_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(dist, "_probe", lambda *a, **kw: {
        "streams": [{"codec_name": "h264", "avg_frame_rate": "20/1"}],
        "packets": [{"pts_time": str(i / 20), "flags": "K_" if i % 10 == 0 else "__"}
                    for i in range(21)]})
    with pytest.raises(ValueError, match="trim start"):
        dist.plan_chunks("unused", frame_start=1)
    with pytest.raises(ValueError, match="trim end"):
        dist.plan_chunks("unused", frame_end=9)


def test_gop_halo_decodes_context_and_writes_only_the_logical_window(tmp_path):
    from roop.procmgr_batch import should_emit_frame

    source = tmp_path / "source.mp4"
    dist._run([dist.ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i",
               "testsrc2=size=128x128:rate=24:duration=3", "-c:v", "libx264",
               "-g", "12", "-keyint_min", "12", "-sc_threshold", "0",
               "-bf", "2", str(source)])
    chunks, codec, _ = dist.plan_chunks(str(source), n_chunks=3, halo=12)
    assert [(c.frames, c.pre_roll, c.post_roll) for c in chunks] == [
        (24, 0, 12), (24, 12, 12), (24, 12, 0)]
    middle = chunks[1]
    sliced = tmp_path / "middle.mp4"
    dist.copy_slice(str(source), middle.decode, codec, str(sliced))
    assert dist._count(str(sliced)) == 48
    assert dist._first_nal_is_idr(str(sliced), codec)

    window = (middle.pre_roll, middle.pre_roll + middle.frames)
    emitted = [middle.decode.start_frame + i for i in range(middle.decode.frames)
               if should_emit_frame(window, i)]
    assert emitted == list(range(24, 48))


def test_vfr_rejected(monkeypatch):
    monkeypatch.setattr(dist, "_probe", lambda *a, **kw: {
        "streams": [{"codec_name": "hevc", "avg_frame_rate": "20/1"}],
        "packets": [{"pts_time": "0", "flags": "K_"},
                    {"pts_time": ".05", "flags": "__"},
                    {"pts_time": ".20", "flags": "K_"}]})
    with pytest.raises(ValueError, match="variable-frame-rate"):
        dist.plan_chunks("unused")


def test_gpu_mask_respected(monkeypatch):
    class Result:
        stdout = "0, GPU-a\n1, GPU-b\n2, GPU-c\n"
    monkeypatch.setattr(dist, "_run", lambda *a, **kw: Result())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert dist.detect_gpus() == ["GPU-c", "GPU-a"]


def test_chunk_project_is_local_and_audio_disabled(tmp_path):
    originals = tmp_path / "originals"
    originals.mkdir()
    asset = originals / "face.png"
    asset.write_bytes(b"test")
    original_project = originals / "job.roop"
    doc = {"format": "roop-session", "project_version": 1,
           "media": {"target": {}, "sources": [{"id": "source-1",
               "relative_path": "face.png", "absolute_path": "C:/stale/face.png"}]},
           "timeline": {"frame_start": 20, "frame_end": 30},
           "settings": {"blend_ratio": .85}, "automation": {}}
    project = tmp_path / "worker.roop"
    chunk = dist.Chunk(0, 20, 30, Fraction(1), Fraction(3, 2))
    dist._project_for_chunk(doc, str(original_project), str(tmp_path / "slice.mp4"),
                            chunk, str(tmp_path / "out.mp4"), str(project))
    saved = json.loads(project.read_text(encoding="utf-8"))
    assert saved["timeline"]["frame_start"] == 0
    assert saved["timeline"]["frame_end"] == 10
    assert saved["settings"]["skip_audio"] is True
    assert saved["settings"]["blend_ratio"] == .85
    assert saved["render"]["filename"] == "out.mp4"
    assert dist.project_io.resolve_media(saved["media"]["sources"][0], str(project)) == str(asset)


def test_the_chunk_target_keeps_the_media_id_its_settings_name(tmp_path):
    """The settings carry `target_media_id` of the ORIGINAL target (its face bank). Without it on the slice's entry
    the headless loader failed every chunk with 'target media is no longer loaded'."""
    doc = {"format": "roop-session", "project_version": 1,
           "media": {"target": {"id": "t1", "target_media_id": "abc123", "absolute_path": "C:/x/clip.mp4"},
                     "sources": []},
           "timeline": {"frame_start": 0, "frame_end": 30},
           "settings": {"target_media_id": "abc123"}, "automation": {}}
    project = tmp_path / "worker.roop"
    dist._project_for_chunk(doc, str(tmp_path / "job.roop"), str(tmp_path / "slice.mp4"),
                            dist.Chunk(0, 0, 30, Fraction(0), Fraction(1)), str(tmp_path / "out.mp4"), str(project))
    saved = json.loads(project.read_text(encoding="utf-8"))
    assert saved["media"]["target"]["target_media_id"] == saved["settings"]["target_media_id"] == "abc123"
    assert saved["media"]["target"]["absolute_path"].endswith("slice.mp4")
    from roop import project_render
    (tmp_path / "slice.mp4").write_bytes(b"x")            # the loader checks that the target file exists
    record = project_render._checkpoint_from_project(saved, str(project), cfg=None)
    assert record["inputs"]["target"]["target_media_id"] == "abc123"
    assert record["inputs"]["target_context"]["target_media_id"] == "abc123"


def test_run_reads_a_child_s_utf8_output_whatever_the_locale(tmp_path):
    """The render prints box-drawing characters and em dashes. Decoded with the Windows ANSI code page the reader
    raised, stdout came back None and every chunk failed."""
    script = tmp_path / "child.py"
    script.write_text("import sys\nsys.stdout.buffer.write('\\u2554\\u2550 done \\u2014 ok\\n'.encode('utf-8'))\n",
                      encoding="utf-8")
    result = dist._run([sys.executable, str(script)])
    assert "\u2554\u2550 done \u2014 ok" in result.stdout
    failing = tmp_path / "fail.py"
    failing.write_text("import sys\nsys.stdout.buffer.write('\\u2550 boom\\n'.encode('utf-8'))\nsys.exit(3)\n",
                       encoding="utf-8")
    log = tmp_path / "fail.log"
    with pytest.raises(RuntimeError, match="boom"):
        dist._run([sys.executable, str(failing)], log_path=str(log))
    assert "\u2550 boom" in log.read_text(encoding="utf-8"), "a failed chunk's log must be kept"


# --- multi-GPU worker isolation (Stage 5) -----------------------------------
# One GPU is all this rig has, so the orchestration is exercised with stubs; what is
# asserted is the contract that makes the CUDA-stream work safe across workers: each
# worker is its OWN process (torch streams, the caching allocator and cuBLAS workspaces
# are process-private), pinned to exactly one physical GPU and addressing it as device
# 0, and no GPU ever runs two chunks at once.
def _stub_render_distributed(monkeypatch, tmp_path, gpus, n_chunks, render_seconds=0.05, solver=None,
                             verify_chunks=lambda paths: [], document_settings=None, remux=None,
                             available_gb=None, workers_per_gpu=1, free_vram_gb=None):
    import sys
    import threading
    import time
    import types

    source = tmp_path / "target.mp4"
    source.write_bytes(b"x")
    document = {"media": {"target": {}, "sources": []}, "timeline": {}, "settings": dict(document_settings or {})}
    chunks = [dist.Chunk(i, i * 10, (i + 1) * 10, Fraction(i), Fraction(i + 1))
              for i in range(n_chunks)]
    monkeypatch.setattr(dist.project_io, "load_project", lambda p: document)
    monkeypatch.setattr(dist.project_io, "resolve_media", lambda ref, p: str(source))
    monkeypatch.setattr(dist, "plan_chunks", lambda *a, **k: (chunks, "h264", Fraction(10)))
    monkeypatch.setattr(dist, "detect_gpus", lambda: list(gpus))
    monkeypatch.setattr(dist, "copy_slice",
                        lambda src, chunk, codec, dest: Path(dest).write_bytes(b"s"))

    def project_for_chunk(doc, project_path, src, chunk, output, destination):
        Path(destination).write_text(json.dumps({"id": f"p{chunk.index}"}), encoding="utf-8")
    monkeypatch.setattr(dist, "_project_for_chunk", project_for_chunk)
    monkeypatch.setattr(dist, "_signature", lambda path: ("h264", 1920, 1080))
    monkeypatch.setattr(dist, "_verify_chunks", verify_chunks)
    monkeypatch.setattr(dist, "_timeline_problems", lambda path, rate, expected: [])
    monkeypatch.setattr(dist, "_available_ram_gb", lambda: available_gb)
    monkeypatch.setattr(dist, "_duration",
                        lambda path: float(sum(c.frames for c in chunks)) / 10
                        if path.endswith("joined.mp4") or path.endswith("final.mp4")
                        else 1.0)
    total = sum(c.frames for c in chunks)
    monkeypatch.setattr(dist, "_count",
                        lambda path: total if path.endswith(("joined.mp4", "final.mp4")) else 10)

    checkpoint = types.ModuleType("project_checkpoint")
    checkpoint.project_path = lambda cid: str(tmp_path / f"{cid}.ckpt")
    monkeypatch.setitem(sys.modules, "project_checkpoint", checkpoint)
    from roop import project_render, provenance_v2
    import update_lock
    monkeypatch.setattr(dist.finalize_output, "finalize_render", remux or (
        lambda joined, out, **kw: Path(out).write_bytes(b"o") and {"ok": True, "labelled": True, "notes": []}))
    monkeypatch.setattr(dist.finalize_output, "export_receipt", lambda path: {})
    monkeypatch.setattr(provenance_v2, "publish_local_receipt", lambda *a, **k: {})
    monkeypatch.setattr(project_render, "authorize_split", lambda *a, **k: ({"id": "p"}, "plan"))
    monkeypatch.setattr(project_render, "authorize_chunk", lambda *a: None)
    monkeypatch.setattr(update_lock, "try_acquire_runtime_lease",
                        lambda: update_lock.try_acquire_activity_lease(path=tmp_path / "lock"))

    class Cfg:
        output_video_codec = "libx264"
        output_video_format = "mp4"
        clear_output = False
        video_swapping_method = "In-Memory processing"
    settings = types.ModuleType("settings")
    settings.Settings = lambda path: Cfg()
    monkeypatch.setitem(sys.modules, "settings", settings)

    calls, active, overlaps, lock = [], {}, [], threading.Lock()
    solved = _stub_render_distributed.solved = []

    def fake_run(command, *, timeout=None, env=None, cwd=None, log_path=None, stop=None):
        if env and env.get("ROOP_DISTRIBUTED_TRACKS", "").startswith("write"):
            solved.append((command, env))
            if solver:
                solver(env)
            raise dist.ChildFailed("stopped before the render was finished", 1)      # what a stopped render returns
        if "--render" in command:
            device = env["CUDA_VISIBLE_DEVICES"]
            with lock:
                calls.append({"command": list(command), "env": dict(env), "cwd": cwd,
                              "thread": threading.get_ident()})
                if active.get(device):
                    overlaps.append(device)
                active[device] = active.get(device, 0) + 1
            time.sleep(render_seconds[device] if isinstance(render_seconds, dict) else render_seconds)
            Path(command[command.index("--output") + 1]).write_bytes(b"r")
            with lock:
                active[device] -= 1
        elif command[-1].endswith("joined.mp4"):
            Path(command[-1]).write_bytes(b"j")
        return types.SimpleNamespace(stdout="", stderr="", returncode=0)
    monkeypatch.setattr(dist, "_run", fake_run)
    # the stub final file is named by the caller; give _count/_duration their names
    final = str(tmp_path / "final.mp4")
    monkeypatch.setattr(dist, "_free_vram_gb", lambda device: free_vram_gb)
    dist.render_distributed(str(tmp_path / "job.roop"), final, work_dir=str(tmp_path / "w"),
                            workers_per_gpu=workers_per_gpu)
    return calls, overlaps


def test_each_worker_is_a_separate_process_pinned_to_one_gpu(monkeypatch, tmp_path):
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a", "GPU-b"], 6)
    assert len(calls) == 6                                   # every chunk rendered once
    for call in calls:
        command = call["command"]
        assert command[0] == sys.executable                  # a child process, not a thread
        assert command[command.index("--cuda_device_id") + 1] == "0"
        assert call["env"]["CUDA_VISIBLE_DEVICES"] in ("GPU-a", "GPU-b")
        assert "," not in call["env"]["CUDA_VISIBLE_DEVICES"]    # exactly one GPU
    assert {c["env"]["CUDA_VISIBLE_DEVICES"] for c in calls} == {"GPU-a", "GPU-b"}
    assert overlaps == []                                    # no GPU ran two chunks at once


def test_the_whole_clip_is_tracked_once_and_every_chunk_reads_its_part(monkeypatch, tmp_path):
    def solver(env):
        folder = Path(env["ROOP_DISTRIBUTED_TRACKS"].split(":", 2)[2])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tracks.json").write_text('{"stage2": {}}', encoding="utf-8")
    calls, _ = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 3, solver=solver)
    assert len(_stub_render_distributed.solved) == 1
    reads = [c["env"]["ROOP_DISTRIBUTED_TRACKS"].split(":", 2) for c in calls]
    assert [(kind, int(offset)) for kind, offset, _ in reads] == [("read", 0), ("read", 10), ("read", 20)]


def test_without_shared_tracks_every_chunk_still_renders(monkeypatch, tmp_path, capsys):
    calls, _ = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 3)
    assert len(calls) == 3 and not any("ROOP_DISTRIBUTED_TRACKS" in c["env"] for c in calls)
    assert "tracks its own part" in capsys.readouterr().out


def test_one_chunk_needs_no_extra_process(monkeypatch, tmp_path):
    calls, _ = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 1)
    assert len(calls) == 1 and _stub_render_distributed.solved == []


def _recording_remux(seen):
    def finalize(joined, out, **kwargs):
        seen.append({"audio": kwargs["audio_source"], "first": kwargs["trim_start"], "last": kwargs["trim_end"], **kwargs})
        Path(out).write_bytes(b"o")
        return {"ok": True, "labelled": True, "notes": []}
    return finalize


def test_the_join_remuxes_an_override_track_with_the_slip_taken_from_the_source_video(monkeypatch, tmp_path):
    seen = []
    track = str(tmp_path / "dub.wav")
    _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 3, remux=_recording_remux(seen),
                             document_settings={"override_audio_path": track, "audio_offset_ms": 250})
    assert len(seen) == 1, "the audio is attached ONCE, to the joined video"
    assert seen[0]["audio"] == track
    assert seen[0]["video_source"] == str(tmp_path / "target.mp4")      # the trim comes from the video, not the audio file
    assert seen[0]["audio_offset_ms"] == 250.0
    assert (seen[0]["first"], seen[0]["last"]) == (0, 30)


def test_a_slip_alone_keeps_the_source_audio_but_still_takes_the_slip(monkeypatch, tmp_path):
    seen = []
    _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 2, remux=_recording_remux(seen),
                             document_settings={"audio_offset_ms": -120})
    assert seen[0]["audio"] == str(tmp_path / "target.mp4")
    assert seen[0]["audio_offset_ms"] == -120.0


def test_a_legacy_lipsync_upload_is_still_the_remuxed_track(monkeypatch, tmp_path):
    seen = []
    track = str(tmp_path / "old_dub.wav")
    _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 2, remux=_recording_remux(seen),
                             document_settings={"lipsync_enabled": True, "lipsync_audio_source": "upload", "lipsync_audio_path": track})
    assert seen[0]["audio"] == track and seen[0]["video_source"] == str(tmp_path / "target.mp4")


def test_with_no_override_and_no_slip_the_sources_own_sound_is_used(monkeypatch, tmp_path):
    seen = []
    _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 2, remux=_recording_remux(seen))
    assert seen[0]["audio"] == seen[0]["video_source"] and seen[0]["audio_offset_ms"] == 0
    assert seen[0]["metadata"]["synthetic_media"] == "true", "the joined deliverable must carry the label"


def test_workers_never_outnumber_chunks_and_never_share_a_gpu(monkeypatch, tmp_path):
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path,
                                               ["GPU-a", "GPU-b", "GPU-c"], 2)
    assert len(calls) == 2
    assert len({c["env"]["CUDA_VISIBLE_DEVICES"] for c in calls}) == 2   # one chunk per GPU
    assert overlaps == []


def test_unusable_chunks_stop_the_join_and_are_kept(monkeypatch, tmp_path):
    """A worker that 'finished' with a truncated file must stop the run BEFORE the concat list
    is written, with the chunk workspace left in place for inspection."""
    import pytest
    with pytest.raises(RuntimeError, match=r"chunk\(s\) unusable"):
        _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 2,
                                 verify_chunks=lambda paths: ["zero bytes: chunk_00001_render.mp4"])
    workspace = tmp_path / "w"
    assert workspace.is_dir() and any(workspace.iterdir()), "intermediates must be retained"
    assert not (workspace / "concat.txt").exists(), "no join list for unusable chunks"


def test_the_real_chunk_check_refuses_missing_empty_and_non_video_files(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"x" * 500)
    reasons = dist._verify_chunks([str(empty), str(junk), str(tmp_path / "gone.mp4")])
    assert len(reasons) == 3


# --- Phase 4 (2026-12-08): chunk sizing, heterogeneous GPUs, RAM guard, seam timeline -------------------------
def test_auto_chunk_count_is_one_per_gpu_or_a_multiple_of_the_gpu_count():
    assert dist.auto_chunk_count(55961, 1) == 1                 # one GPU: a chunk is only a process start and a seam
    assert dist.auto_chunk_count(3000, 2) == 2                  # short clip: one chunk per GPU
    assert dist.auto_chunk_count(50000, 2) == 4                 # 50k / (2 x 9000) = 2 per GPU
    assert dist.auto_chunk_count(200000, 3) == 9                # capped at 3 per GPU
    for frames in (1000, 20000, 50000, 120000):
        for gpus in (2, 3, 4):
            assert dist.auto_chunk_count(frames, gpus) % gpus == 0


def test_the_ram_guard_runs_only_as_many_workers_as_the_host_holds():
    assert dist.parallel_workers(2, 4, available_gb=20.0, worker_ram_gb=17.0) == 1     # a 32 GB desktop
    assert dist.parallel_workers(2, 4, available_gb=40.0, worker_ram_gb=17.0) == 2
    assert dist.parallel_workers(4, 2, available_gb=200.0) == 2                        # never more than chunks
    assert dist.parallel_workers(2, 4, available_gb=None) == 2                         # unknown RAM: not limited
    assert dist.parallel_workers(2, 4, available_gb=3.0) == 1                          # never zero


def test_a_host_without_ram_for_two_renders_uses_one_gpu(monkeypatch, tmp_path):
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a", "GPU-b"], 4, available_gb=20.0)
    assert len(calls) == 4
    assert {c["env"]["CUDA_VISIBLE_DEVICES"] for c in calls} == {"GPU-a"}


def test_a_faster_gpu_takes_more_chunks_instead_of_waiting_for_a_static_half(monkeypatch, tmp_path):
    """The queue is shared: each worker pulls the next chunk when it finishes one. A 4x faster card must end up with
    most of the chunks, not with the 50/50 split that leaves it idle while the slow card straggles."""
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-fast", "GPU-slow"], 10,
                                               render_seconds={"GPU-fast": 0.15, "GPU-slow": 0.6})
    taken = [c["env"]["CUDA_VISIBLE_DEVICES"] for c in calls]
    assert len(taken) == 10 and overlaps == []
    assert taken.count("GPU-fast") >= 7, taken


def test_workers_number_their_gpu_in_pci_order(monkeypatch, tmp_path):
    calls, _ = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 1)
    assert calls[0]["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def _gop_source(tmp_path, frames=600, gop=30):
    source = tmp_path / "gop.mp4"
    dist._run([dist.ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i",
               f"testsrc2=size=128x96:rate=30", "-frames:v", str(frames), "-c:v", "libx264",
               "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "2", str(source)])
    return str(source)


def test_n_chunks_cuts_at_the_keyframes_nearest_to_equal_shares(tmp_path):
    source = _gop_source(tmp_path)
    chunks, codec, rate = dist.plan_chunks(source, None, n_chunks=4)
    assert [(c.start_frame, c.end_frame) for c in chunks] == [(0, 150), (150, 300), (300, 450), (450, 600)]
    chunks, _, _ = dist.plan_chunks(source, None, n_chunks=7)               # 85.7 frames a share, GOP 30
    assert sum(c.frames for c in chunks) == 600 and len(chunks) == 7
    assert max(c.frames for c in chunks) - min(c.frames for c in chunks) <= 30
    auto, _, _ = dist.plan_chunks(source, None, n_workers=2)                # auto: short clip, one per GPU
    assert [(c.start_frame, c.end_frame) for c in auto] == [(0, 300), (300, 600)]


def test_the_seam_check_passes_a_clean_concat_and_catches_a_missing_frame(tmp_path):
    source = _gop_source(tmp_path)
    chunks, codec, rate = dist.plan_chunks(source, None, n_chunks=3)
    parts = []
    for chunk in chunks:
        part = tmp_path / f"part{chunk.index}.mp4"
        dist.copy_slice(source, chunk, codec, str(part))
        parts.append(part)
    listing = tmp_path / "concat.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
    joined = tmp_path / "joined.mp4"
    dist._run([dist.ffmpeg_binary(), "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
               "-c", "copy", str(joined)])
    assert dist._timeline_problems(str(joined), rate, 600) == []
    # A frame dropped while its neighbours keep their timestamps: the count is one short AND the step doubles there.
    holed = tmp_path / "holed.mp4"
    dist._run([dist.ffmpeg_binary(), "-v", "error", "-i", str(joined), "-vf", "select=not(eq(n\\,250))",
               "-fps_mode", "passthrough", "-c:v", "libx264", str(holed)])
    problems = dist._timeline_problems(str(holed), rate, 600)
    assert any("599 timestamps" in p for p in problems), problems
    assert any("irregular frame step" in p and "66.667 ms" in p for p in problems), problems


# --- several workers on one GPU (2026-12-08) --------------------------------------------------------------------
def test_workers_per_gpu_fit_the_emptiest_card_and_the_host_ram():
    # 4070: ~10.2 GB free after the desktop, 4.5 GB per lean worker -> 2; RAM 26 GB / 12.5 -> 2.
    assert dist.workers_per_gpu_for([10.2], 26.0) == 2
    assert dist.workers_per_gpu_for([10.2], 20.0) == 1          # RAM for one lean render only
    assert dist.workers_per_gpu_for([23.0, 10.2], 200.0) == 2    # the smaller card decides
    assert dist.workers_per_gpu_for([80.0], 500.0) == dist.MAX_WORKERS_PER_GPU
    assert dist.workers_per_gpu_for([None], None) == dist.MAX_WORKERS_PER_GPU   # unknown: only the cap
    assert dist.workers_per_gpu_for([2.0], 2.0) == 1             # never zero
    assert dist.workers_per_gpu_for([20.0, 20.0], 50.0) == 2     # 50 GB holds 4 workers over 2 cards


def test_slots_use_every_card_before_doubling_up():
    assert dist.worker_slots(["a", "b"], 2) == ["a", "b", "a", "b"]
    assert dist.worker_slots(["a"], 3) == ["a", "a", "a"]
    assert dist.worker_slots(["a", "b"], 0) == ["a", "b"]


def test_two_workers_share_one_gpu_as_lean_processes(monkeypatch, tmp_path):
    for var in dist.LEAN_POOL_ENV:                                # a value left by another test reads as user-exported
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ROOP_DETECTOR_POOL", "2")                # exported by the user: kept
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 4, render_seconds=0.1,
                                               workers_per_gpu=2)
    assert len(calls) == 4
    assert overlaps, "two chunks must run on the card at the same time"
    assert len({c["thread"] for c in calls}) == 2                # two worker threads, each its own child
    for call in calls:
        assert call["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-a"
        assert call["env"]["ROOP_TRT_POOL"] == "1"
        assert call["env"]["ROOP_DETMASK_POOL"] == "1"
        assert call["env"]["ROOP_DETECTOR_POOL"] == "2"


def test_auto_workers_per_gpu_follows_free_vram(monkeypatch, tmp_path):
    for var in dist.LEAN_POOL_ENV:                                # a value left by another test reads as user-exported
        monkeypatch.delenv(var, raising=False)
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 4, render_seconds=0.1,
                                               workers_per_gpu="auto", free_vram_gb=3.0, available_gb=100.0)
    assert overlaps == []                                        # 3 GB free holds one lean worker
    assert all("ROOP_TRT_POOL" not in c["env"] for c in calls)   # one worker per card: not made lean
    (tmp_path / "two").mkdir()
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path / "two", ["GPU-a"], 4, render_seconds=0.1,
                                               workers_per_gpu="auto", free_vram_gb=10.2, available_gb=100.0)
    assert overlaps and all(c["env"]["ROOP_TRT_POOL"] == "1" for c in calls)


def test_one_worker_per_gpu_is_unchanged_and_not_lean(monkeypatch, tmp_path):
    for var in dist.LEAN_POOL_ENV:                                # a value left by another test reads as user-exported
        monkeypatch.delenv(var, raising=False)
    calls, overlaps = _stub_render_distributed(monkeypatch, tmp_path, ["GPU-a"], 3)
    assert overlaps == []
    assert all("ROOP_TRT_POOL" not in c["env"] for c in calls)


def test_chunk_project_slices_automation_and_scene_cuts_with_halo_offset(tmp_path):
    doc = {
        "format": "roop-session",
        "project_version": 1,
        "media": {"target": {"id": "t1", "absolute_path": "C:/x/clip.mp4"}, "sources": []},
        "timeline": {"frame_start": 0, "frame_end": 120, "scene_cuts": [20, 60, 100]},
        "settings": {"blend_ratio": 0.9},
        "automation": {
            "keyframes": [{"frame": 0, "fidelity": 0.2}, {"frame": 100, "fidelity": 1.0}],
            "fidelity_ramps": [{"in": 20, "out": 80, "from": 0.2, "to": 0.8}],
            "mask_parameters": [
                {"frame": 30, "face_mask_blend": 10},
                {"frame": 50, "face_mask_blend": 30},
                {"frame": 95, "face_mask_blend": 40},
            ],
        },
    }
    decode = dist.Chunk(1, 36, 96, Fraction(0), Fraction(1))  # 12 pre-roll + 48 logical + 12 post-roll = 72
    chunk = dist.Chunk(1, 48, 84, Fraction(0), Fraction(1), decode=decode, post_roll=12)
    project = tmp_path / "chunk1.roop"
    dist._project_for_chunk(doc, str(tmp_path / "job.roop"), str(tmp_path / "slice.mp4"),
                            chunk, str(tmp_path / "out.mp4"), str(project))
    saved = json.loads(project.read_text(encoding="utf-8"))
    # decode_start = 48 - 12 = 36; decode_frames = 12 + 36 + 12 = 60 -> global [36, 95]
    assert saved["timeline"]["frame_start"] == 0
    assert saved["timeline"]["frame_end"] == 60
    assert saved["timeline"]["scene_cuts"] == [24]  # 60 - 36
    kfs = saved["automation"]["keyframes"]
    assert kfs[0]["frame"] == 0 and abs(kfs[0]["fidelity"] - (0.2 + 0.8 * 0.36)) < 1e-6
    assert kfs[-1]["frame"] == 59 and abs(kfs[-1]["fidelity"] - (0.2 + 0.8 * 0.95)) < 1e-6
    ramps = saved["automation"]["fidelity_ramps"]
    assert len(ramps) == 1
    assert ramps[0]["in"] == 0 and ramps[0]["out"] == 44  # 80 - 36
    assert abs(ramps[0]["from"] - (0.2 + 0.6 * (16 / 60))) < 1e-6
    assert abs(ramps[0]["to"] - 0.8) < 1e-6
    mp = saved["automation"]["mask_parameters"]
    assert mp[0]["frame"] == 0 and abs(mp[0]["face_mask_blend"] - 16.0) < 1e-6
    assert mp[1]["frame"] == 14 and mp[1]["face_mask_blend"] == 30
    assert mp[2]["frame"] == 59 and mp[2]["face_mask_blend"] == 40


@pytest.mark.parametrize("good_on", [2, None])
def test_probe_retries_one_cut_off_answer_and_reports_a_second(monkeypatch, capsys, good_on):
    """ffprobe once exited 0 with its closing brace missing, after every chunk had rendered."""
    whole = json.dumps({"streams": [{"codec_name": "hevc"}], "format": {}})
    calls = []

    def run(command, **_kw):
        calls.append(command)
        return SimpleNamespace(stdout=whole if len(calls) == good_on else whole[:-1], stderr="", returncode=0)

    monkeypatch.setattr(dist, "_run", run)
    if good_on:
        assert dist._probe("chunk.mp4")["streams"][0]["codec_name"] == "hevc"
        assert "probing once more" in capsys.readouterr().err
    else:
        with pytest.raises(ValueError, match="unreadable JSON for chunk.mp4"):
            dist._probe("chunk.mp4")
    assert len(calls) == 2
