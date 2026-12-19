"""Production video stages through VFR cancellation and a disk-backed resume."""

import os

import pytest


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


@pytest.mark.gpu
def test_cancel_and_resume_vfr_render_with_audio(tmp_path, monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device and the integration fixtures")
    import project_checkpoint as projects
    import roop.globals as g
    from roop import core, procmgr_runtime, stage_telemetry as stages
    from stage_checkpoint import ProjectStageCache
    from tests.test_pipeline_3stage_sync_and_fps import Rig, probe_video
    from tests.test_release_signoff_vfr_color_cancel import (
        SYNC_TOLERANCE_MS, av_offsets_ms, ids_of, make_clip, pts_of, spacing_error_ms,
    )

    # Rig binds the detector, source library and the actual video batch renderer.
    import compare_enhancers_video as compare
    monkeypatch.setattr(compare, "auto_capture_targets", compare.auto_capture_targets)
    monkeypatch.setattr(compare.sb, "run_swap", compare.sb.run_swap)
    for name, value in tuple(vars(g).items()):
        if not name.startswith("__"):
            monkeypatch.setattr(g, name, value)
    monkeypatch.setattr(projects, "PROJECTS_DIR", os.fspath(tmp_path / "projects"))
    rig = Rig(os.fspath(tmp_path))
    try:
        rig.build()
        total = 60
        video = os.fspath(tmp_path / "resume_vfr.mp4")
        flashes = make_clip(video, rig.frames(total), vfr=True)
        project = projects.new_project(
            job_id=None, name="VFR resume", payload={}, sources=[],
            target=projects.file_identity(video), frame_start=0, frame_end=total,
            output={"directory": rig.out_root}, cfg=g.CFG,
        )
        project_id = project["id"]
        assert projects.finalize_inputs(project_id) == []
        retire = stages.retire
        with monkeypatch.context() as stop:
            stop.setattr(g, "_stage_cache", ProjectStageCache(project_id), raising=False)
            stop.setenv("ROOP_PROFILE_DETAIL", "1")

            def cancel_after_prefix(n=1):
                retire(n)
                if stages.retired_total() >= 8:
                    procmgr_runtime.pause_controller.cancel()
                    g.pause = g.processing = False

            stop.setattr(stages, "retire", cancel_after_prefix)
            partial = rig.render("cancel", video, total=total)
        assert partial["error"] is None
        prefix = probe_video(partial["output"])["frames"]
        assert 8 <= prefix < total
        for stage in (stages.STAGE_1_SPARSE_PRESCAN, stages.STAGE_2_ACTIVE_PREPASS):
            assert partial["report"]["stages"][stage]["state"] == stages.DONE
        timing = partial["report"]["gpu_event_timing"]
        assert timing["names"]["swap"]["samples"] > 0
        assert timing["errors"] == 0

        procmgr_runtime.pause_controller.start()
        rig.out_root = os.fspath(tmp_path / "resumed")
        with monkeypatch.context() as resume:
            resume.setattr(g, "_stage_cache", ProjectStageCache(project_id), raising=False)
            tail = rig.render("resume", video, rng=(prefix, total), total=total)
        assert tail["error"] is None
        for stage in (stages.STAGE_1_SPARSE_PRESCAN, stages.STAGE_2_ACTIVE_PREPASS):
            assert tail["report"]["stages"][stage]["state"] == stages.RESTORED
        assert tail["report"]["stages"][stages.STAGE_3_MAIN_SWAP]["faces_swapped"] > 0
        assert tail["finalize"][-1]["ok"]
        assert probe_video(tail["output"])["frames"] == total - prefix
        measured_flashes = 0
        for result, window in ((partial, slice(0, prefix)), (tail, slice(prefix, total))):
            expected = pts_of(video)[window]
            assert spacing_error_ms(pts_of(result["output"]), expected) < 0.05
            assert ids_of(result["output"]) == ids_of(video)[window]
            offsets, video_count, audio_count = av_offsets_ms(result["output"])
            assert video_count == audio_count
            assert all(abs(offset) < SYNC_TOLERANCE_MS for offset in offsets)
            measured_flashes += video_count
        assert measured_flashes == len(flashes)
    finally:
        try:
            core.release_resources()
        finally:
            rig.close()


def test_live_mode_smoke_causal_and_lk(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from insightface.app.common import Face
    import roop.globals as g
    from roop import core
    from roop.ProcessMgr import ProcessMgr
    from roop.live_mode import LiveFrameProcessor
    from roop.scene_detector import ContentAwareSceneDetector
    from roop.trajectory_cache import CausalTrajectory

    kps = np.array([[38, 51], [74, 51], [56, 72], [42, 92], [71, 92]], np.float32)
    mgr = ProcessMgr(None)
    options = SimpleNamespace(swap_mode="first", selected_index=0, temporal_trajectory_smooth=True)
    mgr.options = options
    mgr.input_face_datas = [object()]
    monkeypatch.setattr(core, "_preview_process_mgr", mgr)
    monkeypatch.setattr(mgr, "initialize", lambda *args: None)
    monkeypatch.setattr(
        "roop.ProcessMgr.get_first_face",
        lambda frame: Face(kps=kps + float(frame[0, 0, 0]), bbox=np.array([15, 22, 96, 112], np.float32),
                           det_score=0.95, embedding=np.array([1.0, 0.0], np.float32)),
    )
    swapped_indices = []
    monkeypatch.setattr(mgr, "process_frame", lambda frame: mgr.swap_faces(frame)[1])
    monkeypatch.setattr(
        mgr, "process_face",
        lambda idx, face, frame, **kw: swapped_indices.append(int(frame[0, 0, 0])) or frame.copy(),
    )

    causal = CausalTrajectory()
    scene = ContentAwareSceneDetector(refractory_frames=0)
    flushed = []
    patch = np.indices((40, 40)).sum(axis=0).astype(np.uint8) * 80
    processor = LiveFrameProcessor(
        swap_frame=lambda f: f,
        detect_faces=lambda f: [SimpleNamespace(landmark_2d_106=kps)],
        detector_interval=4,
        scene_detector=scene,
        flush_callback=lambda: (causal.reset(), flushed.append(True)),
        swap_indexed=lambda frame, index: core.live_swap(frame, options, frame_index=index, causal=causal),
    )
    for i in range(4):
        frame = np.full((128, 128, 3), 10, np.uint8)
        frame[35:75, 45:85] = patch[..., None]
        frame[0, 0, 0] = i
        res = processor.process(frame)
        assert res.frame is not None and res.frame.shape == (128, 128, 3)
    assert swapped_indices == [0, 1, 2, 3]
    assert processor.keyframes == 4
    assert causal.frame_index == 3

    # Strong brightness cut forces immediate flush + new keyframe swap
    cut_frame = np.full((128, 128, 3), 240, np.uint8)
    cut_frame[0, 0, 0] = 4
    cut_res = processor.process(cut_frame)
    assert cut_res.scene_cut and cut_res.keyframe
    assert len(flushed) == 1 and swapped_indices == [0, 1, 2, 3, 4]


def test_single_image_smoke_bypasses_temporal_and_swaps(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from insightface.app.common import Face
    from roop import core
    from roop.ProcessMgr import ProcessMgr

    kps = np.array([[38, 51], [74, 51], [56, 72], [42, 92], [71, 92]], np.float32)
    mgr = ProcessMgr(None)
    options = SimpleNamespace(swap_mode="first", selected_index=0, temporal_trajectory_smooth=True)
    mgr.options = options
    mgr.input_face_datas = [object()]
    monkeypatch.setattr(core, "_preview_process_mgr", mgr)
    monkeypatch.setattr(mgr, "initialize", lambda *args: None)
    monkeypatch.setattr(mgr, "process_frame", lambda frame: mgr.swap_faces(frame)[1])

    # Empty-face image passes through untouched without raising
    monkeypatch.setattr("roop.ProcessMgr.get_first_face", lambda frame: None)
    blank = np.zeros((128, 128, 3), np.uint8)
    out_blank = core.live_swap(blank, options)
    np.testing.assert_array_equal(out_blank, blank)

    # Image with a face swaps directly and leaves temporal trajectories unset
    monkeypatch.setattr(
        "roop.ProcessMgr.get_first_face",
        lambda frame: Face(kps=kps, bbox=np.array([15, 22, 96, 112], np.float32),
                           det_score=0.95, embedding=np.array([1.0, 0.0], np.float32)),
    )
    monkeypatch.setattr(
        mgr, "process_face",
        lambda idx, face, frame, **kw: np.full_like(frame, 180),
    )
    out_swapped = core.live_swap(np.full((128, 128, 3), 20, np.uint8), options)
    assert int(out_swapped.mean()) == 180
    assert mgr._causal_trajectory is None and getattr(mgr, "_preview_trajectory", None) is None
