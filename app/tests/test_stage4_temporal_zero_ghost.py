from dataclasses import fields
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from insightface.app.common import Face

from roop import mask_engine, trajectory_cache as tc
from roop.flow_backend import CropFlowHistory
from roop.geometry import face_geometry as fg, tddfa3d_trt as td
from roop.processors.frequency_split import carry_detail


ARC = np.array([[38, 51], [74, 51], [56, 72], [42, 92], [71, 92]], np.float32)


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def face_at(dx=0, roll=0):
    kps = ARC + np.array([dx, 0], np.float32)
    face = Face(kps=kps, bbox=np.array([15 + dx, 22, 96 + dx, 112], np.float32),
                det_score=.95, embedding=np.array([1., 0.], np.float32))
    face["_geom"] = fg.pack(fg.quat_from_matrix(fg.rot_z(roll)), 1.0, [56 + dx, 72, 0],
                            np.zeros(fg.N_SHP), np.zeros(fg.N_EXP), kps)
    face["_track_id"] = 1
    return face


@pytest.fixture
def geometry_model(monkeypatch):
    # Keep the real FaceGeometry evaluator and serialization. Only supply the
    # mesh here so the numerical gate does not need a session or model files.
    rng = np.random.default_rng(4)
    vertices = rng.normal(0, 8, (68, 3)).astype(np.float32)
    mesh = SimpleNamespace(kp_rows=np.arange(68), normals=np.tile((0, 0, -1), (68, 1)),
                           vertices=lambda shape, exp, rows=None: vertices if rows is None else vertices[rows])
    monkeypatch.setattr(td, "get_regressor", lambda: SimpleNamespace(mesh=mesh))


def stage2_faces(observations, cuts=()):
    from roop.ProcessMgr import ProcessMgr

    mgr = ProcessMgr(None)
    mgr.options = SimpleNamespace(temporal_trajectory_smooth=True)
    mgr._shot_boundaries = set(cuts)
    tracks = [{"id": 1, "obs": observations, "emb_mean": np.array([1., 0.], np.float32)}]
    return mgr._build_temporal_faces(tracks, 0)


def test_stage2_static_landmark_and_crop_wobble(geometry_model):
    jitter = np.random.default_rng(44).normal(0, .35, 600)
    raw = np.stack([face_at(dx).kps for dx in jitter])
    faces = stage2_faces({i: face_at(dx) for i, dx in enumerate(jitter)})
    cache = tc.TrajectoryCache.build(faces)
    smooth = cache.rows["kps"]
    raw_crop = tc.similarity_matrices(raw, tc.template_points())
    raw_error = np.std(raw[:, :, 0] - ARC[:, 0])
    smooth_error = np.std(smooth[:, :, 0] - ARC[:, 0])
    assert smooth_error < min(.2, .2 * raw_error), (raw_error, smooth_error)
    assert np.std(cache.rows["M"][:, 0, 2]) < .2 * np.std(raw_crop[:, 0, 2])
    assert np.isfinite(cache.rows["landmarks68"]).all()


def test_whip_pan_and_cut_have_no_cross_shot_geometry(geometry_model):
    motion = np.r_[np.zeros(45), np.arange(1, 21) * 30, np.full(45, -50)]
    faces = stage2_faces({i: face_at(dx, roll=179 if i % 2 else -179)
                         for i, dx in enumerate(motion)}, cuts={65})
    kps = np.stack([faces[i][0].kps for i in range(len(motion))])
    assert np.max(np.abs(kps[..., 0] - (ARC[:, 0] + motion[:, None]))) < .5
    for i in (20, 50, 65):
        geometry = td.geometry_for(faces[i][0], (1080, 1920), 112, "arcface")
        assert abs(geometry.roll_deg) > 178
        np.testing.assert_allclose(geometry.rotation_mat.T @ geometry.rotation_mat, np.eye(3), atol=1e-6)


def test_flow_mask_reduces_edge_chatter_and_rejects_disocclusion():
    from roop.scene_detector import flush_pipeline_temporal_buffers

    rng = np.random.default_rng(6)
    gray = cv2.GaussianBlur(rng.integers(0, 255, (128, 128), dtype=np.uint8), (5, 5), 1.4)
    guide = cv2.cvtColor(cv2.normalize(gray, None, 30, 210, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    x = np.linspace(-4, 4, 128)
    masks = [np.broadcast_to(1 / (1 + np.exp(-x + (-1)**i * .22)), (128, 128)).astype(np.float32)
             for i in range(72)]
    history = CropFlowHistory()
    locked = []
    for i, alpha in enumerate(masks):
        history.begin(i)
        locked.append(mask_engine.lock_alpha(alpha, history.observe(1, guide), "face"))
    raw_l1 = np.abs(np.diff(masks, axis=0)).mean()
    locked_l1 = np.abs(np.diff(locked, axis=0)).mean()
    assert locked_l1 < .3 * raw_l1, (raw_l1, locked_l1)

    # A translated scene gives the left strip no source in the previous image.
    moved = cv2.warpAffine(guide, np.float32([[1, 0, 6], [0, 1, 0]]), (128, 128))
    history.begin(72)
    fresh = np.full((128, 128), .7, np.float32)
    temporal = history.observe(1, moved)
    assert temporal[0] is not None
    np.testing.assert_allclose(temporal[0].flow[30:95, 97:109, 0].mean(), -6.0, atol=1)
    result = mask_engine.lock_alpha(fresh, temporal, "face")
    np.testing.assert_array_equal(result[:, :3], fresh[:, :3])
    history.begin(73)
    occluded = moved.copy()
    occluded[48:82, 44:88] = 255
    fresh = np.full((128, 128), .5, np.float32)
    temporal = history.observe(1, occluded)
    assert temporal[0] is not None
    result = mask_engine.lock_alpha(fresh, temporal, "face")
    np.testing.assert_array_equal(result[53:76, 51:81], fresh[53:76, 51:81])
    flush_pipeline_temporal_buffers(SimpleNamespace(_crop_flow=history))
    history.begin(74)
    np.testing.assert_array_equal(mask_engine.lock_alpha(fresh, history.observe(1, moved), "face"), fresh)


def test_detail_carries_only_local_texture_and_history_is_bounded():
    rng = np.random.default_rng(26)
    guide = rng.integers(60, 180, (128, 128, 3), dtype=np.uint8)
    texture = np.broadcast_to((((np.indices((128, 128)).sum(0) % 2) * 2 - 1) * 4)[..., None], guide.shape)
    before = (110 + texture).astype(np.uint8)
    after = (110 - texture).astype(np.uint8)
    after[40:90, 40:90] += 45
    history = CropFlowHistory()
    history.begin(0)
    np.testing.assert_array_equal(carry_detail(before, history.observe(1, guide)), before)
    history.begin(1)
    carried = carry_detail(after, history.observe(1, guide))
    assert np.abs(carried[:30].astype(float) - before[:30]).mean() < 4
    np.testing.assert_array_equal(carried[48:82, 48:82], after[48:82, 48:82])
    for i in range(2, 50_002):
        history.begin(i)
        alpha = history.observe(i, guide)[2]
        alpha["face"] = np.zeros((2, 2), np.float32)
    assert len(history.previous) == len(history.current) == 1


def test_live_and_scrub_are_causal_and_single_images_bypass(geometry_model, monkeypatch):
    from roop import core
    from roop.ProcessMgr import ProcessMgr
    from roop.live_mode import LiveFrameProcessor

    raw = [face_at(dx) for dx in (.0, .7, -.5, .6, -.7)]
    mgr = ProcessMgr(None)
    options = SimpleNamespace(swap_mode="first", selected_index=0, temporal_trajectory_smooth=True)
    mgr.options = options
    mgr.input_face_datas = [object()]
    monkeypatch.setattr(core, "_preview_process_mgr", mgr)
    monkeypatch.setattr(mgr, "initialize", lambda *args: None)
    monkeypatch.setattr("roop.ProcessMgr.get_first_face", lambda frame: raw[int(frame[0, 0, 0])])
    observed = []
    monkeypatch.setattr(mgr, "process_frame", lambda frame: mgr.swap_faces(frame)[1])
    monkeypatch.setattr(mgr, "process_face",
                        lambda i, face, frame, **kwargs: observed.append(face.kps.copy()) or frame)
    causal = tc.CausalTrajectory()
    processor = LiveFrameProcessor(
        lambda frame: frame, lambda frame: [], detector_interval=1,
        swap_indexed=lambda frame, index: core.live_swap(frame, options, frame_index=index, causal=causal))
    for i in range(4):
        processor.process(np.full((128, 128, 3), i, np.uint8))
        assert causal.frame_index == i and len(observed) == i + 1
    assert abs(float(observed[2][0, 0]) - 38) < abs(float(raw[2].kps[0, 0]) - 38)
    for i in (0, 1, 4):
        core.live_swap(np.full((128, 128, 3), i, np.uint8), options,
                       frame_index=i, preview_media="clip")
    np.testing.assert_array_equal(observed[-1], raw[4].kps)
    core.live_swap(np.ones((128, 128, 3), np.uint8), options)
    np.testing.assert_array_equal(observed[-1], raw[1].kps)
    assert mgr._causal_trajectory is None and mgr._preview_trajectory is None


def test_default_video_settings_are_saved_by_all_four_contracts():
    import json
    from pathlib import Path

    import yaml
    from roop.ProcessOptions import ProcessOptions
    from settings import Settings

    app = Path(__file__).resolve().parents[1]
    yaml_defaults = yaml.safe_load((app / "default_config.yaml").read_bytes())
    schema = json.loads((app / "settings.schema.json").read_bytes())["settings"]
    defaults = Settings(str(app / "default_config.yaml"))
    options = ProcessOptions({}, 1, .8, "all", 0, None, None, 1, 256, False, False)
    for key in ("temporal_trajectory_smooth", "temporal_flow_mask_lock", "temporal_hf_detail_carry"):
        assert yaml_defaults[key] is schema[key]["default"] is getattr(defaults, key) is getattr(options, key) is True


def test_checkpoint_round_trips_smoothed_face_geometry(geometry_model, monkeypatch, tmp_path):
    import project_checkpoint as pc
    from roop.stage2_plan import build_stage2_plan
    from stage_checkpoint import ProjectStageCache

    monkeypatch.setattr(pc, "PROJECTS_DIR", str(tmp_path))
    source, target = tmp_path / "source.jpg", tmp_path / "video.mp4"
    source.write_bytes(b"source")
    target.write_bytes(b"target")
    cfg = SimpleNamespace(swap_model="realswap", output_path=str(tmp_path))
    record = pc.new_project(job_id=None, name="temporal test", payload={},
                            sources=[pc.file_identity(str(source))], target=pc.file_identity(str(target)),
                            frame_start=100, frame_end=124, output={"directory": str(tmp_path)}, cfg=cfg)
    options = SimpleNamespace(temporal_trajectory_smooth=True)
    faces = stage2_faces({i: face_at(.5 * (-1)**i, roll=179 if i % 2 else -179)
                         for i in range(24)}, cuts={10})
    source_map = {1: (0, np.array([1., 0.], np.float32))}
    mgr = SimpleNamespace(options=options, _temporal_faces=faces, _track_assignments={},
                          _track_source_map=source_map, _temporal_covered=24, _track_scanned=24,
                          _shot_boundaries={10}, _active_ranges=None,
                          stage2_frame_plan=build_stage2_plan(faces, source_map)[0])
    trajectory = tc.TrajectoryCache.build(faces, frame_start=100)
    writer = ProjectStageCache(record["id"])
    assert writer.save_stage2(mgr, frame_start=100, frame_count=24)
    assert writer.save_trajectory(trajectory)
    reader = ProjectStageCache(record["id"])
    restored = SimpleNamespace(options=options, _active_ranges=None)
    assert reader.restore_stage2(restored, frame_start=106, frame_count=18)
    resumed = reader.restore_trajectory(restored._temporal_faces, frame_start=106)
    assert resumed is not None
    assert resumed.rows.tobytes() == trajectory.rows[6:].tobytes()
    for i, (face,) in restored._temporal_faces.items():
        before = td.geometry_for(faces[i + 6][0], (1080, 1920), 112, "arcface")
        after = td.geometry_for(face, (1080, 1920), 112, "arcface")
        for field in fields(fg.FaceGeometry):
            np.testing.assert_array_equal(getattr(before, field.name), getattr(after, field.name))
