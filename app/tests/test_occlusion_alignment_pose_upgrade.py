"""CPU checks for occlusion-aware alignment and .fsz3d pose interpolation."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop import globals as roop_globals
from roop.FaceSet import FaceSet
from roop.face_analyser import canonicalize_face_alignment
from roop.face_util import estimate_norm, swap_template_points
from roop.processors.FaceSwapInsightFace import pose_embedding_for_target
from roop.stage0_preflight import decline_reason
from roop.face_3d_recon import _REF3D_68
from roop.visibility_alignment import (GENERIC_HEAD, KPS_POINTS, POINT_106,
                                       alignment_condition, apply, blend_similarity,
                                       regularize_alignment)


def _face_from_template(size=128, center=(220.0, 200.0), scale=0.42):
    dst = swap_template_points(size, "arcface").astype(np.float32)
    crop_center = np.array([size * 0.5, size * 0.5], np.float32)
    kps = (dst - crop_center) / scale + np.asarray(center, np.float32)
    x0, y0 = kps.min(axis=0) - 35
    x1, y1 = kps.max(axis=0) + 35
    return {"kps": kps.astype(np.float32), "bbox": np.array([x0, y0, x1, y1], np.float32),
            "_adaptive_yaw": 0.0, "_adaptive_pitch": 0.0}


def _dense_face(yaw=0.0, image_size=400):
    params = np.array([0.0, np.radians(yaw), 0.0, np.log(55.0),
                       image_size * 0.5, image_size * 0.5], np.float64)
    rotation = cv2.Rodrigues(params[:3])[0]
    head = np.exp(params[3]) * (GENERIC_HEAD @ rotation.T)[:, :2] + params[4:]
    kps = np.asarray([head[list(group)].mean(axis=0) for group in KPS_POINTS], np.float32)
    lm106 = np.zeros((106, 2), np.float32)
    lm106[list(POINT_106)] = head
    return {"kps": kps, "bbox": np.array([80, 70, 320, 330], np.float32),
            "landmark_2d_106": lm106, "_adaptive_yaw": float(yaw), "_adaptive_pitch": 0.0}


def _assert_valid(matrix):
    linear = np.asarray(matrix, np.float64)[:, :2]
    assert np.isfinite(matrix).all()
    assert float(np.linalg.det(linear)) > 1e-4
    assert alignment_condition(matrix) <= 2.5


def test_weighted_irls_rejects_shifted_occluded_landmark():
    image = np.zeros((440, 440, 3), np.uint8)
    face = _face_from_template()
    clean = face["kps"].copy()
    bad = clean.copy()
    bad[0] += [38.0, 30.0]
    mask = np.zeros((440, 440), np.uint8)
    x, y = np.rint(bad[0]).astype(int)
    mask[y - 2:y + 3, x - 2:x + 3] = 255
    face["kps"] = bad
    face["_ext_fg_mask"] = mask

    _, matrix, info = canonicalize_face_alignment(image, face, 128, "arcface")
    naive = estimate_norm(bad, 128, "arcface")
    expected = estimate_norm(clean, 128, "arcface")
    error = np.linalg.norm(apply(matrix, clean) - apply(expected, clean), axis=1).mean()
    naive_error = np.linalg.norm(apply(naive, clean) - apply(expected, clean), axis=1).mean()
    assert info["alignment_weights"][0] == 0.0
    assert error < 1.0
    assert naive_error > 2.0


def test_external_foreground_mask_zeros_the_covered_landmark_weight():
    image = np.zeros((440, 440, 3), np.uint8)
    face = _face_from_template()
    mask = np.zeros((440, 440), np.float32)
    x, y = np.rint(face["kps"][2]).astype(int)
    mask[y - 3:y + 4, x - 3:x + 4] = 1.0
    face["_ext_fg_mask"] = mask

    _, _, info = canonicalize_face_alignment(image, face, 256, "arcface")
    assert info["alignment_weights"][2] == 0.0


@pytest.mark.parametrize("visible", [0, 1, 2])
def test_sparse_five_point_support_uses_dense_head_fallback(visible):
    image = np.zeros((400, 400, 3), np.uint8)
    face = _dense_face(60.0)
    face["landmark_visibility"] = np.array([1.0] * visible + [0.0] * (5 - visible), np.float32)

    _, matrix, info = canonicalize_face_alignment(image, face, 512, "arcface")
    _assert_valid(matrix)
    assert info["alignment_kind"] == "dense_106_3d"


def test_collinear_three_visible_landmarks_use_dense_head_fallback():
    image = np.zeros((400, 400, 3), np.uint8)
    face = _dense_face(0.0)
    face["kps"] = np.array([[120, 180], [170, 180], [220, 180], [270, 180], [320, 180]], np.float32)
    face["landmark_visibility"] = np.array([1, 1, 1, 0, 0], np.float32)

    _, matrix, info = canonicalize_face_alignment(image, face, 256, "arcface")
    _assert_valid(matrix)
    assert info["alignment_kind"] == "dense_106_3d"


def test_projected_3d_68_anchors_supply_the_large_pose_fallback():
    image = np.zeros((400, 400, 3), np.uint8)
    yaw = 60.0
    rotation = cv2.Rodrigues(np.array([0.0, np.radians(yaw), 0.0]))[0]
    model = np.asarray(_REF3D_68, np.float64) * np.array([1.0, -1.0, 1.0])
    projected = model @ rotation.T
    lm68 = projected * 55.0
    lm68[:, 0] += 200.0
    lm68[:, 1] += 200.0
    head = GENERIC_HEAD @ rotation.T
    kps = np.asarray([head[list(group)].mean(axis=0)[:2] * 55.0 + 200.0
                      for group in KPS_POINTS], np.float32)
    face = {"kps": kps, "bbox": np.array([80, 70, 320, 330], np.float32),
            "landmark_3d_68": lm68.astype(np.float32),
            "_adaptive_yaw": yaw, "_adaptive_pitch": 0.0}

    _, matrix, info = canonicalize_face_alignment(image, face, 256, "arcface")
    _assert_valid(matrix)
    assert info["alignment_kind"] == "dense_106_3d"


def test_extreme_yaw_sweep_stays_positive_finite_and_smooth():
    image = np.zeros((400, 400, 3), np.uint8)
    matrices = []
    for yaw in (0, 30, 45, 60, 75, 88):
        face = _dense_face(yaw)
        _, matrix, _ = canonicalize_face_alignment(image, face, 256, "arcface")
        _assert_valid(matrix)
        matrices.append(np.asarray(matrix, np.float64))
    jumps = [np.linalg.norm(b - a) for a, b in zip(matrices, matrices[1:])]
    assert max(jumps) < 100.0


def _pose_metadata(vectors, yaws, missing=()):
    sources = []
    for index, (vector, yaw) in enumerate(zip(vectors, yaws)):
        geometry = {} if index in missing else {"yaw": float(yaw), "pitch": 0.0}
        sources.append({"geometry": geometry,
                        "identity": {"normalized_embedding": np.asarray(vector, np.float32).tolist()}})
    return {"schema": "roop.faceset", "version": 2, "_archive_format": "roop.fsz3d",
            "sources": sources,
            "default_embedding": np.mean(np.asarray(vectors, np.float32), axis=0).tolist(),
            "mean_embedding": np.mean(np.asarray(vectors, np.float32), axis=0).tolist()}


def _faceset(vectors, yaws, missing=()):
    fs = FaceSet()
    fs.faces = [{"embedding": np.asarray(vector, np.float32)} for vector in vectors]
    fs.attach_v2_metadata(_pose_metadata(vectors, yaws, missing=missing))
    return fs


def test_fsz3d_embedding_interpolation_is_smooth_unit_and_monotonic(monkeypatch):
    monkeypatch.setattr(roop_globals, "occlusion_pose_emb_interp", True, raising=False)
    vectors = np.eye(3, dtype=np.float32)
    fs = _faceset(vectors, (-75.0, 0.0, 75.0))
    values = []
    for yaw in (-90, -60, -30, 0, 30, 60, 90):
        target = {"_adaptive_yaw": float(yaw), "_adaptive_pitch": 0.0}
        embedding = pose_embedding_for_target(fs, target)
        assert np.isfinite(embedding).all()
        assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-6)
        values.append(float(embedding[2]))
    assert np.all(np.diff(values) > 0.0)


def test_stage0_leaves_continuous_fsz3d_interpolation_on_the_live_path(monkeypatch):
    monkeypatch.setattr(roop_globals, "occlusion_pose_emb_interp", True, raising=False)
    fs = _faceset(np.eye(3, dtype=np.float32), (-75.0, 0.0, 75.0))
    reason = decline_reason(fs, swap_mode="normed", use_source_bank=False,
                            quality_engine=False, has_recipe=False)
    assert "interpolates pose embeddings continuously" in reason


def test_fsz3d_single_view_and_disabled_interpolation_keep_pose_cell_path(monkeypatch):
    vector = np.array([0.0, 1.0, 0.0], np.float32)

    class OneView:
        archive_format = "roop.fsz3d"
        faces = [{"embedding": vector}]
        face_metadata = [{"geometry": {"yaw": 0.0, "pitch": 0.0}}]
        format_version = 2
        pose_bins = {("center", "center"): vector}

        def get_pose_matched_embedding(self, *_args, **_kwargs):
            raise AssertionError("one view must use the established single-view path")

        def pose_bin_embedding(self, _pose):
            return vector

    monkeypatch.setattr(roop_globals, "occlusion_pose_emb_interp", True, raising=False)
    np.testing.assert_allclose(pose_embedding_for_target(OneView(), {}), vector)

    fs = _faceset(np.eye(3, dtype=np.float32), (-75.0, 0.0, 75.0))
    monkeypatch.setattr(roop_globals, "occlusion_pose_emb_interp", False, raising=False)
    target = {"_adaptive_yaw": -75.0, "_adaptive_pitch": 0.0}
    np.testing.assert_allclose(pose_embedding_for_target(fs, target),
                               fs.pose_bin_embedding((-75.0, 0.0)), atol=1e-6)


def test_missing_pose_metadata_falls_back_without_nan():
    vectors = np.eye(3, dtype=np.float32)
    fs = _faceset(vectors, (-75.0, 0.0, 75.0), missing=(0, 2))
    result = fs.get_pose_matched_embedding(30.0, 0.0, device="cpu", smooth=True).numpy()
    assert np.isfinite(result).all()
    assert np.linalg.norm(result) == pytest.approx(1.0, abs=1e-6)

    all_missing = _faceset(vectors, (-75.0, 0.0, 75.0), missing=(0, 1, 2))
    result = all_missing.get_pose_matched_embedding(30.0, 0.0, device="cpu", smooth=True).numpy()
    assert np.isfinite(result).all()
    assert np.linalg.norm(result) == pytest.approx(1.0, abs=1e-6)


def test_unoccluded_frontal_fast_path_keeps_three_tuple_contract():
    image = np.random.default_rng(4).integers(0, 256, (440, 440, 3), np.uint8)
    face = _face_from_template()
    expected = estimate_norm(face["kps"], 128, "arcface")

    result = canonicalize_face_alignment(image, face, 128, "arcface")
    assert isinstance(result, tuple) and len(result) == 3
    aligned, matrix, info = result
    assert aligned.shape == (128, 128, 3)
    np.testing.assert_array_equal(matrix, expected)
    assert info["alignment_kind"] == "five_point"


def test_blend_keeps_the_shared_centre_and_the_anamorphic_stretch():
    centre = np.array([640.0, 360.0])

    def fit(degrees, sar=1.0):
        angle = np.radians(degrees)
        linear = 0.5 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        linear[:, 0] *= sar
        return np.column_stack((linear, np.array([128.0, 128.0]) - linear @ centre)).astype(np.float32)

    for sar in (1.0, 1.333):
        mixed = blend_similarity(fit(-10, sar), fit(10, sar), 0.5)
        np.testing.assert_allclose(apply(mixed, centre[None])[0], (128.0, 128.0), atol=1e-2)
        np.testing.assert_allclose(blend_similarity(fit(10, sar), fit(10, sar), 0.3), fit(10, sar), atol=1e-4)


def test_an_ill_conditioned_alignment_is_refused_not_rewritten():
    sheared = np.array([[1.0, 4.0, 10.0], [0.0, 1.0, 20.0]], np.float32)
    assert regularize_alignment(sheared) is None


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
