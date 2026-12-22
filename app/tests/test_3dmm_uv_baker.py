"""Synthetic CPU acceptance gates for Stage 2B identity fitting and UV baking."""

from __future__ import annotations

import hashlib
import os
import sys
import zipfile

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.contracts import AssetProvenance, Calibration, ModelAsset  # noqa: E402
from roop.engine3d.fixtures import create_synthetic_head_fixture  # noqa: E402
from roop.engine3d.kinematics import articulate, so3_exp  # noqa: E402
from roop.engine3d.projection import (  # noqa: E402
    head_rotation_to_camera,
    project_camera_points,
    transform_head_points,
)
from roop.engine3d.uv_baker import (  # noqa: E402
    UVBakeConfig,
    UVBaker,
    _fit_sh_coefficients,
    _harmonic_complete,
    _linearize_observation,
    _robust_landmark_terms,
    perspective_correct_weights,
    read_fsz_images,
    real_sh_basis,
)

_SH_Y0 = 0.282094792
_TRUE_BETA = np.array((0.35,), dtype=np.float64)
_CAMERA_T = np.array((0.0, 0.0, 0.62), dtype=np.float64)


def _metric_asset() -> ModelAsset:
    base = create_synthetic_head_fixture(rings=6, segments=12)
    vertices = np.asarray(base.T_bar, dtype=np.float32) * 0.1
    shape = np.zeros((vertices.size, 1), dtype=np.float32)
    shape[0::3, 0] = vertices[:, 0] * 0.30
    shape[1::3, 0] = -vertices[:, 1] * 0.08
    digest = hashlib.sha256(vertices.tobytes() + base.triangles.tobytes() + shape.tobytes()).hexdigest()
    provenance = AssetProvenance(
        source="generated:test_3dmm_uv_baker.metric_fixture",
        rights_status="synthetic test fixture; not a production asset",
        license_id=None,
        asset_hash=digest,
        synthetic=True,
    )
    return ModelAsset(
        T_bar=vertices,
        triangles=base.triangles,
        uv=base.uv,
        uv_faces=base.uv_faces,
        S=shape,
        E=np.zeros_like(shape),
        shape_stddev=np.array((0.5,), dtype=np.float32),
        expression_stddev=np.ones(1, dtype=np.float32),
        J_reg=base.J_reg,
        parents=base.parents,
        weights=base.weights,
        local_frames=base.local_frames,
        provenance=provenance,
        landmark_maps=base.landmark_maps,
        regions=base.regions,
        model_units="m",
    )


def _calibration(*, crop: np.ndarray | None = None, distortion: np.ndarray | None = None,
                 shot_id: str = "synthetic-shot") -> Calibration:
    return Calibration(
        image_size=(192, 192),
        K=np.array(((180.0, 0.0, 96.0), (0.0, 180.0, 96.0), (0.0, 0.0, 1.0)), dtype=np.float64),
        distortion=distortion,
        crop_transform=np.eye(3) if crop is None else np.asarray(crop, dtype=np.float64),
        rectified=distortion is None,
        shot_id=shot_id,
        metric_quality="calibrated",
        distortion_model="brown_conrady_5" if distortion is not None else None,
    )


def _texture(uv: np.ndarray) -> np.ndarray:
    u, v = np.moveaxis(np.asarray(uv, dtype=np.float64), -1, 0)
    return np.stack((0.24 + 0.14 * u + 0.015 * np.sin(2.0 * np.pi * v),
                     0.18 + 0.15 * v + 0.02 * u,
                     0.13 + 0.09 * u + 0.055 * v), axis=-1)


def _texture_atlas(size: tuple[int, int]) -> np.ndarray:
    width, height = size
    y, x = np.mgrid[:height, :width]
    uv = np.stack(((x + 0.5) / width, 1.0 - (y + 0.5) / height), axis=-1)
    return _texture(uv)


def _barycentric(points: np.ndarray, triangle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = triangle
    v0, v1 = b - a, c - a
    determinant = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(float(determinant)) < 1e-12:
        return np.zeros((points.shape[0], 3)), np.zeros(points.shape[0], dtype=bool)
    delta = points - a
    beta = (delta[:, 0] * v1[1] - v1[0] * delta[:, 1]) / determinant
    gamma = (v0[0] * delta[:, 1] - delta[:, 0] * v0[1]) / determinant
    weights = np.stack((1.0 - beta - gamma, beta, gamma), axis=1)
    return weights, np.all(weights >= -1e-8, axis=1)


def _lighting(view_index: int) -> np.ndarray:
    coefficients = np.zeros((3, 9), dtype=np.float64)
    dc = np.array((1.0, 1.0, 1.0)) if view_index == 0 else np.array(
        (0.90 + 0.07 * view_index, 1.18 - 0.04 * view_index, 0.82 + 0.05 * view_index))
    coefficients[:, 0] = dc / _SH_Y0
    coefficients[:, 1] = np.array((0.05, -0.04, 0.025)) * (1.0 + 0.12 * view_index)
    coefficients[:, 2] = np.array((-0.035, 0.045, -0.02)) * (1.0 - 0.05 * view_index)
    coefficients[:, 3] = np.array((0.04, 0.025, -0.045)) * (1.0 + 0.08 * view_index)
    coefficients[:, 6] = np.array((0.015, -0.01, 0.02))
    return coefficients


def _render_observation(asset: ModelAsset, calibration: Calibration, yaw: float,
                        light: np.ndarray, *, beta: np.ndarray = _TRUE_BETA,
                        exposure: tuple[float, float, float] = (1.0, 1.0, 1.0),
                        extra: dict | None = None) -> dict:
    psi = np.zeros(asset.E.shape[1], dtype=np.float64)
    joints = np.broadcast_to(np.eye(3), (asset.parents.size, 3, 3)).copy()
    Q = so3_exp(np.array((0.0, yaw, 0.0), dtype=np.float64))
    articulated = articulate(asset, beta, psi, joints)
    rotation = head_rotation_to_camera(Q)
    camera_vertices = transform_head_points(articulated.vertices, rotation, _CAMERA_T)
    camera_normals = articulated.vertex_normals @ rotation.T
    projected = project_camera_points(camera_vertices, calibration, 1e-4)
    image_height = image_width = 192
    image = np.zeros((image_height, image_width, 3), dtype=np.float64)
    zbuffer = np.full((image_height, image_width), np.inf, dtype=np.float64)
    rendered = np.zeros((image_height, image_width), dtype=np.float64)

    for face_index, geometry_face in enumerate(asset.triangles):
        xyz = camera_vertices[geometry_face]
        screen = projected.pixels[geometry_face]
        if not np.all(projected.valid[geometry_face]):
            continue
        xmin = max(0, int(np.ceil(np.min(screen[:, 0]) - 0.5)))
        xmax = min(image_width - 1, int(np.floor(np.max(screen[:, 0]) - 0.5)))
        ymin = max(0, int(np.ceil(np.min(screen[:, 1]) - 0.5)))
        ymax = min(image_height - 1, int(np.floor(np.max(screen[:, 1]) - 0.5)))
        if xmin > xmax or ymin > ymax:
            continue
        yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
        pixel_centers = np.stack((xx.ravel() + 0.5, yy.ravel() + 0.5), axis=1)
        screen_bary, inside = _barycentric(pixel_centers, screen)
        if not np.any(inside):
            continue
        px = xx.ravel()[inside]
        py = yy.ravel()[inside]
        screen_bary = screen_bary[inside]
        weights = perspective_correct_weights(screen_bary, np.broadcast_to(xyz[:, 2], screen_bary.shape))
        point = weights @ xyz
        depth = 1.0 / np.sum(screen_bary / xyz[:, 2], axis=1)
        normals = weights @ camera_normals[geometry_face]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        view = -point / np.maximum(np.linalg.norm(point, axis=1, keepdims=True), 1e-12)
        front = np.sum(normals * view, axis=1) > 0.0
        update = front & (depth < zbuffer[py, px])
        if not np.any(update):
            continue
        uv = weights @ np.asarray(asset.uv)[asset.uv_faces[face_index]]
        irradiance = real_sh_basis(normals) @ light.T
        color = _texture(uv) * irradiance
        px, py, depth, color = px[update], py[update], depth[update], color[update]
        zbuffer[py, px] = depth
        image[py, px] = color
        rendered[py, px] = 1.0

    vertex_view = -camera_vertices / np.maximum(np.linalg.norm(camera_vertices, axis=1, keepdims=True), 1e-12)
    visible_vertex = np.sum(camera_normals * vertex_view, axis=1) > 0.05
    landmark_valid = projected.valid & visible_vertex
    landmark_valid &= ((projected.pixels[:, 0] >= 0.0) & (projected.pixels[:, 0] < image_width)
                       & (projected.pixels[:, 1] >= 0.0) & (projected.pixels[:, 1] < image_height))
    landmark_vertices = np.flatnonzero(landmark_valid)
    observation = {
        "authorized": True,
        "linear_rgb": image * np.asarray(exposure, dtype=np.float64),
        "exposure_rgb": exposure,
        "face_mask": rendered,
        "Q": Q,
        "t": _CAMERA_T.copy(),
        "psi": psi,
        "joint_rotations": joints,
        "landmark_vertices": landmark_vertices,
        "landmarks_2d": projected.pixels[landmark_vertices],
        "landmark_confidence": np.ones(landmark_vertices.size, dtype=np.float64),
        "rigid_mask": np.ones(landmark_vertices.size, dtype=bool),
        "shot_id": calibration.shot_id,
    }
    if extra:
        observation.update(extra)
    return observation


def _oracle_views(asset: ModelAsset, yaws: tuple[float, ...] = (0.0, np.pi / 4, -np.pi / 4,
                                                                 np.pi / 2, -np.pi / 2),
                  *, calibration: Calibration | None = None) -> tuple[list[dict], list[Calibration], np.ndarray]:
    calibration = calibration or _calibration()
    observations = []
    calibrations = []
    for index, yaw in enumerate(yaws):
        light = _lighting(index)
        exposure = (1.0, 1.0, 1.0) if index == 0 else (
            1.0 + 0.04 * index, 1.0 - 0.025 * index, 1.0 + 0.015 * index)
        observations.append(_render_observation(asset, calibration, yaw, light, exposure=exposure))
        calibrations.append(calibration)
    return observations, calibrations, _texture_atlas((40, 40))


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    value = np.asarray(linear, dtype=np.float64)
    return np.where(value <= 0.0031308, 12.92 * value,
                    1.055 * np.maximum(value, 0.0) ** (1.0 / 2.4) - 0.055)


def test_robust_landmark_weights_perspective_interpolation_and_sh_oracle():
    errors = np.array(((0.01, 0.02), (0.30, 0.0)), dtype=np.float64)
    confidence = np.array((0.5, 1.0), dtype=np.float64)
    sigma = 0.05
    loss, irls = _robust_landmark_terms(errors, confidence, sigma)
    squared = np.sum(errors * errors, axis=1)
    normalized = confidence / confidence.sum()
    np.testing.assert_allclose(loss, normalized * squared / (squared + sigma**2))
    np.testing.assert_allclose(irls, normalized * sigma**2 / (squared + sigma**2) ** 2)

    screen_barycentric = np.array(((0.2, 0.3, 0.5),), dtype=np.float64)
    depth = np.array(((2.0, 3.0, 5.0),), dtype=np.float64)
    reciprocal = screen_barycentric / depth
    expected = reciprocal / reciprocal.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(perspective_correct_weights(screen_barycentric, depth), expected)
    assert float(1.0 / reciprocal.sum()) == pytest.approx(1.0 / np.sum(screen_barycentric / depth[0]))

    rng = np.random.default_rng(2718)
    normals = rng.normal(size=(600, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    albedo = np.column_stack((0.2 + 0.1 * normals[:, 0],
                              0.3 + 0.1 * normals[:, 1],
                              0.25 + 0.08 * normals[:, 2]))
    gamma = np.zeros((3, 9), dtype=np.float64)
    gamma[:, 0] = 1.0 / _SH_Y0
    gamma[:, 1] = (0.04, -0.03, 0.025)
    gamma[:, 2] = (-0.02, 0.03, 0.015)
    gamma[:, 3] = (0.035, 0.025, -0.03)
    gamma[:, 6] = (0.01, -0.01, 0.005)
    irradiance = real_sh_basis(normals) @ gamma.T
    assert float(np.min(irradiance)) > 0.03
    fit, condition = _fit_sh_coefficients(
        normals, albedo, albedo * irradiance, np.ones(normals.shape[0]),
        lambda_l1=0.0, lambda_l2=0.0, condition_limit=1e8,
        fixed_mean=1.0 / _SH_Y0, e_min=0.03,
    )
    np.testing.assert_allclose(fit, gamma, atol=1e-9, rtol=1e-9)
    assert np.isfinite(condition)

    low_energy = np.full_like(irradiance, 0.001)
    with pytest.raises(ValueError, match="positive effective-irradiance floor"):
        _fit_sh_coefficients(normals, albedo, albedo * low_energy, np.ones(normals.shape[0]),
                             lambda_l1=0.0, lambda_l2=0.0, condition_limit=1e8,
                             fixed_mean=None, e_min=0.03)


def test_image_samples_use_pixel_centres_at_half_coordinates():
    from roop.engine3d.uv_baker import _interpolate_image, _nearest_image

    image = np.arange(12, dtype=np.float64).reshape((3, 4, 1))
    pixels = np.array(((0.5, 0.5), (2.5, 1.5), (2.0, 1.5)))
    np.testing.assert_allclose(_interpolate_image(image, pixels)[0][:, 0], (0.0, 6.0, 5.5))
    np.testing.assert_allclose(_nearest_image(image, np.array(((0.1, 0.9), (2.9, 1.1))))[:, 0], (0.0, 6.0))


def test_uv_square_fills_every_texel_and_unknown_occlusion_is_not_measured(tmp_path):
    from roop.engine3d.uv_baker import _triangle_grid, _uv_to_atlas

    halves = (((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    hit = [_triangle_grid(_uv_to_atlas(np.array(half), 5, 4), 5, 4)[0] for half in halves]
    np.testing.assert_array_equal(np.unique(np.concatenate(hit)), np.arange(20))

    asset, calibration = _metric_asset(), _calibration()
    observation = _render_observation(asset, calibration, 0.0, _lighting(0))
    baker = UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1))
    known = baker.bake(asset, calibration, [observation], identity_id="known", model_prior=_texture_atlas((40, 40)))
    assert np.any(known.observed_mask > 0.0)
    del observation["face_mask"]
    unknown = baker.bake(asset, calibration, [observation], identity_id="unknown", model_prior=_texture_atlas((40, 40)))
    assert not np.any(unknown.observed_mask > 0.0)


def test_linear_rgb_transfer_range_matrix_and_exposure_are_explicit():
    scene_linear = np.array([[[0.12, 0.28, 0.42]]], dtype=np.float64)
    exposure = np.array((1.5, 0.8, 1.1), dtype=np.float64)
    encoded = _linear_to_srgb(scene_linear * exposure)
    recovered, _, _ = _linearize_observation({
        "image_rgb": encoded,
        "transfer": "srgb",
        "exposure_rgb": exposure,
    })
    np.testing.assert_allclose(recovered, scene_linear, atol=1e-12)

    limited_rgb = scene_linear * (219.0 / 255.0) + (16.0 / 255.0)
    recovered, _, _ = _linearize_observation({
        "image_rgb": limited_rgb,
        "transfer": "linear",
        "is_video": True,
        "pixel_format": "rgb",
        "color_range": "limited",
        "color_matrix": "rgb",
    })
    encoded_bgr = limited_rgb[..., ::-1]
    recovered_bgr, _, _ = _linearize_observation({
        "image_rgb": encoded_bgr,
        "transfer": "linear",
        "is_video": True,
        "pixel_format": "rgb",
        "color_range": "limited",
        "color_matrix": "rgb",
        "channel_order": "bgr",
    })
    np.testing.assert_allclose(recovered_bgr, scene_linear, atol=1e-12)

    scale = 1023.0 / 255.0
    y = int(round((16.0 + 219.0 * 0.5) * scale))
    chroma = int(round(128.0 * scale))
    yuv = np.array([[[y, chroma, chroma]]], dtype=np.uint16)
    recovered, _, _ = _linearize_observation({
        "image_rgb": yuv,
        "transfer": "linear",
        "is_video": True,
        "pixel_format": "yuv",
        "bit_depth": 10,
        "color_range": "limited",
        "color_matrix": "bt709",
    })
    np.testing.assert_allclose(recovered, np.full((1, 1, 3), 0.5), atol=0.001)
    with pytest.raises(ValueError, match="explicit transfer"):
        _linearize_observation({"image_rgb": np.zeros((2, 2, 3)), "is_video": True,
                                "color_range": "full", "color_matrix": "rgb"})


def test_harmonic_completion_keeps_observations_and_never_crosses_charts():
    observed = np.zeros((3, 4, 3), dtype=np.float64)
    observed[0, 0] = (0.2, 0.4, 0.6)
    mask = np.zeros((3, 4), dtype=np.float64)
    mask[0, 0] = 1.0
    charts = np.array(((0, 0, 0, -2), (0, 0, 0, -2), (-2, -2, 1, 1)), dtype=np.int32)
    prior = np.full_like(observed, (0.7, 0.3, 0.1))
    config = UVBakeConfig(atlas_size=(8, 8), gutter_pixels=0, allow_inferred=True)
    inferred, inferred_confidence = _harmonic_complete(observed, mask, charts, prior, None, False, config)
    np.testing.assert_array_equal(observed[0, 0], (0.2, 0.4, 0.6))
    np.testing.assert_array_equal(inferred[0, 0], (0.0, 0.0, 0.0))
    np.testing.assert_allclose(inferred[0, 1], observed[0, 0], atol=1e-12)
    np.testing.assert_allclose(inferred[1, 2], observed[0, 0], atol=1e-12)
    np.testing.assert_allclose(inferred[2, 2:], prior[2, 2:], atol=0.0)
    assert inferred_confidence[0, 1] > 0.0
    assert inferred_confidence[2, 2] == config.prior_confidence

    disabled, disabled_confidence = _harmonic_complete(
        observed, mask, charts, prior, None, False, UVBakeConfig(atlas_size=(8, 8), gutter_pixels=0))
    assert not np.any(disabled)
    assert not np.any(disabled_confidence)
    assert np.isfinite(inferred).all()


def test_multiview_synthetic_shape_and_albedo_gate(tmp_path):
    asset = _metric_asset()
    observations, calibrations, prior = _oracle_views(asset)
    config = UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1,
                          coverage_threshold=0.02, max_reprojection_face_fraction=0.10,
                          max_nfev=28)
    state = UVBaker(tmp_path, config).bake(asset, calibrations, observations,
                                           identity_id="oracle-source", identity_role="source",
                                           model_prior=prior)
    shape_error = float(abs(state.beta[0] - _TRUE_BETA[0]))
    view_residuals = [view["heldout_reprojection_px"] for view in state.fit_metadata["geometry"]["views"]
                      if view["status"] == "ready"]
    heldout_median_px = float(np.median(view_residuals))
    measured = state.observed_mask > 0.5
    median_albedo_error = float(np.median(np.abs(state.uv_albedo[measured] - prior[measured])))
    photometric = state.fit_metadata["photometric"]
    runtime = state.fit_metadata["runtime"]

    assert state.identity_role == "source"
    assert state.fit_metadata["geometry"]["shape_fitted"] is True
    assert state.fit_metadata["geometry"]["shape_data_identifiable"] is True
    assert shape_error <= 0.10
    assert heldout_median_px <= 0.10 * np.median(
        [view["d_face_px"] for view in state.fit_metadata["geometry"]["views"] if view["status"] == "ready"])
    assert measured.any() and measured.sum() < np.count_nonzero(state.chart_ids >= 0)
    assert median_albedo_error <= 0.03
    assert all(index in photometric["sh_valid_views"] for index in range(5))
    assert state.channel_confidence.shape == state.uv_albedo.shape
    assert state.weighted_dispersion.shape == state.uv_albedo.shape
    assert runtime["provider_used"] == "numpy-cpu"
    assert runtime["gpu_execution"] is False
    assert np.isfinite(state.uv_albedo).all() and np.isfinite(state.beta_uncertainty).all()
    print(f"oracle shape_error={shape_error:.5f}; heldout_median_px={heldout_median_px:.4f}; "
          f"observed_albedo_median_error={median_albedo_error:.5f}; coverage={measured.mean():.4f}; "
          f"shape_condition={state.fit_metadata['condition']:.4g}; providers={runtime['available_runtime_providers']}")


def test_single_frontal_view_leaves_shape_and_unobserved_atlas_unknown(tmp_path):
    asset = _metric_asset()
    calibration = _calibration()
    observation = _render_observation(asset, calibration, 0.0, _lighting(0))
    state = UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1)).bake(
        asset, calibration, [observation], identity_id="one-still", identity_role="source",
        model_prior=_texture_atlas((40, 40)))

    observed = state.observed_mask > 0.5
    chart = state.chart_ids >= 0
    assert state.beta[0] == 0.0
    np.testing.assert_array_equal(state.beta_uncertainty, asset.shape_stddev)
    assert observed.any() and observed.sum() < np.count_nonzero(chart)
    assert np.all(state.uv_albedo[~observed] == 0.0)
    assert not np.any(state.inferred_mask)
    assert not np.any(state.inferred_albedo)
    assert state.fit_metadata["rear_appearance_status"].startswith("unknown")
    assert "single_view_shape_uncertain_model_prior" in state.fit_metadata["input_uncertainty"]
    assert np.isfinite(state.uv_albedo).all()


def test_saturated_highlight_and_occluded_samples_are_not_measured(tmp_path):
    asset = _metric_asset()
    calibration = _calibration()
    baseline = _render_observation(asset, calibration, 0.0, _lighting(0))
    masked = dict(baseline)
    image_height, image_width = baseline["linear_rgb"].shape[:2]
    saturation = np.zeros((image_height, image_width), dtype=np.float64)
    saturation[:, :75] = 1.0
    specular = np.zeros_like(saturation)
    specular[45:145, 112:140] = 1.0
    occluder = np.zeros_like(saturation)
    occluder[75:125, 82:105] = 1.0
    shadow = np.zeros_like(saturation)
    shadow[85:115, 100:130] = 1.0
    masked.update({"saturation_mask": saturation, "specular_mask": specular,
                   "occluder_mask": occluder, "shadow_mask": shadow})
    config = UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1, coverage_threshold=0.02)
    baker = UVBaker(tmp_path, config)
    prior = _texture_atlas((40, 40))
    full_state = baker.bake(asset, calibration, [baseline], identity_id="clean", model_prior=prior)
    masked_state = baker.bake(asset, calibration, [masked], identity_id="masked", model_prior=prior)
    assert 0.0 < masked_state.observed_mask.sum() < full_state.observed_mask.sum()
    assert np.isfinite(masked_state.coverage).all()
    assert np.all(masked_state.uv_albedo[masked_state.observed_mask == 0.0] == 0.0)


def test_crop_and_distortion_calibration_projects_the_same_holdout(tmp_path):
    asset = _metric_asset()
    crop = np.array(((0.9, 0.0, 9.6), (0.0, 0.9, 9.6), (0.0, 0.0, 1.0)))
    distortion = np.array((0.015, -0.002, 0.0002, -0.0001, 0.0001))
    calibration = _calibration(crop=crop, distortion=distortion, shot_id="distorted-crop")
    observation = _render_observation(asset, calibration, np.pi / 4, _lighting(2), beta=np.zeros(1))
    state = UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1)).bake(
        asset, calibration, [observation], identity_id="crop-test", model_prior=_texture_atlas((40, 40)))
    view = state.fit_metadata["geometry"]["views"][0]
    assert view["status"] == "ready"
    assert view["heldout_reprojection_px"] < 1e-5
    assert state.fit_metadata["metric_scale_status"] == "calibrated"
    assert state.observed_mask.sum() > 0


def test_pnp_initialization_uses_rigid_landmarks_and_calibrated_camera(tmp_path):
    pytest.importorskip("cv2")
    asset = _metric_asset()
    calibration = _calibration()
    observation = _render_observation(asset, calibration, np.pi / 4, _lighting(1), beta=np.zeros(1))
    observation.pop("Q")
    observation.pop("t")
    state = UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1)).bake(
        asset, calibration, [observation], identity_id="pnp-init", model_prior=_texture_atlas((40, 40)))
    view = state.fit_metadata["geometry"]["views"][0]
    assert view["status"] == "ready"
    assert view["pnp_reprojection_px"] < 0.5
    assert view["heldout_reprojection_px"] < 0.5


def test_bad_view_is_rejected_and_single_survivor_cannot_fit_shape(tmp_path):
    asset = _metric_asset()
    calibration = _calibration()
    good = _render_observation(asset, calibration, 0.0, _lighting(0))
    bad = _render_observation(asset, calibration, np.pi / 4, _lighting(1))
    bad = dict(bad)
    bad["landmarks_2d"] = np.asarray(bad["landmarks_2d"]) + np.array((28.0, -20.0))
    state = UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1,
                                           max_reprojection_face_fraction=0.08)).bake(
        asset, [calibration, calibration], [good, bad], identity_id="bad-view",
        identity_role="source", model_prior=_texture_atlas((40, 40)))
    statuses = [view["status"] for view in state.fit_metadata["geometry"]["views"]]
    assert statuses.count("ready") == 1
    assert statuses.count("rejected") == 1
    assert state.fit_metadata["geometry"]["shape_fitted"] is False
    assert "shape_fit_not_run_fewer_than_two_accepted_views" in state.fit_metadata["input_uncertainty"]


def test_same_shot_rejects_intrinsic_drift(tmp_path):
    asset = _metric_asset()
    first_calibration = _calibration(shot_id="fixed-shot")
    second = first_calibration.K.copy()
    second[0, 0] += 2.0
    second_calibration = Calibration(
        image_size=first_calibration.image_size,
        K=second,
        distortion=None,
        crop_transform=np.eye(3),
        rectified=True,
        shot_id="fixed-shot",
        metric_quality="calibrated",
    )
    first = _render_observation(asset, first_calibration, 0.0, _lighting(0))
    second_view = _render_observation(asset, second_calibration, np.pi / 4, _lighting(1))
    with pytest.raises(ValueError, match="fixed intrinsics"):
        UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40))).bake(
            asset, [first_calibration, second_calibration], [first, second_view],
            identity_id="intrinsic-drift", model_prior=_texture_atlas((40, 40)))


def test_source_target_caches_and_target_beta_freezing_are_isolated(tmp_path):
    asset = _metric_asset()
    calibration = _calibration()
    views, calibrations, prior = _oracle_views(asset, yaws=(0.0, np.pi / 4))
    baker = UVBaker(tmp_path, UVBakeConfig(atlas_size=(40, 40), gutter_pixels=1,
                                            max_reprojection_face_fraction=0.10))
    source = baker.bake(asset, calibrations, views, identity_id="source-A", identity_role="source",
                        model_prior=prior)
    source_beta = source.beta.copy()
    repeated = baker.bake(asset, calibrations, views, identity_id="source-A", identity_role="source",
                         model_prior=prior)
    assert repeated.cache_key == source.cache_key

    target = baker.bake(asset, calibrations, views, identity_id="target-A", identity_role="target",
                        model_prior=prior)
    assert target.cache_key != source.cache_key
    assert target.identity_role == "target"
    assert target.fit_metadata["beta_frozen"] is True
    assert target.fit_metadata["shape_fitted"] is False
    assert target.fit_metadata["target_shape_status"] == "uncertain_model_prior"
    assert target.fit_metadata["asset_provenance_hash"] == asset.provenance.asset_hash
    assert target.beta[0] == 0.0
    assert target.observed_mask.sum() == 0.0
    assert target.uv_albedo.sum() == 0.0
    assert target.inferred_mask.sum() == 0.0
    np.testing.assert_allclose(target.inferred_albedo[target.chart_ids >= 0],
                               prior[target.chart_ids >= 0], rtol=0.0, atol=1e-7)

    changed = [dict(item) for item in views]
    changed[0]["linear_rgb"] = np.asarray(changed[0]["linear_rgb"]).copy()
    changed[0]["linear_rgb"][96, 96, 0] += 0.01
    frozen_update = baker.bake(asset, calibrations, changed, identity_id="target-A",
                               identity_role="target", previous_state=target, model_prior=prior)
    np.testing.assert_array_equal(frozen_update.beta, target.beta)
    assert frozen_update.fit_metadata["target_shape_status"] == "uncertain_model_prior"
    np.testing.assert_array_equal(frozen_update.uv_albedo, target.uv_albedo)
    assert frozen_update.cache_key == target.cache_key
    np.testing.assert_array_equal(source.beta, source_beta)

    qualified = baker.bake(asset, calibrations, views, identity_id="target-A", identity_role="target",
                           qualified_keyframe=True, keyframe_id="target-keyframe-1", model_prior=prior)
    assert qualified.fit_metadata["shape_fitted"] is True
    assert qualified.fit_metadata["beta_frozen"] is False
    assert qualified.cache_key not in (source.cache_key, target.cache_key, frozen_update.cache_key)


def test_fsz_reader_supports_legacy_and_migrated_archives_without_mutation(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[..., 0] = 230
    rgb[..., 1] = 90
    rgb[..., 2] = 35
    ok, png = cv2.imencode(".png", rgb[..., ::-1])
    assert ok
    source = tmp_path / "references.fsz"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("0.png", png.tobytes())
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    decoded = read_fsz_images(source)
    assert decoded[0][0] == "0.png"
    np.testing.assert_array_equal(decoded[0][1], rgb)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash

    from roop.faceset_v2 import migrate_legacy_fsz

    migrated = tmp_path / "references-v2.fsz"
    migrate_legacy_fsz(source, migrated)
    decoded_v2 = read_fsz_images(migrated)
    assert len(decoded_v2) == 1
    np.testing.assert_array_equal(decoded_v2[0][1], rgb)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
