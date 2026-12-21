"""Stage 3 target-only rigid pose and locked articulation tests."""

import hashlib
import os
from dataclasses import replace
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.contracts import (  # noqa: E402
    AssetProvenance,
    BarycentricMap,
    Calibration,
    IdentityState,
    ModelAsset,
)
from roop.engine3d.fixtures import create_synthetic_head_fixture  # noqa: E402
from roop.engine3d.kinematics import articulate, so3_exp, so3_geodesic_error, so3_update  # noqa: E402
from roop.engine3d.pose_solver import (  # noqa: E402
    ContourObservation,
    LandmarkObservation,
    PoseFrame,
    PoseSolver,
    PoseSolverConfig,
    _joint_rotations_and_offsets,
    _mesh_edges,
    _pnp_initialize,
    _raster_zbuffer,
    _select_contour_matches,
    _camera_projection,
    _pose_jacobian,
)
from roop.engine3d.projection import (  # noqa: E402
    head_rotation_to_camera,
    project_camera_points,
    transform_head_points,
)
from roop.engine3d.uv_baker import _model_digest  # noqa: E402


def _farthest(points: np.ndarray, candidates: np.ndarray, count: int) -> list[int]:
    selected = [int(candidates[np.argmax(points[candidates, 1])])]
    while len(selected) < count:
        distances = np.linalg.norm(points[candidates, None, :] - points[np.asarray(selected)][None, :, :], axis=2)
        selected.append(int(candidates[np.argmax(np.min(distances, axis=1))]))
    return selected


def _vertex_map(triangles: np.ndarray, vertex: int) -> BarycentricMap:
    faces = np.flatnonzero(np.any(triangles == vertex, axis=1))
    face_index = int(faces[0])
    face = triangles[face_index]
    barycentric = np.zeros(3, dtype=np.float32)
    barycentric[int(np.flatnonzero(face == vertex)[0])] = 1.0
    return BarycentricMap(np.asarray((face_index,), dtype=np.int32), barycentric[None, :])


def _asset_and_names():
    fixture = create_synthetic_head_fixture(rings=8, segments=16)
    vertices = (np.asarray(fixture.T_bar, dtype=np.float64) * 0.075).astype(np.float32)
    triangles = np.asarray(fixture.triangles, dtype=np.int32)
    jaw_vertices = np.flatnonzero(vertices[:, 1] < -0.025)
    rigid_vertices = np.flatnonzero(vertices[:, 1] >= -0.025)
    rigid_ids = _farthest(vertices, rigid_vertices, 8)
    jaw_ids = _farthest(vertices, jaw_vertices, 6)

    weights = np.zeros((vertices.shape[0], 2), dtype=np.float32)
    weights[:, 0] = 1.0
    weights[jaw_vertices, 0] = 0.0
    weights[jaw_vertices, 1] = 1.0
    jaw_joint = np.zeros(vertices.shape[0], dtype=np.float32)
    jaw_joint[jaw_vertices] = 1.0 / len(jaw_vertices)
    joint_regressor = np.stack((np.full(vertices.shape[0], 1.0 / vertices.shape[0]), jaw_joint)).astype(np.float32)

    shape_basis = np.zeros((3 * vertices.shape[0], 1), dtype=np.float32)
    shape_basis[0::3, 0] = vertices[:, 0] * 0.2
    expression_basis = np.zeros((3 * vertices.shape[0], 0), dtype=np.float32)
    landmark_maps = {}
    rigid_names = tuple(f"rigid_{index}" for index in range(len(rigid_ids)))
    jaw_names = tuple(f"jaw_{index}" for index in range(len(jaw_ids)))
    for name, vertex in zip(rigid_names, rigid_ids):
        landmark_maps[name] = _vertex_map(triangles, vertex)
    for name, vertex in zip(jaw_names, jaw_ids):
        landmark_maps[name] = _vertex_map(triangles, vertex)

    digest = hashlib.sha256(vertices.tobytes() + triangles.tobytes() + weights.tobytes()).hexdigest()
    asset = ModelAsset(
        T_bar=vertices,
        triangles=triangles,
        uv=np.asarray(fixture.uv, dtype=np.float32),
        uv_faces=np.asarray(fixture.uv_faces, dtype=np.int32),
        S=shape_basis,
        E=expression_basis,
        shape_stddev=np.ones(1, dtype=np.float32),
        expression_stddev=np.empty(0, dtype=np.float32),
        J_reg=joint_regressor,
        parents=np.asarray((-1, 0), dtype=np.int32),
        weights=weights,
        local_frames=np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy(),
        provenance=AssetProvenance(
            source="synthetic pose fixture",
            rights_status="synthetic test only",
            license_id=None,
            asset_hash=digest,
            synthetic=True,
        ),
        landmark_maps=landmark_maps,
        model_units="m",
    )
    return asset, rigid_names, jaw_names


def _target_identity(asset, beta=0.35, identity_id="target-A"):
    beta_array = np.asarray((beta,), dtype=np.float32)
    neutral = np.asarray(asset.T_bar, dtype=np.float64) + (
        np.asarray(asset.S, dtype=np.float64) @ beta_array.astype(np.float64)
    ).reshape(asset.T_bar.shape)
    model_hash = _model_digest(asset)
    return IdentityState(
        beta=beta_array,
        neutral_vertices=neutral.astype(np.float32),
        uv_albedo=np.zeros((8, 8, 3), dtype=np.float32),
        observed_mask=np.zeros((8, 8), dtype=np.float32),
        coverage=np.zeros((8, 8), dtype=np.float32),
        reliability=np.zeros((8, 8), dtype=np.float32),
        asset_hash=model_hash,
        cache_key=f"fixture-{identity_id}",
        identity_id=identity_id,
        beta_uncertainty=np.ones_like(beta_array),
        identity_role="target",
        fit_metadata={
            "model_hash": model_hash,
            "asset_provenance_hash": asset.provenance.asset_hash,
            "identity_role": "target",
            "target_shape_status": "qualified_target_keyframe_fit",
        },
    )


def _calibration(rectified=True, crop=None, distortion=None):
    return Calibration(
        image_size=(640, 480),
        K=np.asarray(((800.0, 0.0, 320.0), (0.0, 810.0, 240.0), (0.0, 0.0, 1.0)), dtype=np.float64),
        distortion=None if distortion is None else np.asarray(distortion, dtype=np.float64),
        crop_transform=np.eye(3, dtype=np.float64) if crop is None else np.asarray(crop, dtype=np.float64),
        rectified=rectified,
        shot_id="synthetic-shot",
        metric_quality="calibrated",
        distortion_model="brown_conrady_5" if distortion is not None else None,
    )


def _config(rigid_names, jaw_names, contour_chains=None, rigid_contour_chains=None):
    return PoseSolverConfig(
        rigid_anchor_names=rigid_names,
        articulated_landmark_names=jaw_names,
        articulated_joints=(1,),
        jaw_joint_index=1,
        jaw_basis_head=np.eye(3),
        contour_edge_chains={} if contour_chains is None else contour_chains,
        rigid_contour_edge_chains={} if rigid_contour_chains is None else rigid_contour_chains,
        jaw_model_qualified=True,
        lambda_psi=0.0,
    )


def _frame_for_pose(asset, identity, rigid_names, jaw_names, calibration, Q, t, theta, frame_id=0, pts=0.0):
    rotations, offsets = _joint_rotations_and_offsets(
        asset, _config(rigid_names, jaw_names), np.asarray(theta, dtype=np.float64))
    mesh = articulate(asset, identity.beta, np.empty(0), rotations, joint_offsets=offsets)
    R_ch = head_rotation_to_camera(Q)
    camera_vertices = transform_head_points(mesh.vertices, R_ch, t)
    observations = {}
    for name in (*rigid_names, *jaw_names):
        mapping = asset.landmark_maps[name]
        face = np.asarray(asset.triangles)[int(mapping.face_indices[0])]
        point_H = np.asarray(mapping.barycentric[0], dtype=np.float64) @ mesh.vertices[face]
        point_C = transform_head_points(point_H, R_ch, t)
        pixel = project_camera_points(point_C, calibration, 0.05)
        assert bool(pixel.valid)
        observations[name] = LandmarkObservation(
            xy=np.asarray(pixel.pixels, dtype=np.float64),
            detector_confidence=1.0,
            map_confidence=1.0,
            visibility=1.0,
            occlusion_opacity=0.0,
            track_confidence=1.0,
        )
    return PoseFrame(
        track_id="track-1",
        frame_id=frame_id,
        pts=pts,
        image_size=calibration.image_size,
        landmarks=observations,
        d_face_px=130.0,
        identity_association_confidence=1.0,
    )


def _rigid_silhouette_oracle(asset, mesh, Q, t, calibration, rigid_edges):
    R_ch = head_rotation_to_camera(Q)
    camera_vertices = transform_head_points(mesh.vertices, R_ch, t)
    camera_normals = np.asarray(mesh.face_normals) @ R_ch.T
    zbuffer = _raster_zbuffer(camera_vertices, asset.triangles, calibration,
                              calibration.image_size, 0.05)
    adjacency = _mesh_edges(asset)
    observations = []
    for edge_values in rigid_edges:
        edge = tuple(sorted(map(int, edge_values)))
        adjacent = adjacency[edge]
        if len(adjacent) != 2:
            continue
        midpoint_C = 0.5 * (camera_vertices[edge[0]] + camera_vertices[edge[1]])
        view = -midpoint_C / max(np.linalg.norm(midpoint_C), 1e-12)
        facing = [float(camera_normals[index] @ view) for index in adjacent]
        if facing[0] * facing[1] > 0.0 and min(abs(facing[0]), abs(facing[1])) > 0.05:
            continue
        projected_mid = project_camera_points(midpoint_C, calibration, 0.05)
        if not bool(projected_mid.valid):
            continue
        xy = np.asarray(projected_mid.pixels, dtype=np.float64)
        x, y = np.rint(xy).astype(int)
        if not (0 <= x < calibration.image_size[0] and 0 <= y < calibration.image_size[1]):
            continue
        if not np.isfinite(zbuffer[y, x]) or abs(midpoint_C[2] - zbuffer[y, x]) > 0.005:
            continue
        endpoints = project_camera_points(camera_vertices[list(edge)], calibration, 0.05)
        if not np.all(endpoints.valid):
            continue
        tangent = endpoints.pixels[1] - endpoints.pixels[0]
        length = float(np.linalg.norm(tangent))
        if length <= 1e-8:
            continue
        normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64) / length
        observations.append(ContourObservation(xy, normal, 1.0, 1.0, 1.0, 0.0, 1.0))
    return observations


def _pose_fixture():
    asset, rigid_names, jaw_names = _asset_and_names()
    identity = _target_identity(asset)
    calibration = _calibration()
    return asset, rigid_names, jaw_names, identity, calibration


@pytest.mark.parametrize("yaw_degrees", (0.0, 35.0, 70.0))
@pytest.mark.parametrize("jaw_x", (0.0, 0.2, 0.4))
def test_target_pose_uses_target_beta_and_jaw_cannot_move_rigid_pose(yaw_degrees, jaw_x):
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    config = _config(rigid_names, jaw_names)
    solver = PoseSolver(config)
    Q = so3_exp(np.asarray((0.0, np.deg2rad(yaw_degrees), 0.0), dtype=np.float64))
    t = np.asarray((0.006, -0.004, 0.72), dtype=np.float64)
    frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, Q, t,
                            (jaw_x, 0.0, 0.0))

    state, diagnostics = solver.solve(asset, target, calibration, frame)

    assert diagnostics.status == "valid"
    assert diagnostics.rank == 6
    assert so3_geodesic_error(Q, state.Q) <= np.deg2rad(0.5)
    np.testing.assert_allclose(state.t, t, atol=2e-4)
    np.testing.assert_array_equal(state.beta_tgt, target.beta)
    assert state.status == "valid"
    assert diagnostics.residuals["articulation_observable"] == 1.0
    assert diagnostics.residuals["rigid_lm_rejected_trials"] > 0.0
    assert state.jaw == pytest.approx(jaw_x, abs=0.025)
    assert np.isfinite(state.covariance).all()


@pytest.mark.parametrize("yaw_degrees", (60.0, 80.0, 100.0))
def test_profile_pose_uses_independently_certified_visible_rigid_contours(yaw_degrees):
    asset, _, jaw_names = _asset_and_names()
    calibration = _calibration()
    weights = np.asarray(asset.weights, dtype=np.float64)
    candidate_vertices = np.flatnonzero(weights[:, 1] <= 1e-7)
    neutral = articulate(asset, np.asarray((0.35,)), np.empty(0),
                         np.tile(np.eye(3), (2, 1, 1)))
    common_visible = None
    for angle in (60.0, 80.0, 100.0):
        Q_view = so3_exp(np.asarray((0.0, np.deg2rad(angle), 0.0)))
        R_view = head_rotation_to_camera(Q_view)
        points_C = transform_head_points(neutral.vertices[candidate_vertices], R_view,
                                         np.asarray((0.006, -0.004, 0.72)))
        normals_C = neutral.vertex_normals[candidate_vertices] @ R_view.T
        view = -points_C / np.linalg.norm(points_C, axis=1)[:, None]
        visible_ids = set(map(int, candidate_vertices[
            np.sum(normals_C * view, axis=1) > 0.0]))
        common_visible = visible_ids if common_visible is None else common_visible & visible_ids
    profile_vertices = np.asarray(sorted(common_visible), dtype=np.int32)
    assert profile_vertices.size >= 4
    profile_names = tuple(f"profile_rigid_{index}" for index in range(profile_vertices.size))
    maps = dict(asset.landmark_maps)
    maps.update({name: _vertex_map(asset.triangles, int(vertex))
                 for name, vertex in zip(profile_names, profile_vertices)})
    asset = replace(asset, landmark_maps=maps)
    target = _target_identity(asset)
    adjacency = _mesh_edges(asset)
    triangles = np.asarray(asset.triangles, dtype=np.int64)
    rigid_edges = np.asarray([
        edge for edge, faces in adjacency.items()
        if np.max(weights[triangles[np.asarray(faces, dtype=np.int64)], 1]) <= 1e-7
    ], dtype=np.int32)
    config = _config(profile_names, jaw_names, rigid_contour_chains={"rigid_outline": rigid_edges})
    Q = so3_exp(np.asarray((0.0, np.deg2rad(yaw_degrees), 0.0), dtype=np.float64))
    t = np.asarray((0.006, -0.004, 0.72), dtype=np.float64)
    mesh = articulate(asset, target.beta, np.empty(0), np.tile(np.eye(3), (2, 1, 1)))
    base_frame = _frame_for_pose(asset, target, profile_names, jaw_names, calibration,
                                  Q, t, (0.0, 0.0, 0.0))
    R_ch = head_rotation_to_camera(Q)
    visible = {}
    for name in profile_names:
        mapping = asset.landmark_maps[name]
        face = np.asarray(asset.triangles)[int(mapping.face_indices[0])]
        bary = np.asarray(mapping.barycentric[0], dtype=np.float64)
        point_H = bary @ mesh.vertices[face]
        normal_H = bary @ mesh.vertex_normals[face]
        point_C = transform_head_points(point_H, R_ch, t)
        normal_C = normal_H @ R_ch.T
        view = -point_C / np.linalg.norm(point_C)
        if float(normal_C @ view) > 0.0:
            visible[name] = base_frame.landmarks[name]
    assert len(visible) >= 4
    contours = _rigid_silhouette_oracle(asset, mesh, Q, t, calibration, rigid_edges)
    assert contours
    frame = PoseFrame(
        track_id="profile-track", frame_id=0, pts=0.0,
        image_size=calibration.image_size, landmarks=visible,
        rigid_contours={"rigid_outline": contours}, d_face_px=130.0,
        identity_association_confidence=1.0)
    state, diagnostics = PoseSolver(config).solve(asset, target, calibration, frame)
    assert diagnostics.status == "valid"
    assert diagnostics.residuals["rigid_contour_matches"] > 0.0
    assert so3_geodesic_error(Q, state.Q) <= np.deg2rad(1.5)


def test_articulated_mesh_edges_cannot_be_declared_rigid_silhouette():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    adjacency = _mesh_edges(asset)
    weights = np.asarray(asset.weights, dtype=np.float64)
    edge = next(edge for edge in adjacency
                if np.max(weights[np.asarray(edge), 1]) > 0.0)
    config = _config(rigid_names, jaw_names,
                     rigid_contour_chains={"incorrect_rigid_outline": np.asarray((edge,), dtype=np.int32)})
    frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration,
                            np.eye(3), np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="articulated skinning influence"):
        PoseSolver(config).solve(asset, target, calibration, frame)


def test_pose_jacobian_matches_crop_and_distortion_finite_differences():
    asset, rigid_names, jaw_names, target, _ = _pose_fixture()
    crop = np.asarray(((1.15, 0.0, 17.0), (0.0, 1.10, -9.0), (0.0, 0.0, 1.0)))
    calibration = _calibration(rectified=False, crop=crop,
                               distortion=(0.03, -0.01, 0.001, -0.002, 0.002))
    points = np.asarray(target.neutral_vertices, dtype=np.float64)[[0, 8, 22, 47, 72]]
    Q = so3_exp(np.asarray((0.12, -0.18, 0.07), dtype=np.float64))
    t = np.asarray((0.01, -0.015, 0.74), dtype=np.float64)
    scale, d_face = 0.12, 135.0
    _, valid, analytic = _pose_jacobian(points, Q, t, calibration, 0.05, d_face, scale)
    assert valid.all()
    epsilon = 1e-6
    for column in range(6):
        step = np.zeros(6, dtype=np.float64)
        step[column] = epsilon
        Q_plus = so3_update(Q, step[:3], side="left")
        Q_minus = so3_update(Q, -step[:3], side="left")
        t_plus = t + scale * step[3:]
        t_minus = t - scale * step[3:]
        points_plus = transform_head_points(points, head_rotation_to_camera(Q_plus), t_plus)
        points_minus = transform_head_points(points, head_rotation_to_camera(Q_minus), t_minus)
        pixels_plus = project_camera_points(points_plus, calibration, 0.05).pixels
        pixels_minus = project_camera_points(points_minus, calibration, 0.05).pixels
        numeric = (pixels_plus - pixels_minus) / (2.0 * epsilon * d_face)
        np.testing.assert_allclose(analytic[:, :, column], numeric, rtol=2e-5, atol=2e-6)


def test_planar_pnp_ranks_and_compares_alternative_hypotheses():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    vertices = np.asarray(target.neutral_vertices, dtype=np.float64)
    values, counts = np.unique(vertices[:, 1], return_counts=True)
    row_y = next(float(y) for y, count in zip(values, counts) if count >= 6 and y >= -0.025)
    points = vertices[np.isclose(vertices[:, 1], row_y)]
    Q = so3_exp(np.asarray((-np.pi / 2.0, 0.0, 0.0)))
    t = np.asarray((0.0, -0.002, 0.2))
    pixels, valid, _ = _camera_projection(points, Q, t, calibration, 0.05)
    assert np.all(valid)
    Q_fit, t_fit, inliers, info = _pnp_initialize(
        points, pixels, np.ones(points.shape[0]), calibration,
        _config(rigid_names, jaw_names), None)
    assert info["pnp_planar"]
    assert info["pnp_rank"] == 2
    assert info["pnp_alternatives"] == 2
    assert np.all(inliers)
    assert so3_geodesic_error(Q, Q_fit) < 0.05
    np.testing.assert_allclose(t_fit, t, atol=1e-4)


def test_collinear_rigid_observations_are_rejected_by_pnp_initializer():
    _, rigid_names, jaw_names, _, calibration = _pose_fixture()
    config = _config(rigid_names, jaw_names)
    points = np.column_stack((np.linspace(-0.04, 0.04, 6), np.zeros(6), np.zeros(6)))
    pixels = np.column_stack((np.linspace(280.0, 360.0, 6), np.full(6, 240.0)))
    with pytest.raises(ValueError, match="collinear|ill-conditioned"):
        _pnp_initialize(points, pixels, np.ones(6), calibration, config, None)


def test_low_evidence_is_lost_and_short_gap_passes_through_without_inventing_pose():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    config = _config(rigid_names, jaw_names)
    solver = PoseSolver(config)
    Q = so3_exp(np.asarray((0.0, np.deg2rad(35.0), 0.0), dtype=np.float64))
    t = np.asarray((0.0, 0.0, 0.72), dtype=np.float64)
    observed = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, Q, t,
                               (0.0, 0.0, 0.0), frame_id=1, pts=0.0)
    valid, _ = solver.solve(asset, target, calibration, observed)

    short_gap = PoseFrame("track-1", 2, 0.1, calibration.image_size, d_face_px=130.0)
    passed, _ = solver.solve(asset, target, calibration, short_gap, prior=valid, history=(valid,))
    assert passed.status == "pass_through"
    np.testing.assert_allclose(passed.Q, valid.Q)
    np.testing.assert_allclose(passed.t, valid.t)
    assert np.isfinite(passed.covariance).all()

    low_confidence = valid.__class__(
        track_id=valid.track_id, frame_id=valid.frame_id, PTS=valid.PTS, Q=valid.Q, t=valid.t,
        pivot_H=valid.pivot_H, beta_tgt=valid.beta_tgt, jaw=valid.jaw, psi=valid.psi,
        gaze=valid.gaze, light=valid.light, covariance=valid.covariance,
        visibility=valid.visibility, confidence=0.06, status="valid",
        jaw_components=valid.jaw_components)
    low_frame = PoseFrame("track-1", 4, 0.1, calibration.image_size, d_face_px=130.0)
    low_state, _ = solver.solve(asset, target, calibration, low_frame,
                                prior=low_confidence, history=(low_confidence,))
    assert low_state.status == "lost"

    long_gap = PoseFrame("track-1", 3, 0.4, calibration.image_size, d_face_px=130.0)
    lost, diagnostics = solver.solve(asset, target, calibration, long_gap, prior=passed, history=(valid,))
    assert lost.status == "lost"
    assert diagnostics.status == "degraded"
    np.testing.assert_allclose(lost.beta_tgt, target.beta)
    assert np.isfinite(lost.Q).all() and np.isfinite(lost.t).all()


@pytest.mark.parametrize("yaw_degrees", (0.0, 180.0, 360.0))
def test_observed_full_turn_reacquires_only_from_rigid_landmarks(yaw_degrees):
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    solver = PoseSolver(_config(rigid_names, jaw_names))
    Q = so3_exp(np.asarray((0.0, np.deg2rad(yaw_degrees), 0.0), dtype=np.float64))
    frame_id = int(yaw_degrees // 180.0)
    frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, Q,
                            np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0),
                            frame_id=frame_id, pts=frame_id * 0.1)
    prior = None
    history = []
    if frame_id:
        previous_Q = so3_exp(np.asarray((0.0, np.deg2rad((frame_id - 1) * 180.0), 0.0)))
        previous_frame = _frame_for_pose(
            asset, target, rigid_names, jaw_names, calibration, previous_Q,
            np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0),
            frame_id=frame_id - 1, pts=(frame_id - 1) * 0.1)
        prior, _ = solver.solve(asset, target, calibration, previous_frame)
        history = [prior]
        if frame_id == 2:
            zero_Q = np.eye(3)
            zero_frame = _frame_for_pose(
                asset, target, rigid_names, jaw_names, calibration, zero_Q,
                np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0),
                frame_id=0, pts=0.0)
            first, _ = solver.solve(asset, target, calibration, zero_frame)
            history = [first, prior]
    state, diagnostics = solver.solve(asset, target, calibration, frame, prior=prior, history=history)
    assert diagnostics.status == "valid"
    assert so3_geodesic_error(Q, state.Q) <= np.deg2rad(0.5)


def test_pose_pnp_uses_rectified_crop_and_distortion_coordinates():
    asset, rigid_names, jaw_names, target, _ = _pose_fixture()
    crop = np.asarray(((1.08, 0.0, -11.0), (0.0, 1.06, 7.0), (0.0, 0.0, 1.0)))
    calibration = _calibration(rectified=False, crop=crop,
                               distortion=(0.015, -0.004, 0.0005, -0.0007, 0.0002))
    Q = so3_exp(np.asarray((0.0, np.deg2rad(35.0), 0.0), dtype=np.float64))
    t = np.asarray((0.004, -0.002, 0.73), dtype=np.float64)
    frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, Q, t,
                            (0.0, 0.0, 0.0))
    noisy_landmarks = dict(frame.landmarks)
    for index, name in enumerate(rigid_names):
        noise = np.asarray((0.15 * (-1.0) ** index, 0.12 * ((index % 3) - 1)))
        noisy_landmarks[name] = replace(noisy_landmarks[name],
                                         xy=noisy_landmarks[name].xy + noise)
    frame = PoseFrame(
        track_id=frame.track_id, frame_id=frame.frame_id, pts=frame.pts,
        image_size=frame.image_size, landmarks=noisy_landmarks,
        d_face_px=frame.d_face_px, identity_association_confidence=1.0)
    state, diagnostics = PoseSolver(_config(rigid_names, jaw_names)).solve(
        asset, target, calibration, frame)
    assert diagnostics.status == "valid"
    assert so3_geodesic_error(Q, state.Q) <= np.deg2rad(0.5)
    np.testing.assert_allclose(state.t, t, atol=1e-3)


def test_near_plane_and_bad_rigid_observations_are_rejected_without_nan():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    points = np.asarray(target.neutral_vertices, dtype=np.float64)
    _, valid, camera = _camera_projection(
        points, np.eye(3), np.asarray((0.0, 0.0, -0.1)), calibration, 0.05)
    assert not np.any(valid)
    assert np.isfinite(camera).all()

    good_frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration,
                                 np.eye(3), np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0))
    bad_landmarks = {
        name: replace(good_frame.landmarks[name], xy=np.asarray((320.0, 240.0)))
        for name in rigid_names
    }
    bad_frame = PoseFrame(
        track_id=good_frame.track_id, frame_id=good_frame.frame_id, pts=good_frame.pts,
        image_size=good_frame.image_size, landmarks=bad_landmarks,
        d_face_px=good_frame.d_face_px)
    state, diagnostics = PoseSolver(_config(rigid_names, jaw_names)).solve(
        asset, target, calibration, bad_frame)
    assert diagnostics.status == "degraded"
    assert state.status == "lost"
    assert np.isfinite(state.Q).all() and np.isfinite(state.t).all()
    assert np.isfinite(state.covariance).all()


def test_misdeclared_focal_length_biases_depth_and_assumed_mode_is_degraded():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    Q = so3_exp(np.asarray((0.0, np.deg2rad(70.0), 0.0)))
    t = np.asarray((0.006, -0.004, 0.72))
    frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration, Q, t,
                            (0.0, 0.0, 0.0))
    wrong_K = np.asarray(calibration.K).copy()
    wrong_K[0, 0] *= 1.3
    wrong_K[1, 1] *= 1.3
    misdeclared = replace(calibration, K=wrong_K)
    biased, diagnostics = PoseSolver(_config(rigid_names, jaw_names)).solve(
        asset, target, misdeclared, frame)
    assert biased.status == "valid"
    assert abs(biased.t[2] - t[2]) > 0.1
    assert diagnostics.residuals["normalized_reprojection_median"] < 0.01
    assumed = replace(misdeclared, metric_quality="assumed")
    degraded, _ = PoseSolver(_config(rigid_names, jaw_names)).solve(
        asset, target, assumed, frame)
    assert degraded.status == "degraded"


def test_tmj_slide_sign_and_engineering_bounds_are_explicit():
    asset, rigid_names, jaw_names, target, _ = _pose_fixture()
    config = _config(rigid_names, jaw_names)
    theta = np.asarray((0.4, 0.0, 0.0))
    rotations, offsets = _joint_rotations_and_offsets(asset, config, theta)
    np.testing.assert_allclose(offsets[1], (0.0, -0.002, 0.004), atol=1e-12)
    rest = articulate(asset, target.beta, np.empty(0), np.tile(np.eye(3), (2, 1, 1)))
    opened = articulate(asset, target.beta, np.empty(0), rotations, joint_offsets=offsets)
    jaw_vertices = np.flatnonzero(np.asarray(asset.weights)[:, 1] > 0.99)
    chin = int(jaw_vertices[np.argmin(np.linalg.norm(
        np.asarray(asset.T_bar)[jaw_vertices] - np.asarray((0.0, -0.04, 0.05)), axis=1))])
    assert opened.vertices[chin, 1] < rest.vertices[chin, 1]
    with pytest.raises(ValueError, match="engineering limits"):
        PoseSolverConfig(
            rigid_anchor_names=rigid_names,
            articulated_landmark_names=jaw_names,
            articulated_joints=(1,), jaw_joint_index=1,
            jaw_basis_head=np.eye(3), jaw_bounds=((0.0, -0.08, -0.02), (0.46, 0.08, 0.02)))


def test_contour_candidates_are_visible_semantic_geometry_edges_with_hysteresis():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    all_edges = np.asarray(list(_mesh_edges(asset)), dtype=np.int32)
    config = _config(rigid_names, jaw_names, {"jaw_chain": all_edges})
    Q = np.eye(3)
    t = np.asarray((0.0, 0.0, 0.72))
    mesh = articulate(asset, target.beta, np.empty(0), np.tile(np.eye(3), (2, 1, 1)))
    camera_vertices = transform_head_points(mesh.vertices, head_rotation_to_camera(Q), t)
    zbuffer = _raster_zbuffer(camera_vertices, asset.triangles, calibration,
                              calibration.image_size, config.z_near)
    observations = []
    for edge in all_edges:
        endpoints = project_camera_points(camera_vertices[edge], calibration, config.z_near)
        if not np.all(endpoints.valid):
            continue
        a, b = np.asarray(endpoints.pixels, dtype=np.float64)
        tangent = b - a
        length = np.linalg.norm(tangent)
        if length <= 1e-8:
            continue
        midpoint = 0.5 * (a + b)
        normal = np.asarray((-tangent[1], tangent[0])) / length
        x, y = np.rint(midpoint).astype(int)
        if 0 <= x < calibration.image_size[0] and 0 <= y < calibration.image_size[1] and np.isfinite(zbuffer[y, x]):
            observations.append(ContourObservation(midpoint, normal, 1.0, 1.0, 1.0, 0.0, 1.0))
    frame = PoseFrame("contour-track", 0, 0.0, calibration.image_size,
                      contours={"jaw_chain": observations}, d_face_px=130.0)
    matches, _ = _select_contour_matches(
        asset, mesh.vertices, mesh.face_normals, Q, t, calibration, frame,
        config, config.contour_edge_chains, 130.0)
    assert matches
    previous = {("jaw_chain", match.point_index): match.edge for match in matches}
    stable, switches = _select_contour_matches(
        asset, mesh.vertices, mesh.face_normals, Q, t, calibration, frame,
        config, config.contour_edge_chains, 130.0, previous)
    assert switches == 0
    assert [(m.point_index, m.edge) for m in stable] == [(m.point_index, m.edge) for m in matches]

    anchor_point = matches[0].point_index
    old_edge = matches[0].edge
    alternate = next(match for match in matches
                     if match.edge != old_edge and match.point_index != anchor_point)
    changed_observations = list(observations)
    changed_observations[anchor_point] = observations[alternate.point_index]
    changed_frame = PoseFrame(
        "contour-track", 1, 0.03, calibration.image_size,
        contours={"jaw_chain": changed_observations}, d_face_px=130.0)
    rematched, switch_count = _select_contour_matches(
        asset, mesh.vertices, mesh.face_normals, Q, t, calibration, changed_frame,
        config, config.contour_edge_chains, 130.0, previous)
    assert switch_count >= 1
    assert next(match for match in rematched if match.point_index == anchor_point).edge != old_edge


def test_uncertain_target_prior_remains_explicitly_degraded():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    uncertain = target.__class__(
        beta=target.beta,
        neutral_vertices=target.neutral_vertices,
        uv_albedo=target.uv_albedo,
        observed_mask=target.observed_mask,
        coverage=target.coverage,
        reliability=target.reliability,
        asset_hash=target.asset_hash,
        cache_key="uncertain-target",
        beta_uncertainty=np.ones_like(target.beta),
        identity_id=target.identity_id,
        identity_role="target",
        fit_metadata={**target.fit_metadata, "target_shape_status": "uncertain_model_prior"})
    frame = _frame_for_pose(asset, uncertain, rigid_names, jaw_names, calibration,
                            np.eye(3), np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0))
    state, diagnostics = PoseSolver(_config(rigid_names, jaw_names)).solve(
        asset, uncertain, calibration, frame)
    assert state.status == "degraded"
    assert diagnostics.residuals["target_shape_qualified"] == 0.0
    assert diagnostics.residuals["target_beta_uncertainty_max"] == 1.0


def test_target_identity_metadata_and_frozen_beta_are_enforced():
    asset, rigid_names, jaw_names, target, calibration = _pose_fixture()
    solver = PoseSolver(_config(rigid_names, jaw_names))
    frame = _frame_for_pose(asset, target, rigid_names, jaw_names, calibration,
                            np.eye(3), np.asarray((0.0, 0.0, 0.72)), (0.0, 0.0, 0.0))
    source_beta = target.beta.copy()
    source_beta[0] -= 0.5
    wrong_prior = solver.solve(asset, target, calibration, frame)[0]
    wrong_prior = wrong_prior.__class__(
        track_id=wrong_prior.track_id, frame_id=wrong_prior.frame_id, PTS=wrong_prior.PTS,
        Q=wrong_prior.Q, t=wrong_prior.t, pivot_H=wrong_prior.pivot_H,
        beta_tgt=source_beta.astype(np.float64), jaw=wrong_prior.jaw, psi=wrong_prior.psi,
        gaze=wrong_prior.gaze, light=wrong_prior.light, covariance=wrong_prior.covariance,
        visibility=wrong_prior.visibility, confidence=wrong_prior.confidence,
        status=wrong_prior.status, jaw_components=wrong_prior.jaw_components)
    with pytest.raises(ValueError, match="differs from the verified target"):
        solver.solve(asset, target, calibration, frame, prior=wrong_prior)

    source_identity = _target_identity(asset, beta=-0.4, identity_id="source")
    source_identity = source_identity.__class__(
        beta=source_identity.beta, neutral_vertices=source_identity.neutral_vertices,
        uv_albedo=source_identity.uv_albedo, observed_mask=source_identity.observed_mask,
        coverage=source_identity.coverage, reliability=source_identity.reliability,
        asset_hash=source_identity.asset_hash, cache_key=source_identity.cache_key,
        identity_id="source", identity_role="source",
        fit_metadata={**source_identity.fit_metadata, "identity_role": "source"})
    with pytest.raises(ValueError, match="explicit target IdentityState"):
        solver.solve(asset, source_identity, calibration, frame)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
