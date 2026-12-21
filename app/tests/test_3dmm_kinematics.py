"""Stage 2 behavior tests through the public topology and kinematics APIs."""

import os
import sys

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.fixtures import (  # noqa: E402
    create_synthetic_head_fixture,
    create_synthetic_kinematics_fixture,
)
from roop.engine3d.kinematics import (  # noqa: E402
    articulate,
    matrix_to_rotation_6d,
    pca_prior_coefficients,
    pose_corrective_vector,
    project_to_so3,
    rotation_6d_to_matrix,
    skew,
    so3_exp,
    so3_geodesic_error,
    so3_left_jacobian,
    so3_log,
    so3_right_jacobian,
    so3_update,
)
from roop.engine3d.topology import (  # noqa: E402
    TopologyError,
    analyze_topology,
    barycentric_landmarks,
    build_cotangent_laplacian,
    harmonic_mask,
    solve_harmonic_mask,
)


def _rz(angle: float, dtype=np.float32) -> np.ndarray:
    return so3_exp(np.array((0.0, 0.0, angle), dtype=dtype))


def test_random_fp32_so3_round_trip_and_principal_cut_samples():
    rng = np.random.default_rng(20261217)
    axes = rng.normal(size=(1000, 3)).astype(np.float32)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = rng.uniform(0.0, np.pi, size=(1000, 1)).astype(np.float32)
    rotations = so3_exp(axes * angles)
    recovered = so3_exp(so3_log(rotations))
    errors = np.linalg.norm(recovered - rotations, axis=(1, 2))
    assert float(errors.max()) <= 2e-5

    edge_angles = np.array((0.0, 1e-7, 1e-5, 3e-4, np.pi / 2,
                            np.pi - 1e-4, np.pi, np.pi + 1e-4), dtype=np.float32)
    edge_vectors = np.column_stack((np.zeros(edge_angles.size), np.zeros(edge_angles.size), edge_angles))
    edge_rotations = so3_exp(edge_vectors)
    edge_recovered = so3_exp(so3_log(edge_rotations))
    assert np.linalg.norm(edge_recovered - edge_rotations, axis=(1, 2)).max() <= 2e-5

    full_turns = so3_exp(np.array(((0.0, 0.0, 2 * np.pi), (0.0, 0.0, 4 * np.pi)), dtype=np.float32))
    assert np.linalg.norm(full_turns - np.eye(3, dtype=np.float32), axis=(1, 2)).max() <= 2e-6
    np.testing.assert_allclose(so3_exp(so3_log(full_turns)), full_turns, atol=2e-6)


def test_rotation_6d_uses_columns_and_has_so3_error_bounds():
    rng = np.random.default_rng(8102)
    omega = rng.normal(size=(1000, 3)).astype(np.float32)
    rotations = so3_exp(omega)
    representation = matrix_to_rotation_6d(rotations)
    np.testing.assert_allclose(representation, np.concatenate((rotations[..., :, 0], rotations[..., :, 1]), axis=-1))
    result = rotation_6d_to_matrix(representation)
    assert np.asarray(result.valid).all()
    orthogonality_error = np.linalg.norm(
        np.swapaxes(result.rotation, -1, -2) @ result.rotation - np.eye(3, dtype=np.float32), axis=(1, 2)
    )
    determinant_error = np.abs(np.linalg.det(result.rotation) - 1.0)
    assert float(orthogonality_error.max()) <= 2e-6
    assert float(determinant_error.max()) <= 2e-6


def test_invalid_6d_inputs_retain_last_valid_rotation_and_report_invalid():
    previous = _rz(0.3)
    invalid = np.array((
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (1e-12, 0.0, 0.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 2.0, 0.0, 0.0),
        (np.nan, 0.0, 0.0, 0.0, 1.0, 0.0),
    ), dtype=np.float32)
    result = rotation_6d_to_matrix(invalid, previous_rotation=previous)
    np.testing.assert_array_equal(result.valid, (False, False, False, False))
    np.testing.assert_array_equal(result.repaired, (False, False, False, False))
    np.testing.assert_allclose(result.rotation, np.broadcast_to(previous, (4, 3, 3)))


def test_optional_6d_repair_is_flagged_but_does_not_validate_bad_observation():
    result = rotation_6d_to_matrix(
        np.array((1.0, 0.0, 0.0, 2.0, 0.0, 0.0), dtype=np.float32),
        repair_degenerate=True,
    )
    assert bool(result.valid) is False
    assert bool(result.repaired) is True
    np.testing.assert_allclose(result.rotation.T @ result.rotation, np.eye(3), atol=2e-6)
    assert np.linalg.det(result.rotation) == pytest.approx(1.0, abs=2e-6)


def test_near_so3_svd_projection_repairs_only_verified_near_rotations():
    rotation = _rz(0.7, dtype=np.float64)
    perturbed = rotation.copy()
    perturbed[0, 1] += 2e-4
    repaired = project_to_so3(perturbed)
    np.testing.assert_allclose(repaired.T @ repaired, np.eye(3), atol=1e-12)
    assert np.linalg.det(repaired) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match=r"near SO\(3\)"):
        project_to_so3(np.diag((2.0, 1.0, 1.0)))


def test_geodesic_error_uses_relative_rotation_and_principal_angle():
    reference = _rz(0.4, dtype=np.float64)
    estimate = _rz(0.9, dtype=np.float64)
    assert so3_geodesic_error(reference, estimate) == pytest.approx(0.5, abs=1e-12)
    assert so3_geodesic_error(np.eye(3), _rz(np.pi, dtype=np.float64)) == pytest.approx(np.pi, abs=1e-12)
    assert so3_geodesic_error(np.eye(3), _rz(2 * np.pi, dtype=np.float64)) == pytest.approx(0.0, abs=1e-12)


def test_so3_left_and_right_jacobians_match_incremental_finite_differences():
    omega = np.array((0.23, -0.31, 0.17), dtype=np.float64)
    R = so3_exp(omega)
    J_left = so3_left_jacobian(omega)
    J_right = so3_right_jacobian(omega)
    step = 1e-7
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        R_plus = so3_exp(omega + delta)
        left_increment = so3_log(R_plus @ R.T) / step
        right_increment = so3_log(R.T @ R_plus) / step
        np.testing.assert_allclose(left_increment, J_left[:, axis], rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(right_increment, J_right[:, axis], rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(so3_left_jacobian(np.zeros(3)), np.eye(3), atol=0.0)


def test_rotation_update_uses_one_explicit_left_or_right_convention():
    Q = _rz(0.4, dtype=np.float64)
    delta = np.array((0.2, -0.1, 0.05), dtype=np.float64)
    np.testing.assert_allclose(so3_update(Q, delta, side="left"), so3_exp(delta) @ Q)
    np.testing.assert_allclose(so3_update(Q, delta, side="right"), Q @ so3_exp(delta))


def test_torch_autograd_is_finite_at_zero_exp_log_and_regular_6d_input():
    torch = pytest.importorskip("torch")
    zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    exp_jacobian = torch.autograd.functional.jacobian(so3_exp, zero)
    expected_exp = np.stack([skew(np.eye(3)[axis]) for axis in range(3)], axis=-1)
    assert torch.isfinite(exp_jacobian).all()
    np.testing.assert_allclose(exp_jacobian.detach().numpy(), expected_exp, atol=1e-12)

    log_jacobian = torch.autograd.functional.jacobian(lambda value: so3_log(so3_exp(value)), zero)
    assert torch.isfinite(log_jacobian).all()
    np.testing.assert_allclose(log_jacobian.detach().numpy(), np.eye(3), atol=1e-10)

    near_pi = torch.as_tensor(_rz(np.pi, dtype=np.float32))
    torch_reconstructed = so3_exp(so3_log(near_pi))
    assert torch.allclose(torch_reconstructed, near_pi, atol=2e-5, rtol=0.0)

    regular = torch.tensor((1.0, 0.1, -0.2, 0.2, 1.0, 0.3), dtype=torch.float64, requires_grad=True)
    probe = torch.arange(9, dtype=torch.float64).reshape(3, 3)
    jacobian = torch.autograd.functional.jacobian(
        lambda value: (rotation_6d_to_matrix(value).rotation * probe).sum(), regular
    )
    assert torch.isfinite(jacobian).all()
    assert torch.linalg.vector_norm(jacobian) > 0


def test_pca_prior_scaling_happens_once():
    coefficients = np.array((2.0, -3.0), dtype=np.float32)
    stddev = np.array((2.0, 3.0), dtype=np.float32)
    np.testing.assert_allclose(pca_prior_coefficients(coefficients, stddev), (1.0, -1.0))
    np.testing.assert_array_equal(
        pca_prior_coefficients(coefficients, stddev, already_standardized=True), coefficients
    )


def test_asset_ordered_pose_corrective_vector_uses_column_vectorization():
    asset = create_synthetic_kinematics_fixture()
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    rotations[2] = _rz(np.pi / 2)
    rho = pose_corrective_vector(rotations, asset.parents)
    expected_nonroot = np.concatenate((
        (rotations[0] - np.eye(3, dtype=np.float32)).reshape(-1, order="F"),
        (rotations[2] - np.eye(3, dtype=np.float32)).reshape(-1, order="F"),
    ))
    np.testing.assert_allclose(rho, expected_nonroot)


def test_zero_pose_rest_identity_parent_order_and_recomputed_normals():
    asset = create_synthetic_kinematics_fixture()
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    result = articulate(asset, np.zeros(1, np.float32), np.zeros(1, np.float32), rotations)
    np.testing.assert_array_equal(result.vertices, asset.T_bar)
    assert result.global_transforms.shape == (3, 4, 4)
    assert result.skinning_transforms.shape == (3, 4, 4)
    np.testing.assert_allclose(result.global_transforms[:, :3, :3], np.broadcast_to(np.eye(3), (3, 3, 3)))
    np.testing.assert_allclose(result.skinning_transforms, np.broadcast_to(np.eye(4), (3, 4, 4)), atol=1e-7)
    assert result.vertex_normals.shape == asset.T_bar.shape
    np.testing.assert_allclose(np.linalg.norm(result.vertex_normals, axis=1), 1.0, atol=1e-6)
    assert np.all(np.isfinite(result.face_normals))


def test_asset_parent_order_drives_analytic_child_rotation_without_root_gauge_motion():
    asset = create_synthetic_kinematics_fixture()
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    rotations[2] = _rz(np.pi / 2)
    result = articulate(asset, np.zeros(1, np.float32), np.zeros(1, np.float32), rotations)
    # The fixture's root is joint 1, its child is 2, and child 0 is below 2.
    np.testing.assert_allclose(result.vertices[0], (0.0, 0.0, 0.0), atol=2e-6)
    np.testing.assert_allclose(result.vertices[5], (-0.1, 0.0, 0.0), atol=2e-6)
    np.testing.assert_allclose(result.vertices[3], asset.T_bar[3], atol=1e-7)
    np.testing.assert_allclose(result.global_transforms[1][:3, :3], np.eye(3), atol=1e-7)
    np.testing.assert_allclose(result.skinning_transforms[1], np.eye(4), atol=1e-7)
    posed_topology = analyze_topology(result.vertices, asset.triangles)
    np.testing.assert_allclose(result.face_normals, posed_topology.face_normals, atol=1e-7)
    np.testing.assert_allclose(result.vertex_normals, posed_topology.vertex_normals, atol=1e-7)


def test_local_rest_frame_conjugation_does_not_change_pose_corrective_coordinates():
    from dataclasses import replace

    asset = create_synthetic_kinematics_fixture()
    frames = asset.local_frames.copy()
    frames[2] = so3_exp(np.array((np.pi / 2, 0.0, 0.0), dtype=np.float32))
    pose_basis = asset.P.copy()
    pose_basis[0, 9 + 1] = 0.02
    asset = replace(asset, local_frames=frames, P=pose_basis)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    rotations[2] = _rz(np.pi / 2)
    result = articulate(asset, np.zeros(1, np.float32), np.zeros(1, np.float32), rotations)
    expected_parent_rotation = frames[2] @ rotations[2] @ frames[2].T
    np.testing.assert_allclose(result.global_transforms[2, :3, :3], expected_parent_rotation, atol=2e-6)
    assert result.pose_corrective[0, 0] == pytest.approx(0.02, abs=2e-6)


def test_parent_frame_joint_offset_is_applied_once():
    asset = create_synthetic_kinematics_fixture()
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    offsets = np.zeros((3, 3), dtype=np.float32)
    offsets[2] = (0.0, 0.05, 0.0)
    result = articulate(
        asset, np.zeros(1, np.float32), np.zeros(1, np.float32), rotations,
        joint_offsets=offsets,
    )
    np.testing.assert_allclose(result.vertices[1], (0.1, 0.05, 0.0), atol=1e-7)
    np.testing.assert_allclose(result.vertices[0], (0.1, 0.15, 0.0), atol=1e-7)


def test_root_rotation_is_rejected_while_global_pose_is_free():
    asset = create_synthetic_kinematics_fixture()
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    rotations[1] = _rz(0.1)
    with pytest.raises(ValueError, match="root rotation must be identity"):
        articulate(asset, np.zeros(1, np.float32), np.zeros(1, np.float32), rotations)


def test_shape_expression_and_pose_corrective_bases_use_declared_tensor_shapes():
    from dataclasses import replace

    asset = create_synthetic_kinematics_fixture()
    shape_basis = asset.S.copy()
    expression_basis = asset.E.copy()
    pose_basis = asset.P.copy()
    shape_basis[0, 0] = 0.01
    expression_basis[3 * 3 + 2, 0] = 0.02
    pose_basis[0, 9 + 1] = 0.01
    asset = replace(asset, S=shape_basis, E=expression_basis, P=pose_basis)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    rotations[2] = _rz(np.pi / 2)
    result = articulate(asset, np.ones(1, np.float32), np.ones(1, np.float32), rotations)
    # Shape and expression are xyz-row-major; the selected pose basis is vec(R_2-I), column-major.
    assert result.base_vertices[0, 0] == pytest.approx(0.11, abs=2e-6)
    assert result.base_vertices[3, 2] == pytest.approx(0.12, abs=2e-6)
    assert result.pose_corrective[0, 0] == pytest.approx(0.01, abs=2e-6)
    assert result.joints[1, 0] == pytest.approx(0.0, abs=2e-6)


def test_expression_joint_regression_is_explicit_not_implicit():
    from dataclasses import replace

    asset = create_synthetic_kinematics_fixture()
    expression_basis = np.zeros_like(asset.E)
    expression_basis[6, 0] = 0.03  # root regressor selects vertex 2 x
    asset = replace(asset, E=expression_basis)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy()
    default = articulate(asset, np.zeros(1, np.float32), np.ones(1, np.float32), rotations)
    expression_regressed = articulate(
        asset, np.zeros(1, np.float32), np.ones(1, np.float32), rotations,
        regress_expression_for_joints=True,
    )
    assert default.joints[1, 0] == pytest.approx(0.0, abs=1e-7)
    assert expression_regressed.joints[1, 0] == pytest.approx(0.03, abs=1e-7)


def test_unqualified_model_units_cannot_enter_metric_articulation():
    asset = create_synthetic_head_fixture(rings=3, segments=6)
    rotations = np.eye(3, dtype=np.float32)[None, :, :]
    with pytest.raises(ValueError, match="model_units='m'"):
        articulate(asset, np.zeros(1, np.float32), np.zeros(1, np.float32), rotations)


def test_synthetic_head_topology_has_consistent_winding_uv_seams_and_unit_normals():
    asset = create_synthetic_head_fixture(rings=4, segments=8)
    topology = analyze_topology(asset)
    assert topology.winding_consistent is True
    assert topology.boundary_edges.shape[0] == 0
    assert topology.component_count == 1
    assert asset.uv_faces.shape == asset.triangles.shape
    assert asset.uv.shape[0] != asset.T_bar.shape[0]
    assert np.min(np.einsum("ij,ij->i", topology.vertex_normals, asset.T_bar)) > 0.0
    np.testing.assert_allclose(np.linalg.norm(topology.vertex_normals, axis=1), 1.0, atol=1e-6)


def test_zero_area_and_inconsistent_winding_are_rejected():
    with pytest.raises(TopologyError, match="zero-area"):
        build_cotangent_laplacian(
            np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
            np.array(((0, 1, 2),), dtype=np.int32),
        )
    vertices = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)))
    same_direction = np.array(((0, 1, 2), (0, 3, 2)), dtype=np.int32)
    with pytest.raises(TopologyError, match="winding"):
        analyze_topology(vertices, same_direction)


def test_cotangent_laplacian_is_symmetric_row_sum_zero_and_keeps_negative_weights():
    vertices = np.array(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.2, 0.1, 0.0)))
    triangles = np.array(((0, 1, 2),), dtype=np.int32)
    system = build_cotangent_laplacian(vertices, triangles, negative_policy="retain")
    matrix = system.laplacian.toarray()
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    np.testing.assert_allclose(matrix.sum(axis=1), 0.0, atol=1e-12)
    assert np.any(system.edge_weights < 0.0)
    edge_index = np.flatnonzero(np.all(system.edge_vertices == (0, 1), axis=1))[0]
    assert system.edge_weights[edge_index] < 0.0


def test_harmonic_mask_clamps_negative_cotans_and_preserves_exact_pins():
    vertices = np.array(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.2, 0.1, 0.0)))
    triangles = np.array(((0, 1, 2),), dtype=np.int32)
    result = harmonic_mask(vertices, triangles, B0=np.array((0,)), B1=np.array((1,)))
    assert result.mask.dtype == np.float32
    assert result.mask[0] == 0.0 and result.mask[1] == 1.0
    assert np.all((result.mask >= 0.0) & (result.mask <= 1.0))
    assert result.relative_residual <= 1e-8
    assert result.used_uniform_fallback is False


def test_clamp_disconnect_triggers_positive_normalized_uniform_fallback():
    edges = np.array(((0, 1), (1, 2), (2, 3), (3, 4)), dtype=np.int32)
    cotans = np.array((1.0, -0.5, 1.0, -0.5), dtype=np.float64)
    result = solve_harmonic_mask(5, edges, cotans, B0=np.array((0,)), B1=np.array((4,)))
    assert result.used_uniform_fallback is True
    assert result.unanchored_components == 0
    assert result.mask[0] == 0.0 and result.mask[4] == 1.0
    assert np.all((result.mask >= 0.0) & (result.mask <= 1.0))
    assert result.relative_residual <= 1e-8


def test_unanchored_disconnected_free_component_stays_protected_zero():
    edges = np.array(((0, 1), (2, 3)), dtype=np.int32)
    cotans = np.ones(2, dtype=np.float64)
    result = solve_harmonic_mask(4, edges, cotans, B0=np.array((0,)), B1=np.array((1,)))
    np.testing.assert_array_equal(result.mask[2:], (0.0, 0.0))
    assert result.unanchored_components == 1


def test_barycentric_landmark_uses_geometry_face_indices_not_uv_indices():
    asset = create_synthetic_head_fixture(rings=3, segments=6)
    result = barycentric_landmarks(asset.T_bar, asset.triangles, asset.landmark_maps["synthetic_probe"])
    np.testing.assert_array_equal(result[0], asset.T_bar[asset.triangles[0, 0]])


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
