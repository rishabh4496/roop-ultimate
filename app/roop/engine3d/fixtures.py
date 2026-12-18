"""Deterministic synthetic geometry for unit tests; never a production model."""

from __future__ import annotations

import hashlib

import numpy as np

from .contracts import AssetProvenance, BarycentricMap, ModelAsset


def create_synthetic_head_fixture(rings: int = 6, segments: int = 12) -> ModelAsset:
    """Create a small ellipsoid head mesh with a UV seam and a one-joint rig."""
    if rings < 2 or segments < 4:
        raise ValueError("fixture requires at least two rings and four segments")

    vertices: list[tuple[float, float, float]] = [(0.0, 1.0, 0.0)]
    for row in range(1, rings + 1):
        theta = np.pi * row / (rings + 1)
        for column in range(segments):
            phi = 2.0 * np.pi * column / segments
            vertices.append((
                0.72 * np.sin(theta) * np.sin(phi),
                1.0 * np.cos(theta),
                0.82 * np.sin(theta) * np.cos(phi),
            ))
    bottom = len(vertices)
    vertices.append((0.0, -1.0, 0.0))

    def ring_vertex(row: int, column: int) -> int:
        return 1 + row * segments + column % segments

    faces: list[tuple[int, int, int]] = []
    uv_faces: list[tuple[int, int, int]] = []
    uv: list[tuple[float, float]] = []
    uv_rows = rings + 2
    for row in range(uv_rows):
        for column in range(segments + 1):
            uv.append((column / segments, row / (uv_rows - 1)))

    def uv_index(row: int, column: int) -> int:
        return row * (segments + 1) + column

    for column in range(segments):
        next_column = column + 1
        faces.append((0, ring_vertex(0, column), ring_vertex(0, next_column)))
        uv_faces.append((uv_index(0, column), uv_index(1, column), uv_index(1, next_column)))
    for row in range(rings - 1):
        upper_uv_row, lower_uv_row = row + 1, row + 2
        for column in range(segments):
            next_column = column + 1
            a, b = ring_vertex(row, column), ring_vertex(row + 1, column)
            c, d = ring_vertex(row + 1, next_column), ring_vertex(row, next_column)
            ua, ub = uv_index(upper_uv_row, column), uv_index(lower_uv_row, column)
            uc, ud = uv_index(lower_uv_row, next_column), uv_index(upper_uv_row, next_column)
            faces.extend(((a, b, c), (a, c, d)))
            uv_faces.extend(((ua, ub, uc), (ua, uc, ud)))
    last_uv_row = rings
    for column in range(segments):
        next_column = column + 1
        faces.append((ring_vertex(rings - 1, column), bottom, ring_vertex(rings - 1, next_column)))
        uv_faces.append((uv_index(last_uv_row, column), uv_index(rings + 1, column),
                         uv_index(last_uv_row, next_column)))

    vertices_array = np.asarray(vertices, dtype=np.float32)
    triangles_array = np.asarray(faces, dtype=np.int32)
    uv_array = np.asarray(uv, dtype=np.float32)
    uv_faces_array = np.asarray(uv_faces, dtype=np.int32)
    digest = hashlib.sha256(vertices_array.tobytes() + triangles_array.tobytes()).hexdigest()
    landmark_maps = {
        "synthetic_probe": BarycentricMap(
            face_indices=np.zeros(1, dtype=np.int32),
            barycentric=np.array(((1.0, 0.0, 0.0),), dtype=np.float32),
        )
    }
    return ModelAsset(
        T_bar=vertices_array,
        triangles=triangles_array,
        uv=uv_array,
        uv_faces=uv_faces_array,
        S=np.zeros((3 * vertices_array.shape[0], 1), dtype=np.float32),
        E=np.zeros((3 * vertices_array.shape[0], 1), dtype=np.float32),
        shape_stddev=np.ones(1, dtype=np.float32),
        expression_stddev=np.ones(1, dtype=np.float32),
        J_reg=np.full((1, vertices_array.shape[0]), 1.0 / vertices_array.shape[0], dtype=np.float32),
        parents=np.array((-1,), dtype=np.int32),
        weights=np.ones((vertices_array.shape[0], 1), dtype=np.float32),
        local_frames=np.eye(3, dtype=np.float32).reshape((1, 3, 3)),
        provenance=AssetProvenance(
            source="generated:roop.engine3d.fixtures.create_synthetic_head_fixture",
            rights_status="synthetic test fixture; not a production asset",
            license_id=None,
            asset_hash=digest,
            synthetic=True,
        ),
        landmark_maps=landmark_maps,
        regions={"all_vertices": np.arange(vertices_array.shape[0], dtype=np.int32)},
        model_units="arbitrary synthetic units",
    )

def create_synthetic_kinematics_fixture() -> ModelAsset:
    """Create a six-vertex, three-joint metric fixture with non-indexed parents.

    This oracle tests asset-defined joint ordering and LBS; it is synthetic and
    is not a substitute for a qualified production head asset.
    """
    vertices = np.array(
        (
            (0.1, 0.1, 0.0),   # joint 0 descendant
            (0.1, 0.0, 0.0),   # joint 2 pivot
            (0.0, 0.0, 0.0),   # root joint 1
            (0.0, 0.0, 0.1),   # rigid root-weighted point
            (0.2, 0.0, 0.0),   # joint 2 descendant
            (0.1, 0.2, 0.0),   # joint 0 descendant
        ),
        dtype=np.float32,
    )
    triangles = np.array(((0, 1, 3), (1, 2, 3), (2, 4, 3), (0, 3, 5)), dtype=np.int32)
    uv = np.concatenate((vertices[:, :2], vertices[:1, :2]), axis=0).astype(np.float32)
    uv_faces = triangles.copy()
    uv_faces[3, 0] = vertices.shape[0]  # independent seam index, same position
    digest = hashlib.sha256(vertices.tobytes() + triangles.tobytes()).hexdigest()

    shape_basis = np.zeros((3 * vertices.shape[0], 1), dtype=np.float32)
    shape_basis[0, 0] = 0.01
    expression_basis = np.zeros_like(shape_basis)
    expression_basis[1, 0] = 0.02
    pose_basis = np.zeros((3 * vertices.shape[0], 9 * 2), dtype=np.float32)
    pose_basis[3 * 5, 3] = 0.005

    joint_regressor = np.zeros((3, vertices.shape[0]), dtype=np.float32)
    joint_regressor[0, 0] = 1.0
    joint_regressor[1, 2] = 1.0
    joint_regressor[2, 1] = 1.0
    weights = np.zeros((vertices.shape[0], 3), dtype=np.float32)
    weights[np.arange(vertices.shape[0]), np.array((0, 2, 1, 1, 2, 0))] = 1.0

    return ModelAsset(
        T_bar=vertices,
        triangles=triangles,
        uv=uv,
        uv_faces=uv_faces,
        S=shape_basis,
        E=expression_basis,
        shape_stddev=np.ones(1, dtype=np.float32),
        expression_stddev=np.ones(1, dtype=np.float32),
        J_reg=joint_regressor,
        parents=np.array((2, -1, 1), dtype=np.int32),
        weights=weights,
        local_frames=np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy(),
        provenance=AssetProvenance(
            source="generated:roop.engine3d.fixtures.create_synthetic_kinematics_fixture",
            rights_status="synthetic test fixture; not a production asset",
            license_id=None,
            asset_hash=digest,
            synthetic=True,
        ),
        landmark_maps={
            "seam_probe": BarycentricMap(
                face_indices=np.array((3,), dtype=np.int32),
                barycentric=np.array(((1.0, 0.0, 0.0),), dtype=np.float32),
            )
        },
        regions={"fixture_all": np.arange(vertices.shape[0], dtype=np.int32)},
        P=pose_basis,
        model_units="m",
    )
