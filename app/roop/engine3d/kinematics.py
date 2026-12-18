"""SO(3) numerics and asset-order linear-blend-skinning articulation.

Vectors are columns. Joint rotations are active, local rotations expressed in
validated joint-rest frames; ``local_frames`` map those frames into parent
coordinates. The root rotation is fixed to identity so global pose has one gauge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .contracts import ModelAsset
from .topology import face_geometry, vertex_normals


@dataclass(frozen=True, slots=True)
class Rotation6DResult:
    rotation: Any
    valid: Any
    repaired: Any


@dataclass(frozen=True, slots=True)
class ArticulationResult:
    vertices: NDArray
    base_vertices: NDArray
    pose_corrective: NDArray
    joints: NDArray
    global_transforms: NDArray
    skinning_transforms: NDArray
    face_normals: NDArray
    vertex_normals: NDArray


def _torch_for(value: Any) -> Any | None:
    if type(value).__module__.split(".", 1)[0] != "torch":
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.is_tensor(value) else None


def _all_finite(value: Any, torch: Any | None) -> bool:
    if torch is None:
        return bool(np.isfinite(value).all())
    return bool(torch.isfinite(value).all().item())


def _skew_numpy(vector: NDArray) -> NDArray:
    x, y, z = np.moveaxis(vector, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(vector.shape[:-1] + (3, 3))


def skew(vector: Any) -> Any:
    """Return ``[w]_x`` for column-vector cross products, including batches."""
    torch = _torch_for(vector)
    if torch is None:
        value = np.asarray(vector)
        if value.shape[-1:] != (3,):
            raise ValueError("vector must have trailing dimension 3")
        if not np.isfinite(value).all():
            raise ValueError("vector must be finite")
        return _skew_numpy(value)
    if vector.shape[-1] != 3:
        raise ValueError("vector must have trailing dimension 3")
    if not _all_finite(vector, torch):
        raise ValueError("vector must be finite")
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(vector.shape[:-1] + (3, 3))


def _so3_exp_numpy(vector: NDArray) -> NDArray:
    if vector.shape[-1:] != (3,) or not np.isfinite(vector).all():
        raise ValueError("rotation vector must be finite with trailing dimension 3")
    dtype = np.result_type(vector.dtype, np.float32)
    w = vector.astype(dtype, copy=False)
    q = np.sum(w * w, axis=-1)
    if not np.isfinite(q).all():
        raise ValueError("rotation vector norm overflowed")
    small = q < 1e-6
    q_safe = np.where(small, 1.0, q)
    theta_safe = np.sqrt(q_safe)
    A_exact = np.sin(theta_safe) / theta_safe
    half = 0.5 * theta_safe
    B_exact = 0.5 * (np.sin(half) / half) ** 2
    A_small = 1.0 - q / 6.0 + q * q / 120.0
    B_small = 0.5 - q / 24.0 + q * q / 720.0
    A = np.where(small, A_small, A_exact)
    B = np.where(small, B_small, B_exact)
    W = _skew_numpy(w)
    identity = np.broadcast_to(np.eye(3, dtype=dtype), W.shape)
    return identity + A[..., None, None] * W + B[..., None, None] * (W @ W)


def _so3_exp_torch(vector: Any, torch: Any) -> Any:
    if vector.shape[-1] != 3 or not _all_finite(vector, torch):
        raise ValueError("rotation vector must be finite with trailing dimension 3")
    q = torch.sum(vector * vector, dim=-1)
    if not _all_finite(q, torch):
        raise ValueError("rotation vector norm overflowed")
    small = q < 1e-6
    q_safe = torch.where(small, torch.ones_like(q), q)
    theta_safe = torch.sqrt(q_safe)
    A_exact = torch.sin(theta_safe) / theta_safe
    half = 0.5 * theta_safe
    B_exact = 0.5 * (torch.sin(half) / half) ** 2
    A_small = 1.0 - q / 6.0 + q * q / 120.0
    B_small = 0.5 - q / 24.0 + q * q / 720.0
    A = torch.where(small, A_small, A_exact)
    B = torch.where(small, B_small, B_exact)
    W = skew(vector)
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device).expand(W.shape)
    return identity + A[..., None, None] * W + B[..., None, None] * (W @ W)


def so3_exp(vector: Any) -> Any:
    """SO(3) exponential using stable Rodrigues coefficients and safe zero branches."""
    torch = _torch_for(vector)
    if torch is not None:
        return _so3_exp_torch(vector, torch)
    return _so3_exp_numpy(np.asarray(vector))


def _validate_rotation_numpy(rotation: NDArray, *, name: str = "rotation") -> NDArray:
    value = np.asarray(rotation)
    if value.shape[-2:] != (3, 3) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with trailing shape [3,3]")
    tolerance = 2e-4 if value.dtype.itemsize <= 4 else 1e-8
    identity = np.eye(3, dtype=np.float64)
    orthogonality = np.swapaxes(value, -1, -2).astype(np.float64) @ value.astype(np.float64)
    if not np.allclose(orthogonality, identity, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must be in SO(3)")
    determinant = np.linalg.det(value.astype(np.float64))
    if not np.allclose(determinant, 1.0, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must be in SO(3)")
    return value


def _validate_rotation_torch(rotation: Any, torch: Any, *, name: str = "rotation") -> Any:
    if rotation.shape[-2:] != (3, 3) or not _all_finite(rotation, torch):
        raise ValueError(f"{name} must be finite with trailing shape [3,3]")
    tolerance = 2e-4 if rotation.element_size() <= 4 else 1e-8
    identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
    orthogonality = rotation.transpose(-1, -2) @ rotation
    determinant = torch.linalg.det(rotation)
    if not torch.allclose(orthogonality, identity.expand(orthogonality.shape), atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must be in SO(3)")
    if not torch.allclose(determinant, torch.ones_like(determinant), atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must be in SO(3)")
    return rotation


def _vee_numpy(matrix: NDArray) -> NDArray:
    return np.stack((matrix[..., 2, 1], matrix[..., 0, 2], matrix[..., 1, 0]), axis=-1)


def _so3_log_numpy(rotation: NDArray) -> NDArray:
    R = _validate_rotation_numpy(rotation)
    dtype = np.result_type(R.dtype, np.float32)
    value = R.astype(dtype, copy=False)
    anti = value - np.swapaxes(value, -1, -2)
    k = 0.5 * _vee_numpy(anti)
    s2 = np.sum(k * k, axis=-1)
    c = np.clip((np.trace(value, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    s = np.sqrt(np.where(s2 > 0.0, s2, 1.0))
    s = np.where(s2 > 0.0, s, 0.0)
    theta = np.arctan2(s, c)
    small = (c > 0.0) & (s2 < 1e-6)
    near_pi = (c < 0.0) & ((np.pi - theta) < 1e-3)
    small_multiplier = 1.0 + s2 / 6.0 + 3.0 * s2 * s2 / 40.0
    general_multiplier = theta / np.where(s > 0.0, s, 1.0)
    output = np.where(small[..., None], small_multiplier[..., None] * k,
                      general_multiplier[..., None] * k)
    if np.any(near_pi):
        flat_R = value.reshape((-1, 3, 3))
        flat_k = k.reshape((-1, 3))
        flat_theta = theta.reshape(-1)
        flat_near = near_pi.reshape(-1)
        flat_out = output.reshape((-1, 3))
        for index in np.flatnonzero(flat_near):
            current = flat_R[index].astype(np.float64, copy=False)
            current_c = float(np.clip((np.trace(current) - 1.0) * 0.5, -1.0, 1.0))
            denominator = 1.0 - current_c
            H = ((current + current.T) * 0.5 - current_c * np.eye(3)) / denominator
            column = H[:, int(np.argmax(np.diag(H)))]
            norm = float(np.linalg.norm(column))
            if not np.isfinite(norm) or norm <= 1e-12:
                eigenvalues, eigenvectors = np.linalg.eigh(current)
                axis = eigenvectors[:, int(np.argmax(eigenvalues))]
            else:
                axis = column / norm
            informative = float(np.linalg.norm(flat_k[index])) > 1e-12
            if informative:
                if float(np.dot(axis, flat_k[index])) < 0.0:
                    axis = -axis
            else:
                largest = int(np.argmax(np.abs(axis)))
                if axis[largest] < 0.0:
                    axis = -axis
            candidate = flat_theta[index] * axis
            reconstructed = _so3_exp_numpy(candidate)
            if not np.allclose(reconstructed, current, atol=3e-5 if dtype.itemsize <= 4 else 1e-9, rtol=0.0):
                eigenvalues, eigenvectors = np.linalg.eigh(current)
                axis = eigenvectors[:, int(np.argmax(eigenvalues))]
                if informative and np.dot(axis, flat_k[index]) < 0.0:
                    axis = -axis
                elif not informative and axis[int(np.argmax(np.abs(axis)))] < 0.0:
                    axis = -axis
                candidate = flat_theta[index] * axis
                if not np.allclose(_so3_exp_numpy(candidate), current,
                                   atol=3e-5 if dtype.itemsize <= 4 else 1e-9, rtol=0.0):
                    raise ValueError("near-pi axis reconstruction failed exp(log(R)) verification")
            flat_out[index] = candidate.astype(dtype, copy=False)
        output = flat_out.reshape(output.shape)
    return output.astype(dtype, copy=False)


def _so3_log_torch(rotation: Any, torch: Any) -> Any:
    R = _validate_rotation_torch(rotation, torch)
    anti = R - R.transpose(-1, -2)
    k = 0.5 * torch.stack((anti[..., 2, 1], anti[..., 0, 2], anti[..., 1, 0]), dim=-1)
    s2 = torch.sum(k * k, dim=-1)
    c = torch.clamp((torch.diagonal(R, dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5, -1.0, 1.0)
    s_candidate = torch.sqrt(torch.where(s2 > 0.0, s2, torch.ones_like(s2)))
    s = torch.where(s2 > 0.0, s_candidate, torch.zeros_like(s_candidate))
    theta = torch.atan2(s, c)
    small = (c > 0.0) & (s2 < 1e-6)
    near_pi = (c < 0.0) & ((np.pi - theta) < 1e-3)
    small_multiplier = 1.0 + s2 / 6.0 + 3.0 * s2 * s2 / 40.0
    general_multiplier = theta / torch.where(s > 0.0, s, torch.ones_like(s))
    general = general_multiplier[..., None] * k
    output = torch.where(small[..., None], small_multiplier[..., None] * k, general)
    if bool(near_pi.any().item()):
        identity = torch.eye(3, dtype=R.dtype, device=R.device)
        safe_denominator = torch.where(near_pi, 1.0 - c, torch.ones_like(c))
        H = ((R + R.transpose(-1, -2)) * 0.5 - c[..., None, None] * identity) / safe_denominator[..., None, None]
        indices = torch.argmax(torch.diagonal(H, dim1=-2, dim2=-1), dim=-1)
        gather_indices = indices[..., None, None].expand(H.shape[:-1] + (1,))
        axis_raw = torch.gather(H, -1, gather_indices).squeeze(-1)
        axis_norm = torch.linalg.vector_norm(axis_raw, dim=-1)
        ill_conditioned = near_pi & ((~torch.isfinite(axis_norm)) | (axis_norm <= 1e-12))
        axis = axis_raw / torch.where(near_pi & ~ill_conditioned, axis_norm, torch.ones_like(axis_norm))[..., None]
        informative = torch.linalg.vector_norm(k, dim=-1) > 1e-12
        sign_dot = torch.sum(axis * k, dim=-1)
        largest = torch.argmax(torch.abs(axis), dim=-1)
        largest_value = torch.gather(axis, -1, largest[..., None]).squeeze(-1)
        flip = torch.where(informative, sign_dot < 0.0, largest_value < 0.0)
        axis = torch.where(flip[..., None], -axis, axis)
        near_output = theta[..., None] * axis
        near_output = torch.where(near_pi[..., None] & ~ill_conditioned[..., None], near_output, torch.zeros_like(near_output))
        output = torch.where(near_pi[..., None], near_output, output)
        if bool(ill_conditioned.any().item()):
            flat_R = R.detach().reshape((-1, 3, 3))
            flat_k = k.reshape((-1, 3))
            flat_theta = theta.reshape(-1)
            indices = torch.nonzero(ill_conditioned.reshape(-1), as_tuple=False).reshape(-1)
            _, eigenvectors = torch.linalg.eigh(flat_R[indices])
            axis_fallback = eigenvectors[..., :, -1]
            informative_fallback = torch.linalg.vector_norm(flat_k[indices], dim=-1) > 1e-12
            dot_fallback = torch.sum(axis_fallback * flat_k[indices], dim=-1)
            largest_fallback = torch.argmax(torch.abs(axis_fallback), dim=-1)
            largest_value_fallback = torch.gather(axis_fallback, -1, largest_fallback[..., None]).squeeze(-1)
            flip_fallback = torch.where(informative_fallback, dot_fallback < 0.0, largest_value_fallback < 0.0)
            axis_fallback = torch.where(flip_fallback[..., None], -axis_fallback, axis_fallback)
            candidate = flat_theta[indices, None] * axis_fallback
            reconstructed = _so3_exp_torch(candidate, torch)
            tolerance = 3e-5 if R.element_size() <= 4 else 1e-9
            if not torch.allclose(reconstructed, flat_R[indices], atol=tolerance, rtol=0.0):
                raise ValueError("near-pi eigenaxis fallback failed exp(log(R)) verification")
            flat_output = output.reshape((-1, 3))
            flat_output[indices] = candidate
            output = flat_output.reshape(output.shape)
        near_indices = torch.nonzero(near_pi.reshape(-1), as_tuple=False).reshape(-1)
        flat_output = output.reshape((-1, 3))
        flat_R = R.detach().reshape((-1, 3, 3))
        tolerance = 3e-5 if R.element_size() <= 4 else 1e-9
        if not torch.allclose(_so3_exp_torch(flat_output[near_indices], torch), flat_R[near_indices],
                              atol=tolerance, rtol=0.0):
            raise ValueError("near-pi axis reconstruction failed exp(log(R)) verification")
    return output


def so3_log(rotation: Any) -> Any:
    """Principal SO(3) logarithm in [0,pi], with explicit near-pi axis handling."""
    torch = _torch_for(rotation)
    if torch is not None:
        return _so3_log_torch(rotation, torch)
    return _so3_log_numpy(np.asarray(rotation))


def rotation_6d_to_matrix(
    representation: Any,
    *,
    previous_rotation: Any | None = None,
    repair_degenerate: bool = False,
    eps_abs: float = 1e-8,
    eps_rel: float = 1e-6,
) -> Rotation6DResult:
    """Convert concatenated first two columns to SO(3), reporting invalid inputs.

    Degenerate observations return the previous validated rotation or identity.
    Optional least-aligned-axis repair remains marked invalid and is intended
    only to preserve a usable frame while the caller reports lost observation.
    """
    if not np.isfinite(eps_abs) or not np.isfinite(eps_rel) or eps_abs <= 0.0 or eps_rel < 0.0:
        raise ValueError("eps_abs must be positive and eps_rel non-negative")
    torch = _torch_for(representation)
    if torch is None:
        raw = np.asarray(representation)
        if raw.shape[-1:] != (6,):
            raise ValueError("rotation representation must have trailing dimension 6")
        dtype = np.result_type(raw.dtype, np.float32)
        value = raw.astype(dtype, copy=False)
        finite = np.isfinite(value).all(axis=-1)
        a1, a2 = value[..., :3], value[..., 3:]
        scale1 = np.max(np.abs(a1), axis=-1)
        safe_scale1 = np.where(scale1 > 0.0, scale1, 1.0)
        norm1 = scale1 * np.sqrt(np.sum((a1 / safe_scale1[..., None]) ** 2, axis=-1))
        valid1 = finite & (norm1 > eps_abs)
        safe_norm1 = np.where(valid1, norm1, 1.0)
        b1 = a1 / safe_norm1[..., None]
        projection = np.sum(b1 * a2, axis=-1)
        u2 = a2 - projection[..., None] * b1
        scale2 = np.max(np.abs(a2), axis=-1)
        safe_scale2 = np.where(scale2 > 0.0, scale2, 1.0)
        scale_u2 = np.max(np.abs(u2), axis=-1)
        safe_scale_u2 = np.where(scale_u2 > 0.0, scale_u2, 1.0)
        norm2 = scale_u2 * np.sqrt(np.sum((u2 / safe_scale_u2[..., None]) ** 2, axis=-1))
        norm_a2 = scale2 * np.sqrt(np.sum((a2 / safe_scale2[..., None]) ** 2, axis=-1))
        threshold = np.maximum(eps_abs, eps_rel * norm_a2)
        valid = valid1 & np.isfinite(norm2) & (norm2 > threshold)
        safe_norm2 = np.where(valid, norm2, 1.0)
        b2 = u2 / safe_norm2[..., None]
        repaired = np.zeros(value.shape[:-1], dtype=bool)
        if repair_degenerate:
            repairable = valid1 & finite & ~valid
            least_aligned = np.argmin(np.abs(b1), axis=-1)
            canonical = np.eye(3, dtype=dtype)[least_aligned]
            repaired_u2 = canonical - np.sum(canonical * b1, axis=-1, keepdims=True) * b1
            repaired_norm = np.linalg.norm(repaired_u2, axis=-1)
            repaired_b2 = repaired_u2 / np.where(repaired_norm > 0.0, repaired_norm, 1.0)[..., None]
            b2 = np.where(repairable[..., None], repaired_b2, b2)
            repaired = repairable
        b3 = np.cross(b1, b2)
        built = np.stack((b1, b2, b3), axis=-1)
        if previous_rotation is None:
            fallback = np.broadcast_to(np.eye(3, dtype=dtype), built.shape)
        else:
            fallback_raw = _validate_rotation_numpy(np.asarray(previous_rotation), name="previous_rotation")
            fallback = np.broadcast_to(fallback_raw, built.shape).astype(dtype, copy=False)
        result = np.where(valid[..., None, None] | repaired[..., None, None], built, fallback)
        # A repaired value preserves frame shape only; it is never a valid observation.
        return Rotation6DResult(result, valid, repaired)

    raw = representation
    if raw.shape[-1] != 6:
        raise ValueError("rotation representation must have trailing dimension 6")
    if raw.dtype not in (torch.float32, torch.float64):
        raise TypeError("rotation representation must use FP32 or FP64")
    finite = torch.isfinite(raw).all(dim=-1)
    a1, a2 = raw[..., :3], raw[..., 3:]
    scale1 = torch.amax(torch.abs(a1), dim=-1)
    safe_scale1 = torch.where(scale1 > 0.0, scale1, torch.ones_like(scale1))
    norm1 = scale1 * torch.sqrt(torch.sum((a1 / safe_scale1[..., None]) ** 2, dim=-1))
    valid1 = finite & (norm1 > eps_abs)
    safe_norm1 = torch.where(valid1, norm1, torch.ones_like(norm1))
    b1 = a1 / safe_norm1[..., None]
    projection = torch.sum(b1 * a2, dim=-1)
    u2 = a2 - projection[..., None] * b1
    scale2 = torch.amax(torch.abs(a2), dim=-1)
    safe_scale2 = torch.where(scale2 > 0.0, scale2, torch.ones_like(scale2))
    scale_u2 = torch.amax(torch.abs(u2), dim=-1)
    safe_scale_u2 = torch.where(scale_u2 > 0.0, scale_u2, torch.ones_like(scale_u2))
    norm2 = scale_u2 * torch.sqrt(torch.sum((u2 / safe_scale_u2[..., None]) ** 2, dim=-1))
    norm_a2 = scale2 * torch.sqrt(torch.sum((a2 / safe_scale2[..., None]) ** 2, dim=-1))
    threshold = torch.maximum(torch.full_like(norm_a2, eps_abs), eps_rel * norm_a2)
    valid = valid1 & torch.isfinite(norm2) & (norm2 > threshold)
    safe_norm2 = torch.where(valid, norm2, torch.ones_like(norm2))
    b2 = u2 / safe_norm2[..., None]
    repaired = torch.zeros_like(valid)
    if repair_degenerate:
        repairable = valid1 & finite & ~valid
        least_aligned = torch.argmin(torch.abs(b1), dim=-1)
        canonical = torch.nn.functional.one_hot(least_aligned, num_classes=3).to(dtype=raw.dtype)
        repaired_u2 = canonical - torch.sum(canonical * b1, dim=-1, keepdim=True) * b1
        repaired_norm = torch.linalg.vector_norm(repaired_u2, dim=-1)
        repaired_b2 = repaired_u2 / torch.where(repaired_norm > 0.0, repaired_norm, torch.ones_like(repaired_norm))[..., None]
        b2 = torch.where(repairable[..., None], repaired_b2, b2)
        repaired = repairable
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    built = torch.stack((b1, b2, b3), dim=-1)
    if previous_rotation is None:
        fallback = torch.eye(3, dtype=raw.dtype, device=raw.device).expand(built.shape)
    else:
        fallback_raw = _validate_rotation_torch(previous_rotation, torch, name="previous_rotation")
        fallback = torch.broadcast_to(fallback_raw, built.shape)
    result = torch.where((valid | repaired)[..., None, None], built, fallback)
    return Rotation6DResult(result, valid, repaired)


def matrix_to_rotation_6d(rotation: Any) -> Any:
    """Concatenate matrix columns zero and one; never row-reshape the matrix."""
    torch = _torch_for(rotation)
    if torch is None:
        value = _validate_rotation_numpy(np.asarray(rotation))
        return np.concatenate((value[..., :, 0], value[..., :, 1]), axis=-1)
    value = _validate_rotation_torch(rotation, torch)
    return torch.cat((value[..., :, 0], value[..., :, 1]), dim=-1)


def project_to_so3(matrix: object, *, max_distance: float = 1e-2) -> NDArray:
    """SVD-project a verified near-rotation; reject arbitrary matrices/reflections."""
    value = np.asarray(matrix)
    if value.shape[-2:] != (3, 3) or not np.isfinite(value).all():
        raise ValueError("matrix must be finite with trailing shape [3,3]")
    if not np.isfinite(max_distance) or max_distance <= 0.0:
        raise ValueError("max_distance must be finite and positive")
    matrices = value.astype(np.float64, copy=False)
    orthogonality = np.swapaxes(matrices, -1, -2) @ matrices
    error = np.linalg.norm(orthogonality - np.eye(3), axis=(-2, -1))
    determinant = np.linalg.det(matrices)
    if np.any(error > max_distance) or np.any(determinant <= 0.0) or np.any(np.abs(determinant - 1.0) > max_distance):
        raise ValueError("matrix is not a verified near SO(3) rotation")
    U, _, VT = np.linalg.svd(matrices)
    sign = np.linalg.det(U @ VT)
    diagonal = np.broadcast_to(np.eye(3), value.shape).copy()
    diagonal[..., 2, 2] = sign
    projected = U @ diagonal @ VT
    return projected.astype(value.dtype if value.dtype.kind == "f" else np.float64, copy=False)


def so3_geodesic_error(reference: Any, estimate: Any) -> Any:
    """Principal relative-rotation angle in radians, using atan2 rather than acos."""
    torch = _torch_for(reference)
    if torch is None:
        ref = _validate_rotation_numpy(np.asarray(reference), name="reference")
        est = _validate_rotation_numpy(np.asarray(estimate), name="estimate")
        relative = np.swapaxes(ref, -1, -2) @ est
        k = 0.5 * _vee_numpy(relative - np.swapaxes(relative, -1, -2))
        s = np.linalg.norm(k, axis=-1)
        c = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
        angle = np.arctan2(s, c)
        return float(angle) if np.ndim(angle) == 0 else angle
    ref = _validate_rotation_torch(reference, torch, name="reference")
    est = _validate_rotation_torch(estimate, torch, name="estimate")
    relative = ref.transpose(-1, -2) @ est
    anti = relative - relative.transpose(-1, -2)
    k = 0.5 * torch.stack((anti[..., 2, 1], anti[..., 0, 2], anti[..., 1, 0]), dim=-1)
    s = torch.linalg.vector_norm(k, dim=-1)
    c = torch.clamp((torch.diagonal(relative, dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5, -1.0, 1.0)
    return torch.atan2(s, c)


def _jacobian_left_numpy(vector: NDArray) -> NDArray:
    if vector.shape[-1:] != (3,) or not np.isfinite(vector).all():
        raise ValueError("rotation vector must be finite with trailing dimension 3")
    dtype = np.result_type(vector.dtype, np.float32)
    w = vector.astype(dtype, copy=False)
    q = np.sum(w * w, axis=-1)
    small = q < 1e-6
    q_safe = np.where(small, 1.0, q)
    theta = np.sqrt(q_safe)
    B_exact = 0.5 * (np.sin(theta * 0.5) / (theta * 0.5)) ** 2
    C_exact = (theta - np.sin(theta)) / (theta ** 3)
    B = np.where(small, 0.5 - q / 24.0 + q * q / 720.0, B_exact)
    C = np.where(small, 1.0 / 6.0 - q / 120.0 + q * q / 5040.0, C_exact)
    W = _skew_numpy(w)
    identity = np.broadcast_to(np.eye(3, dtype=dtype), W.shape)
    return identity + B[..., None, None] * W + C[..., None, None] * (W @ W)


def _jacobian_left_torch(vector: Any, torch: Any) -> Any:
    if vector.shape[-1] != 3 or not _all_finite(vector, torch):
        raise ValueError("rotation vector must be finite with trailing dimension 3")
    q = torch.sum(vector * vector, dim=-1)
    small = q < 1e-6
    q_safe = torch.where(small, torch.ones_like(q), q)
    theta = torch.sqrt(q_safe)
    half = theta * 0.5
    B_exact = 0.5 * (torch.sin(half) / half) ** 2
    C_exact = (theta - torch.sin(theta)) / (theta ** 3)
    B = torch.where(small, 0.5 - q / 24.0 + q * q / 720.0, B_exact)
    C = torch.where(small, 1.0 / 6.0 - q / 120.0 + q * q / 5040.0, C_exact)
    W = skew(vector)
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device).expand(W.shape)
    return identity + B[..., None, None] * W + C[..., None, None] * (W @ W)


def so3_left_jacobian(vector: Any) -> Any:
    """Left-trivialized exponential Jacobian for ``exp(w + dw) exp(-w)``."""
    torch = _torch_for(vector)
    if torch is not None:
        return _jacobian_left_torch(vector, torch)
    return _jacobian_left_numpy(np.asarray(vector))


def so3_right_jacobian(vector: Any) -> Any:
    """Right-trivialized Jacobian; exactly ``J_l(-w)`` by convention."""
    return so3_left_jacobian(-vector)


def so3_update(rotation: Any, delta: Any, *, side: str = "left") -> Any:
    """Apply a Lie increment consistently on the selected side."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    torch = _torch_for(rotation)
    if torch is None:
        Q = _validate_rotation_numpy(np.asarray(rotation))
        increment = so3_exp(delta)
        return increment @ Q if side == "left" else Q @ increment
    Q = _validate_rotation_torch(rotation, torch)
    increment = so3_exp(delta)
    return increment @ Q if side == "left" else Q @ increment


def pca_prior_coefficients(coefficients: object, stddev: object, *, already_standardized: bool = False) -> NDArray:
    """Return PCA prior coordinates, dividing raw coefficients by stddev once."""
    values = np.asarray(coefficients)
    scale = np.asarray(stddev)
    if values.shape != scale.shape or values.ndim != 1:
        raise ValueError("coefficients and stddev must be matching vectors")
    if not np.isfinite(values).all() or not np.isfinite(scale).all() or np.any(scale <= 0.0):
        raise ValueError("PCA coefficients must be finite and stddev positive")
    return values.copy() if already_standardized else values / scale


def _joint_order(parents: NDArray) -> tuple[int, list[int]]:
    if parents.ndim != 1 or parents.size == 0:
        raise ValueError("parents must be a non-empty vector")
    roots = np.flatnonzero(parents == -1)
    if roots.size != 1:
        raise ValueError("joint hierarchy must have exactly one root")
    root = int(roots[0])
    count = parents.size
    for joint, parent in enumerate(parents):
        if joint == root:
            continue
        if parent < 0 or parent >= count or parent == joint:
            raise ValueError("joint hierarchy contains an invalid parent")
    order: list[int] = []
    visited = np.zeros(count, dtype=bool)
    stack = [root]
    while stack:
        current = stack.pop(0)
        if visited[current]:
            continue
        visited[current] = True
        order.append(current)
        stack.extend(int(child) for child in np.flatnonzero(parents == current) if not visited[child])
    if not visited.all():
        raise ValueError("joint hierarchy contains a cycle or disconnected parent chain")
    return root, order


def pose_corrective_vector(joint_rotations: object, parents: object) -> NDArray:
    """Flatten ``R_k-I`` column-major for non-root joints in asset array order."""
    rotations = np.asarray(joint_rotations)
    parent_array = np.asarray(parents)
    if parent_array.dtype.kind not in "iu" or parent_array.ndim != 1:
        raise ValueError("parents must be an integer [K] array")
    root, _ = _joint_order(parent_array.astype(np.int64, copy=False))
    if rotations.shape != (parent_array.size, 3, 3):
        raise ValueError("joint_rotations must have shape [K,3,3]")
    _validate_rotation_numpy(rotations, name="joint rotations")
    identity = np.eye(3, dtype=rotations.dtype)
    tolerance = 2e-4 if rotations.dtype.itemsize <= 4 else 1e-8
    if not np.allclose(rotations[root], identity, atol=tolerance, rtol=0.0):
        raise ValueError("root rotation must be identity")
    parts = [(rotations[joint] - identity).reshape(-1, order="F")
             for joint in range(parent_array.size) if joint != root]
    return np.concatenate(parts) if parts else np.empty(0, dtype=rotations.dtype)


def _validate_pca(name: str, coefficients: object, dimension: int) -> NDArray:
    values = np.asarray(coefficients)
    if values.shape != (dimension,) or values.dtype.kind != "f" or values.dtype.itemsize < 4:
        raise ValueError(f"{name} must be an FP32-or-better vector of shape [{dimension}]")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def articulate(
    asset: ModelAsset,
    beta: object,
    expression: object,
    joint_rotations: object,
    *,
    joint_offsets: object | None = None,
    regress_expression_for_joints: bool = False,
) -> ArticulationResult:
    """Build shaped/expression mesh, apply pose correctives, hierarchy, and LBS.

    ``asset.P`` is optional. Root rotation remains identity and external head
    pose (``Q`` and translation) is deliberately not part of this articulation.
    Optional child offsets are local translations in the parent's coordinate
    frame; the root offset is fixed to zero. Metric articulation requires an
    asset explicitly declared in metres.
    """
    if asset.model_units != "m":
        raise ValueError("metric articulation requires asset.model_units='m'")
    beta_values = _validate_pca("beta", beta, asset.S.shape[1])
    expression_values = _validate_pca("expression", expression, asset.E.shape[1])
    rotations = np.asarray(joint_rotations)
    joint_count = asset.parents.size
    if rotations.shape != (joint_count, 3, 3) or rotations.dtype.kind != "f" or rotations.dtype.itemsize < 4:
        raise ValueError(f"joint_rotations must be an FP32-or-better [{joint_count},3,3] array")
    _validate_rotation_numpy(rotations, name="joint rotations")
    root, order = _joint_order(np.asarray(asset.parents, dtype=np.int64))
    identity = np.eye(3, dtype=rotations.dtype)
    tolerance = 2e-4 if rotations.dtype.itemsize <= 4 else 1e-8
    if not np.allclose(rotations[root], identity, atol=tolerance, rtol=0.0):
        raise ValueError("root rotation must be identity; global pose belongs in Q")
    if joint_offsets is None:
        offsets = np.zeros((joint_count, 3), dtype=rotations.dtype)
    else:
        offsets = np.asarray(joint_offsets)
        if offsets.shape != (joint_count, 3) or offsets.dtype.kind != "f" or offsets.dtype.itemsize < 4:
            raise ValueError(f"joint_offsets must be an FP32-or-better [{joint_count},3] array")
        if not np.isfinite(offsets).all():
            raise ValueError("joint_offsets must be finite")
        if not np.allclose(offsets[root], 0.0, atol=tolerance, rtol=0.0):
            raise ValueError("root joint offset must be zero")

    dtype = np.result_type(asset.T_bar.dtype, beta_values.dtype, expression_values.dtype, rotations.dtype, np.float32)
    T_bar = np.asarray(asset.T_bar, dtype=dtype)
    shape_delta = np.asarray(asset.S, dtype=dtype) @ beta_values.astype(dtype, copy=False)
    expression_delta = np.asarray(asset.E, dtype=dtype) @ expression_values.astype(dtype, copy=False)
    base_vertices = T_bar + (shape_delta + expression_delta).reshape(T_bar.shape)
    if regress_expression_for_joints:
        joint_template = base_vertices
    else:
        joint_template = T_bar + shape_delta.reshape(T_bar.shape)
    joints = np.asarray(asset.J_reg, dtype=dtype) @ joint_template

    # Local-frame conjugation converts rest-frame rotations into parent-frame rotations.
    frames = np.asarray(asset.local_frames, dtype=dtype)
    local_rotations = rotations.astype(dtype, copy=False)
    parent_rotations = frames @ local_rotations @ np.swapaxes(frames, -1, -2)
    parent_rotations[root] = np.eye(3, dtype=dtype)
    rho = pose_corrective_vector(local_rotations, asset.parents).astype(dtype, copy=False)
    if asset.P is None:
        correction = np.zeros_like(base_vertices)
    else:
        expected_columns = 9 * (joint_count - 1)
        if asset.P.shape != (3 * T_bar.shape[0], expected_columns):
            raise ValueError("pose corrective basis must have shape [3N,9*(K-1)]")
        correction = (np.asarray(asset.P, dtype=dtype) @ rho).reshape(T_bar.shape)
    posed_template = base_vertices + correction

    transforms = np.tile(np.eye(4, dtype=dtype), (joint_count, 1, 1))
    for joint in order:
        if joint == root:
            transforms[joint, :3, :3] = parent_rotations[joint]
            transforms[joint, :3, 3] = joints[joint]
            continue
        parent = int(asset.parents[joint])
        local = np.eye(4, dtype=dtype)
        local[:3, :3] = parent_rotations[joint]
        local[:3, 3] = joints[joint] - joints[parent] + offsets[joint].astype(dtype, copy=False)
        transforms[joint] = transforms[parent] @ local
    skinning = transforms.copy()
    skinning[:, :3, 3] -= np.einsum("kij,kj->ki", transforms[:, :3, :3], joints)

    if np.all(parent_rotations == np.eye(3, dtype=dtype)) and np.all(offsets == 0.0):
        # Preserve exact rest identity rather than accumulating weight-sum round-off.
        vertices = posed_template.copy()
    else:
        weights = np.asarray(asset.weights, dtype=dtype)
        homogeneous = np.concatenate((posed_template, np.ones((posed_template.shape[0], 1), dtype=dtype)), axis=1)
        vertices = np.einsum("nk,kij,nj->ni", weights, skinning, homogeneous)[:, :3]
    face_areas, face_normals = face_geometry(vertices, asset.triangles)
    normals = vertex_normals(vertices, asset.triangles)
    if not np.isfinite(vertices).all() or not np.isfinite(face_areas).all():
        raise ValueError("articulation produced non-finite geometry")
    return ArticulationResult(
        vertices=vertices,
        base_vertices=base_vertices,
        pose_corrective=correction,
        joints=joints,
        global_transforms=transforms,
        skinning_transforms=skinning,
        face_normals=face_normals,
        vertex_normals=normals,
    )
