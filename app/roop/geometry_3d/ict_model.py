"""Validated access to the compact ICT head model."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


_VERTICES = 11248
_IDENTITIES = 100
_EXPRESSIONS = 53
_KEYS = {
    "v_mean", "faces", "uv_coords", "uv_faces", "id_deltas", "exp_deltas",
    "lm_68_idx", "expression_names", "source_sha256", "notice",
}


@dataclass
class IctModel:
    v_mean: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    uv_faces: np.ndarray
    id_deltas: np.ndarray
    exp_deltas: np.ndarray
    lm_68_idx: np.ndarray
    expression_names: np.ndarray
    sha256: str
    _lm_id: np.ndarray = field(init=False, repr=False)
    _lm_exp: np.ndarray = field(init=False, repr=False)
    _id_flat: np.ndarray = field(init=False, repr=False)
    _exp_flat: np.ndarray = field(init=False, repr=False)
    _lm_normals: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        idx = np.asarray(self.lm_68_idx, dtype=np.intp)
        self._lm_id = np.asarray(self.id_deltas[:, idx, :], dtype=np.float32).reshape(len(self.id_deltas), -1)
        self._lm_exp = np.asarray(self.exp_deltas[:, idx, :], dtype=np.float32).reshape(len(self.exp_deltas), -1)
        self._id_flat = np.asarray(self.id_deltas, dtype=np.float32).reshape(len(self.id_deltas), -1)
        self._exp_flat = np.asarray(self.exp_deltas, dtype=np.float32).reshape(len(self.exp_deltas), -1)
        triangles = self.v_mean[self.faces]
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        vertex_normals = np.zeros_like(self.v_mean, dtype=np.float32)
        np.add.at(vertex_normals, self.faces.reshape(-1), np.repeat(face_normals, 3, axis=0))
        lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
        vertex_normals /= np.maximum(lengths, 1e-8)
        self._lm_normals = vertex_normals[idx]
        if np.mean(self._lm_normals[:, 2]) < 0:
            self._lm_normals *= -1

    @classmethod
    def load(cls, path: str | Path) -> "IctModel":
        """Reject malformed archives before their indices reach geometry code."""
        path = Path(path)
        try:
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != _KEYS:
                    raise ValueError("archive keys mismatch")
                data = {key: archive[key] for key in _KEYS}
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"cannot read model archive: {exc}") from None

        def array(name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
            value = data[name]
            if value.dtype != dtype:
                raise ValueError(f"{name} has wrong dtype")
            if value.shape != shape:
                raise ValueError(f"{name} has wrong shape")
            return value

        mean = array("v_mean", np.dtype(np.float32), (_VERTICES, 3))
        faces = data["faces"]
        uv = data["uv_coords"]
        uv_faces = data["uv_faces"]
        ids = array("id_deltas", np.dtype(np.float16), (_IDENTITIES, _VERTICES, 3))
        expr = array("exp_deltas", np.dtype(np.float16), (_EXPRESSIONS, _VERTICES, 3))
        landmarks = array("lm_68_idx", np.dtype(np.int32), (68,))
        names = array("expression_names", data["expression_names"].dtype, (_EXPRESSIONS,))
        if faces.dtype != np.int32 or faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces):
            raise ValueError("faces has wrong shape or dtype")
        if uv.dtype != np.float32 or uv.ndim != 2 or uv.shape[1:] != (2,) or not len(uv):
            raise ValueError("uv_coords has wrong shape or dtype")
        if uv_faces.dtype != np.int32 or uv_faces.shape != faces.shape:
            raise ValueError("uv_faces has wrong shape or dtype")
        if names.dtype.kind not in "US" or any(not str(name) for name in names):
            raise ValueError("expression_names has wrong dtype or value")
        if any(data[key].shape != () or data[key].dtype.kind not in "US" for key in ("source_sha256", "notice")):
            raise ValueError("metadata has wrong shape or dtype")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", str(data["source_sha256"].item())):
            raise ValueError("source_sha256 has wrong value")
        if not str(data["notice"].item()):
            raise ValueError("notice is empty")
        if np.any(faces < 0) or np.any(faces >= _VERTICES):
            raise ValueError("faces index out of range")
        if np.any(uv_faces < 0) or np.any(uv_faces >= len(uv)):
            raise ValueError("uv_faces index out of range")
        if np.any(landmarks < 0) or np.any(landmarks >= _VERTICES):
            raise ValueError("landmark index out of range")
        if not all(np.isfinite(value).all() for value in (mean, uv, ids, expr)):
            raise ValueError("model contains non-finite values")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return cls(mean, faces, uv, uv_faces, ids, expr, landmarks, names, digest.hexdigest())

    def vertices(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """Build the shell with two small matrix products."""
        a = np.asarray(alpha, dtype=np.float32).reshape(1, -1)
        b = np.asarray(beta, dtype=np.float32).reshape(1, -1)
        if a.shape != (1, len(self.id_deltas)) or b.shape != (1, len(self.exp_deltas)):
            raise ValueError("identity or expression weight shape mismatch")
        return (self.v_mean + (a @ self._id_flat).reshape(self.v_mean.shape)
                + (b @ self._exp_flat).reshape(self.v_mean.shape)).astype(np.float32)

    def landmarks(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """Use only the indexed 68 rows so fitting stays cheap."""
        a = np.asarray(alpha, dtype=np.float32).reshape(1, -1)
        b = np.asarray(beta, dtype=np.float32).reshape(1, -1)
        base = self.v_mean[self.lm_68_idx]
        if a.shape != (1, len(self.id_deltas)) or b.shape != (1, len(self.exp_deltas)):
            raise ValueError("identity or expression weight shape mismatch")
        return (base + (a @ self._lm_id).reshape(68, 3) + (b @ self._lm_exp).reshape(68, 3)).astype(np.float32)
