from roop.degrade import swallowed as _swallowed
import numpy as np

from roop.faceset_v2 import (
    FORMAT_NAME,
    FORMAT_VERSION,
    get_pose_matched_embedding,
    stored_space_is_foreign,
    measure_lighting,
    parse_pose_matrix_key,
    pose_matrix_cell,
    select_reference_index as _select_reference_index,
)

class FaceSet:
    faces = []
    ref_images = []
    embedding_average = 'None'
    embeddings_backup = None

    def __init__(self):
        self.faces = []
        self.ref_images = []
        self.embeddings_backup = None
        # V2 is an additive metadata/index layer.  These fields are optional so
        # old in-memory FaceSets and old .fsz archives retain their exact shape.
        self.format_name = FORMAT_NAME
        self.format_version = 1
        self.faceset_metadata = None
        self.archive_format = None
        self.face_metadata = []
        self.dermal_patch = None
        self.identity_embedding = None
        self.normalized_embedding = None
        # Folder uploads keep a compact in-memory 512-D identity bank.  It is
        # intentionally separate from the V2 archive metadata: saving the set
        # through the existing library writer still produces the canonical .fsz.
        self.reference_embeddings = []
        self.reference_weights = []
        self.reference_paths = []
        self.reference_rejected = []
        self.faceset_valid = True
        self.faceset_migration = None
        self.mean_embedding = None
        self.face_poses = None
        self.pose_bins = {}

    def AverageEmbeddings(self):
        # V2 deliberately keeps each pose-specific face embedding intact.  The
        # global identity vector is stored separately in metadata and exposed as
        # `identity_embedding`; callers that need legacy behaviour still get the
        # original averaging path for V1 FaceSets.
        if self.format_version >= 2:
            return
        if len(self.faces) > 1 and self.embeddings_backup is None:
            first_face = self.faces[0]
            if hasattr(first_face, 'embedding'):
                self.embeddings_backup = first_face.embedding
                embeddings = [face.embedding for face in self.faces]
                first_face.embedding = np.mean(embeddings, axis=0)
            else:
                self.embeddings_backup = first_face['embedding']
                embeddings = [face['embedding'] for face in self.faces]
                first_face['embedding'] = np.mean(embeddings, axis=0)

    def attach_v2_metadata(self, metadata):
        """Attach validated V2 metadata without replacing detector Face objects."""
        self.faceset_metadata = metadata
        self.archive_format = metadata.get('_archive_format')
        self.format_name = metadata.get('schema', FORMAT_NAME)
        self.format_version = int(metadata.get('version', FORMAT_VERSION))
        self.face_metadata = list(metadata.get('sources') or [])
        # Stored vectors replace the source identity at swap time, so they must be in the
        # swap space; otherwise the vectors of the faces detected from the archive are used.
        self.identity_embedding = self.normalized_embedding = self.mean_embedding = None
        detected = self.default_embedding
        foreign = stored_space_is_foreign(metadata)
        if foreign:
            print('[FaceSet] stored vectors ignored: recorded under another recognition model')

        def usable(value):
            vector = None if foreign else self._unit_vector(value)
            if vector is not None and detected is not None and vector.size != detected.size:
                return None
            return vector

        self.face_poses = [
            (float((s.get('geometry') or {}).get('yaw', 0.0)),
             float((s.get('geometry') or {}).get('pitch', 0.0)))
            for s in self.face_metadata
        ]
        self.pose_bins = {}
        for key, cell in (metadata.get('pose_bins') or {}).items():
            if not isinstance(cell, dict):
                continue
            parsed = parse_pose_matrix_key(key)
            vec = usable(cell.get('embedding'))
            if parsed is not None and vec is not None:
                self.pose_bins[parsed] = vec
        self.dermal_patch = metadata.get('dermal_patch') or None
        identity = metadata.get('identity') or {}
        # `default_embedding` is the spec'd top-level name; the nested identity
        # block carries the same vector and remains the fallback for archives
        # written before that key existed.
        value = (metadata.get('default_embedding')
                 or identity.get('embedding')
                 or identity.get('normalized_embedding'))
        vector = usable(value)
        if vector is not None:
            self.identity_embedding = vector
            self.normalized_embedding = vector.copy()

        mean_val = metadata.get('mean_embedding')
        if mean_val is None:
            mean_val = identity.get('mean_embedding')
        if mean_val is None:
            mean_val = value
        if mean_val is not None:
            self.mean_embedding = usable(mean_val)
        for index, face in enumerate(self.faces):
            try:
                face['faceset_v2_index'] = index
            except Exception as _degrade_error:
                _swallowed("roop/FaceSet.py:104", _degrade_error, "fallback continued")
                try:
                    setattr(face, 'faceset_v2_index', index)
                except Exception as _degrade_error:
                    _swallowed("roop/FaceSet.py:107", _degrade_error, "fallback continued")
                    pass

    @staticmethod
    def _unit_vector(value):
        if value is None:
            return None
        try:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return None
        if arr.size == 0 or not np.isfinite(arr).all():
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8:
            return None
        return (arr / norm).astype(np.float32)

    @property
    def default_embedding(self):
        """The global normalized centroid, for both V2 and legacy FaceSets.

        V2 reads the stored centroid. V1 has none, so it is derived from the
        faces in memory -- and deliberately from `embeddings_backup` when
        `AverageEmbeddings` has already overwritten `faces[0].embedding` with
        the legacy mean, so this returns the same vector whether or not that
        in-place mutation has happened yet.
        """
        if self.identity_embedding is not None:
            return self.identity_embedding
        vectors = []
        for index, face in enumerate(self.faces or []):
            if index == 0 and self.embeddings_backup is not None:
                value = self.embeddings_backup
            elif isinstance(face, dict):
                value = face.get('embedding')
            else:
                value = getattr(face, 'embedding', None)
            vector = self._unit_vector(value)
            if vector is not None:
                vectors.append(vector)
        if not vectors or len({v.shape for v in vectors}) != 1:
            return None
        return self._unit_vector(np.mean(np.asarray(vectors), axis=0))

    @staticmethod
    def _nearest_pose_index(poses, pose, previous_index, n_faces, hysteresis_deg=15.0):
        """Return index of nearest valid `(yaw, pitch)` pose with hysteresis."""
        if not poses or pose is None or n_faces <= 0:
            return None
        try:
            ty, tp = float(pose[0]), float(pose[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (np.isfinite(ty) and np.isfinite(tp)):
            return None
        best_idx = None
        best_dist = float('inf')
        prev_dist = None
        limit = min(len(poses), int(n_faces))
        for i in range(limit):
            item = poses[i]
            if item is None:
                continue
            try:
                py, pp = item[0], item[1]
                if py is None or pp is None:
                    continue
                dy = float(py) - ty
                dp = float(pp) - tp
                dist = float(np.hypot(dy, dp))
            except (TypeError, ValueError, IndexError):
                continue
            if not np.isfinite(dist):
                continue
            if previous_index is not None and i == int(previous_index):
                prev_dist = dist
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if best_idx is None:
            return None
        if prev_dist is not None and (prev_dist - best_dist) < float(hysteresis_deg):
            return int(previous_index)
        return best_idx

    def ensure_face_poses(self):
        """Precompute face poses if missing on multi-face facesets."""
        if self.face_poses is not None or len(self.faces) < 2:
            return self.face_poses
        try:
            import math as _math
            from roop.face_3d_recon import estimate_pose, decompose_yaw_pitch
            poses = []
            for idx, face in enumerate(self.faces):
                yaw_d = pitch_d = None
                curr_face = face
                if not hasattr(curr_face, 'landmark_3d_68') or curr_face.landmark_3d_68 is None:
                    if idx < len(self.ref_images) and self.ref_images[idx] is not None:
                        from roop.face_util import get_first_face
                        redetected = get_first_face(self.ref_images[idx])
                        if redetected is not None:
                            curr_face = redetected
                            if hasattr(redetected, 'landmark_3d_68'):
                                face.landmark_3d_68 = redetected.landmark_3d_68
                                try:
                                    face['landmark_3d_68'] = redetected.landmark_3d_68
                                except Exception as _degrade_error:
                                    _swallowed("roop/FaceSet.py:ensure_face_poses_lm", _degrade_error, "fallback continued")
                            if hasattr(redetected, 'embedding'):
                                face.embedding = redetected.embedding
                                try:
                                    face['embedding'] = redetected.embedding
                                except Exception as _degrade_error:
                                    _swallowed("roop/FaceSet.py:ensure_face_poses_emb", _degrade_error, "fallback continued")
                if hasattr(curr_face, 'landmark_3d_68') and curr_face.landmark_3d_68 is not None:
                    try:
                        lm = curr_face.landmark_3d_68[:, :2].astype(np.float32)
                        rvec, _ = estimate_pose(lm, 512)
                        y, p = decompose_yaw_pitch(rvec)
                        yaw_d = _math.degrees(y)
                        pitch_d = _math.degrees(p)
                    except Exception as _degrade_error:
                        _swallowed("roop/FaceSet.py:ensure_face_poses", _degrade_error, "fallback continued")
                poses.append((yaw_d, pitch_d))
            self.face_poses = poses
        except Exception as _degrade_error:
            _swallowed("roop/FaceSet.py:ensure_face_poses_outer", _degrade_error, "fallback continued")
        return self.face_poses

    def canonical_poses(self):
        """Per-face `(yaw, pitch)` in `solve_pose_5pt`'s convention (frontal = 0)."""
        if self.format_version >= 2 and self.faceset_metadata and self.face_poses:
            return list(self.face_poses)
        cached = getattr(self, '_canonical_poses', None)
        if cached is not None and len(cached) == len(self.faces):
            return list(cached)
        from roop.head_pose import head_pose_from_kps
        poses = []
        for face in self.faces:
            pose = None
            try:
                kps = getattr(face, 'kps', None)
                if kps is None and hasattr(face, 'get'):
                    kps = face.get('kps')
                hp = head_pose_from_kps(kps)
                if hp is not None:
                    pose = (hp.yaw, hp.pitch)
            except Exception as _degrade_error:
                _swallowed("roop/FaceSet.py:canonical_poses", _degrade_error, "fallback continued")
            poses.append(pose)
        if not any(p is not None for p in poses):
            return list(self.face_poses) if self.face_poses else None
        self._canonical_poses = poses
        return list(poses)

    def canonical_face_index(self):
        """Return the index of the most frontal face in the faceset."""
        if not self.faces:
            return 0
        if self.format_version < 2 and self.embeddings_backup is not None:
            return 0
        self.ensure_face_poses()
        poses = self.canonical_poses()
        if poses:
            valid = [
                (i, float(item[0] or 0.0) ** 2 + float(item[1] or 0.0) ** 2)
                for i, item in enumerate(poses)
                if item is not None and item[0] is not None
            ]
            if valid:
                return min(valid, key=lambda entry: entry[1])[0]
        return 0

    def select_reference_index_canonical(self, pose, previous_index=None):
        """`select_reference_index` for a target pose in `solve_pose_5pt`'s convention."""
        if self.format_version >= 2 and self.faceset_metadata:
            return self.select_reference_index(pose=pose, previous_index=previous_index)
        self.ensure_face_poses()
        poses = self.canonical_poses()
        if pose is not None and poses:
            index = self._nearest_pose_index(poses, pose, previous_index, len(self.faces))
            if index is not None:
                return index
        return self.canonical_face_index()

    def select_reference_index(self, pose=None, appearance=None, embedding=None, previous_index=None):
        """Fast V2 lookup with legacy pose-bank fallback and hysteresis."""
        if self.format_version >= 2 and self.faceset_metadata:
            index = _select_reference_index(self.faceset_metadata, pose=pose)
            return max(0, min(int(index), max(0, len(self.faces) - 1)))
        if pose is not None and self.face_poses:
            index = self._nearest_pose_index(self.face_poses, pose, previous_index, len(self.faces))
            if index is not None:
                return index
        return self.canonical_face_index()

    def select_pose_aware_reference(self, target_pose, appearance=None,
                                    expression=None, previous_index=None):
        """Return a Phase 5 V2 source selection, or ``None`` for legacy sets."""
        if self.format_version < 2 or not self.faceset_metadata:
            return None
        from roop.pose_source_selector import select_pose_aware_source
        return select_pose_aware_source(
            self.faceset_metadata, target_pose, appearance=appearance,
            expression=expression, previous_index=previous_index)

    def pose_bin_embedding(self, pose, fallback=True):
        """Look up the pose-cell unit embedding, widening yaw-column then default."""
        cell = pose_matrix_cell(pose)
        if cell in self.pose_bins:
            return self.pose_bins[cell]
        if not fallback:
            return None
        yaw_bin = cell[0]
        for pitch_bin in ('center', 'up', 'down'):
            candidate = (yaw_bin, pitch_bin)
            if candidate in self.pose_bins:
                return self.pose_bins[candidate]
        return self.default_embedding

    def identity_detail_for(self, source_index=0):
        """Return the persistent V2 detail map, or a safe per-source fallback."""
        if self.format_version < 2 or not self.faceset_metadata:
            return None
        details = self.faceset_metadata.get('identity_details') or {}
        persistent = details.get('high_frequency')
        if isinstance(persistent, dict) and persistent.get('residual_q'):
            return persistent
        try:
            index = int(source_index)
        except (TypeError, ValueError):
            index = 0
        if 0 <= index < len(self.face_metadata):
            return ((self.face_metadata[index].get('identity_details') or {})
                    .get('high_frequency'))
        return None

    @staticmethod
    def lighting_for_frame(image, bbox=None):
        return measure_lighting(image, bbox)

    def get_pose_matched_embedding(self, target_yaw: float, target_pitch: float, device=None, smooth=False):
        """Interpolate compatible reference embeddings around a target head pose."""
        if self.face_poses is None and len(self.faces) > 1:
            self.face_poses = self.canonical_poses()
        return get_pose_matched_embedding(self, target_yaw, target_pitch, device=device, smooth=smooth)
