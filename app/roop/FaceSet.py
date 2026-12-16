from roop.degrade import swallowed as _swallowed
import numpy as np

from roop.faceset_v2 import FORMAT_NAME, FORMAT_VERSION, measure_lighting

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
        self.format_name = metadata.get('schema', FORMAT_NAME)
        self.format_version = int(metadata.get('version', FORMAT_VERSION))
        self.face_metadata = list(metadata.get('sources') or [])
        self.dermal_patch = metadata.get('dermal_patch') or None
        identity = metadata.get('identity') or {}
        # `default_embedding` is the spec'd top-level name; the nested identity
        # block carries the same vector and remains the fallback for archives
        # written before that key existed.
        value = (metadata.get('default_embedding')
                 or identity.get('embedding')
                 or identity.get('normalized_embedding'))
        if value is not None:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8 and np.isfinite(arr).all():
                self.identity_embedding = (arr / norm).astype(np.float32)
                self.normalized_embedding = self.identity_embedding.copy()

        mean_val = metadata.get('mean_embedding')
        if mean_val is None:
            mean_val = identity.get('mean_embedding')
        if mean_val is None:
            mean_val = value
        if mean_val is not None:
            self.mean_embedding = self._unit_vector(mean_val)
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
