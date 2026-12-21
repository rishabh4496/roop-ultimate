"""Focused tests for P1G DTO privacy and faceset upload/thumbnail bounds."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import project_checkpoint as checkpoints  # noqa: E402
import routes_faceset  # noqa: E402
import routes_projects  # noqa: E402


BIOMETRIC_KEYS = (
    "embedding",
    "mean_embedding",
    "normed_embedding",
    "landmark_2d_106",
    "landmark_3d_68",
    "kps",
)


def _find_keys(obj, targets):
    found = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in targets:
                found.add(k)
            found.update(_find_keys(v, targets))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.update(_find_keys(item, targets))
    return found


def _make_legacy_fsz_bytes() -> bytes:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    ok, png = cv2.imencode(".png", img)
    assert ok
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("face_0.png", png.tobytes())
    return buf.getvalue()


class ProjectDetailPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.created = []

    def tearDown(self):
        for project_id in self.created:
            try:
                os.unlink(checkpoints.project_path(project_id))
            except OSError:
                pass

    def test_strip_biometric_vectors_is_recursive_and_non_mutating(self):
        src = {
            "name": "clip",
            "embedding": [0.1, 0.2],
            "nested": (
                {
                    "mean_embedding": [0.3],
                    "normed_embedding": [0.4],
                    "landmark_2d_106": [[1, 2]],
                    "landmark_3d_68": [[1, 2, 3]],
                    "kps": [[4, 5]],
                    "bbox": [1, 2, 3, 4],
                },
            ),
        }
        cleaned = routes_projects._strip_biometric_vectors(src)
        self.assertEqual(_find_keys(cleaned, BIOMETRIC_KEYS), set())
        self.assertEqual(cleaned["name"], "clip")
        self.assertIsInstance(cleaned["nested"], tuple)
        self.assertEqual(cleaned["nested"][0]["bbox"], [1, 2, 3, 4])
        # Original record remains intact.
        self.assertEqual(_find_keys(src, BIOMETRIC_KEYS), set(BIOMETRIC_KEYS))

    def test_get_project_detail_omits_biometrics_and_keeps_disk_intact(self):
        face_data = {
            "bbox": np.array([10.0, 20.0, 110.0, 140.0], dtype=np.float32),
            "kps": np.arange(10, dtype=np.float32).reshape(5, 2),
            "embedding": np.linspace(-1.0, 1.0, 512, dtype=np.float32),
            "mean_embedding": np.linspace(0.0, 1.0, 512, dtype=np.float32),
            "normed_embedding": np.linspace(0.0, 0.5, 512, dtype=np.float32),
            "landmark_2d_106": np.zeros((106, 2), dtype=np.float32),
            "landmark_3d_68": np.zeros((68, 3), dtype=np.float32),
            "gender": np.int64(1),
            "age": np.float32(31.0),
        }
        faces = [{"data": face_data, "group": 0, "thumbnail": "data:,"}]
        record = checkpoints.new_project(
            job_id=None,
            name="privacy-check",
            payload={"blend_ratio": 0.8},
            sources=[],
            target={"name": "probe.mp4", "path": "probe.mp4"},
            frame_start=0,
            frame_end=1,
            output={"directory": "", "format": "mp4"},
            cfg=None,
            target_faces=json.loads(json.dumps(faces, default=checkpoints._json_default)),
            app_version="test",
        )
        pid = record["id"]
        self.created.append(pid)

        fake_api = SimpleNamespace(
            _progress={"processing": False},
            roop_globals=SimpleNamespace(CFG=None),
        )
        app = FastAPI()
        app.include_router(routes_projects.router)
        with mock.patch.object(routes_projects, "_api", return_value=fake_api):
            client = TestClient(app)
            resp = client.get(f"/api/projects/{pid}")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["project"]["id"], pid)
        self.assertEqual(body["project"]["name"], "privacy-check")
        self.assertEqual(body["record"]["name"], "privacy-check")
        self.assertEqual(_find_keys(body, BIOMETRIC_KEYS), set())
        returned_face = body["record"]["inputs"]["target_faces"][0]["data"]
        self.assertEqual(returned_face["gender"], 1)
        self.assertEqual(returned_face["age"], 31.0)
        self.assertEqual(len(returned_face["bbox"]), 4)

        on_disk = checkpoints.load(pid)
        disk_face = on_disk["inputs"]["target_faces"][0]["data"]
        for key in BIOMETRIC_KEYS:
            self.assertIn(key, disk_face, f"{key} must stay persisted on disk")


class FacesetUploadAndThumbBoundsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="p1g_faceset_")
        self.app = FastAPI()
        self.app.include_router(routes_faceset.router)
        self.client = TestClient(self.app)
        self.lib_patch = mock.patch.object(
            routes_faceset, "_faceset_library_dir", lambda: self.tmp
        )
        self.lib_patch.start()

    def tearDown(self):
        self.lib_patch.stop()
        for fn in os.listdir(self.tmp):
            try:
                os.unlink(os.path.join(self.tmp, fn))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    def test_import_rejects_oversized_stream_without_leaking_temp_files(self):
        payload = b"PK\x03\x04" + b"x" * 2048
        with mock.patch.object(routes_faceset, "MAX_FACESET_UPLOAD_BYTES", 1024):
            resp = self.client.post(
                "/api/faceset/library/import",
                files={"file": ("too_big.fsz", payload, "application/octet-stream")},
            )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(os.listdir(self.tmp), [])

    def test_import_rejects_unsafe_link_path_without_leaking_temp_files(self):
        with mock.patch("roop.model_integrity._reject_link_components", side_effect=RuntimeError("symlink")):
            resp = self.client.post(
                "/api/faceset/library/import",
                files={"file": ("linked.fsz", b"PK\x03\x04data", "application/octet-stream")},
            )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(os.listdir(self.tmp), [])

    def test_import_valid_legacy_fsz_publishes_atomically(self):
        raw = _make_legacy_fsz_bytes()
        with mock.patch.object(routes_faceset, "_write_library_thumb"):
            resp = self.client.post(
                "/api/faceset/library/import",
                files={"file": ("alice.fsz", raw, "application/octet-stream")},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["imported"], "alice")
        self.assertEqual(os.listdir(self.tmp), ["alice.fsz"])

    def test_import_retries_name_collision_without_replacing_existing_archive(self):
        raw = _make_legacy_fsz_bytes()
        real_unique = routes_faceset._unique_fsz_path
        injected = False

        def create_collision(name, ext=".fsz"):
            nonlocal injected
            path = real_unique(name, ext)
            if not injected:
                injected = True
                with open(path, "wb") as existing:
                    existing.write(b"keep-existing-archive")
            return path

        with mock.patch.object(routes_faceset, "_unique_fsz_path", side_effect=create_collision), \
                mock.patch.object(routes_faceset, "_write_library_thumb"):
            resp = self.client.post(
                "/api/faceset/library/import",
                files={"file": ("alice.fsz", raw, "application/octet-stream")},
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["imported"], "alice (1)")
        with open(os.path.join(self.tmp, "alice.fsz"), "rb") as existing:
            self.assertEqual(existing.read(), b"keep-existing-archive")
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "alice (1).fsz")))

    def test_import_rejects_legacy_archive_without_a_decodable_root_png(self):
        for name, member in (("empty.fsz", "README.txt"), ("broken.fsz", "face.png")):
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr(member, b"not a faceset reference")
            resp = self.client.post(
                "/api/faceset/library/import",
                files={"file": (name, archive.getvalue(), "application/octet-stream")},
            )
            self.assertEqual(resp.status_code, 400, resp.text)
            self.assertEqual(os.listdir(self.tmp), [])

    def test_thumbnail_writer_does_not_follow_sidecar_symlink(self):
        fsz_path = os.path.join(self.tmp, "protected.fsz")
        thumb_path = os.path.join(self.tmp, "protected.png")
        victim_path = os.path.join(self.tmp, "victim.bin")
        with open(victim_path, "wb") as victim:
            victim.write(b"keep-this-content")
        try:
            os.symlink(victim_path, thumb_path)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlink creation is unavailable: {exc}")

        routes_faceset._write_library_thumb(
            fsz_path, images=[np.zeros((16, 16, 3), dtype=np.uint8)]
        )

        self.assertTrue(os.path.islink(thumb_path))
        with open(victim_path, "rb") as victim:
            self.assertEqual(victim.read(), b"keep-this-content")

    def test_library_thumb_refuses_oversized_sidecar(self):
        fsz_path = os.path.join(self.tmp, "bigthumb.fsz")
        thumb_path = os.path.join(self.tmp, "bigthumb.png")
        with open(fsz_path, "wb") as f:
            f.write(b"stub")
        with open(thumb_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 512)

        with mock.patch.object(routes_faceset, "MAX_THUMB_SIDECAR_BYTES", 128), \
                mock.patch.object(routes_faceset.cv2, "imdecode") as mock_decode, \
                mock.patch.object(routes_faceset, "_bgr_to_jpg_dataurl") as mock_encode:
            result = routes_faceset._library_thumb_dataurl(fsz_path)

        self.assertEqual(result, "")
        mock_decode.assert_not_called()
        mock_encode.assert_not_called()

    def test_library_thumb_decodes_valid_sidecar(self):
        fsz_path = os.path.join(self.tmp, "ok.fsz")
        thumb_path = os.path.join(self.tmp, "ok.png")
        with open(fsz_path, "wb") as f:
            f.write(b"stub")
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)
        with open(thumb_path, "wb") as f:
            f.write(buf.tobytes())

        result = routes_faceset._library_thumb_dataurl(fsz_path)
        self.assertTrue(result.startswith("data:image/jpeg;base64,"))

    def test_library_embedding_cache_invalidates_same_stat_file_replacement(self):
        import routes_identity_lab as identity_lab
        import roop.faceset_v2 as faceset_v2
        import roop.identity_algebra as identity_algebra

        path = os.path.join(self.tmp, "identity.fsz")

        def archive(payload):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("content.bin", payload)
            return buffer.getvalue()

        with open(path, "wb") as target:
            target.write(archive(b"AAAA"))
        original_stat = os.stat(path)
        replacement = os.path.join(self.tmp, "replacement.fsz")
        with open(replacement, "wb") as target:
            target.write(archive(b"BBBB"))
        self.assertEqual(os.path.getsize(replacement), original_stat.st_size)

        vector_a = np.asarray([1.0, 0.0], dtype=np.float32)
        vector_b = np.asarray([0.0, 1.0], dtype=np.float32)

        from roop.recognition_registry import get_model_spec
        default_space = get_model_spec("default").embedding_space_id

        def metadata_for(pathname):
            with open(pathname, "rb") as source:
                vector = vector_a if b"AAAA" in source.read() else vector_b
            return {
                "embedding_space_id": default_space,
                "index": {"normalized_embeddings": [vector.tolist()]},
                "sources": [],
            }

        with mock.patch.object(identity_lab, "_embedding_cache", {}), \
                mock.patch.object(identity_lab, "_is_v2", return_value=True), \
                mock.patch.object(faceset_v2, "read_faceset_archive", side_effect=metadata_for), \
                mock.patch.object(identity_algebra, "blend_embeddings", side_effect=lambda vectors, weights: vectors[0]):
            first, first_space = identity_lab._library_embedding(path)
            os.replace(replacement, path)
            os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            second, second_space = identity_lab._library_embedding(path)

        np.testing.assert_array_equal(first, vector_a)
        np.testing.assert_array_equal(second, vector_b)
        self.assertEqual(first_space, default_space)
        self.assertEqual(second_space, default_space)


if __name__ == "__main__":
    unittest.main()
