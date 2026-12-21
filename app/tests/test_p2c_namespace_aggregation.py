"""P2C: Face Bank extraction and aggregation stay inside one registered embedding space."""
import os
import sys
import types
import unittest
from unittest import mock

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

from roop.face_clustering import extract_face_embedding  # noqa: E402
from roop.face_bank import FaceBank  # noqa: E402
from roop.recognition_registry import get_model_spec  # noqa: E402


DEFAULT_SPACE = get_model_spec("default").embedding_space_id
ADAFACE_SPACE = get_model_spec("adaface").embedding_space_id


def unit(dim=512, index=0):
    value = np.zeros(dim, dtype=np.float32)
    value[index] = 1.0
    return value


def member(embedding, space_id):
    return {
        "face": {"bbox": np.array([0, 0, 8, 8], dtype=np.float32)},
        "embedding": embedding,
        "embedding_space_id": space_id,
        "frame_idx": 0,
        "det_score": 0.9,
        "off_axis": 0.0,
        "crop": np.zeros((8, 8, 3), dtype=np.uint8),
        "yaw": 0.0,
        "pitch": 0.0,
    }


class FaceClusteringNamespaceTests(unittest.TestCase):
    def test_cache_is_not_reused_across_recognition_namespaces(self):
        face = {
            "embedding": unit(index=3),
            "_normed_embedding": unit(index=7),
            "_normed_embedding_space_id": ADAFACE_SPACE,
        }
        observed = extract_face_embedding(face, model_name="default")
        self.assertAlmostEqual(float(observed @ unit(index=3)), 1.0, places=6)
        self.assertEqual(face["_normed_embedding_space_id"], DEFAULT_SPACE)
        self.assertAlmostEqual(float(face["_normed_embedding"] @ unit(index=7)), 0.0, places=6)

    def test_failed_adaface_observation_does_not_fall_back_to_arcface_vector(self):
        face = {"embedding": unit(index=3), "_normed_embedding_space_id": DEFAULT_SPACE}
        with mock.patch("roop.face_clustering._ada.ready", return_value=True), \
                mock.patch("roop.face_clustering._ada.face_embedding", side_effect=RuntimeError("unavailable")):
            self.assertIsNone(extract_face_embedding(face, frame=np.zeros((8, 8, 3), dtype=np.uint8),
                                                     model_name="adaface"))
        self.assertEqual(face["embedding_space_id"] if "embedding_space_id" in face else None, None)


class FaceBankNamespaceTests(unittest.TestCase):
    def test_aggregate_rejects_mixed_unknown_and_unregistered_spaces(self):
        bank = FaceBank()
        cases = [
            [member(unit(index=0), DEFAULT_SPACE), member(unit(index=1), ADAFACE_SPACE)],
            [member(unit(index=0), None), member(unit(index=1), None)],
            [member(unit(index=0), "f" * 64)],
        ]
        for faces in cases:
            with self.subTest(spaces=[f["embedding_space_id"] for f in faces]):
                with self.assertRaises(ValueError):
                    bank._aggregate_characters(faces, [0] * len(faces))

    def test_single_registered_space_is_preserved_on_character_record(self):
        chars = FaceBank()._aggregate_characters(
            [member(unit(index=0), ADAFACE_SPACE), member(unit(index=0), ADAFACE_SPACE)], [0, 0])
        self.assertEqual(chars[0]["embedding_space_id"], ADAFACE_SPACE)

    def test_partial_adaface_scan_drops_failed_observation_without_mixing_spaces(self):
        class Capture:
            def __init__(self):
                self.position = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return 2
                if prop == cv2.CAP_PROP_FPS:
                    return 25.0
                return 0.0

            def set(self, prop, value):
                self.position = int(value)
                return True

            def read(self):
                return True, np.zeros((64, 64, 3), dtype=np.uint8)

            def release(self):
                pass

        class SceneDetector:
            def observe_frame(self, _frame, _frame_index):
                return False

        faces = [
            types.SimpleNamespace(bbox=np.array([8, 8, 56, 56], np.float32),
                                  det_score=0.9, embedding=unit(index=4)),
            types.SimpleNamespace(bbox=np.array([8, 8, 56, 56], np.float32),
                                  det_score=0.9, embedding=unit(index=4)),
        ]
        import roop.face_bank as face_bank
        bank = FaceBank()
        with mock.patch.object(face_bank.os.path, "isfile", return_value=True), \
                mock.patch("roop.video_io_hw.hw_io_wanted", return_value=False), \
                mock.patch("roop.hdr_pipeline.open_capture", return_value=Capture()), \
                mock.patch.object(face_bank, "ContentAwareSceneDetector", SceneDetector), \
                mock.patch.object(face_bank, "get_all_faces", side_effect=[[faces[0]], [faces[1]]]), \
                mock.patch.object(face_bank, "_attach_source_crops"), \
                mock.patch.object(face_bank._ada, "ready", return_value=True), \
                mock.patch.object(face_bank._ada, "face_embedding",
                                  side_effect=[unit(index=2), RuntimeError("partial model failure")]):
            result = bank.scan_video("clip.mp4", max_samples=2, min_face_size=10, min_det_score=0.5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["cluster_size"], 1)
        self.assertEqual(result[0]["embedding_space_id"], ADAFACE_SPACE)


if __name__ == "__main__":
    unittest.main()
