import os
import sys
import unittest
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
APP = os.path.join(ROOT, 'app')
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.face_overlap import build_regions, _same_face
from roop.ProcessMgr import ProcessMgr
from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro


class DummyFace:
    def __init__(self, bbox, kps, track_id=None):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.kps = np.asarray(kps, dtype=np.float32)
        self.det_score = 0.95
        if track_id is not None:
            self._track_id = track_id


class TestGPEN256QualityAndBugs(unittest.TestCase):



    def test_bug3_half_face_swap_duplicate_detection_suppressed(self):
        """Verify concentric duplicate detections do NOT slice a face in half in build_regions."""
        # Face 1: normal detection
        kps1 = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], dtype=np.float32)
        f1 = DummyFace(bbox=[80, 80, 160, 160], kps=kps1)
        
        # Face 2: concentric duplicate detection of the exact same head (slightly offset box)
        kps2 = kps1 + np.array([2.0, -1.0], dtype=np.float32)
        f2 = DummyFace(bbox=[82, 78, 158, 162], kps=kps2)

        faces = [f1, f2]
        frame_shape = (480, 640, 3)
        order = [0, 1]  # Both were claimed/painted

        regions = build_regions(faces, frame_shape, order=order)
        # One of the duplicate claims must be suppressed, meaning there are NOT 2 competing regions
        # carving the head down the middle.
        if regions is not None:
            # If regions is not None, at most 1 face should have a region, or regions should not carve f1
            self.assertTrue(0 not in regions or 1 not in regions,
                            f"Both duplicate faces received carved regions: {list(regions.keys())}")

    def test_procmgr_temporal_track_id_resolution(self):
        """Verify _temporal_track_id correctly extracts track_id from both dicts and objects."""
        d_face = {'_track_id': 7}
        self.assertEqual(ProcessMgr._temporal_track_id(d_face), 7)

        d_face2 = {'track_id': 12}
        self.assertEqual(ProcessMgr._temporal_track_id(d_face2), 12)

        obj_face = DummyFace(bbox=[0, 0, 10, 10], kps=np.zeros((5, 2)), track_id=42)
        self.assertEqual(ProcessMgr._temporal_track_id(obj_face), 42)

        none_face = DummyFace(bbox=[0, 0, 10, 10], kps=np.zeros((5, 2)), track_id=None)
        self.assertIsNone(ProcessMgr._temporal_track_id(none_face))

    def test_gpen256_pro_sharpness_floor_preservation(self):
        """Verify GPEN 256 Pro sharpness floor retains eye/lip feature contrast on soft frames."""
        cls = Enhance_GPEN256Pro
        # Create a completely smooth/flat face (skin_gate -> 1.0)
        smooth = np.full((256, 256, 3), 140, dtype=np.uint8)
        # Add high-frequency eye/lash edge
        smooth[120:130, 100:150] = 30
        
        res = cls._enhance_textures_and_sharpness_cpu(smooth, smooth, input_size=256)
        self.assertEqual(res.shape, (512, 512, 3))
        # Edge contrast should be preserved
        edge_diff = int(res[250, 250, 0]) - int(res[240, 250, 0])
        self.assertGreater(abs(edge_diff), 10)


if __name__ == '__main__':
    unittest.main()
