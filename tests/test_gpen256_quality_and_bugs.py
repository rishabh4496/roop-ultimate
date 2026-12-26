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

from roop.one_euro import EnhancerStabilizer, MaskStabilizer
from roop.face_overlap import build_regions, _same_face
from unittest.mock import MagicMock
from roop.ProcessMgr import ProcessMgr, _face_view_for_enhancer
from roop.temporal_smoother import HighFrequencyFlowStabilizer
from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro
from roop.processors.Enhance_GPEN import Enhance_GPEN
from roop import enhance_blend
from roop.oral_cavity import _get_inner_mouth_landmarks


class DummyFace:
    def __init__(self, bbox, kps, track_id=None):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.kps = np.asarray(kps, dtype=np.float32)
        self.det_score = 0.95
        if track_id is not None:
            self._track_id = track_id


class TestGPEN256QualityAndBugs(unittest.TestCase):
    def test_bug1_two_target_faces_no_smudge_enhancer_stabilizer(self):
        """When 2 target faces are selected/swapped, EnhancerStabilizer must NOT
        cross-contaminate Face B with Face A's texture even when bounding boxes touch.
        """
        es = EnhancerStabilizer(strength=0.6)
        
        # Face A (blueish)
        crop_a = np.full((256, 256, 3), 100, dtype=np.uint8)
        crop_a[:, :, 0] = 250
        kps_a = np.array([[100, 100], [150, 100], [125, 125], [110, 150], [140, 150]], dtype=np.float32)

        # Face B (reddish), nearby/touching
        crop_b = np.full((256, 256, 3), 100, dtype=np.uint8)
        crop_b[:, :, 2] = 250
        kps_b = kps_a + np.array([20.0, 10.0], dtype=np.float32)

        # Apply on frame 0
        out_a0 = es.apply(crop_a, kps_a, t=0, track_id=0)
        out_b0 = es.apply(crop_b, kps_b, t=0, track_id=1)
        self.assertEqual(len(es.tracks), 2, "Tracks must maintain separate entries per track_id")

        # Over 20 frames, Face B must not be smudged with Face A's blue channel
        for t in range(1, 21):
            out_a = es.apply(crop_a, kps_a, t=t, track_id=0)
            out_b = es.apply(crop_b, kps_b, t=t, track_id=1)
            # Face B blue channel should stay 100, not drift towards Face A's 250
            self.assertEqual(int(out_b[128, 128, 0]), 100,
                             f"Face B blue channel contaminated on frame {t}!")
            # Face A red channel should stay 100, not drift towards Face B's 250
            self.assertEqual(int(out_a[128, 128, 2]), 100,
                             f"Face A red channel contaminated on frame {t}!")

    def test_bug1_two_target_faces_mask_stabilizer_isolation(self):
        """MaskStabilizer must also isolate tracks by track_id."""
        ms = MaskStabilizer(strength=0.5)
        mask_a = np.ones((256, 256), dtype=np.float32) * 0.9
        mask_b = np.ones((256, 256), dtype=np.float32) * 0.2
        kps_a = np.array([[100, 100], [150, 100], [125, 125], [110, 150], [140, 150]], dtype=np.float32)
        kps_b = kps_a + np.array([15.0, 5.0], dtype=np.float32)

        out_a0 = ms.apply(mask_a, kps_a, t=0, track_id=0)
        out_b0 = ms.apply(mask_b, kps_b, t=0, track_id=1)
        self.assertEqual(len(ms.tracks), 2)

        for t in range(1, 10):
            out_a = ms.apply(mask_a, kps_a, t=t, track_id=0)
            out_b = ms.apply(mask_b, kps_b, t=t, track_id=1)
            self.assertAlmostEqual(float(out_a.mean()), 0.9, places=2)
            self.assertAlmostEqual(float(out_b.mean()), 0.2, places=2)

    def test_bug2_long_run_quality_retention_in_temporal_smoother(self):
        """Verify HighFrequencyFlowStabilizer does NOT compound blur on long runs."""
        hf_stab = HighFrequencyFlowStabilizer(weight=0.15, enabled=True)
        # Create a textured image
        rng = np.random.default_rng(42)
        base = rng.normal(128, 20, (256, 256, 3)).clip(0, 255).astype(np.uint8)
        
        # Initial Laplacian variance / high-frequency energy
        initial_lap = cv2.Laplacian(base, cv2.CV_64F).var()
        
        cur = base.copy()
        for frame_idx in range(60):
            # Slight subpixel motion/jitter
            jitter = rng.normal(0, 0.5, (256, 256, 3))
            frame = np.clip(base + jitter, 0, 255).astype(np.uint8)
            cur = hf_stab.stabilize(frame, track_id=1, frame_index=frame_idx)

        final_lap = cv2.Laplacian(cur, cv2.CV_64F).var()
        # Sharpness should be retained (>= 75% of initial variance, not decaying to 20%)
        ratio = final_lap / initial_lap
        self.assertGreater(ratio, 0.75, f"High frequency energy collapsed on frame 60: ratio={ratio:.3f}")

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
        """Verify GPEN 256 Pro sharpness preserves eye/lip feature contrast on soft frames."""
        cls = Enhance_GPEN256Pro
        smooth = np.full((256, 256, 3), 140, dtype=np.uint8)
        smooth[120:130, 100:150] = 30

        res = cls._enhance_textures_and_sharpness_cpu(smooth, smooth, input_size=256)
        self.assertEqual(res.shape, (512, 512, 3))
        edge_diff = int(res[250, 250, 0]) - int(res[240, 250, 0])
        self.assertGreater(abs(edge_diff), 10)

    def test_classic_gpen_collapse_guard_and_unsoftened_fallback(self):
        p = Enhance_GPEN()
        p.model_size = 256
        p.name = 'input'
        p.output_name = 'output'
        flat = np.zeros((1, 3, 256, 256), dtype=np.float32)  # finite, uniform grey
        iob = MagicMock()
        iob.copy_outputs_to_cpu = MagicMock(return_value=[flat])
        sess = MagicMock()
        p.model_gpen = sess
        p.sessions[256] = sess
        p.io_bindings[256] = iob

        rng = np.random.default_rng(1)
        crop = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
        out, scale = p.Run(None, None, crop)
        self.assertTrue(np.array_equal(out, crop))
        self.assertEqual(scale, 1)

        # Non-square crop returns original shape & scale 1 on collapse
        rect = crop[:300, :256]
        out_r, scale_r = p.Run(None, None, rect)
        self.assertEqual(out_r.shape, rect.shape)
        self.assertEqual(scale_r, 1)

    def test_face_view_for_enhancer_supports_plain_dict(self):
        d = {'bbox': np.array([0, 0, 10, 10], dtype=np.float32)}
        crop = np.zeros((256, 256, 3), dtype=np.uint8)
        M = np.eye(2, 3, dtype=np.float32)
        view = _face_view_for_enhancer(d, crop, M)
        self.assertIs(view['aligned_img'], crop)
        self.assertIs(view['_aligned_M'], M)
        self.assertNotIn('aligned_img', d)

    def test_frequency_blend_k2_small_sigma_matches_float_and_clamps_region(self):
        rng = np.random.default_rng(3)
        swap = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
        rest = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
        got = enhance_blend.frequency_blend(swap, rest, weight=0.80, sigma=1.0)
        up = cv2.resize(swap, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        low_f = cv2.GaussianBlur(up, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
        rf = rest.astype(np.float32)
        rb_f = cv2.GaussianBlur(rf, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
        want = np.clip(low_f + 0.80 * (rf - rb_f), 0, 255)
        self.assertLessEqual(float(np.abs(got.astype(np.float32) - want).max()), 2.0)

        # Out-of-range region values must clamp cleanly without overflow
        reg = np.full((512, 512), 2.5, dtype=np.float32)
        out_reg = enhance_blend.frequency_blend(swap, rest, weight=0.80, sigma=1.0, region=reg)
        self.assertTrue(np.array_equal(out_reg, got))

    def test_oral_cavity_reads_insightface_landmark_3d_68(self):
        lm = np.zeros((68, 3), dtype=np.float32)
        lm[60:68, :2] = np.arange(16, dtype=np.float32).reshape(8, 2)
        pts = _get_inner_mouth_landmarks({'landmark_3d_68': lm})
        self.assertIsNotNone(pts)
        self.assertEqual(pts.shape, (8, 2))
        self.assertTrue(np.array_equal(pts, lm[60:68, :2]))


if __name__ == '__main__':
    unittest.main()
