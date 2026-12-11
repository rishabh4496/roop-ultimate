"""Focused regression tests for kissing-mask, bystander-track, and auto-angles fixes."""

import os
import sys
import types
import unittest

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.procmgr_tracking import TrackingMixin  # noqa: E402
from roop.processors.Mask_RealityUX import _non_target_keep_mask  # noqa: E402


def _unit_vec(base_idx, noise_idx=None, noise_weight=0.0):
    v = np.zeros(16, dtype=np.float32)
    v[base_idx] = 1.0
    if noise_idx is not None and noise_weight != 0.0:
        v[noise_idx] = float(noise_weight)
    v /= np.linalg.norm(v)
    return v


class _DummyFace(dict):
    def __init__(self, emb, bbox=(0, 0, 100, 100), contam=0.0):
        super().__init__(bbox=np.asarray(bbox, np.float32), _crop_contamination=float(contam))
        self.embedding = np.asarray(emb, np.float32)
        self.bbox = np.asarray(bbox, np.float32)


class _DummyMgr(TrackingMixin):
    def __init__(self, target_emb, threshold=0.75):
        super().__init__()
        self.target_face_datas = [_DummyFace(target_emb)]
        self.target_face_groups = [0]
        self.selected_target_groups = {0}
        self.options = types.SimpleNamespace(
            face_distance_threshold=float(threshold),
            selected_index=0,
        )
        self._shot_boundaries = []
        self._face_bank = None


class NonTargetLandmarkKeepMaskTest(unittest.TestCase):

    def test_dict_numpy_landmarks_do_not_raise_and_preserve_corner_outside_hull(self):
        # 2D hull covering only [140..220, 60..200], leaving corner [120, 40] outside
        # while padded bbox would span [110..230, 35..225].
        lm = np.array([
            [150, 70], [210, 70], [215, 130], [200, 195],
            [155, 190], [145, 130],
        ], dtype=np.float32)
        ntf = {
            "bbox": np.array([130, 50, 220, 210], dtype=np.float32),
            "landmark_2d_106": lm,
        }
        M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        keep = _non_target_keep_mask((256, 256), (256, 256), M, [ntf])
        self.assertEqual(keep[130, 180], 255, "interior of non-target landmark hull must be protected")
        self.assertEqual(keep[42, 122], 0, "corner outside landmark hull must not be carved out of target")

    def test_falls_back_to_bbox_when_landmarks_missing(self):
        ntf = {"bbox": np.array([130, 50, 220, 210], dtype=np.float32)}
        M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        keep = _non_target_keep_mask((256, 256), (256, 256), M, [ntf])
        self.assertEqual(keep[130, 175], 255)
        self.assertEqual(keep[42, 122], 255)


class MinObsAndOverGateTracksTest(unittest.TestCase):

    def test_bystander_track_with_borderline_tail_frames_is_not_rescued_and_gets_capped(self):
        # cosine distance ~0.82 from axis-0 target; 4 frames brush ~0.70 (between
        # gate_floor=0.45 and assign_max=0.75) which must NOT rescue the bystander track.
        target_e = _unit_vec(0)
        byst_mean = _unit_vec(1, noise_idx=0, noise_weight=0.185)   # cos_dist ~= 0.818
        tail_hit = _unit_vec(1, noise_idx=0, noise_weight=0.315)    # cos_dist ~= 0.700
        far_frame = _unit_vec(1)                                    # cos_dist == 1.0

        obs = {}
        for i in range(4):
            obs[i] = _DummyFace(tail_hit)
        for i in range(4, 20):
            obs[i] = _DummyFace(far_frame)

        anchor_track = {
            "id": 1, "first_seen": 100, "last_seen": 150,
            "emb_mean": _unit_vec(0), "emb_n": 30, "obs": {},
        }
        bystander_track = {
            "id": 47, "first_seen": 0, "last_seen": 90,
            "emb_mean": byst_mean, "emb_n": 20, "obs": obs,
        }
        mgr = _DummyMgr(target_e, threshold=0.75)
        mgr._shot_boundaries = [95]
        track_src, _, _, _ = mgr._assign_track_sources([anchor_track, bystander_track], per_frame={})
        self.assertEqual(track_src[1], 0)
        self.assertIsNone(track_src[47], "0.82-mean bystander must not bind from <=0.75 tail hits")
        self.assertIn(47, mgr._over_gate_tracks)
        self.assertLessEqual(mgr._over_gate_fallback_cap, 0.45 + 1e-6)

    def test_genuine_track_with_strong_direct_hits_still_rescued(self):
        # Yoga-style case: track turned away so mean ~= 0.86, but 3 clean frames hit <= 0.10.
        target_e = _unit_vec(0)
        turned = _unit_vec(1, noise_idx=0, noise_weight=0.14)  # cos_dist ~= 0.86
        strong_hit = _unit_vec(0, noise_idx=2, noise_weight=0.10)  # cos_dist ~= 0.005 <= 0.45
        obs = {0: _DummyFace(strong_hit), 1: _DummyFace(strong_hit), 2: _DummyFace(strong_hit)}
        for i in range(3, 15):
            obs[i] = _DummyFace(_unit_vec(1))
        anchor_track = {
            "id": 1, "first_seen": 100, "last_seen": 150,
            "emb_mean": _unit_vec(0), "emb_n": 30, "obs": {},
        }
        turned_track = {
            "id": 2, "first_seen": 0, "last_seen": 40,
            "emb_mean": turned, "emb_n": 15, "obs": obs,
        }
        mgr = _DummyMgr(target_e, threshold=0.75)
        mgr._shot_boundaries = [60]
        track_src, _, _, _ = mgr._assign_track_sources([anchor_track, turned_track], per_frame={})
        self.assertEqual(track_src[2], 0)
        self.assertNotIn(2, mgr._over_gate_tracks)


class WiringAndAutoAnglesContactGuardTest(unittest.TestCase):

    def test_procmgr_masking_and_processmgr_coordinate_occluder_yield_and_watchdog(self):
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        mask_src = open(os.path.join(app_dir, "roop", "procmgr_masking.py"), encoding="utf-8").read()
        mgr_src = open(os.path.join(app_dir, "roop", "ProcessMgr.py"), encoding="utf-8").read()
        self.assertIn("self._tls._occ_yielded_to_rux", mask_src)
        self.assertIn("getattr(self._tls, '_occ_yielded_to_rux', None)", mgr_src)
        self.assertIn("self._over_gate_tracks", mgr_src)
        self.assertIn("self._over_gate_fallback_cap", mgr_src)

    def test_auto_angles_filters_face_contact_crops(self):
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        api_src = open(os.path.join(app_dir, "api.py"), encoding="utf-8").read()
        self.assertIn("face_contact.annotate(faces)", api_src)
        self.assertIn("if face_contact.unreliable(best_f):", api_src)
        self.assertIn("rejected['contact crop'] += 1", api_src)


class RegionOwnerAndOcclusionCreepTest(unittest.TestCase):

    def test_region_owner_scales_to_512_mask_crop_instead_of_top_left_quadrant(self):
        from types import SimpleNamespace
        import numpy as np
        from roop.procmgr_masking import _region_owner_in_crop

        # Full frame 480x640, target ROI [200..400, 100..300] (200x200).
        # Left half owned by target (1.0), right half owned by neighbour (0.0).
        own = np.ones((200, 200), dtype=np.float32)
        own[:, 100:] = 0.0
        region = SimpleNamespace(x0=200, y0=100, x1=400, y1=300, own=own)
        orig = np.zeros((480, 640, 3), dtype=np.uint8)
        scale = 256.0 / 200.0
        M = np.array([[scale, 0.0, -200.0 * scale],
                      [0.0, scale, -100.0 * scale]], dtype=np.float32)

        out_512 = _region_owner_in_crop(region, orig, M, (512, 512), src_shape=(256, 256))
        self.assertIsNotNone(out_512)
        self.assertEqual(out_512.shape, (512, 512))
        # Left half across full 512 height remains target-owned (1.0); right half
        # across full 512 height becomes neighbour-owned (0.0), not shrunk to 0..256.
        self.assertGreater(float(out_512[300:460, 40:220].min()), 0.99)
        self.assertLess(float(out_512[40:460, 280:470].max()), 0.01)

    def test_realityux_stage7_occlusion_does_not_bleed_inward_past_xseg(self):
        import numpy as np
        from unittest.mock import MagicMock
        from roop.processors.Mask_RealityUX import Mask_RealityUX

        rux = Mask_RealityUX()
        rux._parser_enabled = False
        xseg = np.zeros((256, 256), dtype=np.float32)
        # Smooth profile boundary ramp: 0 (face) -> 1 (background) across x=132..142
        for i in range(11):
            xseg[:, 132 + i] = i / 10.0
        xseg[:, 143:] = 1.0
        # Soft highlight dip inside face contour (below 0.40 threshold)
        xseg[110:125, 126:132] = 0.15
        rux._xseg.Run = MagicMock(return_value=xseg)

        crop = np.full((256, 256, 3), 128, dtype=np.uint8)
        out = rux.Run(crop, "", enable_xseg_occlusion=True, occlusion_erosion=3)
        # Blurred Stage-7 occlusion must never push mask above raw XSeg on clean
        # interior skin/lip pixels (which would both blur inward and trip extra).
        self.assertLessEqual(float((out - xseg).max()), 1e-5)
        self.assertAlmostEqual(float(out[117, 129]), 0.15, places=5)


if __name__ == "__main__":
    unittest.main()
