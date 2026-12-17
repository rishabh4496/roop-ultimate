"""Stage 3 (2026-12-16): occlusion-weighted alignment, pre-ArcFace overlap isolation, pose-gated restores.

The brief's verification gate:
  1. one eye + one mouth corner under an occluder keep the swap crop within 1.5 px of the unoccluded ground truth;
  2. two overlapping faces at different depths: each face's recognition / mask input holds none of the other face's
     pixels, the re-embedding replaces the plain one, and disjoint faces short-circuit;
  3. a yaw sweep 0 -> 80 degrees: far-eye enhancer damping rises and the eye / mouth restores fall, monotonic and C1
     (no step, no kink), and a frontal face is untouched;
  4. active lip-sync disables the inner-mouth / original-mouth restores (and the silent-video fallback does not).
Gate 3 needs the 3DDFA_V2 BFM files (skipped without them). Gate 2 proves the INPUTS are clean with a colour
recogniser; real ArcFace identity separation on contact footage is not measured here (sample1.mp4, GPU).
"""
import contextlib
import math
import os
import sys
import time
import unittest
from unittest import mock

import cv2
import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "tests"))

import facegeom                                                            # noqa: E402
import roop.globals                                                        # noqa: E402
from roop import face_overlap, face_util, visibility_alignment as va       # noqa: E402
from roop.face_util import estimate_norm                                   # noqa: E402
from roop.geometry import face_geometry as fg                              # noqa: E402
from roop.geometry import tddfa3d_trt as td                                # noqa: E402
from roop.typing import Face                                               # noqa: E402

_HAVE_MESH = all(os.path.isfile(os.path.join(td.model_dir(), n)) for n in (td.BFM_FILE, td.TRI_FILE))
CROP = 256


def _drift(m, m_gt):
    """Largest displacement (crop px) of the crop's corners and centre between two frame -> crop affines."""
    q = np.array([[0, 0], [CROP, 0], [0, CROP], [CROP, CROP], [CROP / 2, CROP / 2]], np.float64)
    frame = fg.apply_affine(fg.invert_affine(m_gt), q)
    return float(np.linalg.norm(fg.apply_affine(m, frame) - q, axis=1).max())


# ── gate 1 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
class OcclusionWeightedAlignment(unittest.TestCase):
    def _frame(self, dx=0.0, dy=0.0, roll=0.0):
        head = facegeom.head_106()
        lm = facegeom.project_points(head, 8.0, 3.0, roll, scale=160.0, cx=320.0 + dx, cy=240.0 + dy)
        return lm[-5:].astype(np.float32), lm.astype(np.float32)          # the 5 keypoints are the last 5 points

    def test_one_eye_and_one_mouth_corner_occluded_drift_under_1_5_px(self):
        aligner = va.TrackAligner()
        solve = lambda k, w: estimate_norm(np.asarray(k, np.float32), CROP, "arcface", sar=1.0, weights=w)  # noqa
        # frame 0: clean -> the temporal anchor
        k0, l0 = self._frame()
        m0 = estimate_norm(k0, CROP, "arcface", sar=1.0)
        self.assertIs(aligner.align(7, 0, k0, l0, m0, solve, CROP), m0)       # no evidence: the caller's M, as is
        aligner.note(7, 0, np.zeros((CROP, CROP), np.float32), m0, k0, l0)
        # frame 1: a hand over the image-left eye and the image-left mouth corner; its mask is noted
        k1, l1 = self._frame(4.0, 2.0, 1.5)
        m1 = estimate_norm(k1, CROP, "arcface", sar=1.0)
        occ = np.zeros((CROP, CROP), np.float32)
        for p in fg.apply_affine(m1, k1[[0, 3]]):
            cv2.circle(occ, (int(p[0]), int(p[1])), 28, 1.0, -1)
        aligner.align(7, 1, k1, l1, m1, solve, CROP)
        aligner.note(7, 1, occ, m1, k1, l1)
        # frame 2: the head moved again; the detector put the two hidden points on the hand
        k2, l2 = self._frame(9.0, 5.0, 3.0)
        m_gt = estimate_norm(k2, CROP, "arcface", sar=1.0)
        k2_seen, l2_seen = k2.copy(), l2.copy()
        shove = np.array([13.0, -9.0], np.float32)
        k2_seen[[0, 3]] += shove
        hid = np.linalg.norm(fg.apply_affine(m1, l2) - fg.apply_affine(m1, k1[[0]]), axis=1) < 14
        hid |= np.linalg.norm(fg.apply_affine(m1, l2) - fg.apply_affine(m1, k1[[3]]), axis=1) < 14
        l2_seen[hid] += shove
        plain = estimate_norm(k2_seen, CROP, "arcface", sar=1.0)
        weighted = aligner.align(7, 2, k2_seen, l2_seen, plain, solve, CROP)
        self.assertGreater(_drift(plain, m_gt), 1.5)                       # the defect is real at this occlusion
        self.assertLess(_drift(weighted, m_gt), 1.5)

    def test_unoccluded_and_stale_evidence_return_the_callers_matrix_untouched(self):
        aligner = va.TrackAligner()
        k, l = self._frame()
        m = estimate_norm(k, CROP, "arcface", sar=1.0)
        aligner.note(3, 10, np.zeros((CROP, CROP), np.float32), m, k, l)
        self.assertIs(aligner.align(3, 11, k, l, m, None, CROP), m)        # nothing covered: solve never called
        occ = np.ones((CROP, CROP), np.float32)
        aligner.note(3, 11, occ, m, k, l)
        self.assertIs(aligner.align(3, 11 + va.MAX_GAP + 1, k, l, m, None, CROP), m)   # too old to count
        self.assertIs(aligner.align(None, 12, k, l, m, None, CROP), m)     # single image: no track

    def test_the_evidence_is_the_raw_occluder_map_not_the_composite_keep_mask(self):
        # _img_mask carries the mouth restore as "keep": fed to note() it would read every restored mouth as occluded.
        from roop.procmgr_masking import _stamp_occlusion_state
        k, l = self._frame()
        face = Face(kps=k, landmark_2d_106=l)
        occ, m = np.zeros((CROP, CROP), np.float32), estimate_norm(k, CROP, "arcface", sar=1.0)
        _stamp_occlusion_state(face, occ, m)
        self.assertIs(face['_occ_evidence'][0], occ)
        with open(os.path.join(APP, "roop", "ProcessMgr.py"), encoding="utf-8") as fh:
            src = fh.read()
        note = src.split("_va.TRACKS.note(", 1)[1].split("\n\n", 1)[0]
        self.assertIn("_occ_ev[0], _occ_ev[1]", note)
        self.assertNotIn("_img_mask", note)

    def test_estimate_norm_weights_of_one_are_bit_identical(self):
        k, _ = self._frame()
        np.testing.assert_array_equal(estimate_norm(k, CROP, "arcface", sar=1.0),
                                      estimate_norm(k, CROP, "arcface", sar=1.0, weights=np.ones(5)))


# ── gate 2 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _face(cx, cy, r, scale, colour):
    kps = np.array([[cx - 0.35 * r, cy - 0.2 * r], [cx + 0.35 * r, cy - 0.2 * r], [cx, cy + 0.1 * r],
                    [cx - 0.3 * r, cy + 0.45 * r], [cx + 0.3 * r, cy + 0.45 * r]], np.float32)
    geom = fg.pack([0, 0, 0, 1], scale, [cx, cy, 0], np.zeros(40), np.zeros(10), kps)
    f = Face(bbox=np.array([cx - r, cy - r, cx + r, cy + r], np.float32), kps=kps, det_score=0.9, _geom=geom)
    f['colour'] = colour
    return f


def _scene(faces, shape=(480, 640, 3)):
    """Each face painted as its claim ellipse in its own colour, far to near (the near one on top)."""
    img = np.zeros(shape, np.uint8)
    for f in sorted(faces, key=lambda f: float(f['_geom'][4])):
        cv2.fillPoly(img, [face_overlap._claim_polygon(f)], f['colour'])
    return img


RED, BLUE = (0, 0, 255), (255, 0, 0)


def _has(img, colour):
    return int(np.all(np.abs(img.astype(int) - np.array(colour)) < 40, axis=2).sum())


class _ColourRec:
    """A recogniser whose identity is the colour mix of the 112 crop it is shown (what insightface's get() does,
    cropped the same way): the plain crop of a face in contact mixes both people, an isolated one should not."""
    def get(self, img, face):
        from insightface.utils import face_align
        crop = face_align.norm_crop(img, landmark=face.kps, image_size=112).astype(np.float32)
        v = np.array([crop[..., 2].mean(), crop[..., 0].mean(), 1e-3])
        face['embedding'] = v / np.linalg.norm(v)
        return face['embedding']


class OverlapIsolation(unittest.TestCase):
    def setUp(self):
        self.near = _face(300, 240, 90, 2.0, RED)        # larger weak-perspective scale = nearer the camera
        self.far = _face(390, 230, 85, 1.0, BLUE)
        self.faces = [self.far, self.near]
        self.img = _scene(self.faces)

    def test_degenerate_detection_has_no_ownership_claim(self):
        for bbox in ([300, 150, 300, 330], [210, 240, 390, 240], [210, 150, np.inf, 330]):
            self.near.bbox = np.asarray(bbox)
            self.assertIsNone(face_overlap.ownership_regions(self.faces, self.img.shape))
            self.assertIsNone(face_overlap.build_regions(self.faces, self.img.shape))

    def test_each_face_crop_holds_none_of_the_other_face(self):
        regions = face_overlap.ownership_regions(self.faces, self.img.shape)
        self.assertEqual(sorted(regions), [0, 1])
        for i, own, other in ((0, BLUE, RED), (1, RED, BLUE)):
            crop, m = face_util.align_crop(self.img, self.faces[i].kps, 112, mode="arcface")
            self.assertGreater(_has(crop, other), 50, "the plain crop is contaminated (else this proves nothing)")
            iso = face_overlap.isolate_crop(crop, regions[i], m)
            self.assertEqual(_has(iso, other), 0, i)                  # 0 cross-face pixels into the mask / ArcFace
            self.assertGreater(_has(iso, own), 0.5 * _has(crop, own), i)

    def test_the_nearer_face_owns_the_shared_pixels(self):
        regions = face_overlap.ownership_regions(self.faces, self.img.shape)
        x, y = 345, 235                                               # inside both claims
        self.assertGreater(regions[1].own[y - regions[1].y0, x - regions[1].x0], 0.99)
        self.assertLess(regions[0].own[y - regions[0].y0, x - regions[0].x0], 0.01)

    def test_reembedding_replaces_the_plain_embedding_and_separates_the_identities(self):
        rec = _ColourRec()
        for f in self.faces:
            rec.get(self.img, f)
        plain = float(np.dot(self.faces[0]['embedding'], self.faces[1]['embedding']))
        fa = mock.Mock(models={'recognition': rec})
        with mock.patch.object(face_util, "lease_face_analyser", lambda: contextlib.nullcontext(fa)):
            regions = face_util._isolate_and_reembed(self.img, self.faces)
        self.assertIsNotNone(regions)
        self.assertTrue(all(f.get('_emb_isolated') for f in self.faces))
        isolated = float(np.dot(self.faces[0]['embedding'], self.faces[1]['embedding']))
        self.assertLess(isolated, plain - 0.2, (plain, isolated))
        self.assertGreater(self.faces[1]['embedding'][0], 0.99)      # the near face reads pure red
        e = self.faces[0]['embedding']                               # the far face: blue + the neutral fill's grey
        self.assertGreater(e[1] - e[0], 0.6, e)

    def test_disjoint_faces_short_circuit(self):
        apart = [_face(120, 240, 60, 1.0, RED), _face(520, 240, 60, 1.0, BLUE)]
        self.assertIsNone(face_overlap.ownership_regions(apart, (480, 640, 3)))
        with mock.patch.object(face_util, "lease_face_analyser", side_effect=AssertionError("no recogniser call")):
            self.assertIsNone(face_util._isolate_and_reembed(np.zeros((480, 640, 3), np.uint8), apart))
        t = time.perf_counter()
        for _ in range(200):
            face_overlap.ownership_regions(apart, (480, 640, 3))
        self.assertLess((time.perf_counter() - t) / 200, 1e-3)       # two ellipses + rectangle tests, nothing raster


# ── gate 3 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _pose(yaw=0.0, pitch=0.0):
    a, b = math.radians(-yaw), math.radians(pitch)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return ry @ rx


@unittest.skipUnless(_HAVE_MESH, "3DDFA_V2 BFM files not installed")
class PoseGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = td.Mesh(td.load_pickle(os.path.join(td.model_dir(), td.BFM_FILE)),
                           td.load_pickle(os.path.join(td.model_dir(), td.TRI_FILE)))

    def _geometry(self, yaw, pitch=0.0):
        r = _pose(yaw, pitch)
        s, t = 2.5e-3, np.array([320.0, 240.0, 0.0])
        kp = td.frame_points(self.mesh, r, s, t, np.zeros(40), np.zeros(10), self.mesh.kp_rows)
        kps = np.stack([kp[36:42].mean(0), kp[42:48].mean(0), kp[30], kp[48], kp[54]])
        packed = fg.pack(fg.quat_from_matrix(r), s, t, np.zeros(40), np.zeros(10), kps)
        return fg.FaceGeometry.build(packed, kps, self.mesh, CROP, "arcface", (480, 640), sar=1.0)

    def _assert_c1_monotone(self, f, rising, name):
        f = np.asarray(f, np.float64)
        d1 = np.diff(f)
        self.assertTrue((d1 >= -1e-9).all() if rising else (d1 <= 1e-9).all(), (name, f.round(3)))
        # h = 0.25 deg: a smoothstep over >= 20 deg moves <= 0.02 per step and bends <= 0.002; a step or a kink
        # (a slope change of ~0.03 / deg) breaks one of the two by an order of magnitude
        self.assertLess(float(np.abs(d1).max()), 0.03, name)
        self.assertLess(float(np.abs(np.diff(d1)).max()), 0.003, name)
        self.assertAlmostEqual(f[0], 0.0 if rising else 1.0, places=9, msg=name)
        self.assertGreater(abs(f[-1] - f[0]), 0.9, name)

    def test_yaw_sweep_is_c1_and_monotone(self):
        yaws = np.arange(0.0, 80.0 + 1e-9, 0.25)
        damp, eye_far, eye_near, mouth = [], [], [], []
        for y in yaws:
            g = self._geometry(float(y))
            rows, a = g.far_eye_amount()
            if y > 0:
                self.assertEqual(list(rows), list(fg.EYE_R))     # +yaw turns the image-right eye away
            damp.append(a)
            gl, gr = g.eye_restore_gates()
            eye_far.append(gr)
            eye_near.append(gl)
            mouth.append(g.mouth_restore_gate())
        self._assert_c1_monotone(damp, True, "far-eye damping")
        self._assert_c1_monotone(eye_far, False, "far-eye restore")
        self._assert_c1_monotone(eye_near, False, "near-eye restore")
        self._assert_c1_monotone(mouth, False, "mouth restore")

    def test_damping_sits_on_the_far_eye_and_frontal_faces_are_untouched(self):
        g0 = self._geometry(0.0)
        self.assertIsNone(g0.far_eye_damping(512))
        self.assertEqual((g0.eye_restore_gates(), g0.mouth_restore_gate()), ((1.0, 1.0), 1.0))
        g = self._geometry(65.0)
        d = g.far_eye_damping(512)
        k = 512.0 / CROP
        far = fg.apply_affine(g.M_frame_to_crop, g.kps_68_2d[list(fg.EYE_R)]).mean(0) * k
        near = fg.apply_affine(g.M_frame_to_crop, g.kps_68_2d[list(fg.EYE_L)]).mean(0) * k
        self.assertGreater(float(d[int(far[1]), int(far[0])]), 0.8)
        self.assertLess(float(d[int(near[1]), int(near[0])]), 0.05)

    def test_pitch_alone_fades_the_restores(self):
        self.assertEqual(self._geometry(0.0, 45.0).mouth_restore_gate(), 0.0)


# ── gate 4 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
class LipsyncYield(unittest.TestCase):
    def _globals(self, enabled, fallback=""):
        return mock.patch.multiple(roop.globals, lipsync_enabled=enabled, mouth_custody_fallback=fallback,
                                   create=True)

    def test_inner_mouth_restore_steps_aside_for_lipsync(self):
        from roop import oral_cavity
        frame = np.zeros((64, 64, 3), np.uint8)
        face = Face(bbox=np.array([0, 0, 64, 64], np.float32), kps=np.zeros((5, 2), np.float32))
        with self._globals(True), mock.patch.object(oral_cavity, "detect_oral_cavity_mask",
                                                    side_effect=AssertionError("restore ran under lip-sync")):
            self.assertIs(oral_cavity.reconstruct_inner_mouth_geometry(frame, frame, face, viseme_openness=0.9),
                          frame)
        # without lip-sync, and on the silent-video fallback, the restore runs (the guard is not vacuous)
        for enabled, fallback in ((False, ""), (True, "no usable driving audio")):
            with self._globals(enabled, fallback), mock.patch.object(
                    oral_cavity, "detect_oral_cavity_mask", return_value=(None, {})) as det:
                oral_cavity.reconstruct_inner_mouth_geometry(frame, frame, face)
                det.assert_called_once()

    def test_original_mouth_restore_steps_aside_in_the_enhancer_chain(self):
        from roop.pipeline_manager import PipelineManager
        pm = PipelineManager.__new__(PipelineManager)
        pm.anatomical_engine = mock.Mock()
        pm.anatomical_engine.process_enhanced_crop.return_value = (None, {})
        for enabled, fallback, expect in ((True, "", False), (False, "", True), (True, "no audio", True)):
            with self._globals(enabled, fallback):
                pm.process_enhancer_crop(None, None, None, restore_original_mouth=True)
            self.assertIs(pm.anatomical_engine.process_enhanced_crop.call_args.kwargs["restore_original_mouth"],
                          expect, (enabled, fallback))

    def test_the_four_settings_default_on(self):
        from roop.ProcessOptions import ProcessOptions
        import yaml
        cfg = yaml.safe_load(open(os.path.join(APP, "default_config.yaml"), encoding="utf-8"))
        for key, on in (("occlusion_weighted_alignment", True), ("pre_recognition_overlap_isolation", "auto"),
                        ("pose_gated_far_eye_damping", True), ("pose_gated_anatomical_restores", True)):
            self.assertEqual(cfg[key], on, key)
            self.assertEqual(getattr(roop.globals, key), on, key)
        opts = ProcessOptions({}, 0.6, 0.85, "all", 0, "", None, 1, 128, False, False)
        self.assertTrue(opts.occlusion_weighted_alignment and opts.pose_gated_far_eye_damping
                        and opts.pose_gated_anatomical_restores)
        self.assertEqual(opts.pre_recognition_overlap_isolation, "auto")

    def test_nan_embeddings_boxes_and_keypoints_stay_finite(self):
        from roop import identity_manager as im, visibility_alignment as va

        nan_emb = np.array([1.0, float("nan"), 0.0], np.float32)
        ok_emb = np.array([1.0, 0.0, 0.0], np.float32)
        self.assertEqual(im.cosine_similarity(nan_emb, ok_emb), 0.0)
        self.assertEqual(im.bbox_iou([0.0, 0.0, float("nan"), 10.0], [0.0, 0.0, 10.0, 10.0]), 0.0)
        self.assertEqual(im.generalized_iou([0.0, 0.0, float("inf"), 10.0], [0.0, 0.0, 10.0, 10.0]), 0.0)
        bad_kps = np.array([[0.0, 0.0], [float("nan"), 1.0]], np.float32)
        dst_kps = np.array([[0.0, 0.0], [1.0, 1.0]], np.float32)
        self.assertIsNone(va.weighted_similarity(bad_kps, dst_kps))


if __name__ == "__main__":
    unittest.main()
