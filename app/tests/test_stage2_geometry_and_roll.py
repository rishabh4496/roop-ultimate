"""Stage 2 3-D face geometry (roop/geometry) and roll pre-orientation (face_util._preorient_faces).

The brief's verification gate:
  1. SO(3) / quaternion interpolation wraps across +-180 degrees of roll without spinning or gimbal lock;
  2. faces rolled 0 / 45 / 90 / 180 / 270 degrees come back with exact left / right labels, < 0.1 px through the
     one composed affine (and, on a real frame, re-landmarked within the detector's own accuracy);
  3. extreme profiles (|yaw| 60-85) keep every pixel of the swap alpha inside the silhouette, and the
     self-occlusion grows monotonically with yaw;
  4. the TensorRT FP16 regressor runs batch 1 / 2 / 4 at < 1.5 ms per face (RTX 4070).
Gates 1-2 and the stage-cache / trajectory checks need nothing; 3 needs the BFM files; 4 and the real-frame half of 2
need the GPU, the weights and the fixture clip.
"""
import math
import os
import re
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

sys.path.insert(0, os.path.join(APP, "tests"))
import fixtures                                                            # noqa: E402
from roop.geometry import face_geometry as fg                              # noqa: E402
from roop.geometry import tddfa3d_trt as td                                # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)
_HAVE_MESH = all(os.path.isfile(os.path.join(td.model_dir(), n)) for n in (td.BFM_FILE, td.TRI_FILE))


def _pose(yaw=0.0, pitch=0.0, roll=0.0):
    """R = Rz(roll) Ry(-yaw) Rx(pitch), face_geometry's convention."""
    a = math.radians(-yaw)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    b = math.radians(pitch)
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return fg.rot_z(roll) @ ry @ rx


def _angle(r1, r2):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r1.T @ r2) - 1.0) / 2.0))))


# ── gate 1 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
class RotationMath(unittest.TestCase):
    def test_slerp_takes_the_short_way_across_180_degrees_of_roll(self):
        q0, q1 = fg.quat_from_matrix(fg.rot_z(170.0)), fg.quat_from_matrix(fg.rot_z(-170.0))
        path = [fg.matrix_from_quat(fg.slerp(q0, q1, t)) for t in np.linspace(0.0, 1.0, 21)]
        steps = [_angle(a, b) for a, b in zip(path, path[1:])]
        np.testing.assert_allclose(steps, 1.0, atol=1e-6)              # 20 degrees in 20 equal steps, no 340-degree spin
        self.assertAlmostEqual(abs(fg.euler_deg(path[10])[2]), 180.0, places=5)

    def test_slerp_is_uniform_through_gimbal_lock(self):
        # yaw 89 -> 91 with a roll change: Euler pitch/roll are degenerate here, the rotation path is not
        ra, rb = _pose(yaw=89.0, roll=-30.0), _pose(yaw=91.0, pitch=10.0, roll=60.0)
        qa, qb = fg.quat_from_matrix(ra), fg.quat_from_matrix(rb)
        path = [fg.matrix_from_quat(fg.slerp(qa, qb, t)) for t in np.linspace(0.0, 1.0, 11)]
        steps = [_angle(a, b) for a, b in zip(path, path[1:])]
        np.testing.assert_allclose(steps, _angle(ra, rb) / 10.0, rtol=1e-6)

    def test_quaternion_and_matrix_round_trip_and_stay_on_so3(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            r = fg.project_so3(rng.normal(size=(3, 3)))
            self.assertAlmostEqual(np.linalg.det(r), 1.0, places=9)
            q = fg.quat_from_matrix(r)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=12)
            self.assertGreaterEqual(q[3], 0.0)
            np.testing.assert_allclose(fg.matrix_from_quat(q), r, atol=1e-9)

    def test_euler_telemetry_follows_the_pose_convention(self):
        for yaw, pitch, roll in ((30, 0, 0), (-50, 10, 5), (10, -20, 170)):
            np.testing.assert_allclose(fg.euler_deg(_pose(yaw, pitch, roll)), (yaw, pitch, roll), atol=1e-9)
        nose = _pose(yaw=40.0) @ np.array([0.0, 0.0, -1.0])            # the nose points at the camera (-z) when frontal
        self.assertGreater(nose[0], 0.0)                                # +yaw: toward the viewer's right

    def test_euler_keeps_the_pose_branch_through_yaw_90(self):
        for yaw in (-120.0, -90.1, -89.9, 89.9, 90.1, 120.0):
            for pitch in (-25.0, 15.0):
                for roll in (-170.0, 40.0, 170.0):
                    expected = (yaw, pitch, roll)
                    np.testing.assert_allclose(fg.euler_deg(_pose(*expected)), expected, atol=1e-8)

    def test_packed_state_interpolates_on_the_rotation(self):
        kps = ARC * 3
        va = fg.pack(fg.quat_from_matrix(fg.rot_z(170.0)), 2.0, [10, 20, 0], np.zeros(40), np.zeros(10), kps)
        vb = fg.pack(fg.quat_from_matrix(fg.rot_z(-170.0)), 4.0, [30, 40, 0], np.ones(40), np.ones(10), kps)
        mid = fg.unpack(fg.interpolate_packed(va, vb, 0.5))
        self.assertAlmostEqual(abs(fg.euler_deg(fg.matrix_from_quat(mid[0]))[2]), 180.0, places=4)
        self.assertAlmostEqual(mid[1], 3.0, places=5)
        np.testing.assert_allclose(mid[3], 0.5, atol=1e-6)

    def test_smoothstep_is_c1_and_no_hard_yaw_threshold_exists(self):
        x = np.linspace(-1.0, 2.0, 3001)
        y = fg.smoothstep(0.0, 1.0, x)
        d = np.gradient(y, x)
        self.assertLess(np.abs(np.diff(d)).max(), 0.01)                # no jump in the slope anywhere
        src = "".join(open(os.path.join(APP, "roop", "geometry", n), encoding="utf-8").read()
                      for n in ("face_geometry.py", "tddfa3d_trt.py"))
        self.assertIsNone(re.search(r"if\s+abs\((yaw|pitch)[^)]*\)\s*[<>]", src))


# ── gate 2 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _rolled(theta, scale=2.0, centre=(300.0, 260.0)):
    m = cv2.getRotationMatrix2D((56.0, 72.0), -theta, scale)          # clockwise on screen for +theta
    m[:, 2] += np.asarray(centre) - np.array([56.0, 72.0])
    return fg.apply_affine(m, ARC)


def _screen_order(kps):
    """What an upright-trained detector reports for a rolled face: each pair in screen-x order."""
    k = kps.copy()
    for i, j in ((0, 1), (3, 4)):
        if k[i, 0] > k[j, 0]:
            k[[i, j]] = k[[j, i]]
    return k


class _Face(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


@pytest.mark.parametrize("bad_value", [0.0, np.nan, np.inf])
def test_invalid_regressor_row_keeps_healthy_face(bad_value, monkeypatch):
    face = _Face(bbox=[20, 30, 100, 115], kps=ARC)
    bad_face = _Face(face)
    mesh = mock.Mock(kp_rows=np.arange(68))
    vertices = np.zeros((68, 3))
    for rows, value in zip((slice(36, 42), slice(42, 48), 30, 48, 54), ARC):
        vertices[rows, :2] = value
    mesh.vertices.return_value = vertices
    model = object.__new__(td.TDDFA)
    model.mesh = mesh
    initial = td.roi_window(face)
    refined = td.landmark_window(vertices[:, :2], fg.roll_from_kps(ARC))

    def row(window):
        s = np.linalg.norm(window[0, :2])
        x, y = window[:, 2]
        result = np.zeros(62)
        result[:12] = [s, 0, 0, x + 1, 0, s, 0, td.INPUT - y, 0, 0, s, 0]
        return result

    healthy = row(initial)
    broken = healthy.copy()
    broken[:3] = bad_value
    regress = mock.Mock(side_effect=[np.stack([broken, healthy]), row(refined)[None]])
    monkeypatch.setattr(model, "regress", regress)
    with np.errstate(all="raise"):
        assert model.fit(np.zeros((128, 128, 3), np.uint8), [bad_face, face]) == 1
    assert [len(call.args[0]) for call in regress.call_args_list] == [2, 1]
    assert bad_face["_geom"].size == 0
    assert fg.valid_packed(face["_geom"])


@pytest.mark.parametrize("bbox", [[20, 30, 20, 115], [20, 30, 100, 30], [20, 30, np.inf, 115]])
def test_invalid_box_and_empty_frame_never_invoke_regressor(bbox):
    model = object.__new__(td.TDDFA)
    frame = np.zeros((128, 128, 3), np.uint8)
    assert model.fit(frame, []) == 0
    assert model.fit(frame, [_Face(bbox=bbox, kps=ARC)]) == 0


def test_regress_chunks_large_crowds_to_trt_max_batch():
    import threading

    seen = []

    def fake_run(_out, feeds):
        arr = next(iter(feeds.values()))
        seen.append(len(arr))
        assert len(arr) <= 8
        return [np.ones((len(arr), 62), np.float32)]

    model = object.__new__(td.TDDFA)
    model.batched = True
    model._max_batch = 8
    model.input_name = "input"
    model._lock = threading.Lock()
    model.std = np.ones(62, np.float32)
    model.mean = np.zeros(62, np.float32)
    model.session = mock.Mock(run=mock.Mock(side_effect=fake_run))

    out = model.regress(np.zeros((12, td.INPUT, td.INPUT, 3), np.uint8))
    assert seen == [8, 4]
    assert out.shape == (12, 62)
    assert model.regress(np.zeros((0, td.INPUT, td.INPUT, 3), np.uint8)).shape == (0, 62)


@pytest.mark.parametrize("quat", [[0, 0, 0, 0], [np.nan, 0, 0, 1], [0, np.inf, 0, 1]])
def test_invalid_checkpoint_pose_falls_back_to_2d(quat, monkeypatch):
    from roop.trajectory_cache import _geometry_observation

    face = _Face(kps=ARC, _geom=fg.pack(quat, 1, [0, 0, 0], np.zeros(40), np.zeros(10), ARC))
    monkeypatch.setattr(td, "get_regressor", mock.Mock(side_effect=AssertionError("model should not load")))
    assert td.geometry_for(face, (128, 128), 128, "arcface") is None
    assert _geometry_observation(face) is None


def test_application_cleanup_releases_the_shared_3dmm_session(monkeypatch):
    from roop import core

    monkeypatch.setattr(td, "_STATE", {"model": object(), "tried": True})
    core.release_resources()
    assert td._STATE == {"model": None, "tried": False}


class RollPreOrientation(unittest.TestCase):
    ANGLES = (0.0, 45.0, 90.0, 180.0, 270.0)

    def test_roll_is_read_from_the_eye_mouth_axis_whatever_the_labels(self):
        for theta in self.ANGLES:
            truth = _rolled(theta)
            got = fg.roll_from_kps(_screen_order(truth)) - fg.roll_from_kps(ARC)    # the template leans 0.32 degrees
            self.assertAlmostEqual((got - theta + 180.0) % 360.0 - 180.0, 0.0, places=6, msg=theta)

    def test_relabelling_recovers_the_semantic_eye_order(self):
        for theta in self.ANGLES:
            truth = _rolled(theta)
            np.testing.assert_array_equal(fg.upright_order_kps(_screen_order(truth)), truth.astype(np.float32),
                                          err_msg=str(theta))

    def test_the_upright_window_round_trips_below_a_tenth_of_a_pixel(self):
        for theta in self.ANGLES:
            truth = _rolled(theta)
            w = fg.upright_window(truth.mean(0), 300.0, theta, 256)
            up = fg.apply_affine(w, truth)
            # upright in the window: the eye -> mouth axis leans exactly as the template's does
            self.assertAlmostEqual(fg.roll_from_kps(up), fg.roll_from_kps(ARC), places=9)
            self.assertLess(up[0, 0], up[1, 0])
            back = fg.apply_affine(fg.invert_affine(w), up)
            self.assertLess(np.abs(back - truth).max(), 0.1)

    def test_redetection_on_the_upright_window_maps_back_through_one_affine(self):
        from roop import face_util
        for theta in self.ANGLES:
            truth = _rolled(theta)
            face = _Face(kps=_screen_order(truth).astype(np.float32), det_score=np.float32(0.9),
                         bbox=np.r_[truth.min(0) - 40, truth.max(0) + 40].astype(np.float32))

            def fake_detect(win, *a, **k):          # an upright-trained detector, reading the window it was given
                side = win.shape[0]
                w = fg.upright_window(truth.mean(0), 2.0 * float(max(face.bbox[2] - face.bbox[0],
                                                                       face.bbox[3] - face.bbox[1])),
                                      fg.roll_from_kps(face.kps), side)
                return [_Face(kps=fg.apply_affine(w, truth).astype(np.float32), det_score=np.float32(0.95),
                              bbox=np.zeros(4, np.float32))]

            frame = np.zeros((600, 600, 3), np.uint8)
            with mock.patch.object(face_util, "_detect_faces_raw", fake_detect):
                out = face_util._preorient_faces(frame, [face])[0]
            err = np.abs(np.asarray(out.kps, np.float64) - truth).max()
            self.assertLess(err, 0.1, theta)
            np.testing.assert_array_equal(out.bbox, face.bbox)          # the frame box is kept
            if theta:
                self.assertIn("_roll_pre_rot", out)

    def test_an_upright_confident_face_is_untouched(self):
        from roop import face_util
        face = _Face(kps=ARC.astype(np.float32), det_score=np.float32(0.9), bbox=np.array([0, 0, 112, 112], np.float32))
        with mock.patch.object(face_util, "_detect_faces_raw", side_effect=AssertionError("must not re-detect")):
            self.assertIs(face_util._preorient_faces(np.zeros((112, 112, 3), np.uint8), [face])[0], face)


# ── gate 3 ───────────────────────────────────────────────────────────────────────────────────────────────────────────
@unittest.skipUnless(_HAVE_MESH, "3DDFA_V2 BFM files not installed")
class ProfileSilhouette(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = td.Mesh(td.load_pickle(os.path.join(td.model_dir(), td.BFM_FILE)),
                           td.load_pickle(os.path.join(td.model_dir(), td.TRI_FILE)))

    def _geometry(self, yaw, pitch=0.0, full=True, roll=0.0):
        r = _pose(yaw, pitch, roll)
        s, t = 2.5e-3, np.array([320.0, 240.0, 0.0])               # a ~250 px face in a 640 x 480 frame
        kp = td.frame_points(self.mesh, r, s, t, np.zeros(40), np.zeros(10), self.mesh.kp_rows)
        kps = np.stack([kp[36:42].mean(0), kp[42:48].mean(0), kp[30], kp[48], kp[54]])
        packed = fg.pack(fg.quat_from_matrix(r), s, t, np.zeros(40), np.zeros(10), kps)
        return fg.FaceGeometry.build(packed, kps, self.mesh, 256, "arcface", (480, 640), sar=1.0, full=full), kps

    def test_extreme_profiles_keep_every_alpha_pixel_inside_the_silhouette(self):
        from roop.procmgr_masking import MaskingMixin
        for yaw in (60, 65, 70, 75, 80, 85, -60, -70, -85):
            geo, _ = self._geometry(yaw)
            self.assertEqual(geo.silhouette_weight(), 1.0)
            # crop space: the worst matte there is (the whole crop) times the clamp
            alpha = 1.0 - geo.silhouette_weight() * (1.0 - geo.silhouette_keep_at())
            self.assertEqual(int(((alpha > 0) & (geo.silhouette_mask == 0)).sum()), 0, yaw)
            self.assertGreater(float(alpha[geo.silhouette_mask > 0].mean()), 0.5, yaw)
            # frame space, through the paste's own clamp on a full-frame matte canvas
            matte = np.ones((480, 640), np.float32)
            MaskingMixin._silhouette_clamp(matte, geo, 0, 0)
            sil = cv2.warpAffine(geo.silhouette_mask, np.array(geo.M_crop_to_frame), (640, 480),
                                 flags=cv2.INTER_NEAREST)
            self.assertEqual(int(((matte > 0) & (sil == 0)).sum()), 0, yaw)

    def test_frontal_faces_are_not_clamped_and_align_exactly_like_estimate_norm(self):
        from roop.face_util import estimate_norm
        for yaw in (0.0, 15.0, -25.0, 30.0):
            geo, kps = self._geometry(yaw, full=False)
            self.assertIsNone(geo.silhouette_keep_at() if abs(yaw) <= fg.SIL_YAW0 else None)
            np.testing.assert_array_equal(geo.M_frame_to_crop,
                                          estimate_norm(kps.astype(np.float32), 256, "arcface", sar=1.0))

    def test_self_occlusion_is_smooth_and_monotonic_in_yaw(self):
        # The silhouette is the VISIBLE surface, so what the z-buffer hides shows in the landmarks it sampled: the
        # far-side landmarks fade out monotonically as the head turns, the near side stays visible, and the map
        # inside the silhouette has no single-cell speckle.
        far = list(range(9, 17)) + list(range(22, 27)) + list(range(42, 48))     # +yaw turns the image-right side away
        near = list(range(0, 8)) + list(range(17, 22)) + list(range(36, 42))
        far_vis, near_vis = [], []
        for yaw in range(0, 90, 5):
            geo, _ = self._geometry(float(yaw))
            occ, sil = geo.self_occlusion_mask, geo.silhouette_mask > 0
            self.assertTrue(np.isfinite(occ).all() and occ.min() >= 0.0 and occ.max() <= 1.0)
            gy, gx = np.gradient(occ)
            inner = cv2.erode(sil.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            self.assertLess(float(np.hypot(gx, gy)[inner].mean()), 0.02, yaw)
            far_vis.append(float(geo.landmark_visibility[far].mean()))
            near_vis.append(float(geo.landmark_visibility[near].mean()))
        # monotone to 0.01 (one landmark's worth of z-buffer noise); frontal jaw-contour points already graze
        self.assertTrue(all(b <= a + 0.01 for a, b in zip(far_vis, far_vis[1:])), far_vis)
        self.assertGreater(far_vis[0], 0.6)
        self.assertLess(far_vis[-1], 0.05)
        self.assertGreater(min(near_vis), 0.6, near_vis)

    def test_alignment_on_a_profile_keeps_the_face_scale(self):
        # naive 5-point Umeyama blows a turned face up (the anchors bunch together); the 3-D template does not
        from roop.face_util import estimate_norm
        geo0, _ = self._geometry(0.0)
        geo, kps = self._geometry(70.0)
        scale = lambda m: math.hypot(m[0][0], m[1][0])                # noqa: E731
        naive = estimate_norm(kps.astype(np.float32), 256, "arcface", sar=1.0)
        self.assertLess(abs(scale(geo.M_frame_to_crop) / scale(geo0.M_frame_to_crop) - 1.0),
                        abs(scale(naive) / scale(geo0.M_frame_to_crop) - 1.0))

    def test_alignment_stays_continuous_through_yaw_90_with_roll(self):
        before, _ = self._geometry(89.9, pitch=10.0, roll=40.0, full=False)
        after, _ = self._geometry(90.1, pitch=10.0, roll=40.0, full=False)
        self.assertLess(float(np.abs(before.M_frame_to_crop - after.M_frame_to_crop).max()), 2.0)


# ── cache / trajectory ───────────────────────────────────────────────────────────────────────────────────────────────
class Serialisation(unittest.TestCase):
    def test_packed_state_survives_the_stage2_face_table(self):
        from roop import stage_cache as sc
        from roop.typing import Face
        good = fg.pack(fg.quat_from_matrix(_pose(40, 5, 10)), 2.0, [1, 2, 0], np.arange(40), np.arange(10), ARC)
        faces = {0: [Face(bbox=np.zeros(4, np.float32), kps=ARC.astype(np.float32), _geom=good)],
                 1: [Face(bbox=np.zeros(4, np.float32), kps=ARC.astype(np.float32), _geom=td.FIT_FAILED)]}
        path = os.path.join(tempfile.mkdtemp(), "s2.npz")
        with sc.SidecarWriter(path) as w:
            block = sc.write_faces(w, faces, 0)
            w.json(sc.META_MEMBER, {"format": sc.FORMAT_NAME, "version": sc.FORMAT_VERSION})
        r = sc.SidecarReader(path)
        try:
            back = sc.read_faces(r, block, 0, 2, 0)
        finally:
            r.close()
        np.testing.assert_array_equal(back[0][0]["_geom"], good)
        self.assertEqual(np.size(back[1][0]["_geom"]), 0)

    def test_trajectory_pose_column_reads_the_3dmm_rotation(self):
        from roop import trajectory_cache as tc
        from roop.typing import Face
        r = _pose(35.0, -10.0, 20.0)
        packed = fg.pack(fg.quat_from_matrix(r), 2.0, [0, 0, 0], np.zeros(40), np.zeros(10), ARC)
        faces = {0: [Face(bbox=np.zeros(4, np.float32), kps=ARC.astype(np.float32), _track_id=1, _geom=packed),
                     Face(bbox=np.zeros(4, np.float32), kps=ARC.astype(np.float32) + 200, _track_id=2)]}
        rows = tc.TrajectoryCache.build(faces).rows
        np.testing.assert_allclose(rows["pose"][0], (35.0, -10.0, 20.0), atol=1e-3)
        self.assertTrue(np.isnan(rows["pose"][1]).all())

    def test_missing_weights_leave_the_2d_path(self):
        with mock.patch.object(td, "model_dir", return_value=tempfile.mkdtemp()), \
                mock.patch.dict(td._STATE, {"model": None, "tried": False}), \
                mock.patch("roop.globals.use_3dmm_geometry", True, create=True):
            from roop.typing import Face
            face = Face(bbox=np.array([0, 0, 112, 112], np.float32), kps=ARC.astype(np.float32))
            self.assertEqual(td.fit_faces(np.zeros((112, 112, 3), np.uint8), [face]), 0)
            self.assertIsNone(td.geometry_for(face, (112, 112), 128, "arcface"))


# ── gate 4 + the real-frame half of gate 2 ───────────────────────────────────────────────────────────────────────────
def _trt_regressor():
    import roop.globals as g
    from roop.core import decode_execution_providers
    if not os.path.isfile(os.path.join(td.model_dir(), td.ONNX_FILE)):
        pytest.skip("3DDFA_V2 weights not installed")
    try:
        import onnxruntime as ort
        if "TensorrtExecutionProvider" not in ort.get_available_providers():
            pytest.skip("no TensorRT")
    except ImportError:
        pytest.skip("no onnxruntime")
    g.execution_providers = decode_execution_providers(["tensorrt"])
    g.use_3dmm_geometry = True
    td.release()
    model = td.get_regressor()
    if model is None or "TensorrtExecutionProvider" not in model.session.get_providers():
        pytest.skip("the regressor did not come up on TensorRT")
    return model


@pytest.mark.gpu
def test_gate4_dynamic_batch_runs_under_1_5_ms_per_face():
    model = _trt_regressor()
    assert model.batched
    rng = np.random.default_rng(1)
    crops = rng.integers(0, 255, (4, 120, 120, 3), dtype=np.uint8)
    single = np.concatenate([model.regress(crops[i:i + 1]) for i in range(4)])
    for n in (1, 2, 4):
        out = model.regress(crops[:n])
        assert out.shape == (n, 62) and np.isfinite(out).all()
        np.testing.assert_allclose(out, single[:n], rtol=1e-2, atol=1e-2 * float(np.abs(single).max()))
        for _ in range(20):
            model.regress(crops[:n])
        calls = []
        for _ in range(100):                      # median per call: a full-suite run stalls the odd call on the host
            t0 = time.perf_counter()
            model.regress(crops[:n])
            calls.append(time.perf_counter() - t0)
        per_face = float(np.median(calls)) / n * 1e3
        print(f"batch {n}: {per_face:.3f} ms/face")
        assert per_face < 1.5, (n, per_face)


@pytest.mark.gpu
def test_gate2_real_face_rolled_comes_back_with_exact_labels():
    clip = fixtures.clip("angle.mp4")
    if not clip or not os.path.isfile(str(clip)):
        pytest.skip("angle.mp4 fixture not on this machine")
    _trt_regressor()
    import roop.globals as g
    from roop import face_util
    cap = cv2.VideoCapture(str(clip))
    ok, frame = cap.read()
    cap.release()
    assert ok
    frame = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    g.auto_roll_recovery = True
    k0 = np.asarray(face_util.get_all_faces(frame)[0].kps, np.float64)
    half = 240
    c = k0.mean(0)
    sq = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
    sq = sq[int(c[1]):int(c[1]) + 2 * half, int(c[0]):int(c[0]) + 2 * half]
    k0 = k0 - (np.floor(c) - half)
    for theta in (0, 45, 90, 180, 270):
        m = cv2.getRotationMatrix2D((half, half), -theta, 1.0)
        faces = face_util.get_all_faces(cv2.warpAffine(sq, m, (2 * half, 2 * half)))
        assert faces, theta
        truth = fg.apply_affine(m, k0)
        f = min(faces, key=lambda x: np.linalg.norm(np.asarray(x.kps).mean(0) - half))
        err = np.linalg.norm(np.asarray(f.kps, np.float64) - truth, axis=1)
        swapped = np.linalg.norm(np.asarray(f.kps, np.float64)[[1, 0, 2, 4, 3]] - truth, axis=1)
        assert err.mean() < swapped.mean(), theta                     # the labels are the right way round
        assert err.max() < 8.0, (theta, err)                          # the detector's own accuracy (2-5 px upright)
        geo = td.geometry_for(f, (2 * half, 2 * half), 256, "arcface")
        assert geo is not None, theta
        assert abs((geo.roll_deg - theta + 180.0) % 360.0 - 180.0) < 6.0, (theta, geo.roll_deg)
