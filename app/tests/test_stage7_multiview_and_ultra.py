"""Stage 7: continuous multi-view source identity, and the opt-in Ultra Photoreal refiner.

Embeddings, poses and the refiner backend are synthetic: what is asserted is the arithmetic (continuity,
bit-for-bit single-face bypass, clamp) and the custody (OFF does nothing, ON/OFF returns its GPU memory).
No diffusion model ships, so no test here says anything about a model's picture quality.
"""

import math
import os
import sys
import time
import unittest

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import pytest
pytestmark = pytest.mark.gpu        # imports insightface/the ML stack, like its siblings

from insightface.app.common import Face                                   # noqa: E402

import roop.globals                                                       # noqa: E402
import roop.tile_diffusion as td                                          # noqa: E402
from roop import identity_manager as im                                   # noqa: E402
from roop.FaceSet import FaceSet                                          # noqa: E402
from roop.faceset_v2 import multiview_bank, view_from_geom                # noqa: E402
from roop.geometry import face_geometry as fg                             # noqa: E402
from roop.ProcessMgr import _with_unit_embedding                          # noqa: E402

REF_YAWS = (-90.0, -45.0, 0.0, 45.0, 90.0)


def _geom(yaw_deg):
    half = math.radians(-yaw_deg) / 2.0
    return fg.pack((0.0, math.sin(half), 0.0, math.cos(half)), 1.0, np.zeros(3), 0.0, 0.0, np.zeros((5, 2)))


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def _faceset(yaws=REF_YAWS, seed=0):
    rng = np.random.default_rng(seed)
    person = _unit(rng.normal(size=512))
    fs = FaceSet()
    for yaw in yaws:
        embedding = _unit(person + 0.8 * _unit(rng.normal(size=512))) * 20.0
        fs.faces.append(Face(embedding=embedding, det_score=0.9, _geom=_geom(yaw)))
    return fs


class ContinuousSweep(unittest.TestCase):
    def _sweep(self, fs, yaws):
        return np.stack([im.multiview_source(fs, Face(_geom=_geom(y)), _with_unit_embedding).normed_embedding
                         for y in yaws])

    def test_minus_80_to_plus_80_is_c1_smooth_with_no_jumps(self):
        z = self._sweep(_faceset(), np.arange(-80.0, 80.5, 1.0))
        cos = np.sum(z[1:] * z[:-1], axis=1)
        step = np.linalg.norm(np.diff(z, axis=0), axis=1)
        bend = np.linalg.norm(np.diff(z, n=2, axis=0), axis=1)
        self.assertGreater(cos.min(), 0.995)
        self.assertLess(bend.max(), 0.25 * step.max())      # the velocity itself does not jump
        self.assertLess(float(z[0] @ z[-1]), 0.9)           # and the blend really does move
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)

    def test_the_nearest_reference_leads_at_its_own_view(self):
        fs = _faceset()
        embeddings = multiview_bank(fs)[0]
        for i, yaw in enumerate(REF_YAWS):
            z = self._sweep(fs, [yaw])[0]
            self.assertEqual(int(np.argmax(embeddings @ z)), i)

    def test_norm_of_the_raw_embedding_is_kept_for_converter_swappers(self):
        out = im.multiview_source(_faceset(), Face(_geom=_geom(10)), _with_unit_embedding)
        self.assertAlmostEqual(float(np.linalg.norm(out.embedding)), 20.0, places=4)

    def test_corrupt_view_and_quaternion_use_a_finite_quality_weighted_blend(self):
        fs = _faceset()
        pose = _geom(0)
        pose[:4] = 0
        face = Face(_geom=pose, _id_view=[np.nan, np.inf, 0])
        with np.errstate(all="raise"):
            self.assertIsNone(im.target_view(face))
            output = im.multiview_source(fs, face, _with_unit_embedding)
        np.testing.assert_allclose(output.normed_embedding, im.multiview_embedding(multiview_bank(fs), None),
                                   atol=1e-7)

    def test_yaw_sign_and_roll_invariance_of_the_view_vector(self):
        self.assertAlmostEqual(float(view_from_geom(_geom(0))[2]), -1.0, places=6)
        self.assertLess(float(view_from_geom(_geom(40))[0] * view_from_geom(_geom(-40))[0]), 0.0)
        rolled = fg.pack((0.0, 0.0, math.sin(0.5), math.cos(0.5)), 1.0, np.zeros(3), 0.0, 0.0, np.zeros((5, 2)))
        np.testing.assert_allclose(view_from_geom(rolled), view_from_geom(_geom(0)), atol=1e-6)


class SingleFaceBypass(unittest.TestCase):
    def test_one_reference_is_faces0_itself_and_costs_nothing(self):
        fs = _faceset(yaws=(0.0,))
        target = Face(_geom=_geom(60))

        def _never(*_a):
            raise AssertionError("single-face sets must not build anything")

        self.assertIs(im.multiview_source(fs, target, _never), fs.faces[0])
        best = float("inf")
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(2000):
                im.multiview_source(fs, target, _never)
            best = min(best, (time.perf_counter() - t) / 2000)
        self.assertLess(best * 1000.0, 0.05)
        self.assertIsNone(getattr(fs, "_multiview_bank", None))

    def test_the_swap_path_calls_the_blend(self):
        with open(os.path.join(APP, "roop", "ProcessMgr.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("len(fs.faces) > 1", src)
        self.assertIn("multiview_source(fs, target_face, _with_unit_embedding)", src)


class TrackVelocityClamp(unittest.TestCase):
    def _track(self, yaws):
        return {i: Face(_geom=_geom(y)) if y is not None else Face() for i, y in enumerate(yaws)}

    @staticmethod
    def _angle(a, b):
        return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))

    def test_a_pose_jump_turns_at_the_limit(self):
        faces = self._track([0, 0, 60, 60, 60, 60])
        im.clamp_view_track(faces)
        steps = [self._angle(faces[i]["_id_view"], faces[i + 1]["_id_view"]) for i in range(5)]
        self.assertAlmostEqual(max(steps), im.MAX_VIEW_STEP_DEG, places=3)
        self.assertAlmostEqual(self._angle(faces[0]["_id_view"], faces[5]["_id_view"]),
                               4 * im.MAX_VIEW_STEP_DEG, places=3)

    def test_missing_fit_holds_a_cut_restarts_and_gaps_scale(self):
        faces = self._track([0, None, 60])
        im.clamp_view_track(faces)
        np.testing.assert_array_equal(faces[1]["_id_view"], faces[0]["_id_view"])
        faces = self._track([0, 60])
        im.clamp_view_track(faces, cuts=[1])
        self.assertAlmostEqual(self._angle(faces[0]["_id_view"], faces[1]["_id_view"]), 60.0, places=3)
        faces = {0: Face(_geom=_geom(0)), 3: Face(_geom=_geom(60))}
        im.clamp_view_track(faces)
        self.assertAlmostEqual(self._angle(faces[0]["_id_view"], faces[3]["_id_view"]),
                               3 * im.MAX_VIEW_STEP_DEG, places=3)

    def test_the_stamp_is_what_the_blend_reads_and_it_survives_the_stage_cache_rules(self):
        from roop import stage_cache
        faces = self._track([0, 60])
        im.clamp_view_track(faces)
        np.testing.assert_array_equal(im.target_view(faces[1]), faces[1]["_id_view"])
        stage_cache._check_face_consistent(faces[1])
        self.assertEqual(stage_cache._column_kind([f["_id_view"] for f in faces.values()]), "nd")

    def test_the_prepass_stamps_it(self):
        with open(os.path.join(APP, "roop", "procmgr_tracking.py"), encoding="utf-8") as fh:
            self.assertIn("clamp_view_track(merged, cuts)", fh.read())


class DialQuarantine(unittest.TestCase):
    def test_shipped_directions_refuse_the_dead_dials_even_without_validation(self):
        from roop import identity_algebra as ia
        if not os.path.exists(ia.DIRECTIONS_PATH):
            self.skipTest("identity_directions.npz not shipped")
        d = ia.load_directions()
        res = ia.apply_offsets(_unit(np.random.default_rng(3).normal(size=512)),
                               {"age": 20, "gender": 1, "expression": 1}, d)
        self.assertEqual(res.applied, {})


class UltraRefinerOff(unittest.TestCase):
    def test_both_are_on_by_default(self):
        from settings import Settings
        cfg = Settings(os.path.join(APP, "no-such-config.yaml"))
        self.assertIs(cfg.ultra_diffusion_refiner, False)
        self.assertEqual(cfg.multiview_identity_blending, "auto")

    def test_off_builds_nothing_and_holds_no_vram(self):
        import torch
        from roop.processors.Enhance_UltraMax import Enhance_UltraMax
        before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        td.release_ultra_refiner()      # it is on by default, so an earlier test may have built one
        made, real = [], td.get_ultra_refiner
        td.get_ultra_refiner = lambda: made.append(1)
        old = getattr(roop.globals, "ultra_diffusion_refiner", False)
        roop.globals.ultra_diffusion_refiner = False
        try:
            proc = Enhance_UltraMax.__new__(Enhance_UltraMax)
            proc.cfg = type("C", (), {"stage7_enabled": False})()
            face = np.full((512, 512, 3), 90, np.uint8)
            out = proc._stage7(face, face, Face(), "test")
        finally:
            td.get_ultra_refiner = real
            roop.globals.ultra_diffusion_refiner = old
        np.testing.assert_array_equal(out, face)
        self.assertEqual(made, [])
        self.assertIsNone(td._ULTRA)
        if torch.cuda.is_available():
            self.assertEqual(torch.cuda.memory_allocated(), before)


class UltraRefinerOn(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.face = rng.integers(60, 190, (128, 128, 3), np.uint8)
        self.sharper = np.clip(self.face.astype(np.int16) + rng.integers(-20, 21, (128, 128, 1)), 0, 255).astype(np.uint8)

    def _cond(self, frame=0, **extra):
        return dict({"base": self.face, "track_id": 1, "frame_idx": frame}, **extra)

    def test_on_then_off_returns_gpu_memory_and_the_analyser_ceiling(self):
        import torch
        from roop import face_util
        if not torch.cuda.is_available():
            self.skipTest("no CUDA")
        ceiling = face_util.analysis_pool_ceiling()
        before = torch.cuda.memory_allocated()

        def _factory():
            weights = torch.zeros(16 * 1024 * 1024, device="cuda")     # 64 MiB stand-in for the model

            def _run(image, _cond):
                assert weights.numel()
                return self.sharper
            return _run

        for _ in range(2):
            refiner = td.UltraRefiner(_factory)
            out = refiner.refine(self.face, self._cond())
            self.assertGreater(torch.cuda.memory_allocated(), before)
            self.assertFalse(np.array_equal(out, self.face))
            refiner.release()
            self.assertEqual(torch.cuda.memory_allocated(), before)
            self.assertEqual(face_util.analysis_pool_ceiling(), ceiling)

    def test_no_installed_model_passes_through_and_evicts_nothing(self):
        from roop import vram_governor
        if os.path.isdir(os.path.join(APP, "models", "diffusion", td.ULTRA_MODEL)):
            self.skipTest("an Ultra model is installed")
        calls, real = [], vram_governor.evict_idle_sessions
        vram_governor.evict_idle_sessions = lambda: calls.append(1)
        try:
            refiner = td.UltraRefiner()
            self.assertIs(refiner.refine(self.face, self._cond()), self.face)
            refiner.release()
        finally:
            vram_governor.evict_idle_sessions = real
        self.assertEqual(calls, [])

    def test_residual_is_gated_by_normals_and_blended_over_time(self):
        refiner = td.UltraRefiner(lambda: lambda _i, _c: self.sharper)
        away = np.zeros((128, 128, 3), np.float32)                     # no surface faces the camera
        np.testing.assert_array_equal(refiner.refine(self.face, self._cond(normal_map=away)), self.face)
        # the zero residual of frame 0 is remembered, so frame 1 gets half of what a cold start gets
        cold = td.UltraRefiner(lambda: lambda _i, _c: self.sharper).refine(self.face, self._cond(frame=1))
        warm = refiner.refine(self.face, self._cond(frame=1))
        delta = lambda a: np.abs(a.astype(np.int16) - self.face).mean()
        self.assertLess(delta(warm), 0.7 * delta(cold))
        self.assertGreater(delta(warm), 0.0)
        refiner.release()

    def test_normal_map_faces_the_camera_and_is_zero_off_the_face(self):
        u, v = np.meshgrid(np.linspace(-1.2, 1.2, 90), np.linspace(-1.2, 1.2, 90))
        normals = np.stack([np.sin(u) * np.cos(v), np.sin(v), -np.cos(u) * np.cos(v)], -1).reshape(-1, 3)
        mesh = type("M", (), {"normals": normals.astype(np.float32),
                              "vertices": lambda self, shp, exp, rows=None: normals.astype(np.float32) * 40})()
        packed = fg.pack((0, 0, 0, 1), 1.0, np.array([64.0, 64.0, 0.0]), 0.0, 0.0, np.zeros((5, 2)))
        out = fg.normal_map(packed, None, mesh, np.eye(2, 3), 128)
        self.assertEqual(out.shape, (128, 128, 3))
        self.assertLess(float(out[64, 64, 2]), -0.95)
        np.testing.assert_array_equal(out[2, 2], 0.0)


if __name__ == "__main__":
    unittest.main()
