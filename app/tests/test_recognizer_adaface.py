"""AdaFace as a matching-only recogniser.

Two properties matter more than anything the model does:

  1. OFF BY DEFAULT IS INERT. AdaFace is opt-in; with ROOP_ADAFACE unset every
     helper must behave exactly as the old code did — w600k distances, unscaled
     thresholds. Otherwise enabling a research feature would silently change
     everyone's renders.

  2. METRICS NEVER MIX. AdaFace distances live on a different scale from w600k.
     Comparing an AdaFace distance against max_face_distance, or letting half a
     run use one metric and half the other, is worse than consistently using the
     weaker recogniser. begin_run() is therefore all-or-nothing and the tuned
     veto constants are rescaled with the metric, not left behind.

These run without the model file present.
"""

import os
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import recognizer_adaface as ada          # noqa: E402


class _FakeFace(dict):
    """Stands in for insightface's Face — a dict subclass with attributes."""

    def __init__(self, embedding=None):
        super().__init__()
        self.embedding = embedding
        self.kps = None


class TestDisabledIsInert(unittest.TestCase):
    def setUp(self):
        ada._run_active = False

    def test_identity_distance_falls_back_to_w600k(self):
        a = _FakeFace(np.array([1.0, 0.0, 0.0], np.float32))
        b = _FakeFace(np.array([0.0, 1.0, 0.0], np.float32))
        d = ada.identity_distance(a, b)
        self.assertAlmostEqual(d, 1.0, places=5)   # orthogonal -> cosine dist 1

    def test_identical_embeddings_are_zero_distance(self):
        e = np.array([0.3, 0.4, 0.5], np.float32)
        self.assertAlmostEqual(ada.identity_distance(_FakeFace(e), _FakeFace(e)),
                               0.0, places=6)

    def test_missing_embedding_returns_none_not_zero(self):
        """A missing embedding must not read as a perfect match."""
        self.assertIsNone(ada.identity_distance(_FakeFace(None),
                                                _FakeFace(np.zeros(3, np.float32))))

    def test_threshold_and_scale_are_no_ops(self):
        self.assertEqual(ada.active_threshold(0.75), 0.75)
        for v in (0.85, 1.0, 0.15):
            self.assertEqual(ada.scale(v, 0.75), v)

    def test_begin_run_declines_without_opt_in(self):
        self.assertFalse(ada.begin_run([_FakeFace(np.zeros(3, np.float32))]))
        self.assertFalse(ada.ready())


class TestActiveScaling(unittest.TestCase):
    """When AdaFace drives, w600k-tuned constants must move with the metric."""

    def setUp(self):
        self._saved = (ada._run_active, ada.DIST_THRESHOLD)
        ada._run_active = True
        ada.DIST_THRESHOLD = 0.5

    def tearDown(self):
        ada._run_active, ada.DIST_THRESHOLD = self._saved

    def test_match_threshold_switches_scale(self):
        self.assertEqual(ada.active_threshold(0.75), 0.5)

    def test_veto_keeps_its_ratio_to_the_threshold(self):
        # The veto is deliberately LOOSER than the match gate; that relationship
        # is what carries hard frames, so it must survive the metric change.
        w600k_thr, w600k_veto = 0.75, 0.85
        scaled = ada.scale(w600k_veto, w600k_thr)
        self.assertAlmostEqual(scaled / ada.active_threshold(w600k_thr),
                               w600k_veto / w600k_thr, places=6)
        self.assertGreater(scaled, ada.active_threshold(w600k_thr))

    def test_scale_is_safe_when_threshold_is_zero(self):
        self.assertEqual(ada.scale(0.85, 0), 0.85)


class TestIdentitySemantics(unittest.TestCase):
    """Deterministic identity decisions independent of ONNX/model availability."""

    def setUp(self):
        self._saved = ada._run_active
        ada._run_active = False

    def tearDown(self):
        ada._run_active = self._saved

    @staticmethod
    def _face(w600k, adaface=None):
        face = _FakeFace(np.asarray(w600k, dtype=np.float32))
        if adaface is not None:
            face[ada._EMB_KEY] = np.asarray(adaface, dtype=np.float32)
        return face

    def test_selected_person_uses_all_of_only_that_persons_angles(self):
        ada._run_active = True
        # Person 0 has two captured angles. The probe is closest to angle 1,
        # while person 1 has a deliberately different reference bank.
        person_zero = [
            self._face([1, 0, 0], [1, 0, 0]),
            self._face([0, 1, 0], [0, 1, 0]),
        ]
        person_one = [self._face([0, 0, 1], [0, 0, 1])]
        probe = self._face([0, 1, 0], [0, 1, 0])

        angle, distance = ada.best_identity_match(person_zero, probe)
        self.assertEqual(angle, 1)
        self.assertAlmostEqual(distance, 0.0, places=6)
        other_angle, other_distance = ada.best_identity_match(person_one, probe)
        self.assertEqual(other_angle, 0)
        self.assertAlmostEqual(other_distance, 1.0, places=6)

    def test_threshold_is_cosine_distance_lower_is_better(self):
        ada._run_active = True
        target = self._face([1, 0, 0], [1, 0, 0])
        identical = self._face([0, 1, 0], [1, 0, 0])
        orthogonal = self._face([0, 1, 0], [0, 1, 0])
        self.assertLessEqual(ada.identity_distance(target, identical), 0.1)
        self.assertFalse(ada.identity_distance(target, orthogonal) <= 0.1)

    def test_active_run_never_falls_back_to_w600k_when_adaface_side_is_missing(self):
        ada._run_active = True
        target = self._face([1, 0, 0], [1, 0, 0])
        probe_without_adaface = self._face([1, 0, 0])
        self.assertIsNone(ada.identity_distance(target, probe_without_adaface))

    def test_diagnostic_has_stable_distance_threshold_units(self):
        line = ada.identity_diagnostic(0, 0, 2, 0.12549, 0.5, True)
        self.assertEqual(
            line,
            'target_person=0 detected_face=0 best_reference_angle=2 '
            'identity_distance=0.125 threshold=0.500 eligible=true',
        )


class TestContract(unittest.TestCase):
    def test_alignment_matches_the_cached_crop_key(self):
        """face_embedding reuses _attach_source_crops' cached crop, so the two
        must agree on the alignment template or the embedding is subtly wrong."""
        self.assertEqual(ada.ALIGN_MODE, 'arcface_112_v2')
        self.assertIn(ada.ALIGN_MODE, ada._CROP_KEY)

    def test_input_size_matches_the_verified_graph(self):
        self.assertEqual(ada.INPUT_SIZE, 112)

    def test_threshold_is_separate_from_max_face_distance(self):
        """Reusing the w600k threshold across metrics is the failure this guards.

        Checked structurally: the module must own its threshold and must never
        READ the w600k one (CFG.max_face_distance / face_distance_threshold).
        Mentioning it in a comment is fine — consuming it is not.
        """
        src = open(os.path.join(os.path.dirname(__file__), '..', 'roop',
                                'recognizer_adaface.py'), encoding='utf-8').read()
        self.assertIn("ROOP_ADAFACE_DIST", src)
        self.assertNotIn("CFG.max_face_distance", src)
        self.assertNotIn("face_distance_threshold", src)


class TestModelAdmission(unittest.TestCase):
    def test_blocked_rights_status_prevents_model_download(self):
        from roop import recognition_registry

        with mock.patch.object(ada, "_model_path", return_value=os.path.join(
                tempfile.gettempdir(), "missing-adaface.onnx")), \
                mock.patch.object(recognition_registry, "model_status",
                                  return_value={"status": "blocked", "reason": "rights blocked"}), \
                mock.patch.object(ada, "conditional_download") as fetch:
            with self.assertRaisesRegex(RuntimeError, "rights blocked"):
                ada.download()
        fetch.assert_not_called()

    def test_existing_unadmitted_model_is_rejected_before_session_creation(self):
        from roop import model_integrity, recognition_registry, strict_session

        with tempfile.TemporaryDirectory() as directory:
            model = os.path.join(directory, "adaface.onnx")
            with open(model, "wb") as handle:
                handle.write(b"synthetic unadmitted model")
            previous = ada._session
            ada._session = None
            try:
                with mock.patch.object(ada, "_model_path", return_value=model), \
                        mock.patch.object(recognition_registry, "model_status",
                                          return_value={"status": "ready", "reason": "ready"}), \
                        mock.patch.object(recognition_registry, "resolve_model_path",
                                          return_value=model) as resolve, \
                        mock.patch.object(ada, "download") as download, \
                        mock.patch.object(model_integrity, "require_admitted_model_file",
                                          side_effect=RuntimeError("not admitted")) as require, \
                        mock.patch.object(strict_session, "create_strictly_accelerated_session") as create:
                    with self.assertRaisesRegex(RuntimeError, "not admitted"):
                        ada._get_session()
                download.assert_not_called()
                resolve.assert_called_once_with("adaface", os.path.dirname(model))
                require.assert_called_once_with(model)
                create.assert_not_called()
            finally:
                ada._session = previous

    def test_blocked_rights_status_prevents_download_and_session_creation(self):
        from roop import recognition_registry, strict_session

        previous = ada._session
        ada._session = None
        try:
            with mock.patch.object(ada, "_model_path", return_value=os.path.join(
                    tempfile.gettempdir(), "missing-adaface.onnx")), \
                    mock.patch.object(recognition_registry, "model_status",
                                      return_value={"status": "blocked", "reason": "rights blocked"}), \
                    mock.patch.object(ada, "download") as download, \
                    mock.patch.object(strict_session, "create_strictly_accelerated_session") as create:
                with self.assertRaisesRegex(RuntimeError, "rights blocked"):
                    ada._get_session()
            download.assert_not_called()
            create.assert_not_called()
        finally:
            ada._session = previous

    def test_spec_hash_mismatch_refuses_before_session_creation(self):
        from roop import recognition_registry, strict_session

        with tempfile.TemporaryDirectory() as directory:
            model = os.path.join(directory, "adaface.onnx")
            with open(model, "wb") as handle:
                handle.write(b"synthetic bytes with a mismatched spec hash")
            previous = ada._session
            ada._session = None
            try:
                with mock.patch.object(ada, "_model_path", return_value=model), \
                        mock.patch.object(recognition_registry, "model_status",
                                          return_value={"status": "ready", "reason": "ready"}), \
                        mock.patch.object(recognition_registry, "resolve_model_path",
                                          side_effect=RuntimeError("hash does not match recognition spec")) as resolve, \
                        mock.patch.object(strict_session, "create_strictly_accelerated_session") as create:
                    with self.assertRaisesRegex(RuntimeError, "hash does not match recognition spec"):
                        ada._get_session()
                resolve.assert_called_once_with("adaface", directory)
                create.assert_not_called()
            finally:
                ada._session = previous

    def test_registered_tensor_contract_mismatch_refuses_before_session_creation(self):
        from roop import recognition_registry, strict_session

        wrong_spec = replace(recognition_registry.get_model_spec("adaface"), output_dim=256)
        previous = ada._session
        ada._session = None
        try:
            with mock.patch.object(recognition_registry, "get_model_spec", return_value=wrong_spec), \
                    mock.patch.object(strict_session, "create_strictly_accelerated_session") as create:
                with self.assertRaisesRegex(RuntimeError, "does not match its registered model contract"):
                    ada._get_session()
            create.assert_not_called()
        finally:
            ada._session = previous

    def test_admitted_synthetic_model_is_resolved_before_session_creation(self):
        from roop import model_integrity, recognition_registry, strict_session

        with tempfile.TemporaryDirectory() as directory:
            model = os.path.join(directory, "adaface.onnx")
            with open(model, "wb") as handle:
                handle.write(b"synthetic admitted AdaFace bytes")
            sentinel = object()
            previous = ada._session
            ada._session = None
            try:
                with mock.patch.object(ada, "_model_path", return_value=model), \
                        mock.patch.object(recognition_registry, "model_status",
                                          return_value={"status": "ready", "reason": "ready"}), \
                        mock.patch.object(recognition_registry, "resolve_model_path",
                                          return_value=model) as resolve, \
                        mock.patch.object(model_integrity, "require_admitted_model_file",
                                          return_value=model) as require, \
                        mock.patch.object(ada, "providers_for", return_value=([], "fp32")), \
                        mock.patch.object(strict_session, "create_strictly_accelerated_session",
                                          return_value=sentinel) as create:
                    self.assertIs(ada._get_session(), sentinel)
                resolve.assert_called_once_with("adaface", directory)
                require.assert_called_once_with(model)
                create.assert_called_once_with(model, providers=[], tag="recognition:adaface")
            finally:
                ada._session = previous

    def test_embedding_output_must_match_declared_width(self):
        class _Session:
            @staticmethod
            def get_inputs():
                return [type("Input", (), {"name": "input"})()]

            @staticmethod
            def run(_outputs, _feeds):
                return [np.zeros((1, ada.OUTPUT_DIM - 1), dtype=np.float32)]

        with mock.patch.object(ada, "_get_session", return_value=_Session()):
            with self.assertRaisesRegex(RuntimeError, "AdaFace output must have shape"):
                ada.embed_crop(np.zeros((112, 112, 3), dtype=np.uint8))


if __name__ == '__main__':
    unittest.main()
