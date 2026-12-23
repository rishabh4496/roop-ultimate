"""P2A observation DTO: immutable, validated, raw score kept raw (no identity probability)."""

import dataclasses
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop.observation_dto import FaceObservation, ObservationPoint  # noqa: E402


def _obs(**over):
    base = dict(frame_id=12, pts=Fraction(1001, 30000), scene_id="s1", generation=2,
                detector_id="scrfd", detector_digest="abc123", bbox=(10.0, 20.0, 110.0, 140.0),
                score=0.91, visible_fraction=0.8, uncertainty=0.1,
                points=(ObservationPoint(12.0, 30.0, "observed", 1.0),
                        ObservationPoint(40.0, 30.0, "imputed", 0.6)))
    base.update(over)
    return FaceObservation(**base)


class FaceObservationTest(unittest.TestCase):

    def test_valid_observation_keeps_the_raw_score(self):
        obs = _obs()
        self.assertEqual(obs.score, 0.91)
        self.assertEqual(obs.pts, Fraction(1001, 30000))

    def test_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            _obs().score = 1.0

    def test_rejects_bad_values(self):
        cases = [
            dict(frame_id=-1), dict(frame_id=True), dict(pts=0.5), dict(generation=-1),
            dict(bbox=(10.0, 20.0, 10.0, 140.0)),             # zero width is not a box
            dict(bbox=(10.0, 20.0, 110.0)),
            dict(bbox=(float("nan"), 0.0, 1.0, 1.0)),
            dict(score=float("inf")), dict(visible_fraction=1.2), dict(uncertainty=-0.1),
            dict(scene_id=""), dict(detector_digest=""),
            dict(points=(object(),)),
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    _obs(**case)

    def test_point_state_and_weight_are_checked(self):
        with self.assertRaises(ValueError):
            ObservationPoint(1.0, 2.0, "guessed", 0.5)
        with self.assertRaises(ValueError):
            ObservationPoint(1.0, 2.0, "observed", 1.5)

    def test_whitespace_ids_and_mutable_collections_are_hardened(self):
        with self.assertRaises(ValueError):
            _obs(scene_id="   ")
        obs = _obs(flags={"ok"}, detector_config={"det_size": 512},
                   unclipped_bbox=(-5.0, 0.0, 100.0, 120.0))
        self.assertIsInstance(obs.flags, frozenset)
        with self.assertRaises(TypeError):
            obs.detector_config["det_size"] = 640
        self.assertEqual(obs.unclipped_bbox, (-5.0, 0.0, 100.0, 120.0))


class EligibilityTest(unittest.TestCase):

    def test_an_invisible_head_is_never_eligible_for_a_swap(self):
        self.assertTrue(_obs().eligible)
        self.assertFalse(_obs(visible_fraction=0.0).eligible)              # back of the head
        guessed = (ObservationPoint(12.0, 30.0, "imputed", 0.9), ObservationPoint(1.0, 1.0, "missing", 0.0))
        self.assertFalse(_obs(points=guessed).eligible)                    # nothing was actually seen
        self.assertFalse(_obs(points=()).eligible)

    def test_a_missing_point_cannot_carry_weight(self):
        with self.assertRaises(ValueError):
            ObservationPoint(1.0, 2.0, "missing", 0.5)

    def test_flags_must_be_a_collection_not_one_string(self):
        with self.assertRaises(ValueError):
            _obs(flags="blur")                                             # was frozenset({"b", "l", "u", "r"})

    def test_transforms_cannot_be_changed_afterwards(self):
        import numpy as np
        matrix = np.eye(3)
        obs = _obs(transforms=[matrix], provenance_transform=matrix)
        matrix[0, 0] = 99.0
        self.assertEqual(obs.transforms[0][0], (1.0, 0.0, 0.0))
        self.assertEqual(obs.provenance_transform[0], (1.0, 0.0, 0.0))


class ObservationHardeningTest(unittest.TestCase):

    def test_detector_config_is_frozen_at_every_depth(self):
        obs = _obs(detector_config={"det": {"size": [512, 512]}})
        with self.assertRaises(TypeError):
            obs.detector_config["det"]["extra"] = 1
        with self.assertRaises(TypeError):
            obs.detector_config["det"]["size"][0] = 640

    def test_non_sequence_boxes_and_configs_are_value_errors(self):
        for case in (dict(bbox=5), dict(unclipped_bbox=7), dict(detector_config=[1, 2])):
            with self.subTest(case=case), self.assertRaises(ValueError):
                _obs(**case)

    def test_numpy_float_scalars_are_accepted_but_nan_inf_and_bool_are_not(self):
        import numpy as np
        obs = _obs(score=np.float32(0.5), bbox=(np.float32(1), 2.0, 9.0, 8.0))
        self.assertEqual(obs.score, 0.5)
        for case in (dict(score=np.float32("nan")), dict(score=np.float32("inf")), dict(score=True)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                _obs(**case)

if __name__ == "__main__":
    unittest.main()
