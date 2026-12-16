"""Focused regressions for motion continuity, object occlusion, and identity routing."""

import os
import sys
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.face_reference import EmbeddingSlidingWindow, MultiIdentityReferenceRouter, dual_threshold_match
from roop.tracker import FaceTracker
from roop.procmgr_tracking import is_synthetic_face


class TemporalContinuityRegression(unittest.TestCase):
    def test_is_synthetic_face_reads_the_temporal_flags(self):
        # The helper is a reader of the flags, nothing more: the swap path
        # does NOT refuse on it (see process_face; that refusal was the
        # 2026-09-18 flicker). The wiring test in test_occlusion_wiring.py
        # pins that.
        self.assertTrue(is_synthetic_face({'_interpolated': True}))
        self.assertTrue(is_synthetic_face({'_coasted': True}))
        self.assertFalse(is_synthetic_face({'_track_id': 7}))


    def test_fast_track_coasts_beyond_normal_short_gap(self):
        tracker = FaceTracker(max_age=10, max_coast=2, min_hits_to_coast=1)
        face = {
            "bbox": np.asarray((20, 20, 60, 60), dtype=np.float32),
            "embedding": np.eye(1, 512, 0, dtype=np.float32).reshape(-1),
            "det_score": 0.95,
        }
        tracker.update([face], frame_index=0)
        tracker.tracks[0].state[4:6] = (6.0, 0.0)

        coast_runs = []
        for frame_index in (1, 2, 3):
            tracker.update([], frame_index=frame_index)
            coast_runs.append(tracker.coast(frame_index=frame_index))

        self.assertTrue(all(coast_runs))
        self.assertEqual(tracker.tracks[0].coasted_run, 3)


class IdentityContinuityRegression(unittest.TestCase):
    @staticmethod
    def _unit(index):
        result = np.zeros(512, dtype=np.float32)
        result[index] = 1.0
        return result

    def test_one_contaminated_window_entry_cannot_win_by_max_similarity(self):
        identity = self._unit(0)
        other = self._unit(1)
        window = EmbeddingSlidingWindow(maxlen=8)
        for _ in range(7):
            window.add(identity)
        window.add(other)

        matched, score, _, reason = dual_threshold_match(
            other, identity, sliding_window=window)

        self.assertFalse(matched)
        self.assertLess(score, 0.62)
        self.assertEqual(reason, "below_threshold")

    def test_crossing_uses_track_position_and_freezes_identity_memory(self):
        identity_a = self._unit(0)
        identity_b = self._unit(1)
        router = MultiIdentityReferenceRouter({
            "a": {"embedding": identity_a},
            "b": {"embedding": identity_b},
        })
        first = [
            {"bbox": np.asarray((0, 0, 60, 60), dtype=np.float32),
             "embedding": identity_a, "_track_id": 1, "_emb_contam": 0.0},
            {"bbox": np.asarray((60, 0, 120, 60), dtype=np.float32),
             "embedding": identity_b, "_track_id": 2, "_emb_contam": 0.0},
        ]
        self.assertEqual(router.route(first, frame_index=0), ["a", "b"])
        lengths = {name: len(state.sliding_window)
                   for name, state in router.identities.items()}

        crossing = [
            {"bbox": np.asarray((20, 0, 80, 60), dtype=np.float32),
             "embedding": identity_b, "_track_id": 1, "_emb_contam": 0.4},
            {"bbox": np.asarray((40, 0, 100, 60), dtype=np.float32),
             "embedding": identity_a, "_track_id": 2, "_emb_contam": 0.4},
        ]
        self.assertEqual(router.route(crossing, frame_index=1), ["a", "b"])
        self.assertEqual(
            lengths,
            {name: len(state.sliding_window)
             for name, state in router.identities.items()},
        )


if __name__ == "__main__":
    unittest.main()
