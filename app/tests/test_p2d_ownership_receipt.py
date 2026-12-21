"""P2D — certified pixel ownership (tri-state, fail-closed M_allow) and contact hysteresis.

Pure numpy checks: finite/shape validation, uncertain pixels never editable,
receipt hash stability, and enter/exit/cooldown timed in PTS seconds.
"""
import dataclasses
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import face_contact                                          # noqa: E402
from roop.face_contact import ContactHysteresis, contact_closeness     # noqa: E402
from roop.ownership_receipt import (                                   # noqa: E402
    CONFIDENTLY_PROTECTED, OBSERVED_VISIBLE, UNCERTAIN,
    allowed_edit_mask, build_ownership_receipt, classify_ownership)


def _maps():
    observed = np.array([[1, 1, 0, 1]], dtype=np.uint8)
    protected = np.array([[0, 1, 0, 0]], dtype=np.uint8)
    uncertain = np.array([[0, 0, 0, 1]], dtype=np.uint8)
    return observed, protected, uncertain


class OwnershipStateTests(unittest.TestCase):

    def test_tri_state_classification(self):
        state = classify_ownership(*_maps())
        self.assertEqual(state.tolist(), [[OBSERVED_VISIBLE, CONFIDENTLY_PROTECTED,
                                           UNCERTAIN, UNCERTAIN]])

    def test_allowed_edit_is_observed_minus_protected_minus_uncertain(self):
        rng = np.random.default_rng(0)
        o, p, u = (rng.integers(0, 2, size=(16, 24)) for _ in range(3))
        expected = (o == 1) & (p == 0) & (u == 0)
        self.assertTrue(np.array_equal(allowed_edit_mask(classify_ownership(o, p, u)), expected))

    def test_uncertain_pixel_is_not_editable_even_when_observed(self):
        o = np.ones((2, 2), dtype=np.uint8)
        u = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        allowed = allowed_edit_mask(classify_ownership(o, np.zeros_like(o), u))
        self.assertFalse(allowed[0, 0])
        self.assertTrue(allowed[1, 1])

    def test_unknown_pixel_not_observed_not_protected_fails_closed(self):
        z = np.zeros((1, 1), dtype=np.uint8)
        state = classify_ownership(z, z, z)
        self.assertEqual(state[0, 0], UNCERTAIN)
        self.assertFalse(allowed_edit_mask(state)[0, 0])

    def test_rejects_nan_inf_and_non_binary(self):
        o, p, u = _maps()
        for bad in (np.nan, np.inf, -np.inf, 0.5, 2.0):
            arr = o.astype(np.float64)
            arr[0, 0] = bad
            with self.assertRaises(ValueError):
                classify_ownership(arr, p, u)

    def test_rejects_shape_mismatch_and_non_2d(self):
        o, p, u = _maps()
        with self.assertRaises(ValueError):
            classify_ownership(o, p[:, :2], u)
        with self.assertRaises(ValueError):
            classify_ownership(o[0], p[0], u[0])

    def test_rejects_invalid_state_map(self):
        with self.assertRaises(ValueError):
            allowed_edit_mask(np.array([[3]], dtype=np.uint8))
        with self.assertRaises(ValueError):
            allowed_edit_mask(np.array([[0.0]]))


class OwnershipReceiptTests(unittest.TestCase):

    def test_counts_and_fields(self):
        state = classify_ownership(*_maps())
        r = build_ownership_receipt(7, 3, 2, state, reasons=("contact",))
        self.assertEqual((r.frame_id, r.generation, r.track_id), (7, 3, 2))
        self.assertEqual((r.observed_count, r.protected_count, r.uncertain_count), (1, 1, 2))
        self.assertEqual(r.reasons, ("contact",))

    def test_hash_is_stable_and_covers_hard_mask(self):
        state = classify_ownership(*_maps())
        a = build_ownership_receipt(1, 0, 0, state)
        b = build_ownership_receipt(1, 0, 0, state.copy())
        self.assertEqual(a.protected_sha256, b.protected_sha256)
        self.assertEqual(len(a.protected_sha256), 64)
        # Protected -> uncertain keeps the pixel hard-protected, so P_h (and its hash) is unchanged.
        o, p, u = _maps()
        u_more = u.copy()
        u_more[0, 1] = 1
        flipped = classify_ownership(o, p, u_more)
        self.assertEqual(a.protected_sha256,
                         build_ownership_receipt(1, 0, 0, flipped).protected_sha256)
        changed = classify_ownership(np.ones_like(o), np.zeros_like(p), np.zeros_like(u))
        self.assertNotEqual(a.protected_sha256,
                            build_ownership_receipt(1, 0, 0, changed).protected_sha256)

    def test_receipt_is_frozen(self):
        r = build_ownership_receipt(0, 0, 0, classify_ownership(*_maps()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.generation = 5

    def test_rejects_bad_ids_and_reasons(self):
        state = classify_ownership(*_maps())
        with self.assertRaises(ValueError):
            build_ownership_receipt(-1, 0, 0, state)
        with self.assertRaises(ValueError):
            build_ownership_receipt(0, True, 0, state)
        with self.assertRaises(ValueError):
            build_ownership_receipt(0, 0, 0, state, reasons=(1,))


class ContactClosenessTests(unittest.TestCase):

    def test_touching_is_one_and_gap_falls_with_scale(self):
        self.assertEqual(contact_closeness((0, 0, 10, 10), (10, 0, 20, 10), 5.0), 1.0)
        self.assertAlmostEqual(contact_closeness((0, 0, 10, 10), (15, 0, 25, 10), 5.0), 1 / 2)

    def test_rejects_bad_scale_and_boxes(self):
        with self.assertRaises(ValueError):
            contact_closeness((0, 0, 1, 1), (2, 0, 3, 1), 0.0)
        with self.assertRaises(ValueError):
            contact_closeness((0, 0, np.nan, 1), (2, 0, 3, 1), 1.0)
        with self.assertRaises(ValueError):
            contact_closeness((0, 0, 1), (2, 0, 3, 1), 1.0)


class ContactHysteresisTests(unittest.TestCase):

    def _run(self, fps, closeness_at, seconds):
        h = ContactHysteresis(enter=0.6, exit=0.4, cooldown_s=0.5)
        states = []
        for k in range(int(seconds * fps) + 1):
            t = k / fps
            states.append((t, h.update(closeness_at(t), t)))
        return states

    def test_enter_and_exit_times_are_frame_rate_independent(self):
        closeness = lambda t: 1.0 if 1.0 <= t < 3.0 else 0.0   # noqa: E731
        for fps in (30, 60, 120):
            states = self._run(fps, closeness, 4.0)
            entered = next(t for t, s in states if s)
            exited = next(t for t, s in states if t > entered and not s)
            self.assertEqual((entered, exited), (1.0, 3.0), msg=f"fps={fps}")

    def test_hysteresis_band_does_not_flip(self):
        h = ContactHysteresis(enter=0.6, exit=0.4, cooldown_s=0.0)
        self.assertFalse(h.update(0.5, 0.0))      # between thresholds, stays out
        self.assertTrue(h.update(0.7, 1.0))
        self.assertTrue(h.update(0.5, 2.0))       # between thresholds, stays in
        self.assertFalse(h.update(0.3, 3.0))

    def test_cooldown_is_in_seconds(self):
        h = ContactHysteresis(enter=0.6, exit=0.4, cooldown_s=0.5)
        self.assertTrue(h.update(1.0, 0.0))
        self.assertTrue(h.update(0.0, 0.2))       # exit blocked inside cooldown
        self.assertTrue(h.update(0.0, 0.4))
        self.assertFalse(h.update(0.0, 0.5))      # exactly cooldown_s later: allowed

    def test_rejects_bad_parameters_and_inputs(self):
        with self.assertRaises(ValueError):
            ContactHysteresis(enter=0.4, exit=0.6, cooldown_s=0.0)
        with self.assertRaises(ValueError):
            ContactHysteresis(enter=0.6, exit=0.4, cooldown_s=-1.0)
        h = ContactHysteresis(enter=0.6, exit=0.4, cooldown_s=0.0)
        with self.assertRaises(ValueError):
            h.update(float('nan'), 0.0)
        with self.assertRaises(ValueError):
            h.update(1.0, float('inf'))
        h.update(1.0, 2.0)
        with self.assertRaises(ValueError):
            h.update(1.0, 1.0)


if __name__ == '__main__':
    unittest.main()
