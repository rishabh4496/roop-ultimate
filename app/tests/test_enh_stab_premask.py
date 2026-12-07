"""Profile ghost audit F2b: the enhancer stabiliser blends the enhanced crop
BEFORE any mask composites plate pixels into it.

Blended after the composite (as it was until 2026-12-07), its history carried
the plate wherever a mask kept it. Every change in which face owns a pixel
(the F1 face matte at the silhouette, the mask stabiliser, an occluder
appearing) then read to its per-region structure release as moved structure,
and that region was passed through unsmoothed.

The full render is not unit-testable here (a dozen engines), so this pins the
order inside `process_face` and the helper's contract.
"""
import inspect
import unittest

import numpy as np

import roop.ProcessMgr as PM


def _src():
    return inspect.getsource(PM.ProcessMgr.process_face)


class TheOrderInsideProcessFace(unittest.TestCase):
    def test_it_runs_after_the_raw_cache_and_before_the_first_composite(self):
        s = _src()
        publish = s.index("_raw_cache.publish(_raw_slot")
        stab = s.index("self._stabilize_enhanced(")
        keep_raw = s.index("_pre_mask_enhanced = enhanced_frame")
        composite = s.index("self._composite_mask(")
        # The raw cache is shared across stabilisation blocks and must hold the
        # UNfiltered crop; the stabiliser is per-block state.
        self.assertLess(publish, stab)
        self.assertLess(stab, keep_raw)
        self.assertLess(stab, composite)

    def test_the_post_loop_call_is_only_a_fallback(self):
        s = _src()
        self.assertEqual(2, s.count("self._stabilize_enhanced("))
        tail = s[s.rindex("self._stabilize_enhanced(") - 200:]
        self.assertIn("if not _enh_stab_done", tail[:200])
        self.assertNotIn("_es.apply(", s)          # no third, unguarded route

    def test_the_old_order_stays_reachable_for_an_a_b(self):
        self.assertIn("ROOP_ENH_STAB_PREMASK", _src())


class _Stab:
    def __init__(self):
        self.calls = []

    def apply(self, crop, kps, t, track_id=None):
        self.calls.append((t, track_id))
        return crop + 1


class _PM:
    _stabilize_enhanced = PM.ProcessMgr._stabilize_enhanced

    def __init__(self, active=True, stab=True):
        self._stab_active = active
        self._es = _Stab() if stab else None

    def _cur_enh_stab(self):
        return self._es

    def _cur_stab_t(self):
        return 7

    def _temporal_track_id(self, face):
        return 3


class _Face:
    kps = np.zeros((5, 2), np.float32)


class TheHelper(unittest.TestCase):
    def test_it_blends_and_says_so(self):
        pm = _PM()
        out, done = pm._stabilize_enhanced(np.zeros((4, 4, 3), np.uint8), _Face(), None)
        self.assertTrue(done)
        self.assertEqual(1, int(out.max()))
        self.assertEqual([(7, 3)], pm._es.calls)

    def test_it_declines_without_touching_the_crop(self):
        crop = np.zeros((4, 4, 3), np.uint8)
        for pm, rot, c in ((_PM(active=False), None, crop), (_PM(stab=False), None, crop),
                           (_PM(), 'rotate_90', crop), (_PM(), None, None)):
            out, done = pm._stabilize_enhanced(c, _Face(), rot)
            self.assertFalse(done)
            self.assertIs(out, c)
            if pm._es is not None:
                self.assertEqual([], pm._es.calls)


if __name__ == '__main__':
    unittest.main()
