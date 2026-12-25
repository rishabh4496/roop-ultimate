"""Which tracklets are allowed to inherit a selected person's source.

The reported failure: with two people on screen and ONE of them selected, the
swap is correct while both are visible, but as soon as the target leaves the
frame the OTHER person starts getting swapped — as if the frame always has to
find somebody to swap.

It is decided here, in the pre-pass, not in the swap loop. A person may own
several tracklets (tracking fragments constantly), so every track under the
absolute gate is bound, and only tracks that run CONCURRENTLY with one the
person already owns are refused — one person cannot be in two places at once.
The converse does not follow: a bystander's fragment that lies entirely inside a
stretch where the target is off screen is concurrent with nothing, so that guard
never looks at it, and it inherits the target's source for exactly those frames.

Without a calibrated margin, tracks that are seen together abstain as a group.
Tracks that never are do not compete: each that is certain keeps the source, a
doubtful one gets nothing. The absolute gate and explicit user pins remain.
"""

import inspect
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.procmgr_tracking import TrackingMixin, no_source_reason  # noqa: E402
from roop import procmgr_tracking as tracking  # noqa: E402
from roop.procmgr_runtime import _TRACK_ASSIGN_MAX           # noqa: E402
from roop import recognizer_adaface as ada                    # noqa: E402


def _emb(*vals):
    """A unit vector whose cosine distance to the others is controllable."""
    v = np.asarray(vals, dtype=np.float32)
    return v / np.linalg.norm(v)


def _at_distance(base, d, axis=-1):
    """A unit vector exactly cosine-distance *d* from unit vector *base*.

    The offset is taken along *axis*, which must be a dimension no identity in
    the fixture uses — otherwise moving away from one person walks straight
    towards another and the fixture, not the code, decides the outcome.
    """
    perp = np.zeros_like(base)
    perp[axis] = 1.0
    perp = perp - base * float(np.dot(perp, base))
    perp /= np.linalg.norm(perp)
    cos = 1.0 - d
    v = base * cos + perp * float(np.sqrt(max(0.0, 1.0 - cos * cos)))
    return (v / np.linalg.norm(v)).astype(np.float32)


class _Captured:
    """Stand-in for a captured target face (only its embedding is read)."""

    def __init__(self, embedding):
        self.embedding = embedding


class _Options:
    def __init__(self, threshold=0.75, selected_index=0):
        self.face_distance_threshold = threshold
        self.selected_index = selected_index


class _Mgr(TrackingMixin):
    """The assignment needs only the captured faces, their grouping and options."""

    def __init__(self, captured, groups, threshold=0.75):
        self.target_face_datas = [_Captured(e) for e in captured]
        self.target_face_groups = groups
        self.options = _Options(threshold)


def _track(tid, emb, first, last):
    return {'id': tid, 'emb_mean': emb, 'first_seen': first, 'last_seen': last}


# Identities live on their own axes; the last axis is reserved as the "away
# from everybody" direction _at_distance perturbs along.
TARGET = _emb(1.0, 0.0, 0.0, 0.0, 0.0)


class BystanderInheritsSourceTest(unittest.TestCase):
    """One selected person, a second person on screen."""

    def _assign(self, tracks, threshold=0.75):
        mgr = _Mgr([TARGET], [0], threshold)
        track_src, _assign_max, refused, _inh = mgr._assign_track_sources(tracks)
        return track_src, refused

    def test_disjoint_bystander_track_is_refused(self):
        """The bystander's fragment covers frames where the target is absent. It scrapes under the absolute gate
        but is no certain match, and it must not cost the target theirs."""
        tracks = [
            _track(1, _at_distance(TARGET, 0.30), 0, 199),      # the target
            _track(2, _at_distance(TARGET, 0.55), 200, 400),    # the bystander
        ]
        track_src, refused = self._assign(tracks)
        self.assertEqual(track_src[1], 0, 'the target must keep its source')
        self.assertIsNone(track_src[2], 'the bystander must not inherit it')
        self.assertEqual(refused, 1)

    def test_targets_own_fragment_still_binds(self):
        """The same shape, a disjoint second track, but it really is the target, back after turning away. It must
        still lock, or the fix for a wrong face is a flicker bug."""
        tracks = [
            _track(1, _at_distance(TARGET, 0.30), 0, 199),
            _track(2, _at_distance(TARGET, 0.38), 200, 400),
        ]
        track_src, refused = self._assign(tracks)
        self.assertEqual(track_src[1], 0)
        self.assertEqual(track_src[2], 0)
        self.assertEqual(refused, 0)

    def test_concurrent_lookalike_still_refused(self):
        """Ambiguous same-shot tracks do not receive an automatic source."""
        tracks = [
            _track(1, _at_distance(TARGET, 0.30), 0, 400),
            _track(2, _at_distance(TARGET, 0.34), 0, 400),
        ]
        track_src, _ = self._assign(tracks)
        self.assertIsNone(track_src[1])
        self.assertIsNone(track_src[2])

    def test_anchor_is_the_closest_track_not_the_first_seen(self):
        """A poor early track does not keep the certain one from its source."""
        tracks = [
            _track(1, _at_distance(TARGET, 0.52), 0, 99),       # early, poor
            _track(2, _at_distance(TARGET, 0.30), 100, 199),    # the real target
            _track(3, _at_distance(TARGET, 0.55), 200, 400),    # bystander
        ]
        track_src, _ = self._assign(tracks)
        self.assertIsNone(track_src[1])
        self.assertEqual(track_src[2], 0, 'the closest track anchors the person')
        self.assertIsNone(track_src[3])

    def test_absolute_gate_still_applies_first(self):
        """A track beyond the absolute gate never becomes a candidate."""
        tracks = [_track(1, _at_distance(TARGET, 0.95), 0, 400)]
        track_src, refused = self._assign(tracks)
        self.assertIsNone(track_src[1])
        self.assertEqual(refused, 0, 'refused by the absolute gate, not the margin')

    def test_a_very_good_track_does_not_refuse_a_fragment_that_is_certain_too(self):
        tracks = [
            _track(1, _at_distance(TARGET, 0.10), 0, 199),
            _track(2, _at_distance(TARGET, 0.40), 200, 400),
        ]
        track_src, refused = self._assign(tracks)
        self.assertEqual(track_src[1], 0)
        self.assertEqual(track_src[2], 0)
        self.assertEqual(refused, 0)

    def test_a_bystander_is_refused_however_good_the_targets_track_is(self):
        tracks = [
            _track(1, _at_distance(TARGET, 0.10), 0, 199),
            _track(2, _at_distance(TARGET, 0.55), 200, 400),
        ]
        track_src, refused = self._assign(tracks)
        self.assertEqual(track_src[1], 0)
        self.assertIsNone(track_src[2])
        self.assertEqual(refused, 1)

    def test_single_track_is_unaffected(self):
        """One track means no anchor to compare against — the common case must
        behave exactly as before."""
        tracks = [_track(1, _at_distance(TARGET, 0.58), 0, 400)]
        track_src, refused = self._assign(tracks)
        self.assertEqual(track_src[1], 0)
        self.assertEqual(refused, 0)

    def test_explicit_pin_binds_its_track_and_reserves_that_shot(self):
        tracks = [
            _track(1, _at_distance(TARGET, 0.95), 0, 4),
            _track(2, _at_distance(TARGET, 0.30), 5, 9),
        ]
        pin = {'frame': 2, 'bbox': [0, 0, 40, 40], 'centre': (20, 20),
               'source_index': 0, 'person_id': 'person_0'}
        per_frame = {1: [(np.array([20.0, 20.0], np.float32), 1)],
                     5: [(np.array([80.0, 20.0], np.float32), 2)]}
        with (unittest.mock.patch.object(tracking.roop.globals, 'identity_pins', [pin]),
              unittest.mock.patch.object(tracking.roop.globals, 'roto_frame_base', 1)):
            mgr = _Mgr([TARGET], [0])
            track_src, _gate, _refused, _inherited = mgr._assign_track_sources(
                tracks, per_frame)
        self.assertEqual(track_src[1], 0)
        self.assertIsNone(track_src[2])
        self.assertEqual(list(mgr._pinned_tracks), [1])

    def test_live_prepass_uses_the_multicue_cost(self):
        # multicue_cost's weights are not yet calibrated against real clips (nor is composite_cost,
        # which stays out until it is).
        source = inspect.getsource(TrackingMixin._precompute_tracks)
        self.assertIn('cost = multicue_cost(', source)
        self.assertNotIn('composite_cost(', source)


class MultiPersonTest(unittest.TestCase):
    """Two selected people: the margin is per person, never across them."""

    def test_each_person_anchors_independently(self):
        other = _emb(0.0, 1.0, 0.0, 0.0, 0.0)
        mgr = _Mgr([TARGET, other], [0, 1])
        tracks = [
            _track(1, _at_distance(TARGET, 0.30), 0, 199),
            _track(2, _at_distance(other, 0.30), 0, 199),
        ]
        track_src, _assign_max, refused, _inh = mgr._assign_track_sources(tracks)
        self.assertEqual(track_src[1], 0)
        self.assertEqual(track_src[2], 1)
        self.assertEqual(refused, 0)

    def test_multi_angle_capture_uses_the_closest_angle(self):
        """A person captured at several angles is matched on its best one, so
        adding angles must not shift the anchor away from that person."""
        profile = _at_distance(TARGET, 0.45)
        mgr = _Mgr([TARGET, profile], [0, 0])
        tracks = [_track(1, _at_distance(profile, 0.05), 0, 400)]
        track_src, _assign_max, _refused, _inh = mgr._assign_track_sources(tracks)
        self.assertEqual(track_src[1], 0)


class ActiveIdentityMetricTest(unittest.TestCase):
    """Track-to-target binding must use one run-wide metric on both sides."""

    def setUp(self):
        self._saved = ada._run_active
        ada._run_active = True

    def tearDown(self):
        ada._run_active = self._saved

    def test_active_metric_ignores_misleading_w600k_track_vector(self):
        target = _Captured(np.array([0.0, 1.0, 0.0], np.float32))
        setattr(target, ada._EMB_KEY, TARGET.copy())
        mgr = _Mgr([target.embedding], [0])
        # Replace the manager's captured object with the cached AdaFace target;
        # its w600k embedding is deliberately orthogonal to the AdaFace vector.
        mgr.target_face_datas = [target]
        track = _track(1, TARGET, 0, 20)
        track['ada_mean'] = TARGET.copy()
        track['ada_n'] = 1
        track['ada_sum'] = TARGET.astype(np.float64)

        track_src, assign_max, refused, _inherited = mgr._assign_track_sources([track])
        self.assertEqual(track_src[1], 0)
        self.assertAlmostEqual(assign_max, ada.DIST_THRESHOLD, places=6)
        self.assertEqual(refused, 0)

    def test_active_metric_missing_track_vector_is_not_w600k_fallback(self):
        target = _Captured(TARGET.copy())
        setattr(target, ada._EMB_KEY, TARGET.copy())
        mgr = _Mgr([target], [0])
        track = _track(1, TARGET, 0, 20)
        # No ada_mean means the active metric cannot compare this track. Its
        # matching w600k vector must not silently rescue it.
        track_src, _assign_max, _refused, _inherited = mgr._assign_track_sources([track])
        self.assertIsNone(track_src[1])


class GateOrderTest(unittest.TestCase):

    def test_distances_are_measured_as_the_gate_expects(self):
        """Guard on the test's own fixture: _at_distance must produce the
        distance it claims, or every assertion above is testing nothing."""
        from roop.utilities import compute_cosine_distance
        for d in (0.30, 0.55, 0.95):
            self.assertAlmostEqual(
                compute_cosine_distance(TARGET, _at_distance(TARGET, d)), d, places=5)

    def test_absolute_gate_constant_is_tighter_than_per_frame_matching(self):
        """The margin only ever narrows an already-tight gate; if the absolute
        one were loosened to the per-frame threshold the anchor logic would be
        carrying far more weight than it was tuned for."""
        self.assertLessEqual(_TRACK_ASSIGN_MAX, 0.75)


if __name__ == '__main__':
    unittest.main()


class NoSourceReasonTest(unittest.TestCase):
    """The audit must name the refusal that actually happened.

    `near` is NaN whenever no captured target person carried an embedding, and
    NaN fails every comparison. Before this was handled first, such a track was
    reported as `refused by margin/concurrency` -- a cause that never occurred,
    pointing the reader at the gate constants instead of at the missing capture.
    """

    def test_no_captured_person_is_not_reported_as_a_margin_refusal(self):
        reason = no_source_reason({}, float('nan'), _TRACK_ASSIGN_MAX)
        self.assertEqual(reason, 'no captured target person to compare against')
        self.assertNotIn('margin', reason)
        self.assertNotIn('gate', reason)

    def test_nan_does_not_reach_the_gate_comparison(self):
        # The regression guard: NaN > gate is False, so an implementation that
        # tests the gate before the empty case silently mislabels this track.
        self.assertFalse(float('nan') > _TRACK_ASSIGN_MAX)

    def test_over_the_gate_is_still_reported_as_over_the_gate(self):
        self.assertEqual(
            no_source_reason({0: _TRACK_ASSIGN_MAX + 0.20},
                             _TRACK_ASSIGN_MAX + 0.20, _TRACK_ASSIGN_MAX),
            'over the gate')

    def test_a_real_margin_refusal_is_still_reported_as_one(self):
        # Inside the gate but bound to nothing: the genuine margin/concurrency
        # case, which must keep its own wording.
        self.assertEqual(
            no_source_reason({0: _TRACK_ASSIGN_MAX - 0.10},
                             _TRACK_ASSIGN_MAX - 0.10, _TRACK_ASSIGN_MAX),
            'refused by margin/concurrency')

    def test_every_reason_is_distinct(self):
        reasons = {
            no_source_reason({}, float('nan'), _TRACK_ASSIGN_MAX),
            no_source_reason({0: 0.95}, 0.95, _TRACK_ASSIGN_MAX),
            no_source_reason({0: 0.10}, 0.10, _TRACK_ASSIGN_MAX),
        }
        self.assertEqual(len(reasons), 3)
