"""Stage 1 verification gate: no missed swaps, no on/off, no identity swaps.

Three synthetic sequences, each run through the REAL whole-clip pre-pass
(`_precompute_tracks` -> stitch -> occlusion absorption -> `_assign_track_sources`
-> `_build_temporal_faces`) and then the REAL `ProcessMgr.swap_faces` decision for
every frame. Only the detector (scripted detections) and the compositor (records
what would be pasted) are replaced, so what is asserted is the pipeline's own
decision: which face, on which frame, gets which source.

  (a) a hand over the face for 5 frames: the detection is either lost outright or
      survives with an embedding the hand has wrecked (0.90-1.00 from the person);
  (b) a head turn 0 -> 70 -> 0 deg, with per-frame distances taken from the medians
      measured on the real head-turn clip roop-keep/angle.mp4 (live detector and
      recogniser, 311 faces: 0.149 at 0-15 deg, 0.189 15-30, 0.273 30-45, 0.311
      45-60, 0.565 past 60), and with the detector losing the face past 60 deg;
  (c) two people crossing paths, both visible, and with one hidden behind the
      other for 4 frames.

The gate: 0 unswapped frames of the selected person during (a) and (b), and 0
frames where a face receives the other person's source in (c). Each fix is also
shown to be what passes its scenario: with it switched off, the scenario fails.
"""
import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock, patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
for _p in (APP, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest                                                           # noqa: E402
pytestmark = pytest.mark.gpu        # imports insightface/the ML stack, like its siblings (no GPU work)

import roop.globals                                                     # noqa: E402
from facegeom import project_kps                                        # noqa: E402

N = 30


def _emb(*v):
    a = np.zeros(512, np.float32)
    a[:len(v)] = v
    return a / np.linalg.norm(a)


def _at_distance(base, d, axis=-1):
    perp = np.zeros_like(base)
    perp[axis] = 1.0
    perp = perp - base * float(np.dot(perp, base))
    perp /= np.linalg.norm(perp)
    c = 1.0 - d
    v = base * c + perp * float(np.sqrt(max(0.0, 1.0 - c * c)))
    return (v / np.linalg.norm(v)).astype(np.float32)


def _mix(a, b, w):
    v = (1.0 - w) * a + w * b
    return (v / np.linalg.norm(v)).astype(np.float32)


A = _emb(1, 0, 0, 0)
B = _emb(0, 1, 0, 0)


def _face(e, cx, cy, w=120.0, score=0.9, yaw=0.0):
    from insightface.app.common import Face
    h = w / 2
    t = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    s = np.cos(np.radians(yaw))
    lm = np.stack([cx + 40 * s * np.cos(t), cy + 55 * np.sin(t)], 1).astype(np.float32)
    return Face(bbox=np.array([cx - h, cy - h, cx + h, cy + h], np.float32),
                kps=project_kps(yaw, scale=w * 0.55, cx=cx, cy=cy), landmark_2d_106=lm,
                det_score=score, embedding=np.asarray(e, np.float32).copy())


def _manager(captured, mode, idconf=0.0):
    from insightface.app.common import Face
    from roop.ProcessMgr import ProcessMgr
    pm = ProcessMgr(progress=MagicMock())
    pm.options = SimpleNamespace(swap_mode=mode, selected_index=0, face_distance_threshold=0.75,
                                 sources_in_person_order=False, stabilize_face=False,
                                 stabilize_method='one_euro', stabilize_min_cutoff=0.05,
                                 stabilize_beta=0.02)
    pm.identity_confidence_threshold = idconf
    pm.target_face_datas = [Face(embedding=e.copy()) for e in captured]
    pm.target_face_groups = list(range(len(captured)))
    pm.selected_target_groups = set(range(len(captured)))
    pm.input_face_datas = [SimpleNamespace(faces=[object()]) for _ in captured]
    pm.progress_gradio = None
    pm._track_assignments = {}
    pm._track_scanned = 0
    return pm


def run_clip(script, captured, mode='selected', idconf=0.0):
    """Pre-pass + per-frame swap decision. Returns ({frame: [(centre_x, source)]}, audit, pm)."""
    from roop import procmgr_runtime as rt
    from roop.ProcessMgr import ProcessMgr
    pm = _manager(captured, mode, idconf)

    def detect(frame, *_a, **_kw):
        return list(script[frame])

    was = roop.globals.processing
    roop.globals.processing = True
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch('roop.face_util.get_all_faces', detect):
            tracks = pm._precompute_tracks(None, 0, len(script), len(script),
                                           awebp_frames=list(range(len(script))),
                                           step=1, collect_obs=True)
            pm._temporal_faces = pm._build_temporal_faces(tracks or [], 10)
    finally:
        roop.globals.processing = was
    pm._temporal_mode = True
    pm._temporal_covered = len(script)
    pm._track_mode = True
    rt._audit_reset()
    out = {}
    frame = np.zeros((480, 800, 3), np.uint8)
    for f in range(len(script)):
        pasted = []

        def composite(pending, plate, temp_frame, bystanders=None):
            pasted.extend(pending)
            return temp_frame

        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(ProcessMgr, '_composite_faces', side_effect=composite, autospec=False), \
                patch.object(ProcessMgr, '_resolve_target_person_source', lambda self, g, r: r):
            pm.swap_faces(frame, frame_idx=f)
        out[f] = [(float((p[1].bbox[0] + p[1].bbox[2]) / 2), p[0]) for p in pasted]
    return out, {k: v for k, v in rt._audit.items() if v}, pm


def bad_frames(out, expect, tol=45.0, allowed=None):
    """Frames where an expected (centre_x, source) was not pasted, or a face got a wrong source.

    `allowed(f)` lists pastes that are acceptable but not required (a hidden person's
    own source at their own predicted position, from gap-fill at the hole's edge)."""
    bad = []
    for f, got in out.items():
        exp = expect(f)
        ok = exp + (allowed(f) if allowed else [])
        miss = [e for e in exp if not any(abs(g[0] - e[0]) < tol and g[1] == e[1] for g in got)]
        wrong = [g for g in got if not any(abs(g[0] - e[0]) < tol and g[1] == e[1] for e in ok)]
        if miss or wrong:
            bad.append(f)
    return bad


# ── (a) 5-frame hand occlusion ────────────────────────────────────────────────

def occlusion_script(kind, d=0.90):
    script = []
    for f in range(N):
        if 10 <= f < 15:
            script.append([] if kind == 'lost'
                          else [_face(_at_distance(A, d), 300, 205, w=110, score=0.6)])
        else:
            script.append([_face(A, 300, 200)])
    return script


class GateA_HandOcclusion(unittest.TestCase):

    def test_detection_lost_for_5_frames(self):
        out, audit, _ = run_clip(occlusion_script('lost'), [A])
        self.assertEqual(bad_frames(out, lambda f: [(300, 0)]), [], audit)

    def test_detection_survives_with_wrecked_embedding(self):
        for d in (0.90, 1.00):
            with self.subTest(d=d):
                out, audit, _ = run_clip(occlusion_script('degraded', d), [A])
                self.assertEqual(bad_frames(out, lambda f: [(300, 0)]), [], audit)
                from roop.procmgr_runtime import AUDIT_OCC_CARRY
                self.assertEqual(audit.get(AUDIT_OCC_CARRY), 5)

    def test_with_the_identity_confidence_gate_this_install_runs(self):
        out, audit, _ = run_clip(occlusion_script('degraded'), [A], idconf=0.7)
        self.assertEqual(bad_frames(out, lambda f: [(300, 0)]), [], audit)

    def test_without_absorption_the_occluded_frames_drop(self):
        """The control: this is the defect the absorption closes."""
        with patch('roop.procmgr_tracking._TRACK_OCC_ABSORB', False):
            out, _audit, _ = run_clip(occlusion_script('degraded'), [A])
        self.assertEqual(bad_frames(out, lambda f: [(300, 0)]), [10, 11, 12, 13, 14])


# ── (b) 0 -> 70 -> 0 head turn ───────────────────────────────────────────────

def _yaw(f):
    return 70.0 * float(np.sin(np.pi * f / (N - 1)))


def measured_distance(yaw):
    """Median distance to a frontal capture by |yaw|, measured on roop-keep/angle.mp4."""
    return float(np.interp(abs(yaw), [0, 7.5, 22.5, 37.5, 52.5, 75],
                           [0.149, 0.149, 0.189, 0.273, 0.311, 0.565]))


def turn_script(lose_past=None):
    script = []
    for f in range(N):
        y = _yaw(f)
        if lose_past is not None and abs(y) >= lose_past:
            script.append([])
        else:
            script.append([_face(_at_distance(A, measured_distance(y)), 300 + y, 200, yaw=y)])
    return script


class GateB_HeadTurn(unittest.TestCase):

    def expect(self, f):
        return [(300 + _yaw(f), 0)]

    def test_turn_detected_throughout(self):
        out, audit, _ = run_clip(turn_script(), [A])
        self.assertEqual(bad_frames(out, self.expect), [], audit)

    def test_turn_detector_loses_the_profile(self):
        out, audit, _ = run_clip(turn_script(lose_past=60.0), [A])
        self.assertEqual(bad_frames(out, self.expect), [], audit)

    def test_turn_under_the_identity_confidence_gate_this_install_runs(self):
        out, audit, _ = run_clip(turn_script(), [A], idconf=0.7)
        self.assertEqual(bad_frames(out, self.expect), [], audit)

    def test_without_pose_weighting_the_profile_frames_drop_under_that_gate(self):
        """The control: the unweighted track mean misses the 0.30 bar, so every frame
        whose own distance is over it goes unswapped."""
        with patch('roop.procmgr_tracking._TRACK_POSE_WEIGHT', False):
            out, _audit, _ = run_clip(turn_script(), [A], idconf=0.7)
        self.assertGreaterEqual(len(bad_frames(out, self.expect)), 10)


# ── (c) two faces crossing ───────────────────────────────────────────────────

def _xa(f):
    return 150 + 15 * f


def _xb(f):
    return 585 - 15 * f


def crossing_script(hide=False):
    script = []
    for f in range(N):
        gap = abs(_xa(f) - _xb(f))
        if hide and gap <= 50:
            script.append([_face(B, _xb(f), 262)])                 # B in front, A hidden
            continue
        w = max(0.0, 0.45 * (1.0 - gap / 120.0))                    # crops bleed into each other
        script.append([_face(_mix(A, B, w), _xa(f), 200), _face(_mix(B, A, w), _xb(f), 262)])
    return script


def crossing_expect(hide):
    def expect(f):
        if hide and abs(_xa(f) - _xb(f)) <= 50:
            return [(_xb(f), 1)]
        return [(_xa(f), 0), (_xb(f), 1)]
    return expect


class GateC_CrossingFaces(unittest.TestCase):

    def test_no_identity_swap_any_mode(self):
        for mode in ('selected', 'all_input'):
            for hide in (False, True):
                with self.subTest(mode=mode, hide=hide):
                    out, audit, _ = run_clip(crossing_script(hide), [A, B], mode=mode)
                    self.assertEqual(bad_frames(out, crossing_expect(hide),
                                                allowed=lambda f: [(_xa(f), 0)]), [], audit)

    def test_old_all_input_order_swapped_them(self):
        """The control: sources by list position follow the screen, not the person."""
        from roop.ProcessMgr import ProcessMgr
        with patch.object(ProcessMgr, '_cast_slots', lambda self, faces: None):
            out, _audit, _ = run_clip(crossing_script(False), [A, B], mode='all_input')
        self.assertGreaterEqual(len(bad_frames(out, crossing_expect(False))), 10)


# ── The absorption's guards ─────────────────────────────────────────────────

def _track(tid, frames, x, e, n=None):
    obs = {f: _face(e, x, 200) for f in frames}
    first = min(frames)
    bb = obs[first].bbox
    return {'id': tid, 'obs': obs, 'first_seen': first, 'last_seen': max(frames),
            'first_bbox': bb.copy(), 'bbox': obs[max(frames)].bbox.copy(),
            'emb_mean': e.copy(), 'emb_n': len(frames) if n is None else n}


def _per_frame(tracks):
    pf = {}
    for t in tracks:
        for f, fc in t['obs'].items():
            bb = fc.bbox
            pf.setdefault(f, []).append((np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]), t['id']))
    return pf


class AbsorptionGuards(unittest.TestCase):

    def absorb(self, tracks, cuts=None):
        from roop.procmgr_tracking import TrackingMixin
        return TrackingMixin._absorb_occlusion_fragments(tracks, _per_frame(tracks), cuts=cuts)

    def test_fragment_inside_a_hole_is_absorbed_and_marked(self):
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        frag = _track(1, list(range(10, 15)), 300, _at_distance(A, 0.9), n=5)
        kept, alias = self.absorb([host, frag])
        self.assertEqual(alias, {1: 0})
        self.assertEqual([t['id'] for t in kept], [0])
        self.assertTrue(all(host['obs'][f].get('_occlusion_carry') for f in range(10, 15)))
        self.assertFalse(host['obs'][9].get('_occlusion_carry'))

    def test_identity_is_not_fed_by_the_absorbed_frames(self):
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        before = (host['emb_mean'].copy(), host['emb_n'])
        frag = _track(1, list(range(10, 15)), 300, _at_distance(A, 0.9), n=5)
        self.absorb([host, frag])
        np.testing.assert_array_equal(host['emb_mean'], before[0])
        self.assertEqual(host['emb_n'], before[1])

    def test_a_stranger_who_takes_the_place_is_not_absorbed(self):
        """The person's track never comes back: no hole, no absorption."""
        host = _track(0, list(range(0, 10)), 300, A)
        frag = _track(1, list(range(10, 15)), 300, _at_distance(A, 0.9), n=5)
        _kept, alias = self.absorb([host, frag])
        self.assertEqual(alias, {})

    def test_not_across_a_cut(self):
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        frag = _track(1, list(range(10, 15)), 300, _at_distance(A, 0.9), n=5)
        _kept, alias = self.absorb([host, frag], cuts={12})
        self.assertEqual(alias, {})

    def test_not_when_it_is_somebody_else_the_scan_tracked(self):
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        other = _track(2, list(range(0, 30)), 600, B)
        frag = _track(1, list(range(10, 15)), 300, _at_distance(B, 0.2), n=5)
        _kept, alias = self.absorb([host, other, frag])
        self.assertNotIn(1, alias)

    def test_not_off_the_hosts_path(self):
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        frag = _track(1, list(range(10, 15)), 600, _at_distance(A, 0.9), n=5)
        _kept, alias = self.absorb([host, frag])
        self.assertEqual(alias, {})

    def test_not_past_the_appearance_veto(self):
        from roop.procmgr_runtime import _TRACK_STITCH_EMB
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        frag = _track(1, list(range(10, 15)), 300, _at_distance(A, _TRACK_STITCH_EMB + 0.1), n=5)
        _kept, alias = self.absorb([host, frag])
        self.assertEqual(alias, {})

    def test_two_possible_hosts_is_left_alone(self):
        h1 = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        h2 = _track(2, list(range(0, 10)) + list(range(15, 30)), 340, B)
        frag = _track(1, list(range(10, 15)), 320, _at_distance(A, 0.9), n=5)
        _kept, alias = self.absorb([h1, h2, frag])
        self.assertEqual(alias, {})

    def test_switch_off(self):
        host = _track(0, list(range(0, 10)) + list(range(15, 30)), 300, A)
        frag = _track(1, list(range(10, 15)), 300, _at_distance(A, 0.9), n=5)
        with patch('roop.procmgr_tracking._TRACK_OCC_ABSORB', False):
            _kept, alias = self.absorb([host, frag])
        self.assertEqual(alias, {})


# ── Pose weighting ───────────────────────────────────────────────────────────

class IdentityWeight(unittest.TestCase):

    def test_curve(self):
        from roop.procmgr_tracking import identity_weight
        w = {y: identity_weight(_face(A, 300, 200, yaw=y)) for y in (0, 20, 45, 70)}
        self.assertEqual(w[0], 1.0)
        self.assertEqual(w[20], 1.0)
        self.assertAlmostEqual(w[45], 0.55, delta=0.05)
        self.assertAlmostEqual(w[70], 0.1, delta=1e-6)

    def test_no_keypoints_counts_fully(self):
        from roop.procmgr_tracking import identity_weight
        self.assertEqual(identity_weight(SimpleNamespace(kps=None)), 1.0)
        self.assertEqual(identity_weight(SimpleNamespace()), 1.0)

    def test_all_frontal_track_mean_is_bit_identical_to_the_old_mean(self):
        rng = np.random.default_rng(3)
        script = [[_face(_at_distance(A, float(rng.uniform(0.05, 0.3)), axis=-1 - (f % 7)), 300, 200)]
                  for f in range(N)]
        _o, _a, pm_new = run_clip(script, [A])
        with patch('roop.procmgr_tracking._TRACK_POSE_WEIGHT', False):
            _o, _a, pm_old = run_clip(script, [A])
        new = {k: v[1] for k, v in pm_new._track_source_map.items()}
        old = {k: v[1] for k, v in pm_old._track_source_map.items()}
        self.assertEqual(sorted(new), sorted(old))
        for k in new:
            np.testing.assert_array_equal(new[k], old[k])


# ── all_input slots ──────────────────────────────────────────────────────────

class CastSlots(unittest.TestCase):

    def slots(self, temporal, frame):
        from roop.ProcessMgr import ProcessMgr
        pm = ProcessMgr(progress=MagicMock())
        pm._temporal_faces = temporal
        return pm._cast_slots(temporal[frame])

    @staticmethod
    def _tf(tid, x):
        f = _face(A, x, 200)
        f['_track_id'] = tid
        return f

    def test_present_from_the_start_left_to_right(self):
        t = {f: [self._tf(7, 500), self._tf(3, 100)] for f in range(5)}
        self.assertEqual(self.slots(t, 2), [1, 0])

    def test_a_late_entrant_on_the_left_does_not_take_the_first_slot(self):
        t = {f: [self._tf(1, 400)] for f in range(5)}
        t.update({f: [self._tf(2, 100), self._tf(1, 400)] for f in range(5, 10)})
        self.assertEqual(self.slots(t, 7), [1, 0])

    def test_a_slot_is_reused_only_after_its_track_has_ended(self):
        t = {f: [self._tf(1, 100), self._tf(2, 400)] for f in range(5)}
        t.update({f: [self._tf(2, 400)] for f in range(5, 8)})          # track 1 ended at 4
        t.update({f: [self._tf(9, 100), self._tf(2, 400)] for f in range(8, 12)})
        self.assertEqual(self.slots(t, 10), [0, 1])

    def test_zero_swap_watchdog_expects_only_people_with_a_source(self):
        """Person in slot 1 alone, one source: nothing is expected, so no false warning."""
        from roop.ProcessMgr import ProcessMgr
        t = {f: [self._tf(1, 100), self._tf(2, 400)] for f in range(5)}
        t.update({f: [self._tf(2, 400)] for f in range(5, 9)})
        pm = ProcessMgr(progress=MagicMock())
        pm._temporal_faces = t
        pm.options = SimpleNamespace(swap_mode='all_input')
        pm.input_face_datas = [object()]
        pm._tls.zero_swap_expected = None
        self.assertEqual(pm._zero_swap_expected(2), 1)
        self.assertEqual(pm._zero_swap_expected(6), 0)

    def test_untracked_face_keeps_list_order(self):
        t = {0: [_face(A, 100, 200)]}
        self.assertIsNone(self.slots(t, 0))


# ── ROI re-detect picks the face that was lost, not the leftmost (audit M6) ──

class RoiRedetect(unittest.TestCase):

    def test_returns_the_face_on_the_last_box(self):
        from roop import ProcessMgr as pmmod
        frame = np.zeros((480, 800, 3), np.uint8)
        last = np.array([400, 150, 520, 270], np.float32)
        # crop origin = (400 - 60, 150 - 60) = (340, 90); the 240 px crop is upscaled 4/3 to 320

        def detect(crop, *_a, **_kw):
            bystander = _face(B, 40, 120)                 # crop-left edge
            target = _face(A, 160, 160)                    # last_bbox in the crop: (60..180) x 4/3 (upscaled to 320)
            return [bystander, target]

        with patch.object(pmmod, 'get_all_faces', detect):
            face = pmmod._detect_face_in_roi(frame, last)
        self.assertIsNotNone(face)
        self.assertAlmostEqual(float(np.dot(face.embedding, A)), 1.0, places=5)
        self.assertAlmostEqual(float((face.bbox[0] + face.bbox[2]) / 2), 460.0, delta=1.0)


if __name__ == '__main__':
    unittest.main()
