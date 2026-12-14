"""Stage 6: the A-tier control registry (react-ui-v2/src/engine/atier/controls.ts, exported to
controls.generated.json) against the backend it claims to drive, and the preview diagnostics.

Pinned here:
- every registry key is a live `Settings` attribute whose default the UI shows,
- every key round-trips through POST /api/settings -> config.yaml -> a fresh Settings load
  (the same handler the UI's debounced setSettings calls), at a value different from its default,
- every `reads` site named as `path:Symbol` exists (a control may not point at nothing),
- select options are values the engine accepts (stage4 CHOICES), presets stay in range and keep
  hold >= acquire, and the hysteresis guard refuses hold < acquire,
- the three new settings reach their live env readers, and far_cheek_feather 0 turns the Stage 4
  taper off (1 = the old call),
- preview_diagnostics: lock states, the overlay colour order, HUD box matching, rotated faces.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(APP)
sys.path.insert(0, APP)

import roop.globals as G  # noqa: E402

REGISTRY = os.path.join(ROOT, 'react-ui-v2', 'src', 'engine', 'atier', 'controls.generated.json')


def _registry():
    with open(REGISTRY, encoding='utf-8') as fh:
        return json.load(fh)


def _probe(field, current):
    """A valid value different from `current`."""
    kind = field['kind']
    if kind == 'switch':
        on = field.get('on', True)
        off = field.get('off', False)
        return off if current == on else on
    if kind == 'select':
        opts = field.get('options') or []
        for o in opts:
            v = o['value'] if isinstance(o, dict) else o
            if v != current:
                return v
        return None
    lo, hi, step = field['min'], field['max'], field['step']
    v = lo + round(((hi - lo) * 0.37) / step) * step
    if field.get('integer'):
        v = int(round(v))
    else:
        v = round(v, 6)
    if v == current:
        v = hi if not field.get('integer') else int(hi)
    return v


class _EnvAndGlobals(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        self._globals = dict(vars(G))
        import settings as S
        self.S = S
        self.dir = tempfile.mkdtemp(prefix='s6cfg_')
        self.path = os.path.join(self.dir, 'config.yaml')
        self.cfg = S.Settings(self.path)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        for k in list(vars(G)):
            if k not in self._globals:
                delattr(G, k)
        for k, v in self._globals.items():
            setattr(G, k, v)
        shutil.rmtree(self.dir, ignore_errors=True)


class RegistryMatchesSettings(_EnvAndGlobals):
    def test_registry_is_not_empty_and_keys_are_unique(self):
        keys = [f['key'] for f in _registry()['fields']]
        self.assertGreater(len(keys), 40)
        self.assertEqual(len(keys), len(set(keys)))

    def test_every_key_is_a_settings_attribute_with_the_default_the_ui_shows(self):
        for f in _registry()['fields']:
            self.assertTrue(hasattr(self.cfg, f['key']), f['key'])
            self.assertEqual(getattr(self.cfg, f['key']), f['fallback'], f['key'])

    def test_every_named_reader_exists(self):
        checked = 0
        for f in _registry()['fields']:
            m = re.match(r'^(?:app/)?(roop/[\w/]+\.py|[\w]+\.py):([A-Za-z_][\w.]*)', f['reads'])
            if not m:
                continue
            path = os.path.join(APP, m.group(1))
            self.assertTrue(os.path.isfile(path), f"{f['key']}: {path}")
            with open(path, encoding='utf-8') as fh:
                src = fh.read()
            for part in m.group(2).split('.'):
                self.assertIn(part, src, f"{f['key']}: {m.group(2)} in {m.group(1)}")
            checked += 1
        self.assertGreater(checked, 10)

    def test_select_options_are_engine_choices(self):
        from roop.stage4_settings import CHOICES
        for f in _registry()['fields']:
            if f['kind'] != 'select' or f['key'] not in CHOICES:
                continue
            for o in f['options']:
                v = o['value'] if isinstance(o, dict) else o
                self.assertIn(v, CHOICES[f['key']], f['key'])

    def test_slider_ranges_fit_the_api_validator(self):
        import api
        ranges = {**api._SETTINGS_INT_RANGES, **api._SETTINGS_FLOAT_RANGES}
        self.assertIn('occlusion_grace_frames', ranges)
        for f in _registry()['fields']:
            r = ranges.get(f['key'])
            if f['kind'] != 'slider' or not r:
                continue
            lo, hi = r[0], r[1]
            self.assertGreaterEqual(f['min'], lo, f['key'])
            self.assertLessEqual(f['max'], hi, f['key'])


class RoundTrip(_EnvAndGlobals):
    @classmethod
    def setUpClass(cls):
        import api
        cls.api = api

    def _save(self, body):
        with mock.patch.object(G, 'CFG', self.cfg):
            return self.api.save_settings(dict(body))

    def _get(self):
        with mock.patch.object(G, 'CFG', self.cfg):
            return self.api.get_settings()

    def test_every_control_round_trips_through_the_settings_route_and_the_file(self):
        fields = _registry()['fields']
        # Keep the hysteresis valid whatever acquire is probed at.
        sent = {}
        for f in fields:
            v = _probe(f, getattr(self.cfg, f['key']))
            if v is None:
                continue   # a meta-list select (restorer_2): options come from the install
            sent[f['key']] = v
        sent['track_hold_distance'] = max(sent.get('track_hold_distance', 0), sent.get('max_face_distance', 0.75))
        r = self._save(sent)
        self.assertEqual(r, {'status': 'success'}, getattr(r, 'body', r))
        got = self._get()
        fresh = self.S.Settings(self.path)
        for k, v in sent.items():
            self.assertEqual(got.get(k), v, f'GET {k}')
            self.assertEqual(getattr(fresh, k), v, f'config.yaml {k}')

    def test_restorer_2_round_trips(self):
        self.assertEqual(self._save({'restorer_2': 'GFPGAN'}), {'status': 'success'})
        self.assertEqual(self.S.Settings(self.path).restorer_2, 'GFPGAN')

    def test_hold_below_acquire_is_refused_and_nothing_is_stored(self):
        r = self._save({'max_face_distance': 0.9, 'track_hold_distance': 0.5})
        self.assertEqual(getattr(r, 'status_code', None), 400)
        self.assertEqual(self.cfg.track_hold_distance, 0.95)
        # hold 0 = hold off, allowed; an acquire-only payload is never refused by the guard.
        self.assertEqual(self._save({'track_hold_distance': 0.0}), {'status': 'success'})
        self.assertEqual(self._save({'max_face_distance': 1.2}), {'status': 'success'})

    def test_out_of_range_new_settings_are_refused(self):
        for bad in ({'occlusion_grace_frames': 46}, {'occlusion_grace_frames': -1},
                    {'far_cheek_feather': 1.5}, {'track_hold_distance': 2.5}):
            r = self._save(bad)
            self.assertEqual(getattr(r, 'status_code', None), 400, bad)

    def test_every_preset_saves_as_a_profile_shape_and_stays_in_range(self):
        reg = _registry()
        by_key = {f['key']: f for f in reg['fields']}
        names = {p['name'] for p in reg['presets']}
        self.assertEqual(len(reg['presets']), 4)
        for want in ('Realtime Preview', 'A-Tier Cinema', 'Extreme Angle', 'Ultra Fast Batch'):
            self.assertTrue(any(want in n for n in names), want)
        for p in reg['presets']:
            patch = p['patch']
            for k, v in patch.items():
                self.assertTrue(hasattr(self.cfg, k), f"{p['id']}: {k}")
                f = by_key.get(k)
                if f and f['kind'] == 'slider':
                    self.assertGreaterEqual(v, f['min'], f"{p['id']}: {k}")
                    self.assertLessEqual(v, f['max'], f"{p['id']}: {k}")
            acq = patch.get('max_face_distance', self.cfg.max_face_distance)
            hold = patch.get('track_hold_distance', self.cfg.track_hold_distance)
            self.assertTrue(hold <= 0 or hold >= acq, p['id'])
            cfg = self.S.Settings(os.path.join(self.dir, f"{p['id']}.yaml"))
            with mock.patch.object(G, 'CFG', cfg):
                self.assertEqual(self.api.save_settings(dict(patch)), {'status': 'success'}, p['id'])


class LiveReaders(_EnvAndGlobals):
    def test_new_settings_export_to_the_env_their_readers_read(self):
        import api
        from roop.procmgr_runtime import selected_hold_dist, track_occ_absorb_max
        from roop.profile_feather import strength
        with mock.patch.object(G, 'CFG', self.cfg):
            self.assertEqual(api.save_settings({'max_face_distance': 0.7, 'track_hold_distance': 1.1,
                                                'occlusion_grace_frames': 30, 'far_cheek_feather': 0.0}),
                             {'status': 'success'})
        self.assertAlmostEqual(selected_hold_dist(), 1.1)
        self.assertEqual(track_occ_absorb_max(), 30)
        self.assertEqual(strength(), 0.0)

    def test_reader_defaults_equal_the_old_constants(self):
        from roop import procmgr_runtime as R
        for k in ('ROOP_SELECTED_HOLD', 'ROOP_TRACK_OCC_ABSORB_MAX'):
            os.environ.pop(k, None)
        self.assertEqual(R.selected_hold_dist(), 0.95)
        self.assertEqual(R.track_occ_absorb_max(), 15)

    def test_far_cheek_feather_scales_the_stage4_taper(self):
        """0 skips the taper; otherwise the setting is the scale far_cheek_weight is called with."""
        from roop import mask_engine
        from roop import profile_feather
        lm = np.zeros((106, 2), np.float32)
        lm[:, 0] = np.linspace(60, 200, 106)
        lm[:, 1] = 128 + 60 * np.sin(np.linspace(0, 6.28, 106))
        kps = np.array([[100, 110], [156, 110], [128, 140], [105, 170], [151, 170]], np.float32)
        matrix = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        calls = []
        def spy(*args):
            calls.append(args[-1])
            return np.ones((256, 256), np.float32)
        with mock.patch.object(profile_feather, 'far_cheek_weight', spy):
            with mock.patch.dict(os.environ, {'ROOP_FAR_CHEEK_FEATHER': '0'}):
                self.assertIsNone(mask_engine.anatomy(lm, kps, matrix, 60.0)[1])
            self.assertEqual(calls, [])
            for raw, want in (('1', 1.0), ('0.4', 0.4)):
                with mock.patch.dict(os.environ, {'ROOP_FAR_CHEEK_FEATHER': raw}):
                    self.assertIsNotNone(mask_engine.anatomy(lm, kps, matrix, 60.0)[1])
                self.assertAlmostEqual(calls[-1], want)


class _Face(dict):
    def __init__(self, bbox, kps, emb, **extra):
        super().__init__(**extra)
        self.bbox = np.asarray(bbox, np.float32)
        self.kps = np.asarray(kps, np.float32)
        self.embedding = emb


class _Bundle:
    def __init__(self):
        s = 256
        self.boundary = np.zeros((s, s), np.float32)
        self.boundary[40:216, 40:216] = 1
        self.xseg = np.ones((s, s), np.float32)
        self.xseg[150:216, 40:216] = 0          # a hand over the chin
        self.semantic = np.ones((s, s), np.float32)
        self.semantic[40:70, 40:216] = 0        # hair over the forehead
        self.final_alpha = self.boundary * self.xseg * self.semantic


class Diagnostics(unittest.TestCase):
    def setUp(self):
        from roop import preview_diagnostics as D
        self.D = D
        rng = np.random.default_rng(0)
        self.src = rng.normal(size=512).astype(np.float32)
        self.src /= np.linalg.norm(self.src)

    def _face(self, **extra):
        kps = [[100, 110], [156, 110], [128, 140], [105, 170], [151, 170]]
        return _Face([60, 60, 200, 220], kps, self.src.copy(), **extra)

    def test_lock_states(self):
        L = self.D.lock_state
        self.assertEqual(L(0.5, 0.75, 0.95), 'ACQUIRED')
        self.assertEqual(L(0.85, 0.75, 0.95), 'HELD')
        self.assertEqual(L(0.99, 0.75, 0.95), 'OUT')
        self.assertEqual(L(0.85, 0.75, 0.0), 'OUT')          # hold off
        self.assertEqual(L(0.99, 0.75, 0.95, synthetic=True), 'GRACE')
        self.assertEqual(L(None, 0.75, 0.95), 'OUT')
        self.assertEqual(L(None, 0.75, 0.95, gated=False), 'UNGATED')   # all-faces: no identity gate
        self.assertEqual(L(0.1, 0.75, 0.95, gated=False), 'UNGATED')
        self.assertEqual(L(None, 0.75, 0.95, synthetic=True, gated=False), 'GRACE')

    def test_record_measures_identity_and_tracks(self):
        sink = self.D.DiagnosticSink()
        sink.record(source_index=0, target_face=self._face(_track_id=7), source_embedding=self.src,
                    gate_distance=0.31, gated=True)
        rec = sink.faces[0]
        self.assertEqual(rec.track_id, 7)
        # `distance` is the GATE's (face vs the selected person's angles), not the source photo's.
        self.assertAlmostEqual(rec.distance, 0.31)
        self.assertAlmostEqual(rec.source_distance, 0.0, places=4)
        self.assertTrue(rec.gated)
        self.assertFalse(rec.synthetic)
        sink.record(source_index=1, target_face=self._face(_stage2_track=3, _coasted=True), source_embedding=self.src)
        self.assertEqual(sink.faces[1].track_id, 3)
        self.assertTrue(sink.faces[1].synthetic)

    def test_overlay_colours_carve_red_preserve_blue_swap_green(self):
        sink = self.D.DiagnosticSink()
        b = _Bundle()
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        sink.record(source_index=0, target_face=self._face(), source_embedding=self.src, matrix=M,
                    bundle=b, alpha=b.final_alpha)
        img = self.D.overlay_rgba(sink, (256, 256, 3))
        self.assertEqual(img.shape, (256, 256, 4))
        def px(y, x):
            return img[y, x]
        g, carve, keep, out = px(120, 128), px(190, 128), px(55, 128), px(10, 10)
        self.assertGreater(g[1], max(g[0], g[2]))           # BGR: green
        self.assertGreater(carve[2], max(carve[0], carve[1]))  # red
        self.assertGreater(keep[0], max(keep[1], keep[2]))   # blue
        self.assertEqual(out[3], 0)
        self.assertTrue(self.D.overlay_dataurl(sink, (256, 256, 3)).startswith('data:image/png;base64,'))

    def test_brush_layer_is_drawn_on_top(self):
        sink = self.D.DiagnosticSink()
        b = _Bundle()
        brush = np.zeros((256, 256), np.float32)
        brush[100:130, 100:130] = 1
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        sink.record(source_index=0, target_face=self._face(), source_embedding=self.src, matrix=M,
                    bundle=b, alpha=b.final_alpha * (1 - brush), brush=brush)
        img = self.D.overlay_rgba(sink, (256, 256, 3))
        p = img[115, 115]
        self.assertGreater(min(p[0], p[2]), p[1])            # magenta: B and R over G

    def test_rotated_faces_report_but_draw_no_layers(self):
        sink = self.D.DiagnosticSink()
        b = _Bundle()
        sink.record(source_index=0, target_face=self._face(), source_embedding=self.src,
                    matrix=np.eye(2, 3), bundle=b, alpha=b.final_alpha, rotation_action='rot90')
        self.assertEqual(sink.faces[0].layers, {})
        self.assertIsNone(self.D.overlay_rgba(sink, (256, 256, 3)))

    def test_hud_matches_detected_boxes_and_marks_the_rest_not_swapped(self):
        sink = self.D.DiagnosticSink()
        sink.record(source_index=0, target_face=self._face(_track_id=2), source_embedding=self.src,
                    gate_distance=0.2, gated=True)
        sink.record(source_index=0, target_face=_Face([400, 400, 480, 500], [[0, 0]] * 5, self.src.copy()),
                    source_embedding=self.src)                         # all-faces style: no gate
        kps = [[100, 110], [156, 110], [128, 140], [105, 170], [151, 170]]
        boxes = [[62, 58, 198, 222], [400, 400, 480, 500], [900, 900, 960, 980]]
        rows = self.D.hud(sink, boxes, [kps, kps, kps], ['p1', 'p2', None], acquire=0.75, hold=0.95)
        self.assertEqual([r['lock'] for r in rows], ['ACQUIRED', 'UNGATED', 'NOT_SWAPPED'])
        self.assertEqual(rows[0]['track_id'], 2)
        self.assertEqual(rows[0]['person_id'], 'p1')
        self.assertAlmostEqual(rows[0]['similarity'], 0.8, places=3)
        self.assertAlmostEqual(rows[0]['source_similarity'], 1.0, places=3)
        self.assertIsNone(rows[1]['similarity'])
        self.assertEqual(len(rows[0]['pose']), 3)
        out = self.D.collect(sink, (1000, 1000, 3), boxes, [kps, kps, kps], ['p1', 'p2', None], acquire=0.75, hold=0.95)
        self.assertEqual(out['thresholds'], {'acquire': 0.75, 'hold': 0.95})
        json.dumps(out)                                       # the route returns it as JSON

    def test_sink_is_installed_only_for_the_request(self):
        self.assertIsNone(G.preview_diagnostics)
        sink = self.D.begin()
        self.assertIs(self.D.active(), sink)
        self.D.end()
        self.assertIsNone(G.preview_diagnostics)


if __name__ == '__main__':
    unittest.main()
