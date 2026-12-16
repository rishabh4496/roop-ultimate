"""The backend glue React UI 2.0 gained in the readiness pass (docs/PIPELINE_STATE.md §12).

Each test drives the named site and reads what it produced: the composed grade LUT, the restored project
settings, the DFM import refusals, the leftover-slice cleanup, the per-job telemetry, the audition audio and
the preview's diagnostic payload.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from unittest import mock

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(APP)
sys.path.insert(0, APP)

import roop.globals as G  # noqa: E402

UI2 = os.path.join(ROOT, 'react-ui-v2', 'src')


def _cube(path, fn, size=2):
    rows = []
    for b in range(size):
        for g in range(size):
            for r in range(size):
                rows.append('%f %f %f' % fn(r / (size - 1), g / (size - 1), b / (size - 1)))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('LUT_3D_SIZE %d\n' % size + '\n'.join(rows) + '\n')


class Grade(unittest.TestCase):
    def setUp(self):
        from roop import color_grade
        self.g = color_grade
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_neutral_sliders_leave_the_users_own_lut_untouched(self):
        lut = os.path.join(self.dir, 'look.cube')
        _cube(lut, lambda r, g, b: (r, g, b))
        params = self.g.params_from({})
        self.assertTrue(self.g.is_neutral(params))
        self.assertEqual(self.g.effective_lut(params, lut), lut)
        self.assertFalse(self.g.effective_lut(params, ''))

    def test_sliders_compose_a_cube_that_changes_pixels(self):
        from PIL import ImageFilter
        self.assertTrue(callable(ImageFilter.Color3DLUT))
        with mock.patch.object(self.g, 'COMPOSED_DIR', os.path.join(self.dir, 'composed')):
            path = self.g.effective_lut(self.g.params_from({'gain_m': 0.5}), '')
            self.assertTrue(os.path.isfile(path))
            out = self.g.apply_bgr(np.full((4, 4, 3), 200, np.uint8), path)
        self.assertEqual(out.shape, (4, 4, 3))
        self.assertLess(int(out[0, 0, 0]), 160)

    def test_legacy_slider_names_still_read(self):
        self.assertEqual(self.g.params_from({'color_gain': 1.5})['gain_m'], 1.5)

    def test_a_1d_lut_is_refused(self):
        path = os.path.join(self.dir, 'one.cube')
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write('LUT_1D_SIZE 2\n0 0 0\n1 1 1\n')
        with self.assertRaisesRegex(ValueError, '1D LUT'):
            self.g.parse_cube(path)


class Projects(unittest.TestCase):
    def test_request_names_win_and_machine_keys_are_not_restored(self):
        from project_checkpoint import settings_from_payload
        got = settings_from_payload({'enhancer': 'GFPGAN', 'selected_enhancer': 'old', 'face_distance': 0.6,
                                     '_private': 1, 'provider': 'cpu', 'swap_model': None})
        self.assertEqual(got['selected_enhancer'], 'GFPGAN')
        self.assertEqual(got['max_face_distance'], 0.6)
        for key in ('enhancer', '_private', 'provider', 'swap_model'):
            self.assertNotIn(key, got)

    def test_runtime_identity_records_the_restorer_the_request_named(self):
        from project_checkpoint import runtime_identity
        cfg = types.SimpleNamespace(selected_enhancer='UltraMax', hardware={})
        self.assertEqual(runtime_identity({'enhancer': 'GPEN 256'}, cfg)['models']['enhancer'], 'GPEN 256')
        self.assertEqual(runtime_identity({}, cfg)['models']['enhancer'], 'UltraMax')

    def test_only_missing_inputs_block_a_load(self):
        from project_checkpoint import load_blockers, PROJECT_SCHEMA_VERSION
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b'x')
        self.addCleanup(os.remove, fh.name)
        record = {'schema_version': PROJECT_SCHEMA_VERSION,
                  'inputs': {'sources': [{'path': fh.name}], 'target': {'path': fh.name}}}
        self.assertEqual(load_blockers(record), [])
        record['inputs']['target'] = {'path': fh.name + '.gone'}
        self.assertEqual(len(load_blockers(record)), 1)

    def test_one_refused_value_costs_that_key_only(self):
        import routes_projects
        saved = {}
        api = types.SimpleNamespace(
            roop_globals=types.SimpleNamespace(CFG=types.SimpleNamespace(blend_ratio=1.0, max_threads=4)),
            _validate_settings_payload=lambda v: 'bad' if 'max_threads' in v else None,
            save_settings=saved.update)
        record = {'settings': {'payload': {'blend_ratio': 0.5, 'max_threads': -1, 'nonsense': 1}}}
        with mock.patch.object(routes_projects, '_api', lambda: api):
            self.assertEqual(routes_projects._restore_settings(record), ['blend_ratio'])
        self.assertEqual(saved, {'blend_ratio': 0.5})

    def test_tool_state_comes_back_from_the_record(self):
        from roop.project_io import clip_tool_state
        got = clip_tool_state({'roto_polygons': json.dumps([{'id': 1}]), 'audio_offset_ms': 40,
                               'clip_timeline': {'markers': [5], 'curves': {'blend': []}}}, {}, {})
        self.assertEqual(got['roto'], [{'id': 1}])
        self.assertEqual(got['markers'], [5])
        self.assertEqual(got['audio'], {'audio_offset_ms': 40})


class Dfm(unittest.TestCase):
    def setUp(self):
        import routes_dfm
        self.r = routes_dfm
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        patcher = mock.patch.object(routes_dfm, 'models_dir', lambda: self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _upload(self, name, data):
        from starlette.datastructures import UploadFile
        return self.r.dfm_import(UploadFile(file=io.BytesIO(data), filename=name))

    def test_wrong_extension_and_garbage_are_refused_and_leave_nothing(self):
        self.assertEqual(self._upload('model.onnx', b'x').status_code, 400)
        refused = self._upload('model.dfm', b'not a graph')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('not an ONNX graph', json.loads(refused.body)['message'])
        self.assertEqual(self.r.dfm_list()['models'], [])
        self.assertEqual([n for _, _, names in os.walk(self.dir) for n in names], [])

    def test_import_inspects_a_valid_graph_and_lists_it(self):
        from onnx import TensorProto, helper
        shape = [1, 8, 8, 3]
        graph = helper.make_graph(
            [helper.make_node("Identity", ["in_face"], ["out_celeb_face"])],
            "dfm_import_check",
            [helper.make_tensor_value_info("in_face", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("out_celeb_face", TensorProto.FLOAT, shape)],
        )
        model = helper.make_model(graph, ir_version=8,
                                  opset_imports=[helper.make_opsetid("", 13)])
        imported = self._upload("actor.dfm", model.SerializeToString())
        self.assertEqual((imported["key"], imported["size"]), ("dfm:actor", 8))
        self.assertEqual([m["key"] for m in self.r.dfm_list()["models"]], ["dfm:actor"])

    def test_helpers_report_what_is_on_disk(self):
        with open(os.path.join(self.dir, 'xseg.onnx'), 'wb') as fh:
            fh.write(b'abc')
        rows = {h['id']: h for h in self.r.helper_status()['helpers']}
        self.assertTrue(rows['xseg']['ready'])
        self.assertFalse(rows['bisenet']['ready'])
        self.assertEqual(rows['xseg']['files'][0]['bytes'], 3)


class OrphanSlices(unittest.TestCase):
    def test_only_listed_folders_are_deleted(self):
        import routes_queue
        from roop import segment_output
        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out, True)
        root = os.path.join(out, segment_output.SEGMENTS_DIRNAME)
        for name in ('left_over', 'keep'):
            os.makedirs(os.path.join(root, name))
            with open(os.path.join(root, name, 'seg_0000.mp4'), 'wb') as fh:
                fh.write(b'1234')
        with mock.patch.object(routes_queue.roop_globals, 'output_path', out), \
                mock.patch.dict(routes_queue._queue, {'jobs': [], 'running': False}):
            listed = routes_queue.queue_segment_orphans()['orphans']
            self.assertEqual([(o['name'], o['files'], o['bytes']) for o in listed], [('keep', 1, 4), ('left_over', 1, 4)])
            result = routes_queue.queue_segment_orphans_delete({'names': ['left_over', '..', 'nope']})
        self.assertEqual(result['removed'], ['left_over'])
        self.assertTrue(os.path.isdir(os.path.join(root, 'keep')))


class Telemetry(unittest.TestCase):
    def test_job_summary_carries_the_four_numbers_and_invents_none(self):
        from roop import stage_telemetry
        with mock.patch.object(stage_telemetry._vram, "start"):
            stage_telemetry.begin_run(10)
        with mock.patch.object(stage_telemetry, "_smart_skip_enabled", return_value=None):
            summary = stage_telemetry.build_summary(ok=True)
        telemetry = summary['telemetry']
        self.assertEqual(set(telemetry), {'dropped_frames', 'fallback_count', 'average_fps', 'peak_vram_gb'})
        self.assertEqual(telemetry['fallback_count'], 0)
        self.assertIsNone(telemetry['average_fps'])


class Audition(unittest.TestCase):
    def setUp(self):
        from roop.ffmpeg_path import ffmpeg_binary
        self.ffmpeg = ffmpeg_binary()
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _clip(self, name, audio):
        path = os.path.join(self.dir, name)
        cmd = [self.ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=10:duration=1']
        if audio:
            cmd += ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=1']
        subprocess.run(cmd + ['-shortest', path], check=True)
        return path

    def test_audio_is_decoded_once_and_a_silent_clip_is_none(self):
        from roop import audition
        cache = os.path.join(self.dir, 'cache')
        wav = audition.audition_wav(self._clip('talk.mp4', True), cache)
        with wave.open(wav) as fh:
            self.assertEqual((fh.getframerate(), fh.getnchannels()), (audition.SAMPLE_RATE, 1))
            self.assertGreater(fh.getnframes(), audition.SAMPLE_RATE // 2)
        stamp = os.path.getmtime(wav)
        self.assertEqual(audition.audition_wav(os.path.join(self.dir, 'talk.mp4'), cache), wav)
        self.assertEqual(os.path.getmtime(wav), stamp)
        self.assertIsNone(audition.audition_wav(self._clip('mute.mp4', False), cache))
        self.assertEqual([n for n in os.listdir(cache) if n.endswith('.part')], [])


class PreviewAnswers(unittest.TestCase):
    def test_missing_model_reason_is_passed_on(self):
        import api
        said = "Model 'x.onnx' is not available locally and could not be downloaded (offline)."
        self.assertEqual(api._missing_model_reason(RuntimeError(said)), said)
        self.assertEqual(api._missing_model_reason(FileNotFoundError("DFM model 'a' not found at z")),
                         "DFM model 'a' not found at z")
        self.assertIsNone(api._missing_model_reason(RuntimeError('CUDA out of memory')))

    def test_diagnostics_brush_is_yellow_and_execution_is_reported(self):
        from roop import preview_diagnostics as D
        self.assertEqual(D.COLORS['brush'], (0, 220, 255))       # BGR
        with mock.patch.object(G, 'execution_providers', ['CUDAExecutionProvider'], create=True):
            meta = D.collect(D.DiagnosticSink(), (8, 8, 3), [], [], [], acquire=0.75, hold=0.95)
        self.assertEqual(meta['colors']['brush'], 'yellow')
        self.assertEqual(meta['execution']['provider'], 'cuda')
        self.assertEqual(set(meta['execution']), {'provider', 'downgrades', 'last_downgrade', 'fallbacks'})


class TypesSync(unittest.TestCase):
    """react-ui-v2/src/engine/types*.ts against what the engine serves."""

    @staticmethod
    def _interface(source, name):
        body = source.split('export interface %s {' % name, 1)[1].split('\n}', 1)[0]
        return [line.strip().split(':', 1)[0].rstrip('?').strip('"')
                for line in body.splitlines() if ':' in line and not line.strip().startswith(('/', '*'))]

    def _read(self, name):
        with open(os.path.join(UI2, 'engine', name), encoding='utf-8') as fh:
            return fh.read().replace('\r\n', '\n')

    def test_swap_pipeline_config_names_every_setting(self):
        with open(os.path.join(APP, 'settings.schema.json'), encoding='utf-8') as fh:
            settings = json.load(fh)['settings']
        self.assertEqual(self._interface(self._read('types.generated.ts'), 'SwapPipelineConfig'), list(settings))

    def test_diagnostic_frame_meta_matches_collect(self):
        from roop import preview_diagnostics as D
        meta = D.collect(D.DiagnosticSink(), (8, 8, 3), [[0, 0, 4, 4]], [None], [None], acquire=0.75, hold=0.95)
        types_ts = self._read('types.ts')
        self.assertEqual(sorted(self._interface(types_ts, 'DiagnosticFrameMeta')),
                         sorted([*meta, 'error']))
        face = set(self._interface(types_ts, 'DiagnosticFace'))
        self.assertLessEqual(set(meta['faces'][0]), face)


if __name__ == '__main__':
    unittest.main()
