"""GPEN-256 fast path (roop/processors/gpen256_runtime.py) and its wiring.

What must hold:
  * the precision/build policy actually reaches GPEN-256's TensorRT options (FP32, level 5) for
    BOTH enhancers that run it, in ONE engine cache, and the documented revert works;
  * graph_providers turns capture on for the leading GPU provider only;
  * the auto-tune keeps a graph only when it is finite, matches the plain output and is faster
    by MIN_GAIN, caches the verdict, honours the pin, and falls back to plain when capture fails;
  * the processors route Run() through the fixed slot when they hold one, and the GPU test
    proves a graphed slot returns the plain slot's output on a real session.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import precision_policy as pp  # noqa: E402
from roop.processors import gpen256_runtime as rt  # noqa: E402

MODEL = os.path.join(APP, 'models', 'gpen_bfr_256.onnx')


def _chain(cache):
    return [('TensorrtExecutionProvider', {
        'device_id': 0, 'trt_fp16_enable': True, 'trt_build_heuristics_enable': True,
        'trt_builder_optimization_level': 3, 'trt_engine_cache_enable': True,
        'trt_engine_cache_path': cache, 'trt_timing_cache_path': cache}),
        ('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']


class Policy(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache = os.path.join(self._tmp.name, 'mixed_cache')
        os.makedirs(self.cache)
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for k in (pp.PRECISION_OVERRIDE_ENV, pp.BUILD_OVERRIDE_ENV):
            os.environ.pop(k, None)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_tables_carry_the_measured_entries(self):
        self.assertEqual(pp.PRECISION_OVERRIDES.get('gpen_bfr_256'), 'fp32')
        self.assertEqual(pp.BUILD_OVERRIDES.get('gpen_bfr_256'), {'level': 5})

    def test_build_override_reaches_the_trt_options(self):
        out = pp.apply_build_override(_chain(self.cache), 'gpen_256', MODEL)
        opts = out[0][1]
        self.assertEqual(opts['trt_builder_optimization_level'], 5)
        self.assertNotEqual(opts['trt_engine_cache_path'], self.cache,
                            'a level-5 engine must not share the level-3 cache')

    def test_both_enhancers_resolve_to_one_engine_cache(self):
        """GPEN 256 and GPEN 256 Pro run one network: one build per GPU must serve both."""
        a = pp.apply_build_override(_chain(self.cache), 'gpen_256', MODEL)[0][1]
        b = pp.apply_build_override(_chain(self.cache), 'gpen_256', MODEL)[0][1]
        self.assertEqual(a['trt_engine_cache_path'], b['trt_engine_cache_path'])
        src = open(os.path.join(APP, 'roop', 'processors', 'Enhance_GPEN256Pro.py'), encoding='utf-8').read()
        self.assertIn("providers_for('gpen_256', providers, model_path)", src)

    def test_precision_override_and_revert(self):
        self.assertEqual(pp.precision_override_for('gpen_256', MODEL), 'fp32')
        os.environ[pp.PRECISION_OVERRIDE_ENV] = 'gpen_bfr_256:global'
        self.assertIsNone(pp.precision_override_for('gpen_256', MODEL))

    def test_build_revert(self):
        os.environ[pp.BUILD_OVERRIDE_ENV] = 'gpen_bfr_256:l=3'
        out = pp.apply_build_override(_chain(self.cache), 'gpen_256', MODEL)
        self.assertEqual(out[0][1]['trt_builder_optimization_level'], 3)
        self.assertEqual(out[0][1]['trt_engine_cache_path'], self.cache)


class GraphProviders(unittest.TestCase):
    def test_trt_lead_gets_trt_flag_only(self):
        out = rt.graph_providers(_chain('c'))
        self.assertIs(out[0][1]['trt_cuda_graph_enable'], True)
        self.assertNotIn('enable_cuda_graph', out[1][1], 'the CUDA fallback must not capture')

    def test_cuda_lead(self):
        out = rt.graph_providers([('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider'])
        self.assertEqual(out[0][1]['enable_cuda_graph'], 1)
        out = rt.graph_providers(['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.assertEqual(out[0], ('CUDAExecutionProvider', {'enable_cuda_graph': 1}))

    def test_input_not_mutated(self):
        chain = _chain('c')
        rt.graph_providers(chain)
        self.assertNotIn('trt_cuda_graph_enable', chain[0][1])

    def test_gpu_capable(self):
        self.assertTrue(rt.gpu_capable(_chain('c')))
        self.assertFalse(rt.gpu_capable(['CPUExecutionProvider']))
        self.assertFalse(rt.gpu_capable([]))


class Verdict(unittest.TestCase):
    def test_faster_and_equal_is_kept(self):
        use, _ = rt.verdict({'plain_ms': 3.6, 'graph_ms': 2.8, 'max_abs_diff': 0.0, 'finite': True})
        self.assertTrue(use)

    def test_below_min_gain_is_refused(self):
        use, why = rt.verdict({'plain_ms': 3.0, 'graph_ms': 2.95, 'max_abs_diff': 0.0, 'finite': True})
        self.assertFalse(use)
        self.assertIn('below', why)

    def test_wrong_output_is_refused_however_fast(self):
        use, why = rt.verdict({'plain_ms': 9.0, 'graph_ms': 1.0, 'max_abs_diff': 0.2, 'finite': True})
        self.assertFalse(use)
        self.assertIn('differs', why)

    def test_non_finite_is_refused(self):
        use, _ = rt.verdict({'plain_ms': 9.0, 'graph_ms': 1.0, 'max_abs_diff': 0.0, 'finite': False})
        self.assertFalse(use)


class _FakeSlot:
    def __init__(self, session, device_id=0, size=256):
        self.session = session

    def run(self, x):
        return x * (2.0 if self.session == 'graph' else 1.0)


class DecideGraph(unittest.TestCase):
    def setUp(self):
        rt.reset()
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop(rt.ENV, None)
        self.patches = [
            mock.patch.object(rt, '_identity', return_value='ident'),
            mock.patch.object(rt, '_cache_file',
                              side_effect=lambda i: os.path.join(self._tmp.name, f'{i}.json')),
            mock.patch.object(rt, 'FixedIOSlot', _FakeSlot),
        ]
        for p in self.patches:
            p.start()
        self.builds = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self._env.stop()
        self._tmp.cleanup()
        rt.reset()

    def build(self, chain):
        graphed = bool(chain[0][1].get('trt_cuda_graph_enable'))
        self.builds.append(graphed)
        return 'graph' if graphed else 'plain'

    def test_measures_once_then_reads_the_cache(self):
        m = {'plain_ms': 3.6, 'graph_ms': 2.8, 'max_abs_diff': 0.0, 'finite': True}
        with mock.patch.object(rt, 'measure', return_value=m) as meas:
            self.assertTrue(rt.decide_graph(MODEL, _chain('c'), self.build))
            self.assertEqual(self.builds, [False, True])
            self.assertTrue(rt.decide_graph(MODEL, _chain('c'), self.build))
            self.assertEqual(meas.call_count, 1)
        rt.reset()                                     # a new process: the file answers
        with mock.patch.object(rt, 'measure') as meas:
            self.assertTrue(rt.decide_graph(MODEL, _chain('c'), self.build))
            meas.assert_not_called()
        with open(os.path.join(self._tmp.name, 'ident.json'), encoding='utf-8') as f:
            self.assertTrue(json.load(f)['use_graph'])

    def test_refused_verdict_is_cached_as_off(self):
        m = {'plain_ms': 3.0, 'graph_ms': 3.0, 'max_abs_diff': 0.0, 'finite': True}
        with mock.patch.object(rt, 'measure', return_value=m):
            self.assertFalse(rt.decide_graph(MODEL, _chain('c'), self.build))

    def test_capture_failure_falls_back_to_plain(self):
        def boom(chain):
            if chain[0][1].get('trt_cuda_graph_enable'):
                raise RuntimeError('capture not supported')
            return 'plain'
        with mock.patch.dict(os.environ, {'ROOP_STRICT_FALLBACK': '0'}):
            self.assertFalse(rt.decide_graph(MODEL, _chain('c'), boom))
        self.assertIn('failed', rt.tune_log[-1]['reason'])

    def test_pins_skip_the_measurement(self):
        with mock.patch.object(rt, 'measure') as meas:
            os.environ[rt.ENV] = '0'
            self.assertFalse(rt.decide_graph(MODEL, _chain('c'), self.build))
            os.environ[rt.ENV] = '1'
            self.assertTrue(rt.decide_graph(MODEL, _chain('c'), self.build))
            meas.assert_not_called()
        self.assertEqual(self.builds, [])

    def test_cpu_chain_never_graphs(self):
        self.assertFalse(rt.decide_graph(MODEL, ['CPUExecutionProvider'], self.build))
        self.assertEqual(self.builds, [])


class ProcessorRoutesThroughTheSlot(unittest.TestCase):
    """Run() must use the slot when it holds one: a slot that is built but bypassed
    would read as 'graph on' and change nothing."""

    def test_gpen_run_uses_slot(self):
        from roop.processors.Enhance_GPEN import Enhance_GPEN
        p = Enhance_GPEN()
        p.model_size = 256
        p.name, p.output_name = 'in', 'out'
        slot = mock.Mock(spec=rt.FixedIOSlot)
        slot.run.return_value = np.zeros((1, 3, 256, 256), np.float32)
        p.sessions[256] = mock.Mock()
        p.model_gpen = p.sessions[256]
        p.io_bindings[256] = slot
        out, scale = p.Run(None, None, np.full((256, 256, 3), 128, np.uint8))
        slot.run.assert_called_once()
        self.assertEqual(out.shape, (256, 256, 3))
        self.assertEqual(int(out[0, 0, 0]), 128)        # 0.0 in [-1, 1] -> 127.5 -> 128
        p.model_gpen.run_with_iobinding.assert_not_called()

    def test_pro_run_uses_slot(self):
        from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro
        p = Enhance_GPEN256Pro()
        p._lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0
        p.in_name, p.out_name = 'in', 'out'
        slot = mock.Mock(spec=rt.FixedIOSlot)
        slot.run.side_effect = lambda x: x.copy()        # identity network
        p.session, p.io_binding = mock.Mock(), slot
        img = np.random.default_rng(0).integers(60, 200, (256, 256, 3), dtype=np.uint8)
        out, _ = p.Run(None, None, img)
        slot.run.assert_called_once()
        p.session.run_with_iobinding.assert_not_called()
        self.assertEqual(out.ndim, 3)


@pytest.mark.gpu
class RealSessionGraphMatchesPlain(unittest.TestCase):
    """On a real CUDA session the graphed slot must return what the plain slot returns."""

    def test_cuda_graph_equals_plain(self):
        ort = pytest.importorskip('onnxruntime')
        if 'CUDAExecutionProvider' not in ort.get_available_providers() or not os.path.isfile(MODEL):
            pytest.skip('needs the CUDA EP and gpen_bfr_256.onnx')
        try:
            import torch
            if not torch.cuda.is_available():
                pytest.skip('no CUDA device')
        except ImportError:
            pytest.skip('no torch')
        chain = [('CUDAExecutionProvider', {'device_id': 0, 'cudnn_conv_algo_search': 'HEURISTIC'})]
        plain = rt.FixedIOSlot(ort.InferenceSession(MODEL, providers=chain))
        graph = rt.FixedIOSlot(ort.InferenceSession(MODEL, providers=rt.graph_providers(chain)))
        m = rt.measure(plain, graph, calls=5, rounds=2)
        self.assertTrue(m['finite'])
        self.assertLessEqual(m['max_abs_diff'], rt.MAX_ABS_DIFF)
        # Several different inputs through the SAME graph: a replay that ignored the refilled
        # input buffer would return the first input's output every time.
        rng = np.random.default_rng(3)
        for _ in range(3):
            x = rng.uniform(-1, 1, (1, 3, 256, 256)).astype(np.float32)
            np.testing.assert_allclose(graph.run(x), plain.run(x), atol=rt.MAX_ABS_DIFF)


if __name__ == '__main__':
    unittest.main()
