"""Enhancer CUDA graphs (roop/processors/graph_tune.py) and their wiring.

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
from roop.processors import graph_tune as rt  # noqa: E402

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


class _WeightedSlot:
    """A fake slot computing x * w. ``frozen=True`` models a TensorRT graph that keeps the
    weight it captured: ``set`` is accepted and ignored."""

    def __init__(self, frozen=False):
        self.in_name = 'x'
        self.inputs = {'x': None, 'w': None}
        self.initial = {'x': np.zeros((1, 3, 4, 4), np.float32), 'w': np.array([0.5])}
        self._x_dtype = np.float32
        self.w = 0.5
        self.frozen = frozen

    def set(self, name, value):
        if not self.frozen:
            self.w = float(np.asarray(value).reshape(-1)[0])

    def run(self, x):
        return x * self.w

    def run_many(self, feed):
        return [self.run(feed['x'])]


class SecondaryInputs(unittest.TestCase):
    def test_a_graph_that_keeps_a_captured_weight_is_refused(self):
        x = np.ones((1, 3, 4, 4), np.float32)
        m = rt.measure(_WeightedSlot(), _WeightedSlot(frozen=True), calls=2, rounds=2, x=x)
        self.assertGreater(m['max_abs_diff'], rt.MAX_ABS_DIFF)
        self.assertFalse(rt.verdict(dict(m, plain_ms=10.0, graph_ms=5.0))[0])

    def test_a_graph_that_follows_the_weight_passes(self):
        x = np.ones((1, 3, 4, 4), np.float32)
        m = rt.measure(_WeightedSlot(), _WeightedSlot(), calls=2, rounds=2, x=x)
        self.assertEqual(m['max_abs_diff'], 0.0)

    def test_alternate_differs(self):
        self.assertEqual(float(rt._alternate(np.array(0.5))), 0.9)
        self.assertEqual(float(rt._alternate(np.array([0.9]))[0]), 0.3)
        self.assertEqual(rt._alternate(np.array([0.5])).shape, (1,))


class _FakeSlot:
    def __init__(self, session, inputs=None, outputs=None, device_id=0, primary=None):
        self.session = session
        self.in_name = 'in'

    def run(self, x):
        return x * (2.0 if self.session == 'graph' else 1.0)

    def run_many(self, feed):
        return [self.run(feed[self.in_name])]


class DecideGraph(unittest.TestCase):
    def setUp(self):
        rt.reset()
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for k in (rt.ENV, 'ROOP_GPEN256_GRAPH'):
            os.environ.pop(k, None)
        self.patches = [
            mock.patch.object(rt, '_identity', return_value='ident'),
            mock.patch.object(rt, '_cache_file',
                              side_effect=lambda n, i: os.path.join(self._tmp.name, f'{n}_{i}.json')),
            mock.patch.object(rt, 'FixedIOSlot', _FakeSlot),
            mock.patch.object(rt, 'image_feeds', return_value={'in': np.zeros((1, 3, 8, 8), np.float32)}),
            mock.patch.object(rt, 'static_outputs', return_value={'out': ([1, 3, 8, 8], 'float32')}),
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

    def decide(self, chain=None, name='gpen256', **kw):
        return rt.decide(MODEL, chain or _chain('c'), self.build, name=name, size=8, **kw)

    def test_measures_once_then_reads_the_cache(self):
        m = {'plain_ms': 3.6, 'graph_ms': 2.8, 'max_abs_diff': 0.0, 'finite': True}
        with mock.patch.object(rt, 'measure', return_value=m) as meas:
            plan = self.decide()
            self.assertTrue(plan)
            self.assertEqual(plan.outputs, {'out': ([1, 3, 8, 8], 'float32')})
            self.assertEqual(self.builds, [False, True])
            self.assertTrue(self.decide())
            self.assertEqual(meas.call_count, 1)
        rt.reset()                                     # a new process: the file answers
        with mock.patch.object(rt, 'measure') as meas:
            self.assertTrue(self.decide())
            meas.assert_not_called()
        with open(os.path.join(self._tmp.name, 'gpen256_ident.json'), encoding='utf-8') as f:
            rec = json.load(f)
        self.assertTrue(rec['use_graph'])
        self.assertEqual(rec['outputs'], {'out': [[1, 3, 8, 8], 'float32']})

    def test_each_network_has_its_own_verdict_file(self):
        on = {'plain_ms': 3.6, 'graph_ms': 2.8, 'max_abs_diff': 0.0, 'finite': True}
        off = {'plain_ms': 20.0, 'graph_ms': 19.9, 'max_abs_diff': 0.0, 'finite': True}
        with mock.patch.object(rt, 'measure', side_effect=[on, off]):
            with mock.patch.object(rt, '_identity', side_effect=['a', 'b']):
                self.assertTrue(self.decide(name='gpen256'))
                self.assertFalse(self.decide(name='gfpgan'))
        self.assertEqual(sorted(os.listdir(self._tmp.name)), ['gfpgan_b.json', 'gpen256_a.json'])

    def test_timing_under_memory_pressure_is_not_cached(self):
        m = {'plain_ms': 3.6, 'graph_ms': 2.8, 'max_abs_diff': 0.0, 'finite': True}
        with mock.patch.object(rt, 'measure', return_value=m),                 mock.patch.object(rt, '_vram_tight', return_value=True):
            self.assertFalse(self.decide())
        self.assertEqual(os.listdir(self._tmp.name), [], 'a squeezed timing must be measured again')
        self.assertIn('nearly full', rt.tune_log[-1]['reason'])

    def test_a_wrong_graph_is_cached_whatever_the_memory(self):
        m = {'plain_ms': 3.6, 'graph_ms': 2.8, 'max_abs_diff': 2.1, 'finite': True}
        with mock.patch.object(rt, 'measure', return_value=m),                 mock.patch.object(rt, '_vram_tight', return_value=True):
            self.assertFalse(self.decide())
        self.assertEqual(len(os.listdir(self._tmp.name)), 1)

    def test_a_four_percent_gain_is_not_enough(self):
        self.assertFalse(rt.verdict({'plain_ms': 20.0, 'graph_ms': 19.2, 'max_abs_diff': 0.0, 'finite': True})[0])

    def test_refused_verdict_is_cached_as_off(self):
        m = {'plain_ms': 3.0, 'graph_ms': 3.0, 'max_abs_diff': 0.0, 'finite': True}
        with mock.patch.object(rt, 'measure', return_value=m):
            self.assertFalse(self.decide())

    def test_capture_failure_falls_back_to_plain(self):
        def boom(chain):
            if chain[0][1].get('trt_cuda_graph_enable'):
                raise RuntimeError('capture not supported')
            return 'plain'
        with mock.patch.dict(os.environ, {'ROOP_STRICT_FALLBACK': '0'}):
            self.assertFalse(rt.decide(MODEL, _chain('c'), boom, name='x', size=8))
        self.assertIn('failed', rt.tune_log[-1]['reason'])

    def test_pins_skip_the_measurement(self):
        with mock.patch.object(rt, 'measure') as meas:
            os.environ[rt.ENV] = '0'
            self.assertFalse(self.decide())
            os.environ[rt.ENV] = '1'
            plan = self.decide()
            self.assertTrue(plan)
            self.assertEqual(plan.outputs, {'out': ([1, 3, 8, 8], 'float32')})
            meas.assert_not_called()
        self.assertEqual(self.builds, [False], 'pinned on builds one plain session for the output spec only')

    def test_pin_list_and_legacy_env(self):
        os.environ[rt.ENV] = 'gfpgan:0, codeformer:1'
        self.assertEqual(rt.pinned('gfpgan'), 'off')
        self.assertEqual(rt.pinned('codeformer'), 'on')
        self.assertIsNone(rt.pinned('gpen256'))
        os.environ['ROOP_GPEN256_GRAPH'] = '0'
        self.assertEqual(rt.pinned('gpen256', 'ROOP_GPEN256_GRAPH'), 'off')

    def test_cpu_chain_never_graphs(self):
        self.assertFalse(self.decide(chain=['CPUExecutionProvider']))
        self.assertEqual(self.builds, [])


class Slots(unittest.TestCase):
    def test_make_slot_refuses_symbolic_outputs_without_a_spec(self):
        sess = mock.Mock()
        sess.get_inputs.return_value = [mock.Mock(type='tensor(float)')]
        sess.get_inputs.return_value[0].name = 'x'
        out = mock.Mock(type='tensor(float)', shape=['batch', 3, 512, 512])
        out.name = 'y'
        sess.get_outputs.return_value = [out]
        with self.assertRaises(ValueError):
            rt.make_slot(rt.Plan(True, None), sess, 512)

    def test_static_outputs(self):
        sess = mock.Mock()
        o = mock.Mock(type='tensor(float16)', shape=[1, 3, 512, 512])
        o.name = 'y'
        sess.get_outputs.return_value = [o]
        self.assertEqual(rt.static_outputs(sess), {'y': ([1, 3, 512, 512], 'float16')})
        o.shape = ['n', 3, 512, 512]
        self.assertIsNone(rt.static_outputs(sess))

    def test_plan_for_off_the_gpu(self):
        plan, chain, _ = rt.plan_for(MODEL, _chain('c'), None, 'cpu', name='x', size=8)
        self.assertFalse(plan)
        self.assertEqual(chain, _chain('c'))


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

    def test_gfpgan_run_uses_slot(self):
        from roop.processors.Enhance_GFPGAN import Enhance_GFPGAN
        p = Enhance_GFPGAN()
        p._lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0
        p.name = 'input'
        slot = mock.Mock(spec=rt.FixedIOSlot)
        slot.run.return_value = np.zeros((1, 3, 512, 512), np.float32)
        p.model_gfpgan, p.io_binding = mock.Mock(), slot
        out, _ = p.Run(None, None, np.full((512, 512, 3), 90, np.uint8))
        slot.run.assert_called_once()
        p.model_gfpgan.run_with_iobinding.assert_not_called()
        self.assertEqual(int(out[0, 0, 0]), 128)

    def test_codeformer_run_uses_slot_and_refills_the_weight_only_on_change(self):
        import roop.globals
        from roop.processors.Enhance_CodeFormer import Enhance_CodeFormer
        p = Enhance_CodeFormer()
        p._lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0
        i0, i1 = mock.Mock(), mock.Mock()
        i0.name, i1.name = 'x', 'w'
        p.model_inputs = [i0, i1]
        sess = mock.Mock()
        slot = mock.Mock(spec=rt.FixedIOSlot)
        slot.run.return_value = np.zeros((1, 3, 512, 512), np.float32)
        slot.w = 0.5
        p.model_codeformer, p._graph_slots = sess, {id(sess): slot}
        img = np.full((512, 512, 3), 90, np.uint8)
        with mock.patch.object(roop.globals, 'codeformer_fidelity', 0.5, create=True):
            p.Run(None, None, img)
        slot.set.assert_not_called()
        with mock.patch.object(roop.globals, 'codeformer_fidelity', 0.8, create=True):
            p.Run(None, None, img)
            p.Run(None, None, img)
        self.assertEqual(slot.set.call_count, 1)
        np.testing.assert_array_equal(slot.set.call_args[0][1], np.array([0.8]))
        self.assertEqual(slot.run.call_count, 3)
        sess.run_with_iobinding.assert_not_called()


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
        sp = ort.InferenceSession(MODEL, providers=chain)
        feeds, outs = rt.image_feeds(sp, 256), rt.static_outputs(sp)
        plain = rt.FixedIOSlot(sp, feeds, outs)
        graph = rt.FixedIOSlot(ort.InferenceSession(MODEL, providers=rt.graph_providers(chain)), feeds, outs)
        m = rt.measure(plain, graph, calls=5, rounds=2)
        self.assertTrue(m['finite'])
        self.assertLessEqual(m['max_abs_diff'], rt.MAX_ABS_DIFF)
        # Several different inputs through the SAME graph: a replay that ignored the refilled
        # input buffer would return the first input's output every time.
        rng = np.random.default_rng(3)
        for _ in range(3):
            x = rng.uniform(-1, 1, (1, 3, 256, 256)).astype(np.float32)
            np.testing.assert_allclose(graph.run(x), plain.run(x), atol=rt.MAX_ABS_DIFF)

    def test_two_inputs_and_symbolic_outputs_codeformer(self):
        """CodeFormer: a second input (the fidelity weight) and outputs the model leaves
        symbolic, probed from one plain run. The weight refilled in place must reach the graph."""
        ort = pytest.importorskip('onnxruntime')
        model = os.path.join(APP, 'models', 'CodeFormer', 'CodeFormerv0.1.onnx')
        if 'CUDAExecutionProvider' not in ort.get_available_providers() or not os.path.isfile(model):
            pytest.skip('needs the CUDA EP and CodeFormerv0.1.onnx')
        # DEFAULT, as cudnn_algo picks for the CodeFormer family: with torch's cuDNN loaded
        # (pytest imports torch) HEURISTIC fails at '/blocks.12/conv/Conv'.
        chain = [('CUDAExecutionProvider', {'device_id': 0, 'cudnn_conv_algo_search': 'DEFAULT'})]
        w0 = {'w': np.array([0.5], dtype=np.float64)}
        sp = ort.InferenceSession(model, providers=chain)
        sp.disable_fallback()
        feeds = rt.image_feeds(sp, 512, w0)
        outs = rt.probe_outputs(sp, feeds)
        self.assertEqual(outs['y'][0], [1, 3, 512, 512])
        plain = rt.FixedIOSlot(sp, feeds, outs)
        graph = rt.FixedIOSlot(ort.InferenceSession(model, providers=rt.graph_providers(chain)), feeds, outs)
        x = feeds['x']
        for _ in range(3):
            graph.run(x)
        for w in (0.5, 0.9):
            plain.set('w', np.array([w])), graph.set('w', np.array([w]))
            np.testing.assert_allclose(graph.run(x), plain.run(x), atol=rt.MAX_ABS_DIFF)
        graph.set('w', np.array([0.9]))
        high = graph.run(x).copy()
        graph.set('w', np.array([0.5]))
        low = graph.run(x)
        self.assertGreater(float(np.abs(high - low).max()), 0,
                           'the weight must change the output, or this test proves nothing')


if __name__ == '__main__':
    unittest.main()


class _Slot:
    """A fake FixedIOSlot for the GraphedSession / swapper routing tests."""

    def __init__(self, shape=(1, 3, 8, 8), fail=False):
        self.initial = {'in': np.zeros(shape, np.float32)}
        self.out_names = ['a', 'b']
        self.calls = 0
        self.fail = fail

    def matches(self, feed, dtype=True):
        return rt.FixedIOSlot.matches(self, feed, dtype)

    def run_many(self, feed):
        self.calls += 1
        if self.fail:
            raise RuntimeError('replay failed')
        return [np.full((1,), 1.0), np.full((1,), 2.0)]


class GraphedSessionDispatch(unittest.TestCase):
    """The detector wrapper: the captured shape replays, every other call is the plain session's."""

    def setUp(self):
        self.plain = mock.Mock()
        self.plain.run.return_value = ['plain']

    def test_captured_shape_replays_and_maps_output_names(self):
        slot = _Slot()
        g = rt.GraphedSession(self.plain, slot)
        self.assertEqual(g.run(['b', 'a'], {'in': np.ones((1, 3, 8, 8), np.float32)}), [2.0, 1.0])
        self.assertEqual(g.run(None, {'in': np.ones((1, 3, 8, 8), np.float32)})[0][0], 1.0)
        self.assertEqual(slot.calls, 2)
        self.plain.run.assert_not_called()

    def test_another_size_or_dtype_runs_plain(self):
        slot = _Slot()
        g = rt.GraphedSession(self.plain, slot)
        self.assertEqual(g.run(None, {'in': np.ones((1, 3, 4, 4), np.float32)}), ['plain'])
        self.assertEqual(g.run(None, {'in': np.ones((1, 3, 8, 8), np.float64)}), ['plain'])
        self.assertEqual(g.run(None, {'other': np.ones((1, 3, 8, 8), np.float32)}), ['plain'])
        self.assertEqual(slot.calls, 0)

    def test_a_failed_replay_falls_back_for_good(self):
        slot = _Slot(fail=True)
        g = rt.GraphedSession(self.plain, slot)
        x = {'in': np.ones((1, 3, 8, 8), np.float32)}
        self.assertEqual(g.run(None, x), ['plain'])
        self.assertFalse(g.graphed)
        g.run(None, x)
        self.assertEqual(slot.calls, 1)

    def test_other_attributes_are_the_plain_sessions(self):
        self.plain.get_inputs.return_value = ['i']
        self.assertEqual(rt.GraphedSession(self.plain, _Slot()).get_inputs(), ['i'])


class AttachRefusals(unittest.TestCase):
    def _session(self, lead):
        s = mock.Mock()
        s.get_providers.return_value = [lead, 'CPUExecutionProvider']
        return s

    def test_a_cpu_chain_keeps_the_session(self):
        s = self._session('CPUExecutionProvider')
        self.assertIs(rt.attach(s, 'm.onnx', ['CPUExecutionProvider'], mock.Mock(), name='n',
                                feeds={'in': np.zeros((1, 3, 8, 8), np.float32)}), s)

    def test_a_session_built_on_another_chain_is_left_alone(self):
        # The TensorRT chain was asked for, the session stepped down to CUDA: the TensorRT
        # verdict is not this session's.
        s = self._session('CUDAExecutionProvider')
        with mock.patch.object(rt, 'decide') as decide:
            out = rt.attach(s, 'm.onnx', [('TensorrtExecutionProvider', {}), 'CUDAExecutionProvider'],
                            mock.Mock(), name='n', feeds={'in': np.zeros((1, 3, 8, 8), np.float32)})
        self.assertIs(out, s)
        decide.assert_not_called()

    def test_attach_never_raises(self):
        s = self._session('CUDAExecutionProvider')
        with mock.patch.object(rt, 'decide', side_effect=RuntimeError('boom')):
            self.assertIs(rt.attach(s, 'm.onnx', ['CUDAExecutionProvider'], mock.Mock(), name='n',
                                    feeds={'in': np.zeros((1, 3, 8, 8), np.float32)}), s)

    def test_model_pins_use_their_own_variable(self):
        with mock.patch.dict(os.environ, {'ROOP_ENHANCER_GRAPH': '0'}, clear=False):
            os.environ.pop('ROOP_MODEL_GRAPH', None)
            self.assertIsNone(rt.pinned('det_10g', env=rt.MODEL_ENV))
        with mock.patch.dict(os.environ, {'ROOP_MODEL_GRAPH': 'det_10g:0'}, clear=False):
            self.assertEqual(rt.pinned('det_10g', env=rt.MODEL_ENV), 'off')
            self.assertIsNone(rt.pinned('mask_xseg', env=rt.MODEL_ENV))


class AlternateVector(unittest.TestCase):
    def test_an_identity_is_reversed_and_negated(self):
        v = np.arange(1, 5, dtype=np.float32).reshape(1, 4) / 10
        alt = rt._alternate(v)
        self.assertEqual(alt.shape, v.shape)
        self.assertAlmostEqual(float(np.linalg.norm(alt)), float(np.linalg.norm(v)), places=6)
        self.assertFalse(np.allclose(alt, v))

    def test_a_constant_vector_still_changes(self):
        v = np.full((1, 4), 0.5, np.float32)
        self.assertTrue(np.allclose(rt._alternate(v), 0.9))


class SwapperRoutesThroughTheSlot(unittest.TestCase):
    """FaceSwapInsightFace._infer: a graphed session is run through its slot, never through
    CudaOrtIOBinding or session.run."""

    def _swapper(self):
        from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace
        p = FaceSwapInsightFace()
        p.image_input_name = 'target'
        p.model_swap_insightface = mock.Mock()
        return p

    def test_single_face_call_uses_the_slot(self):
        p = self._swapper()
        slot = mock.Mock()
        slot.matches.return_value = True
        slot.run_many.return_value = ['out', 'mask']
        p._graph_slots = {id(p.model_swap_insightface): slot}
        feed = {'target': np.zeros((1, 3, 8, 8), np.float32), 'source': np.zeros((1, 512), np.float32)}
        self.assertEqual(p._infer(feed), ['out', 'mask'])
        slot.run_many.assert_called_once_with(feed)
        p.model_swap_insightface.run.assert_not_called()
        p.model_swap_insightface.run_with_iobinding.assert_not_called()

    def test_an_ungraphed_session_keeps_the_old_path(self):
        p = self._swapper()
        p.model_swap_insightface.run.return_value = ['plain']
        with mock.patch.dict(os.environ, {'ROOP_ORT_IO_BINDING': '0'}):
            self.assertEqual(p._infer({'target': np.zeros((1, 3, 8, 8), np.float32)}), ['plain'])

    def test_no_graph_on_a_batch_dynamic_session(self):
        # Initialize guards the attach on `not _BATCH_SWAP`: the cross-frame batcher feeds
        # batches of 1-8 and a graph replays one shape.
        import inspect
        from roop.processors import FaceSwapInsightFace as mod
        src = inspect.getsource(mod.FaceSwapInsightFace.Initialize)
        self.assertIn('if not _BATCH_SWAP and not self._trt_disabled:', src)


class CaptureAtCreation(unittest.TestCase):
    """A graphed session is recorded where it is built: ORT records on a session's 2nd run, in
    global capture mode, so a recording during a render fails every other thread's CUDA call."""

    def test_make_slot_records_before_returning(self):
        fake = mock.Mock()
        fake.initial = {'in': np.zeros((1, 3, 8, 8), np.float32)}
        with mock.patch.object(rt, 'FixedIOSlot', return_value=fake):
            out = rt.make_slot(rt.Plan(True, {'o': ([1], 'float32')}), mock.Mock(),
                               feeds={'in': np.zeros((1, 3, 8, 8), np.float32)})
        self.assertIs(out, fake)
        self.assertEqual(fake.run_many.call_count, rt.CAPTURE_RUNS)
        self.assertGreaterEqual(rt.CAPTURE_RUNS, 2)

    def test_a_failed_recording_raises(self):
        fake = mock.Mock()
        fake.initial = {}
        fake.run_many.side_effect = RuntimeError('operation not permitted when stream is capturing')
        with mock.patch.object(rt, 'FixedIOSlot', return_value=fake):
            with self.assertRaises(RuntimeError):
                rt.make_slot(rt.Plan(True, {'o': ([1], 'float32')}), mock.Mock(), feeds={})


class DetectorGraphsAreOptIn(unittest.TestCase):
    def test_off_unless_asked(self):
        model = mock.Mock()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('ROOP_DETECTOR_GRAPH', None)
            self.assertFalse(rt.detector_graphs_enabled())
            self.assertFalse(rt.attach_model(model, ['CUDAExecutionProvider'], name='det', hw=640))
        with mock.patch.dict(os.environ, {'ROOP_DETECTOR_GRAPH': '1'}):
            self.assertTrue(rt.detector_graphs_enabled())


class PinnedThread(unittest.TestCase):
    """ORT keeps a graph per CALLING thread, so a graphed slot must run every call on one thread."""

    def test_every_caller_lands_on_the_same_thread(self):
        import threading
        pin = rt._PinnedThread('t')
        seen = set()
        ths = [threading.Thread(target=lambda: [pin.call(lambda: seen.add(threading.get_ident()))
                                                for _ in range(20)]) for _ in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        pin.close()
        self.assertEqual(len(seen), 1)
        self.assertNotIn(threading.get_ident(), seen)

    def test_an_exception_reaches_the_caller(self):
        pin = rt._PinnedThread('t')
        with self.assertRaises(ZeroDivisionError):
            pin.call(lambda: 1 / 0)
        self.assertEqual(pin.call(lambda: 7), 7)       # the thread survives it
        pin.close()

    def test_the_slot_routes_through_its_thread(self):
        import threading
        slot = rt.FixedIOSlot.__new__(rt.FixedIOSlot)
        slot._pin = rt._PinnedThread('t')
        where = []
        slot._run_many = lambda feed: where.append(threading.current_thread().name) or ['ok']
        self.assertEqual(slot.run_many({}), ['ok'])
        self.assertEqual(where, ['t'])
        slot._pin.close()
        slot._pin = None

    def test_a_dropped_slot_is_freed_and_its_thread_exits(self):
        """The thread must not keep its slot alive. Its loop held the last call's closure
        (``lambda: self._run_many(feed)``, i.e. the slot) in a local while it waited for the
        next call, so a slot was never freed and ``__del__`` never closed the thread: every
        graphed twin session (TensorRT engine and bound device buffers included) lived for the
        rest of the process. Found 2026-12-07: after ~7,000 tests the full suite still held
        18 xseg + 18 occluder twins from two render test modules."""
        import gc
        import weakref
        slot = rt.FixedIOSlot.__new__(rt.FixedIOSlot)
        slot._pin = rt._PinnedThread('t-drop')
        slot._run_many = lambda feed: ['ok']   # run_many's closure (lambda: self._run_many) holds the slot
        self.assertEqual(slot.run_many({}), ['ok'])
        thread = slot._pin._t
        ref = weakref.ref(slot)
        del slot
        gc.collect()
        self.assertIsNone(ref(), 'the pinned thread still holds the slot')
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive(), 'the freed slot did not close its thread')

class DefaultOff(unittest.TestCase):
    """A graph that passes the one-thread tune but measured slower in a thread pool is off unless pinned on."""

    def test_codeformer_fp16_is_off_by_default_and_env_wins(self):
        with mock.patch.dict(os.environ, {rt.ENV: ''}):
            self.assertEqual(rt.pinned('codeformer_fp16'), 'off')
            self.assertIsNone(rt.pinned('ultramax'))        # same network, gains at 4 threads
            self.assertIsNone(rt.pinned('codeformer'))
        with mock.patch.dict(os.environ, {rt.ENV: 'codeformer_fp16:1'}):
            self.assertEqual(rt.pinned('codeformer_fp16'), 'on')
        with mock.patch.dict(os.environ, {rt.ENV: '1'}):
            self.assertEqual(rt.pinned('codeformer_fp16'), 'on')

    def test_swap_graphs_are_off_by_default_and_env_wins(self):
        with mock.patch.dict(os.environ, {rt.MODEL_ENV: ''}):
            for name in ('swap_hyperswap', 'swap_hyperswap_1a', 'swap_inswapper', 'swap_hififace'):
                self.assertEqual(rt.pinned(name, env=rt.MODEL_ENV), 'off', name)
            self.assertIsNone(rt.pinned('mask_xseg', env=rt.MODEL_ENV))
        with mock.patch.dict(os.environ, {rt.MODEL_ENV: 'swap_hyperswap:1'}):
            self.assertEqual(rt.pinned('swap_hyperswap', env=rt.MODEL_ENV), 'on')
        with mock.patch.dict(os.environ, {rt.MODEL_ENV: '1'}):
            self.assertEqual(rt.pinned('swap_inswapper', env=rt.MODEL_ENV), 'on')

    def test_default_off_plan_does_not_measure(self):
        with mock.patch.dict(os.environ, {rt.ENV: ''}):
            plan = rt.decide('m.onnx', ['TensorrtExecutionProvider'], lambda c: None, name='codeformer_fp16', size=512)
        self.assertFalse(plan.use)
        self.assertEqual(plan.reason, 'pinned off')
