"""UltraMaxCudaSlot / UltraMaxSlotPool (roop/processors/ultramax_cuda_slot.py) on a real ORT session.

A tiny graph with UltraMax's IO signature -- x float16 [batch,3,8,8], w float32 scalar,
y float16 with SYMBOLIC spatial dims (codeformer.fp16's output is [batch,3,?,?]) -- so the
slot's fixed Torch output binding is exercised against a dynamic output, the case
CUDA_EXECUTION_POLICY flags. y = x * w + 0.25 makes every input visible in the output.
"""
import os
import sys
import unittest
import unittest.mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.processors.ultramax_cuda_slot import UltraMaxCudaSlot, UltraMaxSlotPool

SHAPE = (1, 3, 8, 8)


def _model_bytes():
    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT16, ['batch', 3, 8, 8])
    w = helper.make_tensor_value_info('w', TensorProto.FLOAT, [])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT16, ['batch', 3, 'h', 'w'])
    nodes = [
        helper.make_node('Cast', ['w'], ['w16'], to=TensorProto.FLOAT16),
        helper.make_node('Mul', ['x', 'w16'], ['xw']),
        helper.make_node('Add', ['xw', 'b'], ['y']),
    ]
    b = helper.make_tensor('b', TensorProto.FLOAT16, [], [0.25])
    graph = helper.make_graph(nodes, 'um_sig', [x, w], [y], initializer=[b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 8
    return model.SerializeToString()


def _session(providers):
    import onnxruntime as ort
    return ort.InferenceSession(_model_bytes(), providers=providers)


def _expected(x, w):
    return (x.astype(np.float16) * np.float16(w) + np.float16(0.25)).astype(np.float32)


class HostFeed(unittest.TestCase):
    """The route DirectML / ROCm / MPS / CPU sessions take."""

    def test_cpu_session_is_not_cuda_and_infers_through_run(self):
        slot = UltraMaxCudaSlot(_session(['CPUExecutionProvider']), input_shape=SHAPE,
                                output_shape=SHAPE)
        self.assertFalse(slot.is_cuda)
        x = np.random.default_rng(0).uniform(-1, 1, SHAPE).astype(np.float16)
        out = slot.infer_numpy(x, 0.5)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, _expected(x, 0.5), atol=2e-3)
        with self.assertRaises(RuntimeError):
            slot.infer_cuda(None)

    def test_a_closed_slot_refuses_work(self):
        slot = UltraMaxCudaSlot(_session(['CPUExecutionProvider']), input_shape=SHAPE,
                                output_shape=SHAPE)
        slot.close()
        with self.assertRaises(RuntimeError):
            slot.infer_numpy(np.zeros(SHAPE, np.float16))

    def test_pool_reuses_per_session_and_close_all_empties_it(self):
        pool = UltraMaxSlotPool(max_slots=2)
        a, b, c = (_session(['CPUExecutionProvider']) for _ in range(3))
        sa = pool.get_or_create(a, input_shape=SHAPE, output_shape=SHAPE)
        self.assertIs(pool.get_or_create(a, input_shape=SHAPE, output_shape=SHAPE), sa)
        pool.get_or_create(b, input_shape=SHAPE, output_shape=SHAPE)
        pool.get_or_create(c, input_shape=SHAPE, output_shape=SHAPE)   # evicts the oldest
        self.assertTrue(sa._closed)
        pool.close_all()
        self.assertEqual(pool._slots, {})

    def test_pool_replaces_closed_slot_and_id_collision_slot(self):
        pool = UltraMaxSlotPool(max_slots=2)
        a = _session(['CPUExecutionProvider'])
        s1 = pool.get_or_create(a, input_shape=SHAPE, output_shape=SHAPE)
        s1.close()
        s2 = pool.get_or_create(a, input_shape=SHAPE, output_shape=SHAPE)
        self.assertIsNot(s2, s1)
        self.assertFalse(s2._closed)

        # Simulate Python id(session) reuse after an earlier session was GC'd
        b = _session(['CPUExecutionProvider'])
        stale_slot = pool.get_or_create(a, input_shape=SHAPE, output_shape=SHAPE)
        pool._slots[(id(b), SHAPE)] = stale_slot
        s3 = pool.get_or_create(b, input_shape=SHAPE, output_shape=SHAPE)
        self.assertIsNot(s3, stale_slot)
        self.assertTrue(stale_slot._closed)
        self.assertIs(s3._session, b)
        self.assertFalse(s3._closed)
        pool.close_all()


class SessionUserStreamDetection(unittest.TestCase):
    """Enhance_UltraMax._session_user_stream: read the session's own provider options."""

    def _p(self):
        import roop.processors.Enhance_UltraMax as UM
        return UM, UM.Enhance_UltraMax()

    def test_no_user_stream_means_the_explicit_sync_path(self):
        from unittest.mock import MagicMock
        UM, p = self._p()
        sess = MagicMock()
        sess.get_provider_options.return_value = {
            'TensorrtExecutionProvider': {'has_user_compute_stream': '0', 'user_compute_stream': '0'},
            'CUDAExecutionProvider': {'has_user_compute_stream': '0'}}
        self.assertIsNone(p._session_user_stream(sess))
        slot = MagicMock()
        with unittest.mock.patch.object(p._ultramax_slot_pool, 'get_or_create', return_value=slot) as goc:
            p._slot(sess)
        self.assertIs(goc.call_args.kwargs['use_user_stream'], False)
        self.assertIsNone(goc.call_args.kwargs['cuda_stream'])

    def test_a_session_without_provider_options_is_not_an_error(self):
        from unittest.mock import MagicMock
        _UM, p = self._p()
        sess = MagicMock()
        sess.get_provider_options.side_effect = RuntimeError('not built')
        self.assertIsNone(p._session_user_stream(sess))

    def test_the_cache_is_dropped_on_release(self):
        from unittest.mock import MagicMock
        _UM, p = self._p()
        sess = MagicMock()
        sess.get_provider_options.return_value = {}
        p._session_user_stream(sess)
        self.assertIn(id(sess), p._user_stream_cache)
        p._release()
        self.assertNotIn('_user_stream_cache', p.__dict__)


class CudaRoute(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        self.torch = torch

    def _slot(self, graph):
        opts = {'enable_cuda_graph': '1'} if graph else {}
        sess = _session([('CUDAExecutionProvider', opts), 'CPUExecutionProvider'])
        if 'CUDAExecutionProvider' not in sess.get_providers():
            self.skipTest('CUDA EP unavailable in this process')
        return UltraMaxCudaSlot(sess, input_shape=SHAPE, output_shape=SHAPE,
                                enable_cuda_graph=graph)

    def _check(self, graph):
        torch = self.torch
        slot = self._slot(graph)
        self.assertTrue(slot.is_cuda)
        in_ptr, out_ptr = slot._in_ptr, slot._out_ptr
        rng = np.random.default_rng(1)
        for i, w in enumerate((0.5, 0.5, 0.9, 0.1, 0.9)):
            x = rng.uniform(-1, 1, SHAPE).astype(np.float16)
            out = slot.infer_cuda(torch.from_numpy(x).cuda(), w)
            self.assertEqual(out.dtype, torch.float32)
            np.testing.assert_allclose(out.cpu().numpy(), _expected(x, w), atol=2e-3,
                                       err_msg=f'call {i} (graph={graph}): stale or wrong output')
        # The fixed buffers never moved, and the caller's result is not the slot's buffer.
        self.assertEqual((slot._static_in.data_ptr(), slot._static_out.data_ptr()), (in_ptr, out_ptr))
        self.assertNotEqual(out.data_ptr(), out_ptr)
        slot.close()
        self.assertIsNone(slot._static_out)

    def test_plain_cuda_session_tracks_every_input(self):
        self._check(graph=False)

    def test_graphed_cuda_session_tracks_every_input_after_capture(self):
        self._check(graph=True)

    def test_user_compute_stream_session_orders_streams_and_tracks_inputs(self):
        """A session BUILT with an ORT user_compute_stream: the slot runs on that stream
        (wait_stream / record_stream, no per-call host sync) and every call still gets its
        own output -- two distinct inputs give two distinct, correct outputs."""
        torch = self.torch
        stream = torch.cuda.Stream()
        sess = _session([('CUDAExecutionProvider', {'user_compute_stream': str(stream.cuda_stream)}),
                         'CPUExecutionProvider'])
        if 'CUDAExecutionProvider' not in sess.get_providers():
            self.skipTest('CUDA EP unavailable in this process')
        opts = sess.get_provider_options()['CUDAExecutionProvider']
        self.assertEqual(opts.get('has_user_compute_stream'), '1')
        import roop.processors.Enhance_UltraMax as UM
        p = UM.Enhance_UltraMax()
        found = p._session_user_stream(sess)
        self.assertIsNotNone(found, 'the session user stream was not detected')
        self.assertEqual(found.cuda_stream, stream.cuda_stream)
        slot = UltraMaxCudaSlot(sess, input_shape=SHAPE, output_shape=SHAPE,
                                use_user_stream=True, cuda_stream=found, enable_cuda_graph=False)
        rng = np.random.default_rng(2)
        outs = []
        for w in (0.5, 0.5):
            x = rng.uniform(-1, 1, SHAPE).astype(np.float16)
            out = slot.infer_cuda(torch.from_numpy(x).cuda(), w).cpu().numpy()
            np.testing.assert_allclose(out, _expected(x, w), atol=2e-3)
            outs.append(out)
        self.assertGreater(float(np.abs(outs[0] - outs[1]).max()), 0.1)
        slot.close()

    def test_the_result_is_copied_before_the_next_worker_may_write(self):
        """Workers share the slot and have streams of their own: a copy still queued when the lock opens would read
        the next face."""
        torch = self.torch
        slot, seen = self._slot(graph=False), []
        slot.infer_cuda(torch.zeros(SHAPE, dtype=torch.float16).cuda(), 0.5)
        real = torch.nan_to_num_
        stream = torch.cuda.current_stream()

        class Spy:
            def synchronize(self):
                seen.append('wait')
                stream.synchronize()

        with unittest.mock.patch.object(torch.cuda, 'current_stream', return_value=Spy()), \
                unittest.mock.patch.object(torch, 'nan_to_num_', side_effect=lambda *a, **k: (seen.append('copied'), real(*a, **k))[1]):
            slot.infer_cuda(torch.zeros(SHAPE, dtype=torch.float16).cuda(), 0.5)
        self.assertEqual(seen[-2:], ['copied', 'wait'])
        slot.close()

    def test_non_finite_output_is_zeroed(self):
        """The slot's documented sanitisation: NaN -> 0, +inf -> 1, -inf -> -1."""
        torch = self.torch
        slot = self._slot(graph=False)
        x = np.zeros(SHAPE, np.float16)
        x[0, 0, 0, 0], x[0, 0, 0, 1], x[0, 0, 0, 2] = np.nan, np.inf, -np.inf
        out = slot.infer_cuda(torch.from_numpy(x).cuda(), 1.0).cpu().numpy()
        self.assertEqual(out[0, 0, 0, 0], 0.0)
        self.assertEqual(out[0, 0, 0, 1], 1.0)
        self.assertEqual(out[0, 0, 0, 2], -1.0)

    def test_warmup_falls_back_when_gpu_graph_id_config_entry_raises(self):
        from unittest.mock import MagicMock
        import roop.processors.ultramax_cuda_slot as mod

        torch = self.torch
        for use_user_stream in (False, True):
            sess = MagicMock()
            sess.get_providers.return_value = ['CUDAExecutionProvider']
            inp0 = MagicMock(name='x', type='tensor(float16)', shape=[1, 3, 8, 8])
            inp0.name = 'x'
            inp1 = MagicMock(name='w', type='tensor(float)', shape=[])
            inp1.name = 'w'
            out0 = MagicMock(name='y', type='tensor(float16)', shape=[1, 3, 8, 8])
            out0.name = 'y'
            sess.get_inputs.return_value = [inp0, inp1]
            sess.get_outputs.return_value = [out0]
            io_binding = MagicMock()
            sess.io_binding.return_value = io_binding

            stream = torch.cuda.Stream() if use_user_stream else None
            slot = UltraMaxCudaSlot(
                sess,
                input_shape=SHAPE,
                output_shape=SHAPE,
                use_user_stream=use_user_stream,
                cuda_stream=stream,
                enable_cuda_graph=True,
            )

            ro_instance = MagicMock()
            ro_instance.add_run_config_entry.side_effect = RuntimeError('unsupported')
            with unittest.mock.patch.object(mod.ort, 'RunOptions', return_value=ro_instance):
                slot._run_warmup_if_needed()

            self.assertTrue(slot._warmed_up)
            sess.run_with_iobinding.assert_called_once_with(io_binding)
            if not use_user_stream:
                io_binding.synchronize_inputs.assert_called_once()
                io_binding.synchronize_outputs.assert_called_once()
            slot.close()


if __name__ == '__main__':
    unittest.main()
