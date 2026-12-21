"""codeformer_w32: the CodeFormer exports' float64 fidelity input becomes float32, arithmetic unchanged.

A float64 `w` is cast outside TensorRT (no float64 there), so a CUDA graph of the engine replayed the
captured cast output and ignored a new fidelity value (2026-12-05). The copy makes `w` a float32 input
the engine reads itself. These tests use a tiny model shaped like the real ones: `w` (double, rank 0)
consumed only by Cast nodes, one to float32 and one to float16.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

onnx = __import__('pytest').importorskip('onnx')
from onnx import TensorProto, helper  # noqa: E402

from roop.processors import codeformer_w32 as cw  # noqa: E402


def _model(extra_consumer=False):
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4])
    w = helper.make_tensor_value_info('w', TensorProto.DOUBLE, [])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 4])
    z = helper.make_tensor_value_info('z', TensorProto.FLOAT16, [1, 4])
    nodes = [
        helper.make_node('Cast', ['w'], ['wf'], to=TensorProto.FLOAT),
        helper.make_node('Mul', ['x', 'wf'], ['y']),
        helper.make_node('Cast', ['w'], ['wh'], to=TensorProto.FLOAT16),
        helper.make_node('Cast', ['x'], ['xh'], to=TensorProto.FLOAT16),
        helper.make_node('Mul', ['xh', 'wh'], ['z']),
    ]
    outs = [y, z]
    if extra_consumer:
        nodes.append(helper.make_node('Identity', ['w'], ['wd']))
        outs.append(helper.make_tensor_value_info('wd', TensorProto.DOUBLE, []))
    g = helper.make_graph(nodes, 'g', [x, w], outs)
    return helper.make_model(g, opset_imports=[helper.make_opsetid('', 13)])


class Convert(unittest.TestCase):
    def test_w_becomes_float32_and_only_the_float_cast_is_dropped(self):
        m = _model()
        self.assertTrue(cw.convert(m))
        w = next(i for i in m.graph.input if i.name == 'w')
        self.assertEqual(w.type.tensor_type.elem_type, TensorProto.FLOAT)
        ops = [n.op_type for n in m.graph.node if 'w' in n.input]
        self.assertEqual(sorted(ops), ['Cast', 'Identity'])     # the float16 cast stays
        onnx.checker.check_model(m)

    def test_same_outputs_for_any_weight(self):
        ort = __import__('pytest').importorskip('onnxruntime')
        orig, conv = _model(), _model()
        cw.convert(conv)
        a = ort.InferenceSession(orig.SerializeToString(), providers=['CPUExecutionProvider'])
        b = ort.InferenceSession(conv.SerializeToString(), providers=['CPUExecutionProvider'])
        x = np.random.default_rng(0).standard_normal((1, 4)).astype(np.float32)
        for w in (0.0, 0.3, 0.5, 0.7, 1.0, 0.123456789):
            ra = a.run(None, {'x': x, 'w': np.array(w, np.float64)})
            rb = b.run(None, {'x': x, 'w': np.array(w, np.float32)})
            for p, q in zip(ra, rb):
                self.assertTrue(np.array_equal(p, q), w)
        self.assertEqual(cw.fidelity_dtype(b), np.float32)
        self.assertEqual(cw.fidelity_dtype(a), np.float64)

    def test_refuses_a_model_that_uses_w_otherwise(self):
        m = _model(extra_consumer=True)
        self.assertFalse(cw.convert(m))
        w = next(i for i in m.graph.input if i.name == 'w')
        self.assertEqual(w.type.tensor_type.elem_type, TensorProto.DOUBLE)

    def test_model_for_writes_once_beside_the_original_with_the_same_name(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, 'codeformer.fp16.onnx')
            onnx.save(_model(), src)
            out = cw.model_for(src)
            self.assertEqual(out, os.path.join(d, 'w32', 'codeformer.fp16.onnx'))
            mtime = os.path.getmtime(out)
            self.assertEqual(cw.model_for(src), out)
            self.assertEqual(os.path.getmtime(out), mtime)            # reused, not rewritten

    def test_checked_path_rejects_a_derived_copy_changed_after_it_was_pinned(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, 'codeformer.fp16.onnx')
            onnx.save(_model(), src)
            out = cw.model_for(src)
            self.assertEqual(cw.checked_path(src, out), out)
            self.assertEqual(cw.checked_path(src, src), src)
            with open(out, 'ab') as f:
                f.write(b'tamper')
            self.assertEqual(cw.checked_path(src, out), src)             # falls back to the admitted original
            self.assertEqual(cw.checked_path(src, os.path.join(d, 'gone.onnx')), src)

    def test_switch_off_returns_the_original(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {'ROOP_CODEFORMER_W32': '0'}):
            self.assertEqual(cw.model_for('x/codeformer.fp16.onnx'), 'x/codeformer.fp16.onnx')

    def test_a_failure_returns_the_original(self):
        self.assertEqual(cw.model_for('does/not/exist.onnx'), 'does/not/exist.onnx')


if __name__ == '__main__':
    unittest.main()
