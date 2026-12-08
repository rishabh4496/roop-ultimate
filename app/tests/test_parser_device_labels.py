"""BiSeNet's class map with the argmax on the GPU (Mask_FaceParser._device_labels) is the host map, exactly.

The real-model test builds the production chain (TensorRT, CUDA, CPU) on this GPU and compares the two
routes on real frames of a local clip; it skips without CUDA, the model or a clip.
"""
import glob
import os
import sys
import unittest
from unittest import mock

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.processors import Mask_FaceParser as fp  # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


class _Session:
    """A plain ORT-looking session: ``run`` gives fixed logits, ``io_binding`` is configurable."""

    def __init__(self, logits, binding_error=None, lead='TensorrtExecutionProvider'):
        self.logits = logits
        self.binding_error = binding_error
        self.lead = lead
        self.runs = 0

    def get_providers(self):
        return [self.lead, 'CPUExecutionProvider']

    def get_provider_options(self):
        return {self.lead: {'device_id': '0'}}

    def io_binding(self):
        if self.binding_error:
            raise self.binding_error
        raise AssertionError('device route must not be taken here')

    def run(self, names, feed):
        self.runs += 1
        return [self.logits]


def _parser(sess):
    p = fp.Mask_FaceParser()
    p.model, p.pool, p.input_name, p.output_name = sess, None, 'input', 'output'
    return p


class TestFallbacks(unittest.TestCase):
    def setUp(self):
        fp._device_labels_off.clear()
        self.logits = np.random.default_rng(3).standard_normal((1, 19, 512, 512)).astype(np.float32)
        self.img = np.random.default_rng(4).integers(0, 255, (300, 300, 3), dtype=np.uint8)

    def tearDown(self):
        fp._device_labels_off.clear()

    def test_a_failing_device_route_falls_back_once_and_stays_on_the_host(self):
        sess = _Session(self.logits, binding_error=RuntimeError('no binding'))
        with mock.patch('torch.cuda.is_available', return_value=True):
            labels = _parser(sess).RunLabels(self.img)
        np.testing.assert_array_equal(labels, self.logits[0].argmax(0))
        self.assertTrue(fp._device_labels_off.is_set())
        sess.binding_error = None                       # would now assert if the route were retried
        labels = _parser(sess).RunLabels(self.img)
        np.testing.assert_array_equal(labels, self.logits[0].argmax(0))

    def test_a_cpu_session_never_tries_the_device(self):
        sess = _Session(self.logits, lead='CPUExecutionProvider')
        np.testing.assert_array_equal(_parser(sess).RunLabels(self.img), self.logits[0].argmax(0))
        self.assertFalse(fp._device_labels_off.is_set())

    def test_a_graphed_session_keeps_its_own_route(self):
        sess = _Session(self.logits)
        sess.graphed = True
        np.testing.assert_array_equal(_parser(sess).RunLabels(self.img), self.logits[0].argmax(0))
        self.assertEqual(sess.runs, 1)


def _clip():
    for pattern in ('temp/api_uploads/*.mp4', 'output/*.mp4'):
        found = sorted(glob.glob(os.path.join(APP, pattern)), key=os.path.getsize)
        if found:
            return found[-1]
    return None


class TestRealModelParity(unittest.TestCase):
    def test_device_labels_equal_host_labels_on_real_frames(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        if not torch.cuda.is_available():
            self.skipTest('no CUDA')
        model = os.path.join(APP, 'models', fp._MODEL_FILE)
        clip = _clip()
        if not os.path.isfile(model) or clip is None:
            self.skipTest('parser model or a local clip missing')
        import cv2
        import roop.globals as g
        from roop.strict_session import create_strictly_accelerated_session
        from roop.utilities import get_onnx_session_options
        from roop.precision_policy import providers_for
        fp._device_labels_off.clear()
        chain = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
        g.execution_providers = chain
        chain, _ = providers_for('masking:bisenet', chain, model)
        sess = create_strictly_accelerated_session(model, providers=chain, sess_options=get_onnx_session_options(),
                                                   tag='test:bisenet')
        p = _parser(sess)
        p.input_name, p.output_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
        cap = cv2.VideoCapture(clip)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        checked = 0
        for k in range(24):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * max(1, n - 1) / 24))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            s = min(h, w)
            for crop in (frame[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2],
                         frame[:s // 2, :s // 2], frame[h // 4:h // 4 + s // 2, w // 3:w // 3 + s // 2]):
                resized = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)
                rgb = (cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - fp._MEAN) / fp._STD
                blob = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
                host = sess.run([p.output_name], {p.input_name: blob})[0][0].argmax(0)
                device = fp._device_labels(sess, p.input_name, p.output_name, blob)
                self.assertIsNotNone(device, 'device route fell back')
                self.assertEqual(device.dtype, host.dtype)
                np.testing.assert_array_equal(device, host)
                checked += 1
        cap.release()
        self.assertGreaterEqual(checked, 30)


if __name__ == '__main__':
    unittest.main()
