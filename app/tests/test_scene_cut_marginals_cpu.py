"""The scene-cut metric moved off the GPU without changing what it measures.

`ContentAwareSceneDetector.calculate_difference` used torch (upload, three
`histc`, `.item()` sync) once per frame on the Stage 2 consumer thread: 16% of
that thread live. `rgb_marginals` is the same 32-bin per-channel histogram as
an integer lookup. Held here to the torch computation it replaced, which is
re-implemented below verbatim, on torch's CPU device always and on CUDA when
asked (ROOP_TEST_SCENE_CUDA=1: a render holding the GPU must not be disturbed).
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roop import scene_detector as sd   # noqa: E402


def _old_hist(frame, device):
    """The removed `compute_hist_gpu`, with the device as a parameter."""
    h, w = frame.shape[:2]
    stride = max(1, int(max(h, w) / 128))
    small = frame[::stride, ::stride, :3]
    t_frame = torch.from_numpy(np.ascontiguousarray(small)).to(device).float() / 255.0
    hists = [torch.histc(t_frame[:, :, c].contiguous(), bins=32, min=0.0, max=1.0) for c in range(3)]
    hist_tensor = torch.cat(hists)
    return hist_tensor / (torch.norm(hist_tensor, p=1) + 1e-7)


def _old_diff(a, b):
    return torch.sum(torch.abs(a - b)).item() * 0.5


def _devices():
    devs = ['cpu']
    if os.environ.get('ROOP_TEST_SCENE_CUDA') == '1' and torch.cuda.is_available():
        devs.append('cuda')
    return devs


def _frames(seed, n=40, shape=(720, 1280, 3)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, shape, dtype=np.uint8)
    out = []
    for i in range(n):
        if i % 9 == 0:
            base = rng.integers(0, 256, shape, dtype=np.uint8)        # a hard cut
        f = cv2.GaussianBlur(base, (0, 0), 1.0 + (i % 3))
        f = cv2.add(f, np.full(shape, int(rng.integers(0, 40)), np.uint8))
        out.append(f)
    return out


class RgbMarginalsMatchTheTorchHistogramTest(unittest.TestCase):

    def test_every_uint8_value_lands_in_the_torch_bin(self):
        for device in _devices():
            vals = torch.arange(256, dtype=torch.float32, device=device) / 255.0
            for x in range(256):
                h = torch.histc(vals[x:x + 1], bins=32, min=0.0, max=1.0).cpu().numpy()
                self.assertEqual(int(np.argmax(h)), int(sd._MARGINAL_LUT[x]), f'{device} value {x}')

    def test_counts_are_identical_and_the_metric_agrees_to_float_rounding(self):
        for device in _devices():
            for shape in ((720, 1280, 3), (1080, 1920, 3), (480, 640, 3), (2160, 3840, 3), (720, 1280, 4)):
                frames = _frames(sum(shape), n=12, shape=shape)
                prev_old = prev_new = None
                for f in frames:
                    old = _old_hist(f, device).cpu().numpy()
                    new = sd.rgb_marginals(f)
                    # same counts: the normalised vectors differ only by the float32 division
                    np.testing.assert_allclose(new, old, rtol=0, atol=1e-7)
                    if prev_old is not None:
                        d_old = _old_diff(torch.from_numpy(old), torch.from_numpy(prev_old))
                        d_new = float(np.abs(new - prev_new).sum(dtype=np.float32)) * 0.5
                        self.assertLess(abs(d_old - d_new), 1e-6, f'{device} {shape}')
                    prev_old, prev_new = old, new

    def test_the_detector_calls_the_same_cuts(self):
        frames = _frames(3, n=60)
        det = sd.ContentAwareSceneDetector()
        if not det.use_gpu:
            self.skipTest('no CUDA: the detector uses its HSV metric, which this change does not touch')
        cuts = [i for i, f in enumerate(frames) if det.observe_frame(f, i)]
        # reference: the same state machine fed the old torch metric
        ref = sd.ContentAwareSceneDetector()
        last = [None]

        def old_metric(frame):
            h = _old_hist(frame, 'cpu')
            if last[0] is None:
                last[0] = h
                return 0.0
            d = _old_diff(h, last[0])
            last[0] = h
            return float(d)

        ref.calculate_difference = old_metric
        ref_cuts = [i for i, f in enumerate(frames) if ref.observe_frame(f, i)]
        self.assertEqual(cuts, ref_cuts)
        self.assertGreater(len(cuts), 3)

    def test_no_cuda_work_per_frame(self):
        det = sd.ContentAwareSceneDetector()
        det.use_gpu = True
        f = _frames(1, n=1)[0]
        orig = torch.Tensor.cuda
        try:
            def _boom(*a, **k):
                raise AssertionError('calculate_difference touched CUDA')
            torch.Tensor.cuda = _boom
            det.calculate_difference(f)
            det.calculate_difference(f)
        finally:
            torch.Tensor.cuda = orig


if __name__ == '__main__':
    unittest.main()
