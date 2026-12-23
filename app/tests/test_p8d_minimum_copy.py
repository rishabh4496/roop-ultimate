"""P8D: work Stage 3 no longer sends to the GPU and back, with the same bits as before."""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.temporal_smoother import HighFrequencyFlowStabilizer, _mean_abs_diff_channels  # noqa: E402


def _bands(frames, shape=(64, 48, 3), seed=5):
    rng = np.random.default_rng(seed)
    current = rng.normal(0, 9, shape).astype(np.float32)
    history = [current + rng.normal(0, 4, shape).astype(np.float32) for _ in range(frames - 1)]
    masks = [rng.random(shape[:2], np.float32) for _ in history]
    return current, history, masks


def _reference(stab, current, history, masks):
    """The average as it was written before P8D: stacked arrays, summed along the first axis."""
    values, weights = [current], [np.ones(current.shape[:2], np.float32)]
    for value, mask, age in zip(history, masks, (1.0, 0.5)):
        near = np.exp(-_mean_abs_diff_channels(value, current) / stab.bilateral_sigma).astype(np.float32)
        weights.append(np.clip(mask, 0.0, 1.0) * near * float(age) * stab.weight)
        values.append(value)
    w = np.stack(weights)
    return (np.stack(values) * w[..., None]).sum(axis=0) / np.maximum(w.sum(axis=0)[..., None], 1e-4)


class TextureAverageTest(unittest.TestCase):
    def test_same_bits_as_the_stacked_average(self):
        stab = HighFrequencyFlowStabilizer(weight=0.6)
        for frames in (2, 3):
            for shape in ((64, 48, 3), (33, 57, 3)):
                current, history, masks = _bands(frames, shape)
                kept = [a.copy() for a in (current, *history, *masks)]
                got = stab._temporal_bilateral(current, history, masks)
                self.assertEqual(got.dtype, np.float32)
                np.testing.assert_array_equal(got, _reference(stab, current, history, masks))
                for before, after in zip(kept, (current, *history, *masks)):
                    np.testing.assert_array_equal(before, after)          # the carried bands are reused next frame

    def test_a_view_with_gaps_gives_the_same_bits(self):
        stab = HighFrequencyFlowStabilizer(weight=0.6)
        current, history, masks = _bands(3, (64, 96, 3))
        view = lambda a: a[:, ::2]                                        # noqa: E731
        got = stab._temporal_bilateral(view(current), [view(h) for h in history], [view(m) for m in masks])
        packed = [np.ascontiguousarray(view(a)) for a in (current, *history, *masks)]
        np.testing.assert_array_equal(got, _reference(stab, packed[0], packed[1:3], packed[3:]))

    def test_the_gpu_is_used_only_when_asked_for(self):
        current, history, masks = _bands(3)
        for setting, asked in (('auto', False), ('off', False), ('on', True)):
            stab = HighFrequencyFlowStabilizer(weight=0.6, vram_filter=setting)
            with patch.object(HighFrequencyFlowStabilizer, '_torch_cuda_available', return_value=False) as probe:
                stab._temporal_bilateral(current, history, masks)
            self.assertEqual(probe.called, asked, setting)

    @unittest.skipUnless(HighFrequencyFlowStabilizer._torch_cuda_available(), 'needs a CUDA GPU')
    def test_the_gpu_gives_the_same_bits(self):
        current, history, masks = _bands(3, (256, 256, 3))
        cpu, gpu = (HighFrequencyFlowStabilizer(weight=0.6, vram_filter=v)._temporal_bilateral(current, history, masks)
                    for v in ('auto', 'on'))
        np.testing.assert_array_equal(cpu, gpu)


if __name__ == '__main__':
    unittest.main()
