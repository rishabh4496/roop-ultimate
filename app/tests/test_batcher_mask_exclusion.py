"""Cross-frame swap batching vs the swap model's own face mask.

These two features are mutually exclusive by construction. The batcher
coalesces crops from several worker threads into one inference, so a mask
coming back out cannot be attributed to the frame that asked for it — the
cross-frame path therefore publishes no mask at all.

That trade was invisible while cross-frame batching was opt-in. It stopped
being invisible when perf_batch_swap='auto' (the shipped default) began
exporting ROOP_BATCH_SWAP_XFRAME=1, because the collision now resolves against
the user by default: raise "swap model's own face mask" off 0 and nothing
happens, with nothing on screen to say why. The slider's own help text calls it
"the first thing to raise if a hififace or hyperswap paste reaches up into
hair", so the setting most likely to be reached for is the one that silently
does nothing.

Batching is the optional half — it trades speed for a mask the user asked for
by name — so batching is what has to yield.
"""
import os
import sys
import unittest
import inspect
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import roop.globals                                    # noqa: E402
from roop import ProcessMgr as _pm                     # noqa: E402
from roop.ProcessMgr import ProcessMgr                 # noqa: E402


class _Swapper:
    type = 'swap'
    pool = None

    def __init__(self, has_mask):
        self.model_has_mask = has_mask

    def RunBatchMulti(self, requests):
        return []


class _Stub:
    """Just enough `self` for the real _make_swap_batcher to run."""

    def __init__(self, has_mask, vram_gb=None):
        self.processors = [_Swapper(has_mask)]
        # The real runtime profile recommends a small initial batch and the
        # production code raises it only to the tier-specific default.
        self._runtime_swap_batch_size = 2
        if vram_gb is not None:
            self.runtime_profile = SimpleNamespace(
                hardware=SimpleNamespace(vram_total_gb=vram_gb))


class BatcherYieldsToTheMask(unittest.TestCase):

    def setUp(self):
        self._env = dict(os.environ)
        self._batch = _pm._BATCH_SWAP
        self._strength = getattr(roop.globals, 'swap_model_mask_strength', 0.0)
        # The shipped default state: both halves enabled.
        os.environ['ROOP_BATCH_SWAP_XFRAME'] = '1'
        os.environ.pop('ROOP_BATCH_SWAP_MAX', None)
        _pm._BATCH_SWAP = True

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        _pm._BATCH_SWAP = self._batch
        roop.globals.swap_model_mask_strength = self._strength

    def _make(self, has_mask, strength, threads=4, vram_gb=None):
        roop.globals.swap_model_mask_strength = strength
        return ProcessMgr._make_swap_batcher(_Stub(has_mask, vram_gb), threads)

    def test_batcher_is_built_when_the_mask_is_off(self):
        """The perf default must survive — this is the common case."""
        self.assertIsNotNone(self._make(has_mask=True, strength=0.0))

    def test_batcher_yields_when_the_mask_is_requested(self):
        self.assertIsNone(
            self._make(has_mask=True, strength=25.0),
            'cross-frame batching cannot attribute the mask, so asking for the '
            'mask has to turn batching off — not the other way round',
        )

    def test_a_maskless_swapper_still_batches(self):
        """inswapper et al emit no mask, so the setting cannot cost them speed."""
        self.assertIsNotNone(self._make(has_mask=False, strength=25.0))

    def test_a_string_strength_does_not_crash_the_run(self):
        """Settings arrive off a JSON payload; this must not raise mid-render."""
        self.assertIsNone(self._make(has_mask=True, strength='25'))

    def test_a_none_strength_reads_as_off(self):
        self.assertIsNotNone(self._make(has_mask=True, strength=None))

    def test_desktop_profile_uses_the_measured_batch_eight_default(self):
        batcher = self._make(has_mask=False, strength=0.0, threads=8, vram_gb=12.0)
        try:
            self.assertEqual(batcher._max_batch, 8)
        finally:
            batcher.stop()

    def test_small_card_keeps_the_bounded_batch_default(self):
        batcher = self._make(has_mask=False, strength=0.0, threads=8, vram_gb=6.0)
        try:
            self.assertEqual(batcher._max_batch, 4)
        finally:
            batcher.stop()

    def test_explicit_batch_cap_wins_on_the_desktop_profile(self):
        os.environ['ROOP_BATCH_SWAP_MAX'] = '3'
        batcher = self._make(has_mask=False, strength=0.0, threads=8, vram_gb=12.0)
        try:
            self.assertEqual(batcher._max_batch, 3)
        finally:
            batcher.stop()

    def test_single_thread_never_batches(self):
        self.assertIsNone(self._make(has_mask=False, strength=0.0, threads=1))

    def test_xframe_off_never_batches(self):
        os.environ['ROOP_BATCH_SWAP_XFRAME'] = '0'
        self.assertIsNone(self._make(has_mask=False, strength=0.0))

    def test_batcher_is_reachable_on_stabilized_production_path(self):
        """The stabilized branch must not bypass the configured batcher."""
        source = inspect.getsource(ProcessMgr._run_batch_inmem)
        build = 'self._swap_batcher = self._make_swap_batcher(threads)'
        self.assertEqual(source.count(build), 1)
        dispatch = source.index('if use_parallel_stab:', source.index(build))
        self.assertLess(source.index(build), dispatch)
        cleanup = source.rfind('if self._swap_batcher is not None:')
        self.assertGreater(cleanup, dispatch)


if __name__ == '__main__':
    unittest.main()
