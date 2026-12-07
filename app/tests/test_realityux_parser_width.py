"""RealityUX's BiSeNet helper threads must be as wide as the parser's session pool.

Every Stage 3 worker shares one Mask_RealityUX, so its helper executor is one queue for all of them. With one helper
thread only one BiSeNet parse was ever in flight, whatever the pool width: on the RTX 4070 (pool of 2) each face waited
~30 ms for the parser after its own XSeg had finished (ROOP_PROFILE `wait_parse`, 2026-12-08). These tests pin the width
and that two parses really run at once; the labels are the parser's own, unchanged.
"""
import threading
import unittest
from unittest import mock

import numpy as np


def _engine(pool_size):
    from roop.processors.Mask_RealityUX import Mask_RealityUX
    r = Mask_RealityUX()
    r._xseg.Initialize = mock.MagicMock()
    r._parser.Initialize = mock.MagicMock()
    r._parser.pool = None if pool_size is None else mock.MagicMock(size=pool_size)
    with mock.patch('roop.processors.Mask_RealityUX._small_card_parser_enabled', return_value=True):
        r.Initialize({'devicename': 'cpu'})
    return r


class ParserWidth(unittest.TestCase):
    def tearDown(self):
        r = getattr(self, 'r', None)
        if r is not None and r._executor is not None:
            r._executor.shutdown(wait=True)

    def test_width_follows_the_pool(self):
        for size, want in ((None, 1), (1, 1), (2, 2), (3, 3)):
            self.r = _engine(size)
            self.assertEqual(self.r._executor._max_workers, want, size)
            self.r._executor.shutdown(wait=True)

    def test_reinitialising_with_a_different_pool_rebuilds_the_executor(self):
        self.r = _engine(1)
        first = self.r._executor
        self.r._parser.pool = mock.MagicMock(size=2)
        with mock.patch('roop.processors.Mask_RealityUX._small_card_parser_enabled', return_value=True):
            self.r.Initialize({'devicename': 'cpu'})
        self.assertIsNot(self.r._executor, first)
        self.assertEqual(self.r._executor._max_workers, 2)
        first.shutdown(wait=True)

    def test_two_parses_are_in_flight_at_once(self):
        self.r = _engine(2)
        both_in = threading.Barrier(2, timeout=5.0)
        labels = np.arange(512 * 512, dtype=np.int64).reshape(512, 512) % 19

        def run_labels(img):
            both_in.wait()          # raises BrokenBarrierError if the second parse never starts
            return labels

        self.r._parser.RunLabels = run_labels
        img = np.zeros((256, 256, 3), np.uint8)
        futures = [self.r._executor.submit(self.r._timed_labels, img) for _ in range(2)]
        for f in futures:
            self.assertIs(f.result(timeout=10.0), labels)

    def test_a_pool_without_a_usable_size_falls_back_to_one(self):
        self.r = _engine(None)
        self.r._parser.pool = object()
        self.assertEqual(self.r._parser_width(), 1)


if __name__ == '__main__':
    unittest.main()
