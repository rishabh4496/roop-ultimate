"""P5A: `snapshot_seq` on /api/progress is process-wide, monotonic and additive.

The UI drops any status poll whose seq is not newer than the one it holds
(react-ui-v2 src/engine/transactions.js acceptSnapshot). These tests pin the
counter itself; they do not start a render.
"""

import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SnapshotSeqCounter(unittest.TestCase):
    def test_monotonic_and_increments_by_one(self):
        import api
        a = api._next_snapshot_seq()
        b = api._next_snapshot_seq()
        self.assertEqual(b, a + 1)

    def test_thread_safe_no_duplicates(self):
        import api
        per_thread, n_threads = 200, 8
        out, lock = [], threading.Lock()

        def run():
            got = [api._next_snapshot_seq() for _ in range(per_thread)]
            with lock:
                out.extend(got)

        threads = [threading.Thread(target=run) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(out), per_thread * n_threads)
        self.assertEqual(len(set(out)), len(out))


class ProgressResponseAdditive(unittest.TestCase):
    def test_progress_carries_seq_and_epoch_and_seq_grows(self):
        import api
        first = api.get_progress()
        second = api.get_progress()
        self.assertIsInstance(first["snapshot_seq"], int)
        self.assertGreater(second["snapshot_seq"], first["snapshot_seq"])
        self.assertEqual(first["snapshot_epoch"], second["snapshot_epoch"])
        # Additive: the keys the UI already reads are still present.
        for key in ("processing", "desc", "output", "live_seq", "eta_s", "runtime", "log"):
            self.assertIn(key, second)


if __name__ == "__main__":
    unittest.main()
