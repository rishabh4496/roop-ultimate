import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.bystander_bank import TargetBank, bystanders_from_tracks  # noqa: E402
from roop.recognition_registry import get_model_spec  # noqa: E402
from roop.procmgr_tracking import (  # noqa: E402
    _embedding_update_allowed,
    _linear_assignment_with_unmatched,
)


def _unit(index):
    value = np.zeros(512, dtype=np.float32)
    value[index] = 1.0
    return value


class P2CIdentityHardeningTest(unittest.TestCase):
    def test_embedding_outlier_gate_uses_a_finite_same_space_distance(self):
        base = _unit(0)
        close = (0.9 * base + 0.1 * _unit(1)).astype(np.float32)
        far = _unit(2)
        self.assertTrue(_embedding_update_allowed(base, close, 0.5))
        self.assertFalse(_embedding_update_allowed(base, far, 0.5))
        self.assertFalse(_embedding_update_allowed(base, np.full(512, np.nan), 0.5))

    def test_hungarian_assignment_leaves_unmatched_rows_and_columns_free(self):
        self.assertEqual(
            _linear_assignment_with_unmatched(
                np.asarray([[0.1, 1e5], [0.2, 1e5]], dtype=np.float32)),
            [(0, 0)],
        )
        self.assertEqual(
            _linear_assignment_with_unmatched(np.full((2, 2), 1e5, dtype=np.float32)),
            [],
        )

    def test_bystander_evidence_count_matches_the_active_embedding_space(self):
        target, other = _unit(0), _unit(1)
        ada_space = get_model_spec('adaface').embedding_space_id

        class Bank:
            embedding_space_id = ada_space

            def __init__(self):
                self.entries = []

            def add(self, embedding, weight=1.0, *, embedding_space_id=None):
                if embedding_space_id != self.embedding_space_id:
                    raise ValueError('embedding namespace mismatch')
                self.entries.append((embedding, weight, embedding_space_id))

        bank = Bank()
        tracks = [
            {'emb_mean': other, 'emb_n': 20, 'ada_mean': other, 'ada_n': 1,
             'emb_dirty': False},
            {'emb_mean': other, 'emb_n': 1, 'ada_mean': other, 'ada_n': 8,
             'emb_dirty': False},
        ]
        bystanders_from_tracks(
            tracks, TargetBank([target], embedding_space_id=ada_space), min_obs=5,
            embedding_key='ada_mean', embedding_space_id=ada_space, bank=bank)
        self.assertEqual(len(bank.entries), 1)
        self.assertEqual(bank.entries[0][1], 8.0)
        self.assertEqual(bank.entries[0][2], ada_space)


if __name__ == '__main__':
    unittest.main()
