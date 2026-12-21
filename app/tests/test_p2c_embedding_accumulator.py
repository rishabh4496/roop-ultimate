"""Exercise P2C identity accumulation through the production tracking pre-pass."""

import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import roop.globals as G  # noqa: E402
import roop.procmgr_tracking as tracking  # noqa: E402
from roop.bystander_bank import IdentityBank, TargetBank, bystanders_from_tracks  # noqa: E402
from roop.recognition_registry import get_model_spec  # noqa: E402
from roop.procmgr_tracking import TrackingMixin  # noqa: E402


def _unit(axis):
    value = np.zeros(512, dtype=np.float32)
    value[axis] = 1.0
    return value


def _at_distance(base, distance, axis):
    orthogonal = _unit(axis)
    cosine = 1.0 - distance
    return (base * cosine + orthogonal * np.sqrt(1.0 - cosine * cosine)).astype(np.float32)


class _Face:
    def __init__(self, embedding, ada_embedding, contamination=0.0):
        self.bbox = np.array([100, 100, 200, 200], dtype=np.float32)
        self.embedding = np.asarray(embedding, dtype=np.float32)
        self.ada_embedding = np.asarray(ada_embedding, dtype=np.float32)
        self._fields = {'_emb_contam': contamination}

    def get(self, key, default=None):
        return self._fields.get(key, default)

    def __getitem__(self, key):
        return self._fields[key]

    def __setitem__(self, key, value):
        self._fields[key] = value


class _Manager(TrackingMixin):
    def __init__(self, embedding, ada_embedding):
        self.target_face_datas = [SimpleNamespace(
            embedding=np.asarray(embedding, dtype=np.float32),
            ada_embedding=np.asarray(ada_embedding, dtype=np.float32))]
        self.target_face_groups = [0]
        self.options = SimpleNamespace(face_distance_threshold=0.75, selected_index=0)
        self.progress_gradio = None
        self._track_assignments = {}
        self._track_scanned = 0

    def _publish_live(self, frame):
        pass


def _scan(script):
    w600k = script[0][0].embedding
    adaface = script[0][0].ada_embedding
    manager = _Manager(w600k, adaface)
    old_processing = G.processing

    def detect(frame, *_args, **_kwargs):
        return list(script[int(frame)])

    try:
        G.processing = True
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch('roop.face_util.get_all_faces', detect))
            stack.enter_context(mock.patch(
                'roop.procmgr_tracking.session_pool.detmask_pooling_enabled', return_value=False))
            stack.enter_context(mock.patch(
                'roop.procmgr_tracking.session_pool.detmask_pool_size', return_value=1))
            stack.enter_context(mock.patch(
                'roop.face_util.small_card_prepass_active', return_value=False))
            stack.enter_context(mock.patch.object(tracking._ada, 'ready', return_value=True))
            stack.enter_context(mock.patch.object(
                tracking._ada, 'metric_name', return_value='adaface'))
            stack.enter_context(mock.patch.object(
                tracking._ada, 'face_embedding', side_effect=lambda face, *_a, **_kw: face.ada_embedding))
            stack.enter_context(mock.patch.object(tracking._ada, 'DIST_THRESHOLD', 0.5))
            stack.enter_context(mock.patch.object(tracking, '_TRACK_EMB_MAX', 0.7))
            stack.enter_context(mock.patch.object(tracking.face_contact, 'CONTAM_MAX', 0.35))
            stack.enter_context(mock.patch.dict(os.environ, {
                'ROOP_TRACK_ROI_CROP': '0',
                'ROOP_TRACK_HIRES_MISS': '0',
                'ROOP_TRACK_TRUEMEAN': '1',
            }))
            with contextlib.redirect_stdout(io.StringIO()):
                tracks = manager._precompute_tracks(
                    None, 0, len(script), len(script),
                    awebp_frames=list(range(len(script))), step=1, collect_obs=False)
    finally:
        G.processing = old_processing
    return tracks


class P2CEmbeddingAccumulatorTest(unittest.TestCase):
    def test_outlier_updates_leave_w600k_and_adaface_accumulators_unchanged(self):
        w0, ada0 = _unit(0), _unit(2)
        script = [
            [_Face(w0, ada0)],
            [_Face(_at_distance(w0, 0.6, 1), _at_distance(ada0, 0.6, 3))],
        ]

        tracks = _scan(script)
        self.assertEqual(len(tracks), 1, 'both observations must reach one real prepass track')
        track = tracks[0]
        self.assertEqual(track['emb_n'], 1)
        self.assertEqual(track['ada_n'], 1)
        np.testing.assert_array_equal(track['emb_sum'], w0.astype(np.float64))
        np.testing.assert_array_equal(track['ada_sum'], ada0.astype(np.float64))
        np.testing.assert_allclose(track['emb_mean'], w0, atol=1e-7)
        np.testing.assert_allclose(track['ada_mean'], ada0, atol=1e-7)

    def test_first_clean_observation_resets_a_dirty_seed(self):
        dirty_w, clean_w = _unit(0), _at_distance(_unit(0), 0.2, 1)
        dirty_ada, clean_ada = _unit(2), _at_distance(_unit(2), 0.2, 3)
        script = [
            [_Face(dirty_w, dirty_ada, contamination=1.0)],
            [_Face(clean_w, clean_ada)],
        ]

        tracks = _scan(script)
        self.assertEqual(len(tracks), 1, 'the clean face must associate to its dirty-seeded track')
        track = tracks[0]
        self.assertFalse(track['emb_dirty'])
        self.assertEqual(track['emb_n'], 1)
        self.assertEqual(track['ada_n'], 1)
        np.testing.assert_array_equal(track['emb_sum'], clean_w.astype(np.float64))
        np.testing.assert_array_equal(track['ada_sum'], clean_ada.astype(np.float64))
        np.testing.assert_allclose(track['emb_mean'], clean_w, atol=1e-7)
        np.testing.assert_allclose(track['ada_mean'], clean_ada, atol=1e-7)

    def test_bystander_helper_uses_ada_observation_count_and_weight(self):
        anchor = _unit(0)
        ada_space = get_model_spec('adaface').embedding_space_id
        ada = (0.5 * anchor + np.sqrt(0.75) * _unit(1)).astype(np.float32)
        target = TargetBank([_unit(2)], embedding_space_id=ada_space)
        bank = IdentityBank(merge_sim=0.1, embedding_space_id=ada_space)
        bank.add(anchor, weight=1.0, embedding_space_id=ada_space)
        track = {
            'emb_mean': ada,
            'emb_n': 1,
            'ada_mean': ada,
            'ada_n': 8,
            'emb_dirty': False,
        }

        result = bystanders_from_tracks(
            [track], target, min_obs=5, embedding_key='ada_mean',
            embedding_space_id=ada_space, bank=bank)

        expected = anchor.astype(np.float64) + 8.0 * ada.astype(np.float64)
        expected /= np.linalg.norm(expected)
        self.assertIs(result, bank)
        self.assertEqual(len(bank), 1, 'the AdaFace count must admit this track despite emb_n=1')
        np.testing.assert_allclose(bank.centroids[0], expected, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
