"""Unit tests for Hungarian Bipartite Identity Matching & Hysteresis State Machine.

Simulates multi-identity trajectory crossings and identity retention for multi-person videos
(e.g., 'double' dataset with distinct identities: 'person_k' and 'person_e').

Verifies:
1. Global Cost Matrix Formulation:
   - C_{i,j} = alpha * (1 - CosineSimilarity) + (1 - alpha) * (1 - GeneralizedIoU)
   - Alpha = 0.75 prioritizes ArcFace identity embeddings over spatial positions.
2. Optimal Bipartite Matching:
   - Jonker-Volgenant algorithm (scipy.optimize.linear_sum_assignment).
   - Gating threshold: C_{i,j} > 0.45 rejects unmapped background / bystander faces.
3. Hysteresis State Machine:
   - IoU > 0.3 locks identity assignments and sets alpha = 1.0 (disabling spatial weight).
   - Unlocks when bounding boxes separate by >= 1.5x average face width.
4. Trajectory Crossing Simulation:
   - Trajectory crossing of 'person_k' and 'person_e' with zero identity flipping and zero track swapping.
5. End-to-end integration with face_swapper.process_frame_tracked for single ('person_k') and
   double ('person_k', 'person_e') facesets.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import unittest

import numpy as np

# Ensure repository root and app directory are on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / 'app'
for p in (str(REPO_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# No insightface imports needed by this unit test suite

from roop.identity_manager import (
    DEFAULT_ALPHA,
    CROSSING_ALPHA,
    DEFAULT_GATING_THRESHOLD,
    CROSSING_IOU_THRESHOLD,
    SEPARATION_MULTIPLIER,
    cosine_similarity,
    cosine_distance,
    bbox_iou,
    generalized_iou,
    giou_distance,
    average_face_width,
    bbox_separation_distance,
    bbox_center_distance,
    are_boxes_separated,
    compute_cost_matrix,
    match_bipartite,
    TrackedIdentity,
    HysteresisState,
    IdentityManager,
    extract_face_bbox,
    extract_face_embedding,
)
from roop.processors.frame import face_swapper
from roop import procmgr_tracking as tracking
from roop.procmgr_tracking import TrackingMixin
from roop.recognition_registry import get_model_spec


def create_synthetic_embedding(seed: int, dim: int = 512) -> np.ndarray:
    """Generate a deterministic normalized 512-D ArcFace embedding."""
    rng = np.random.RandomState(seed)
    vector = rng.randn(dim).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm


def create_face_dict(bbox: Sequence[float],
                     embedding: np.ndarray,
                     track_id: Optional[int] = None,
                     det_score: float = 0.95) -> Dict[str, Any]:
    """Create a mock face dictionary compatible with InsightFace Face."""
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    w, h = x2 - x1, y2 - y1
    kps = np.array([
        [x1 + 0.3 * w, y1 + 0.35 * h],
        [x1 + 0.7 * w, y1 + 0.35 * h],
        [x1 + 0.5 * w, y1 + 0.55 * h],
        [x1 + 0.35 * w, y1 + 0.75 * h],
        [x1 + 0.65 * w, y1 + 0.75 * h],
    ], dtype=np.float32)
    face = {
        'bbox': np.asarray([x1, y1, x2, y2], dtype=np.float32),
        'kps': kps,
        'embedding': np.asarray(embedding, dtype=np.float32),
        'normed_embedding': np.asarray(embedding, dtype=np.float32),
        'det_score': float(det_score),
    }
    if track_id is not None:
        face['_track_id'] = int(track_id)
    return face


class TestMathematicalFormulation(unittest.TestCase):
    """Test mathematical formulations of similarity, GIoU, and the global cost matrix."""

    def test_cosine_similarity_and_distance(self):
        emb1 = create_synthetic_embedding(10)
        emb2 = emb1.copy()
        # Identical embeddings
        self.assertAlmostEqual(cosine_similarity(emb1, emb2), 1.0, places=5)
        self.assertAlmostEqual(cosine_distance(emb1, emb2), 0.0, places=5)

        # Opposite embeddings
        emb_opp = -emb1
        self.assertAlmostEqual(cosine_similarity(emb1, emb_opp), -1.0, places=5)
        self.assertAlmostEqual(cosine_distance(emb1, emb_opp), 2.0, places=5)

        # Orthogonal embeddings
        ortho = np.zeros(512, dtype=np.float32)
        ortho[0] = 1.0
        ortho2 = np.zeros(512, dtype=np.float32)
        ortho2[1] = 1.0
        self.assertAlmostEqual(cosine_similarity(ortho, ortho2), 0.0, places=5)
        self.assertAlmostEqual(cosine_distance(ortho, ortho2), 1.0, places=5)

        # None / missing
        self.assertEqual(cosine_similarity(None, emb1), 0.0)
        self.assertEqual(cosine_distance(None, emb1), 1.0)

    def test_generalized_iou_properties(self):
        box_a = [100.0, 100.0, 200.0, 200.0]
        box_b = [100.0, 100.0, 200.0, 200.0]
        # Identical boxes: IoU = 1.0, GIoU = 1.0, giou_distance = 0.0
        self.assertAlmostEqual(bbox_iou(box_a, box_b), 1.0, places=5)
        self.assertAlmostEqual(generalized_iou(box_a, box_b), 1.0, places=5)
        self.assertAlmostEqual(giou_distance(box_a, box_b), 0.0, places=5)

        # Disjoint boxes: IoU = 0.0, GIoU < 0.0
        box_c = [300.0, 100.0, 400.0, 200.0]
        self.assertAlmostEqual(bbox_iou(box_a, box_c), 0.0, places=5)
        giou_val = generalized_iou(box_a, box_c)
        self.assertLess(giou_val, 0.0)
        self.assertGreater(giou_distance(box_a, box_c), 1.0)

    def test_global_cost_matrix_weighting(self):
        emb_ref = create_synthetic_embedding(1)
        emb_diff = create_synthetic_embedding(2)

        identity = TrackedIdentity(
            identity_id='person_k',
            name='person_k',
            reference_embedding=emb_ref,
            current_bbox=np.array([100, 100, 200, 200], dtype=np.float32),
        )

        # Target 1: same identity (cos_dist = 0), same box (giou_dist = 0)
        target_same = create_face_dict([100, 100, 200, 200], emb_ref)
        # Target 2: different identity (cos_dist > 0.8), same box (giou_dist = 0)
        target_diff_emb = create_face_dict([100, 100, 200, 200], emb_diff)

        cost_mat = compute_cost_matrix([target_same, target_diff_emb], [identity], alpha=0.75)
        self.assertEqual(cost_mat.shape, (2, 1))

        # Target 1 cost should be near 0
        self.assertAlmostEqual(float(cost_mat[0, 0]), 0.0, places=4)

        # Target 2 cost should be >= 0.75 * cos_dist, prioritizing ArcFace identity
        cos_d = cosine_distance(emb_diff, emb_ref)
        expected_cost = 0.75 * cos_d + 0.25 * 0.0
        self.assertAlmostEqual(float(cost_mat[1, 0]), expected_cost, places=4)

    def test_alpha_1_disables_spatial_weight(self):
        emb_ref = create_synthetic_embedding(1)
        identity = TrackedIdentity(
            identity_id='person_k',
            name='person_k',
            reference_embedding=emb_ref,
            current_bbox=np.array([100, 100, 200, 200], dtype=np.float32),
        )

        # Target far away spatially ([900, 900, 1000, 1000]) but identical embedding
        target_far = create_face_dict([900, 900, 1000, 1000], emb_ref)

        cost_alpha_1 = compute_cost_matrix([target_far], [identity], alpha=1.0)
        # Spatial distance must be completely ignored (alpha = 1.0)
        self.assertAlmostEqual(float(cost_alpha_1[0, 0]), 0.0, places=5)


class TestOptimalBipartiteMatching(unittest.TestCase):
    """Test Jonker-Volgenant bipartite matching with gating threshold (0.45)."""

    def setUp(self):
        self.emb_person_k = create_synthetic_embedding(100)
        self.emb_person_e = create_synthetic_embedding(200)
        self.emb_bystander = create_synthetic_embedding(300)

        self.mgr = IdentityManager(
            alpha=DEFAULT_ALPHA,
            gating_threshold=DEFAULT_GATING_THRESHOLD,
        )
        self.mgr.bind_facesets({
            'person_k': {'name': 'person_k', 'embedding': self.emb_person_k},
            'person_e': {'name': 'person_e', 'embedding': self.emb_person_e},
        })

    def test_clean_double_identity_assignment(self):
        face_person_k = create_face_dict([50, 100, 150, 200], self.emb_person_k)
        face_person_e = create_face_dict([350, 100, 450, 200], self.emb_person_e)

        assignments = self.mgr.assign([face_person_k, face_person_e], frame_index=1)
        self.assertEqual(len(assignments), 2)
        self.assertIsNotNone(assignments[0])
        self.assertIsNotNone(assignments[1])

        id_0, cost_0 = assignments[0]
        id_1, cost_1 = assignments[1]

        self.assertEqual(id_0.name, 'person_k')
        self.assertEqual(id_1.name, 'person_e')
        self.assertLess(cost_0, DEFAULT_GATING_THRESHOLD)
        self.assertLess(cost_1, DEFAULT_GATING_THRESHOLD)

    def test_gating_threshold_rejects_unmapped_bystander(self):
        """Bystander face must be rejected when cost > 0.45, rather than forced into swap."""
        face_person_k = create_face_dict([50, 100, 150, 200], self.emb_person_k)
        face_bystander = create_face_dict([500, 500, 600, 600], self.emb_bystander)

        # Frame has person_k and an unmapped bystander (person_e is off-screen)
        assignments = self.mgr.assign([face_person_k, face_bystander], frame_index=2)
        self.assertEqual(len(assignments), 2)

        # person_k is correctly assigned
        self.assertIsNotNone(assignments[0])
        self.assertEqual(assignments[0][0].name, 'person_k')

        # Bystander MUST be rejected as unmapped background face (assignment is None)
        self.assertIsNone(assignments[1], "Unmapped background face should be rejected by gating threshold")
        self.assertGreaterEqual(self.mgr.stats['gating_rejections'], 1)


class TestHysteresisStateMachine(unittest.TestCase):
    """Test the hysteresis state machine behavior during face crossing and separation."""

    def test_box_separation_logic(self):
        # Average face width = 100
        box_a = [0.0, 0.0, 100.0, 100.0]
        # Box touching edge: width = 100, edge gap = 0, center dist = 100
        box_touching = [100.0, 0.0, 200.0, 100.0]
        self.assertFalse(are_boxes_separated(box_a, box_touching, multiplier=1.5))

        # Box separated by 1.5x face width: edge gap = 150 (from 100 to 250)
        box_separated_edge = [250.0, 0.0, 350.0, 100.0]
        self.assertTrue(are_boxes_separated(box_a, box_separated_edge, multiplier=1.5))

        # Box separated by center distance >= 1.5x width (center_dist = 150, IoU = 0)
        box_separated_center = [150.0, 0.0, 250.0, 100.0]
        self.assertTrue(are_boxes_separated(box_a, box_separated_center, multiplier=1.5))

    def test_crossing_triggers_locked_state_and_alpha_1(self):
        emb_person_k = create_synthetic_embedding(11)
        emb_person_e = create_synthetic_embedding(22)

        mgr = IdentityManager(
            alpha=DEFAULT_ALPHA,
            crossing_alpha=CROSSING_ALPHA,
            crossing_iou_threshold=CROSSING_IOU_THRESHOLD,
            separation_multiplier=SEPARATION_MULTIPLIER,
        )
        mgr.bind_facesets({
            'person_k': {'name': 'person_k', 'embedding': emb_person_k},
            'person_e': {'name': 'person_e', 'embedding': emb_person_e},
        })

        # Frame 1: Non-overlapping faces (IoU = 0.0) -> Normal state, alpha = 0.75
        face_1 = create_face_dict([50, 100, 150, 200], emb_person_k, track_id=1)
        face_2 = create_face_dict([350, 100, 450, 200], emb_person_e, track_id=2)
        mgr.assign([face_1, face_2], frame_index=1)
        self.assertEqual(mgr.state, HysteresisState.NORMAL)

        # Frame 2: Crossing tracks with IoU > 0.3
        # Box 1: [190, 100, 290, 200]
        # Box 2: [210, 100, 310, 200]
        # Intersection width = 80, union width = 120 -> IoU = 80/120 = 0.667 > 0.3
        crossing_face_1 = create_face_dict([190, 100, 290, 200], emb_person_k, track_id=1)
        crossing_face_2 = create_face_dict([210, 100, 310, 200], emb_person_e, track_id=2)
        mgr.assign([crossing_face_1, crossing_face_2], frame_index=2)

        # State must transition to CROSSING_LOCKED
        self.assertEqual(mgr.state, HysteresisState.CROSSING_LOCKED)
        self.assertEqual(mgr.stats['crossings_entered'], 1)

        # Frame 3: Separated by > 1.5x face width
        # Box 1 moves left to [0, 100, 100, 200]
        # Box 2 moves right to [350, 100, 450, 200]
        # Separation gap = 350 - 100 = 250 > 1.5 * 100 = 150
        sep_face_1 = create_face_dict([0, 100, 100, 200], emb_person_k, track_id=1)
        sep_face_2 = create_face_dict([350, 100, 450, 200], emb_person_e, track_id=2)
        mgr.assign([sep_face_1, sep_face_2], frame_index=3)

        # State must return to NORMAL
        self.assertEqual(mgr.state, HysteresisState.NORMAL)
        self.assertEqual(mgr.stats['crossings_cleared'], 1)


class TestTrajectoryCrossingSimulation(unittest.TestCase):
    """Simulate a multi-frame trajectory crossing between 'person_k' and 'person_e'

    Verifies 100% identity retention and zero identity flipping / track swapping.
    """

    def test_crossing_simulation_retains_identities_without_flipping(self):
        emb_person_k = create_synthetic_embedding(101)
        emb_person_e = create_synthetic_embedding(202)

        mgr = IdentityManager(
            alpha=DEFAULT_ALPHA,
            crossing_alpha=CROSSING_ALPHA,
            gating_threshold=DEFAULT_GATING_THRESHOLD,
            crossing_iou_threshold=CROSSING_IOU_THRESHOLD,
            separation_multiplier=SEPARATION_MULTIPLIER,
        )
        mgr.bind_facesets({
            'person_k': {'name': 'person_k', 'embedding': emb_person_k},
            'person_e': {'name': 'person_e', 'embedding': emb_person_e},
        })

        # person_k moves left to right: x from 50 -> 450
        # person_e moves right to left: x from 450 -> 50
        # Face width = 100
        frames = 11
        person_k_x_coords = np.linspace(50, 450, frames)
        person_e_x_coords = np.linspace(450, 50, frames)

        person_k_assignments = []
        person_e_assignments = []

        for f_idx in range(frames):
            mx = float(person_k_x_coords[f_idx])
            sx = float(person_e_x_coords[f_idx])

            box_person_k = [mx, 100.0, mx + 100.0, 200.0]
            box_person_e = [sx, 100.0, sx + 100.0, 200.0]

            face_m = create_face_dict(box_person_k, emb_person_k, track_id=10)
            face_s = create_face_dict(box_person_e, emb_person_e, track_id=20)

            # Intentionally shuffle detector ordering in middle frames to test invariance
            if f_idx % 2 == 1:
                targets = [face_s, face_m]
                m_target_idx = 1
                s_target_idx = 0
            else:
                targets = [face_m, face_s]
                m_target_idx = 0
                s_target_idx = 1

            assignments = mgr.assign(targets, frame_index=f_idx)

            assigned_to_person_k = assignments[m_target_idx]
            assigned_to_person_e = assignments[s_target_idx]

            self.assertIsNotNone(assigned_to_person_k, f"person_k unassigned at frame {f_idx}")
            self.assertIsNotNone(assigned_to_person_e, f"person_e unassigned at frame {f_idx}")

            person_k_assignments.append(assigned_to_person_k[0].name)
            person_e_assignments.append(assigned_to_person_e[0].name)

        # Assert zero identity flips across all 11 frames
        self.assertEqual(person_k_assignments, ['person_k'] * frames,
                         "Identity flipping detected for 'person_k'")
        self.assertEqual(person_e_assignments, ['person_e'] * frames,
                         "Identity flipping detected for 'person_e'")
        # Confirm that a crossing was encountered and resolved
        self.assertGreaterEqual(mgr.stats['crossings_entered'], 1)
        self.assertGreaterEqual(mgr.stats['crossings_cleared'], 1)


class TestFaceSwapperIntegration(unittest.TestCase):
    """Test integration into roop.processors.frame.face_swapper."""

    def setUp(self):
        face_swapper.clear_temporal_state()
        self.emb_person_k = create_synthetic_embedding(111)
        self.emb_person_e = create_synthetic_embedding(222)
        self.emb_bystander = create_synthetic_embedding(333)

        self.source_person_k = {'name': 'person_k', 'embedding': self.emb_person_k}
        self.source_person_e = {'name': 'person_e', 'embedding': self.emb_person_e}

    def tearDown(self):
        face_swapper.clear_temporal_state()

    def test_single_faceset_mode(self):
        """Single faceset 'person_k' must bind to person_k and reject bystander."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        target_person_k = create_face_dict([50, 50, 150, 150], self.emb_person_k)
        target_bystander = create_face_dict([300, 300, 400, 400], self.emb_bystander)

        # Mock model lookup so unit test stays offline without downloading inswapper_128.onnx.
        with unittest.mock.patch.object(face_swapper, 'get_face_swapper', return_value=None):
            result = face_swapper.process_frame_tracked(
                self.source_person_k, [target_person_k, target_bystander], frame, frame_index=0)
        self.assertIsNotNone(result)

        # Verify identity metadata stamped
        self.assertEqual(target_person_k.get('_assigned_identity'), 'person_k')
        self.assertIsNone(target_bystander.get('_assigned_identity'))

    def test_double_faceset_mode(self):
        """Double faceset ['person_k', 'person_e'] binds both targets correctly."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        target_person_k = create_face_dict([50, 50, 150, 150], self.emb_person_k)
        target_person_e = create_face_dict([300, 100, 400, 200], self.emb_person_e)

        with unittest.mock.patch.object(face_swapper, 'get_face_swapper', return_value=None):
            result = face_swapper.process_frame_tracked(
                [self.source_person_k, self.source_person_e],
                [target_person_k, target_person_e],
                frame,
                frame_index=0
            )
        self.assertIsNotNone(result)

        self.assertEqual(target_person_k.get('_assigned_identity'), 'person_k')
        self.assertEqual(target_person_e.get('_assigned_identity'), 'person_e')


class TestDurableTrackGlobalAssignment(unittest.TestCase):
    """Exercise the real prepass assignment with a deterministic cost matrix."""

    class _Captured:
        def __init__(self, embedding):
            self.embedding = embedding

    class _Options:
        face_distance_threshold = 0.75
        selected_index = 0

    class _Mgr(TrackingMixin):
        def __init__(self, embeddings):
            self.target_face_datas = [TestDurableTrackGlobalAssignment._Captured(e)
                                      for e in embeddings]
            self.target_face_groups = [0, 1]
            self.options = TestDurableTrackGlobalAssignment._Options()

    @staticmethod
    def _track(tid, embedding, first, last):
        return {'id': tid, 'emb_mean': embedding,
                'first_seen': first, 'last_seen': last}

    def _assign(self, matrix, seen=None):
        targets = [np.array([1.0, 0.0], np.float32),
                   np.array([0.0, 1.0], np.float32)]
        tracks = [self._track(10, np.array([10.0], np.float32), 0, 9),
                  self._track(20, np.array([20.0], np.float32), 10, 19)]
        by_id = {id(targets[g]): g for g in range(2)}
        by_track = {id(track['emb_mean']): track['id'] for track in tracks}

        def distance(a, b):
            return matrix[(by_track[id(b)], by_id[id(a)])]

        mgr = self._Mgr(targets)
        with (unittest.mock.patch.object(tracking, 'compute_cosine_distance', distance),
              unittest.mock.patch.object(tracking, '_BYSTANDER_VETO', False),
              unittest.mock.patch.object(tracking._ada, 'ready', return_value=False),
              unittest.mock.patch.object(tracking._ada, 'active_threshold',
                                         side_effect=lambda threshold: threshold),
              unittest.mock.patch.object(tracking._ada, 'metric_name',
                                         return_value='w600k'),
              unittest.mock.patch.object(tracking.roop.globals, 'identity_pins', [])):
            per_frame = {f: [(None, tid) for tid, frames in (seen or {}).items() if f in frames] for f in range(20)}
            assigned, _gate, _refused, _inherited = mgr._assign_track_sources(tracks, per_frame if seen else None)
        return mgr, assigned

    def test_the_worse_of_two_look_alikes_seen_together_is_named(self):
        # Neither is bound. Track 20 fits person 0 worse and may never take their source on a lucky frame.
        matrix = {(10, 0): 0.01, (10, 1): 0.90, (20, 0): 0.03, (20, 1): 0.90}
        for seen, expected in (({10: range(20), 20: range(20)}, {(20, 0)}),
                               ({10: range(10), 20: range(10, 20)}, set()),       # never together: maybe one person
                               ({10: range(18, 20), 20: range(20)}, set())):      # a blip must not cost 20 the clip
            with self.subTest(seen=seen):
                mgr, assigned = self._assign(matrix, seen)
                if expected:
                    self.assertEqual(assigned, {10: None, 20: None})
                self.assertEqual(set(mgr._outmatched_tracks), expected)

    def test_global_assignment_resolves_the_greedy_cardinality_conflict(self):
        # Greedy takes track 10 -> person 0 (0.10) and leaves track 20 with no
        # candidate; the global feasible assignment binds both tracks.
        matrix = {(10, 0): 0.10, (10, 1): 0.20,
                  (20, 0): 0.11, (20, 1): 0.80}
        mgr, assigned = self._assign(matrix)
        self.assertEqual(assigned, {10: 1, 20: 0})
        diag = mgr._track_assignment_diagnostics
        self.assertEqual(diag['association_matrix'], matrix)
        self.assertTrue(diag['candidate_eligible_matrix'][(10, 0)])
        self.assertTrue(diag['candidate_eligible_matrix'][(10, 1)])
        self.assertTrue(diag['candidate_eligible_matrix'][(20, 0)])
        self.assertFalse(diag['candidate_eligible_matrix'][(20, 1)])
        self.assertTrue(diag['eligible_swap_matrix'][(10, 1)])
        self.assertTrue(diag['eligible_swap_matrix'][(20, 0)])
        self.assertFalse(diag['eligible_swap_matrix'][(10, 0)])
        self.assertFalse(diag['eligible_swap_matrix'][(20, 1)])
        self.assertEqual(diag['assignment_decisions'][(10, 1)], 'assigned')
        self.assertEqual(diag['assignment_decisions'][(20, 0)], 'assigned')
        self.assertEqual(diag['assignment_decisions'][(10, 0)],
                         'not-chosen-by-global-assignment')
        self.assertEqual(diag['assignment_decisions'][(20, 1)],
                         'absolute-gate-refused')
        self.assertEqual(diag['global_assignment_evidence'][0]['next_cost'], None)
        self.assertEqual(
            diag['global_assignment_evidence'][0]['margin_status'],
            'unique-assignment; no margin threshold applied')

    def test_ambiguous_global_assignment_abstains_and_records_reasons(self):
        matrix = {(10, 0): 0.20, (10, 1): 0.20,
                  (20, 0): 0.20, (20, 1): 0.20}
        mgr, assigned = self._assign(matrix)
        self.assertEqual(assigned, {10: None, 20: None})
        diag = mgr._track_assignment_diagnostics
        self.assertEqual(diag['association_matrix'], matrix)
        self.assertEqual(diag['ambiguous_tracks'], frozenset({10, 20}))
        self.assertTrue(all(diag['candidate_eligible_matrix'].values()))
        self.assertFalse(any(diag['eligible_swap_matrix'].values()))
        self.assertTrue(all(reason == 'global-assignment-ambiguous'
                            for reason in diag['assignment_decisions'].values()))
        self.assertEqual(diag['global_assignment_evidence'][0]['mean_cost_gap'], 0.0)
        self.assertFalse(diag['global_assignment_evidence'][0]['margin_calibrated'])
        self.assertEqual(
            diag['global_assignment_evidence'][0]['margin_status'],
            'non-unique-alternative-abstained; no margin threshold applied')
        self.assertFalse(diag['global_assignment_evidence'][0]['motion_gate_available'])
        self.assertEqual(
            diag['global_assignment_evidence'][0]['motion_gate_status'],
            'unverified_prepass_track_has_bbox_velocity_without_predictive_covariance')

    def test_non_exact_near_tie_abstains_without_a_calibrated_margin(self):
        matrix = {(10, 0): 0.20, (10, 1): 0.20,
                  (20, 0): 0.20, (20, 1): 0.2001}
        mgr, assigned = self._assign(matrix)
        self.assertEqual(assigned, {10: None, 20: None})
        diag = mgr._track_assignment_diagnostics
        self.assertEqual(diag['ambiguous_tracks'], frozenset({10, 20}))
        self.assertFalse(any(diag['eligible_swap_matrix'].values()))
        evidence = diag['global_assignment_evidence'][0]
        self.assertIsNotNone(evidence['next_cost'])
        self.assertGreater(evidence['mean_cost_gap'], 0.0)
        self.assertEqual(
            evidence['margin_status'],
            'non-unique-alternative-abstained; no margin threshold applied')

    def test_live_bystander_bank_uses_the_active_identity_space(self):
        targets = [np.array([1.0, 0.0, 0.0], np.float32),
                   np.array([0.0, 1.0, 0.0], np.float32)]
        tracks = [
            self._track(10, targets[0].copy(), 0, 9),
            self._track(20, targets[1].copy(), 10, 19),
            self._track(30, np.array([0.0, 0.0, 1.0], np.float32), 20, 29),
        ]
        for track in tracks:
            track['emb_n'] = 1
        mgr = self._Mgr(targets)
        with (unittest.mock.patch.object(tracking, '_BYSTANDER_VETO', True),
              unittest.mock.patch.object(tracking, '_BYSTANDER_MIN_OBS', 1),
              unittest.mock.patch.object(tracking._ada, 'ready', return_value=False),
              unittest.mock.patch.object(tracking._ada, 'active_threshold',
                                         side_effect=lambda threshold: threshold),
              unittest.mock.patch.object(tracking._ada, 'metric_name',
                                         return_value='w600k'),
              unittest.mock.patch.object(tracking.roop.globals, 'identity_pins', [])):
            assigned, _gate, _refused, _inherited = mgr._assign_track_sources(tracks)

        self.assertEqual(assigned, {10: 0, 20: 1, 30: None})
        diag = mgr._track_assignment_diagnostics
        self.assertEqual(diag['identity_metric'], 'w600k')
        self.assertEqual(diag['identity_embedding_key'], 'emb_mean')
        full_space_id = get_model_spec('default').embedding_space_id
        self.assertEqual(diag['identity_embedding_space_id'], full_space_id)
        self.assertEqual(diag['target_bank_embedding_space_id'], full_space_id)
        self.assertEqual(diag['bystander_embedding_space_id'], full_space_id)
        self.assertTrue(diag['bystander_same_space'])
        self.assertEqual(diag['eligible_swap_matrix'][(10, 0)], True)
        self.assertEqual(diag['eligible_swap_matrix'][(20, 1)], True)
        self.assertFalse(diag['eligible_swap_matrix'][(30, 0)])


if __name__ == '__main__':
    unittest.main()
