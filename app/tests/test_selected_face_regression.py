"""Deterministic unit-level regression harness for the "Selected Face" bug.

The bug: selecting one target person could still swap the wrong person, swap a
bystander, or (its worst form) silently redirect an invalid/removed source onto
person zero. These tests pin the routing DECISION -- the exact function the
render path runs, ``roop.selected_routing.compute_selected_assignment`` -- with
SYNTHETIC embeddings, so the contract is checked with no GPU, no detector, and
no randomness.

Scenario (shared across the assertions):
  source faceset  = person_a                    -> source index 0
  target person A = group 0, meant to receive person_a   (detected face A)
  target person B = group 1, an unrelated person       (detected face B)
  a third detected face C = a bystander, nobody's target
  mode = Selected Face, exactly one target person selected

Identity is supplied to the router as a cosine over synthetic unit vectors, the
same shape ``recognizer_adaface.best_identity_match`` returns, so these tests
exercise the real decision code rather than a paraphrase of it.

The eight required assertions and where they live:
  1 person A receives the source        -> AReceivesSource
  2 person B unchanged                   -> BUnchanged / OnlyOnePersonSwaps
  3 no third face swapped                -> NoBystanderSwap
  4 changing selection changes eligible  -> ChangingSelectionChangesEligible
  5 removing selection -> zero swaps     -> NoSelectionNoSwap
  6 preview and render pick the same     -> covered in the real-frame harness
                                            (integration_selected_face_regression.py)
  7 CPU/CUDA/TensorRT same routing       -> ditto (provider is a runtime layer;
                                            the decision here is provider-free)
  8 log the distance for every candidate -> DistancesAreLoggedForEveryCandidate
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from roop import selected_routing as sr  # noqa: E402


# ── synthetic identity space ──────────────────────────────────────────────────
# Three near-orthogonal unit vectors: three distinct people. Distance is cosine
# distance (1 - cos), so the same-person distance is ~0 and cross-person ~1.
def _unit(*components):
    v = np.zeros(8, dtype=np.float64)
    for i, c in components:
        v[i] = c
    v /= np.linalg.norm(v)
    return v


ID_A = _unit((0, 1.0))
ID_B = _unit((1, 1.0))
ID_C = _unit((2, 1.0))
# A slightly noisy re-observation of A: same person, small distance.
ID_A_NOISY = _unit((0, 1.0), (3, 0.15))


def _cos_dist(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class _Face:
    """The two attributes the router's callables read: an embedding, and a bbox
    for the log. Nothing else is touched, on purpose."""
    def __init__(self, name, embedding, bbox=(0, 0, 10, 10), unreliable=False):
        self.name = name
        self.embedding = np.asarray(embedding, np.float64)
        self.bbox = bbox
        self._unreliable = unreliable


def _identity_match(reference_faces, probe_face):
    """(best_reference_index, distance) -- the shape best_identity_match returns."""
    best_i, best_d = None, None
    for i, ref in enumerate(reference_faces or []):
        d = _cos_dist(ref.embedding, probe_face.embedding)
        if best_d is None or d < best_d:
            best_i, best_d = i, d
    return best_i, best_d


def _unreliable(face):
    return getattr(face, '_unreliable', False)


# A comfortable gate: same-person ~0.02, cross-person ~1.0, so nothing is
# borderline and the tests isolate ROUTING, not threshold tuning.
THRESHOLD = 0.5


def _run(faces, target_datas, groups, selected_groups, selected_index=0,
         num_sources=1, threshold=THRESHOLD, calibrated_margin=None):
    return sr.compute_selected_assignment(
        faces, target_datas, groups, selected_groups, selected_index,
        num_sources, threshold,
        identity_match=_identity_match, unreliable=_unreliable,
        assignment_margin=calibrated_margin,
        assignment_margin_calibrated=calibrated_margin is not None)


def _scenario():
    """The three detected faces and the two captured target people."""
    faces = [
        _Face("A", ID_A_NOISY, bbox=(100, 100, 200, 220)),
        _Face("B", ID_B, bbox=(300, 100, 400, 220)),
        _Face("C", ID_C, bbox=(500, 100, 600, 220)),
    ]
    target_datas = [_Face("captureA", ID_A), _Face("captureB", ID_B)]
    groups = [0, 1]                       # person A = group 0, person B = group 1
    return faces, target_datas, groups


A, B, C = 0, 1, 2   # detected-face indices


class AReceivesSource(unittest.TestCase):
    def test_selected_person_a_receives_source_zero(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0})
        self.assertIn(A, r.swapped_face_indices(), "person A must be swapped")
        self.assertEqual(r.source_for_face(A), 0, "A must receive source 0 (person_a)")


class BUnchanged(unittest.TestCase):
    def test_unrelated_person_b_is_not_swapped_when_a_is_selected(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0})
        self.assertNotIn(B, r.swapped_face_indices())
        self.assertEqual(r.reasons[B], sr.REFUSED_OVER_THRESHOLD,
                         "B is not the selected person, so B is over-threshold for A")


class NoBystanderSwap(unittest.TestCase):
    def test_third_detected_face_is_never_swapped(self):
        faces, td, groups = _scenario()
        for sel in ({0}, {1}):
            r = _run(faces, td, groups, selected_groups=sel)
            self.assertNotIn(C, r.swapped_face_indices(),
                             f"bystander C swapped with selection {sel}")

    def test_exactly_one_face_swaps_for_a_single_selected_person(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0})
        self.assertEqual(len(r.pending), 1, "single selected person -> one swap")


class ChangingSelectionChangesEligible(unittest.TestCase):
    def test_selecting_b_swaps_b_and_leaves_a(self):
        faces, td, groups = _scenario()
        ra = _run(faces, td, groups, selected_groups={0})
        rb = _run(faces, td, groups, selected_groups={1})
        self.assertEqual(ra.swapped_face_indices(), [A])
        self.assertEqual(rb.swapped_face_indices(), [B])
        # The eligible set moved from exactly {A} to exactly {B}; C stayed out.
        self.assertNotEqual(ra.swapped_face_indices(), rb.swapped_face_indices())

    def test_the_source_binding_follows_the_selected_person(self):
        # single-person selection always applies the gallery-selected source,
        # whichever person is selected -- so the SOURCE is stable and only the
        # eligible FACE changes. That is the selection contract, not a bug.
        faces, td, groups = _scenario()
        rb = _run(faces, td, groups, selected_groups={1}, selected_index=0)
        self.assertEqual(rb.source_for_face(B), 0)


class NoSelectionNoSwap(unittest.TestCase):
    def test_empty_selection_swaps_nobody(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups=set())
        self.assertEqual(r.pending, [])
        self.assertEqual(r.swapped_face_indices(), [])
        # every detected face is accounted for as over-threshold (no person was
        # eligible to claim it), never silently swapped.
        for fidx in (A, B, C):
            self.assertEqual(r.reasons[fidx], sr.REFUSED_OVER_THRESHOLD)

    def test_none_selection_is_the_same_as_empty(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups=None)
        self.assertEqual(r.pending, [])


class InvalidSourceIsRefusedNotRedirected(unittest.TestCase):
    def test_no_source_faceset_refuses_rather_than_swapping_person_zero(self):
        # The bug's worst form: a selected person whose source is gone must NOT
        # be redirected to source 0. With zero sources, A is refused, not swapped.
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0}, num_sources=0)
        self.assertEqual(r.pending, [])
        self.assertEqual(r.reasons[A], sr.REFUSED_NO_SOURCE)
        self.assertTrue(r.candidate_eligible_matrix[(A, 0)])
        self.assertFalse(r.eligible_swap_matrix[(A, 0)])
        self.assertEqual(r.assignment_decisions[(A, 0)], sr.REFUSED_NO_SOURCE)

    def test_selected_index_out_of_range_refuses(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0},
                 selected_index=5, num_sources=1)
        self.assertEqual(r.pending, [])
        self.assertEqual(r.reasons[A], sr.REFUSED_NO_SOURCE)


class ContaminatedFaceIsOfferedToNobody(unittest.TestCase):
    def test_a_crop_shared_with_the_neighbour_is_refused(self):
        faces, td, groups = _scenario()
        faces[A]._unreliable = True     # A's crop is fused with its neighbour
        r = _run(faces, td, groups, selected_groups={0})
        self.assertEqual(r.pending, [], "a contaminated face must not swap")
        self.assertEqual(r.reasons[A], sr.REFUSED_CONTAMINATED)


class OneToOneAssignment(unittest.TestCase):
    def test_two_selected_people_each_get_their_own_face(self):
        faces, td, groups = _scenario()
        # multi-person: both people selected, two sources mapped by rank.
        r = _run(faces, td, groups, selected_groups={0, 1},
                 selected_index=0, num_sources=2, calibrated_margin=0.0)
        pairs = dict((fidx, src) for src, fidx in r.pending)
        self.assertEqual(pairs, {A: 0, B: 1}, "A->src0, B->src1, C untouched")
        self.assertNotIn(C, pairs)

    def test_a_face_is_not_forced_between_ambiguous_duplicate_people(self):
        # Two captured people who are actually the SAME identity make the
        # source ambiguous. A deterministic solver tie-break must not choose.
        faces = [_Face("A", ID_A_NOISY, bbox=(100, 100, 200, 220))]
        td = [_Face("cap0", ID_A), _Face("cap1", ID_A)]
        groups = [0, 1]
        r = _run(faces, td, groups, selected_groups={0, 1},
                 selected_index=0, num_sources=2)
        self.assertEqual(r.pending, [])
        self.assertEqual(r.reasons[0], sr.REFUSED_AMBIGUOUS)
        self.assertEqual(r.association_matrix[(0, 0)], r.association_matrix[(0, 1)])
        self.assertTrue(r.candidate_eligible_matrix[(0, 0)])
        self.assertFalse(r.eligible_swap_matrix[(0, 0)])
        self.assertEqual(r.assignment_decisions[(0, 0)], sr.REFUSED_AMBIGUOUS)

    def test_global_assignment_recovers_a_pair_greedy_matching_loses(self):
        # Closest-first takes face 0 -> person 0 (0.10), leaving face 1 with no
        # eligible source. The globally feasible assignment gives face 0 to
        # person 1 and face 1 to person 0, producing two safe matches.
        faces = [_Face("f0", ID_A), _Face("f1", ID_B)]
        targets = [_Face("p0", ID_A), _Face("p1", ID_B)]
        costs = {("f0", 0): 0.10, ("f0", 1): 0.20,
                 ("f1", 0): 0.11, ("f1", 1): 0.80}

        def match(refs, face):
            group = int(refs[0].name[1:])
            return 0, costs[(face.name, group)]

        r = sr.compute_selected_assignment(
            faces, targets, [0, 1], {0, 1}, 0, 2, 0.5,
            identity_match=match, unreliable=_unreliable,
            assignment_margin=0.0, assignment_margin_calibrated=True)
        self.assertEqual(dict((fidx, src) for src, fidx in r.pending),
                         {0: 1, 1: 0})
        self.assertEqual(r.association_matrix[(0, 0)], 0.10)
        self.assertEqual(r.association_matrix[(0, 1)], 0.20)
        self.assertTrue(r.candidate_eligible_matrix[(1, 0)])
        self.assertFalse(r.candidate_eligible_matrix[(1, 1)])
        self.assertTrue(r.eligible_swap_matrix[(0, 1)])
        self.assertTrue(r.eligible_swap_matrix[(1, 0)])
        self.assertFalse(r.eligible_swap_matrix[(0, 0)])
        self.assertFalse(r.eligible_swap_matrix[(1, 1)])
        self.assertEqual(r.assignment_decisions[(0, 1)], sr.SWAPPED)
        self.assertEqual(r.assignment_decisions[(1, 0)], sr.SWAPPED)
        self.assertEqual(r.assignment_decisions[(0, 0)], sr.REFUSED_GLOBAL_CONFLICT)

    def test_equal_cost_global_assignments_abstain_with_matrix_reasons(self):
        faces = [_Face("f0", ID_A), _Face("f1", ID_B)]
        targets = [_Face("p0", ID_A), _Face("p1", ID_B)]

        def match(refs, face):
            return 0, 0.2

        r = sr.compute_selected_assignment(
            faces, targets, [0, 1], {0, 1}, 0, 2, 0.5,
            identity_match=match, unreliable=_unreliable)
        self.assertEqual(r.pending, [])
        self.assertEqual(r.reasons, {0: sr.REFUSED_AMBIGUOUS,
                                     1: sr.REFUSED_AMBIGUOUS})
        self.assertEqual(len(r.association_matrix), 4)
        self.assertTrue(all(r.candidate_eligible_matrix.values()))
        self.assertEqual(len(r.eligible_swap_matrix), 4)
        self.assertFalse(any(r.eligible_swap_matrix.values()))
        self.assertTrue(all(value == sr.REFUSED_AMBIGUOUS
                            for value in r.assignment_decisions.values()))
        self.assertEqual(r.assignment_margin_evidence[0]['mean_cost_gap'], 0.0)
        self.assertFalse(r.assignment_margin_evidence[0]['margin_calibrated'])

    def test_near_tie_multi_person_assignment_is_withheld_without_calibration(self):
        faces = [_Face("f0", ID_A), _Face("f1", ID_B)]
        targets = [_Face("p0", ID_A), _Face("p1", ID_B)]
        costs = {("f0", 0): 0.20, ("f0", 1): 0.21,
                 ("f1", 0): 0.22, ("f1", 1): 0.20}

        def match(refs, face):
            group = int(refs[0].name[1:])
            return 0, costs[(face.name, group)]

        r = sr.compute_selected_assignment(
            faces, targets, [0, 1], {0, 1}, 0, 2, 0.5,
            identity_match=match, unreliable=_unreliable)

        self.assertEqual(r.pending, [])
        self.assertEqual(r.reasons, {
            0: sr.REFUSED_MARGIN_UNCALIBRATED,
            1: sr.REFUSED_MARGIN_UNCALIBRATED,
        })
        self.assertFalse(any(r.eligible_swap_matrix.values()))
        self.assertTrue(all(
            decision == sr.REFUSED_MARGIN_UNCALIBRATED
            for decision in r.assignment_decisions.values()))
        evidence = r.assignment_margin_evidence[0]
        self.assertAlmostEqual(evidence['mean_cost_gap'], 0.015)
        self.assertFalse(evidence['margin_calibrated'])
        self.assertEqual(evidence['assignment_status'], 'withheld_uncalibrated')

    def test_near_tie_single_person_assignment_is_withheld_without_calibration(self):
        faces = [_Face("f0", ID_A), _Face("f1", ID_B)]
        targets = [_Face("capture", ID_A)]
        costs = {"f0": 0.20, "f1": 0.21}

        def match(_refs, face):
            return 0, costs[face.name]

        r = sr.compute_selected_assignment(
            faces, targets, [0], {0}, 0, 1, 0.5,
            identity_match=match, unreliable=_unreliable)

        self.assertEqual(r.pending, [])
        self.assertEqual(r.reasons, {
            0: sr.REFUSED_MARGIN_UNCALIBRATED,
            1: sr.REFUSED_MARGIN_UNCALIBRATED,
        })
        self.assertTrue(all(r.candidate_eligible_matrix.values()))
        self.assertFalse(any(r.eligible_swap_matrix.values()))
        self.assertTrue(all(
            decision == sr.REFUSED_MARGIN_UNCALIBRATED
            for decision in r.assignment_decisions.values()))
        evidence = r.assignment_margin_evidence[0]
        self.assertAlmostEqual(evidence['mean_cost_gap'], 0.01)
        self.assertFalse(evidence['margin_calibrated'])
        self.assertEqual(evidence['assignment_status'], 'withheld_uncalibrated')

        calibrated = sr.compute_selected_assignment(
            faces, targets, [0], {0}, 0, 1, 0.5,
            identity_match=match, unreliable=_unreliable,
            assignment_margin=0.0, assignment_margin_calibrated=True)
        self.assertEqual(calibrated.pending, [(0, 0)])

    def test_uncontested_multi_person_pairs_bind_without_calibration(self):
        # Each face fits one selected person and each person one face: there is
        # no alternative for a margin to compare, exactly as with one person.
        faces, targets, groups = _scenario()
        r = _run(faces, targets, groups, selected_groups={0, 1}, num_sources=2)

        self.assertEqual({fidx: src for src, fidx in r.pending}, {A: 0, B: 1})
        self.assertEqual(r.reasons[C], sr.REFUSED_OVER_THRESHOLD)
        self.assertEqual(
            r.assignment_margin_evidence[0]['assignment_status'], 'uncontested')
        self.assertFalse(r.assignment_margin_evidence[0]['margin_calibrated'])

    def test_contested_pair_is_withheld_while_an_uncontested_one_binds(self):
        faces = [_Face("f0", ID_A), _Face("f1", ID_B), _Face("f2", ID_C)]
        targets = [_Face("p0", ID_A), _Face("p1", ID_B)]
        costs = {("f0", 0): 0.10, ("f1", 1): 0.20, ("f2", 1): 0.45}

        def match(refs, face):
            return 0, costs.get((face.name, int(refs[0].name[1:])), 0.9)

        r = sr.compute_selected_assignment(
            faces, targets, [0, 1], {0, 1}, 0, 2, 0.5,
            identity_match=match, unreliable=_unreliable)
        self.assertEqual(r.pending, [(0, 0)])
        for face in (1, 2):         # f2 may be a bystander: person 1 abstains
            self.assertEqual(r.reasons[face], sr.REFUSED_MARGIN_UNCALIBRATED)
            self.assertFalse(r.eligible_swap_matrix[(face, 1)])

    def test_a_forced_pairing_of_a_contested_face_is_still_withheld(self):
        # f0 fits both people; f1 fits only person 1. Maximum cardinality forces
        # f0 -> person 0, but f0 is a far better person 1, so nobody is painted.
        faces = [_Face("f0", ID_B), _Face("f1", ID_C)]
        targets = [_Face("p0", ID_A), _Face("p1", ID_B)]
        costs = {("f0", 0): 0.48, ("f0", 1): 0.05, ("f1", 1): 0.49}

        def match(refs, face):
            return 0, costs.get((face.name, int(refs[0].name[1:])), 0.9)

        r = sr.compute_selected_assignment(
            faces, targets, [0, 1], {0, 1}, 0, 2, 0.5,
            identity_match=match, unreliable=_unreliable)
        self.assertEqual(r.pending, [])

    def test_a_track_hold_contests_a_confirmed_match_of_the_same_person(self):
        faces = [_Face("f0", ID_A), _Face("f1", ID_A)]
        targets = [_Face("p0", ID_A), _Face("p1", ID_B)]
        costs = {("f0", 0): 0.30, ("f1", 0): 0.60}

        def match(refs, face):
            return 0, costs.get((face.name, int(refs[0].name[1:])), 0.9)

        r = sr.compute_selected_assignment(
            faces, targets, [0, 1], {0, 1}, 0, 2, 0.5,
            identity_match=match, unreliable=_unreliable,
            track_binding=lambda f: 0 if f.name == "f1" else None,
            hold_threshold=0.75)
        self.assertEqual(r.pending, [])

    def test_non_calibrated_margin_value_does_not_enable_contested_pairs(self):
        faces, targets, groups = _scenario()
        faces[C].embedding = np.asarray(ID_A, np.float64)   # a second face fits person A
        r = sr.compute_selected_assignment(
            faces, targets, groups, {0}, 0, 2, THRESHOLD,
            identity_match=_identity_match, unreliable=_unreliable,
            assignment_margin=0.0)
        self.assertEqual(r.pending, [])
        self.assertFalse(any(r.eligible_swap_matrix.values()))
        self.assertTrue(all(
            r.assignment_decisions[pair] == sr.REFUSED_MARGIN_UNCALIBRATED
            for pair, eligible in r.candidate_eligible_matrix.items()
            if eligible))


class DistancesAreLoggedForEveryCandidate(unittest.TestCase):
    def test_every_detected_face_has_a_logged_distance(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0})
        logged = {cd.face_index for cd in r.distances}
        self.assertEqual(logged, {A, B, C},
                         "assertion 8: every detected candidate logs a distance")
        # A is close to its captured angle, B and C are far -- the log carries
        # the real numbers, not just a verdict.
        by_face = {cd.face_index: cd for cd in r.distances}
        self.assertLess(by_face[A].distance, THRESHOLD)
        self.assertGreater(by_face[B].distance, THRESHOLD)
        self.assertTrue(by_face[A].eligible)
        self.assertFalse(by_face[B].eligible)

    def test_contaminated_face_is_logged_as_such(self):
        faces, td, groups = _scenario()
        faces[C]._unreliable = True
        r = _run(faces, td, groups, selected_groups={0})
        row = next(cd for cd in r.distances if cd.face_index == C)
        self.assertTrue(row.contaminated)

    def test_format_distance_log_is_a_stable_single_line(self):
        faces, td, groups = _scenario()
        r = _run(faces, td, groups, selected_groups={0})
        line = sr.format_distance_log(r, frame_idx=7)
        self.assertIn("[SelectedRoute]", line)
        self.assertIn("frame=7", line)
        self.assertIn("swapped=[0]", line)
        self.assertIn("face=0", line)
        self.assertNotIn("\n", line)          # one stable line per frame
        self.assertIn("d=0.011", line)        # the real distance, not a verdict


class CrossBoundTrackProtection(unittest.TestCase):
    def test_person_a_cannot_steal_track_bound_to_person_b(self):
        faces, td, groups = _scenario()
        # Suppose face B has an embedding that is slightly closer to Person A (e.g. noisy lighting),
        # but Face B's track is bound to Source 1 (Person B).
        # Person A must NOT steal Face B!
        track_map = {A: 0, B: 1}  # Face A bound to Source 0, Face B bound to Source 1
        r = sr.compute_selected_assignment(
            faces, td, groups, selected_target_groups={0, 1},
            selected_index=0, num_sources=2, id_threshold=THRESHOLD,
            identity_match=_identity_match, unreliable=_unreliable,
            track_binding=lambda f: track_map.get(faces.index(f)),
            assignment_margin=0.0, assignment_margin_calibrated=True,
        )
        pairs = dict((fidx, src) for src, fidx in r.pending)
        self.assertEqual(pairs.get(B), 1, "Face B must remain assigned to Source 1")
        self.assertEqual(pairs.get(A), 0, "Face A must remain assigned to Source 0")


class MatchesTheShippingBranchShape(unittest.TestCase):
    """Guards that the render path still routes through this function, so these
    unit tests keep describing the code that actually runs."""
    def test_processmgr_calls_the_pure_router(self):
        from pathlib import Path
        pm = (Path(__file__).resolve().parents[1] / "roop" / "ProcessMgr.py").read_text(encoding="utf-8")
        self.assertIn("selected_routing.compute_selected_assignment", pm)
        self.assertIn("from roop import selected_routing", pm)


if __name__ == "__main__":
    unittest.main()
