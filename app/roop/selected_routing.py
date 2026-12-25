"""The Selected-Face routing decision, as one pure, testable function.

This is the exact per-frame assignment that ``ProcessMgr.swap_faces`` runs in
``selected`` / ``selected_multi`` mode, lifted out of the 400-line method so the
one thing the "Selected Face" bug is about -- *which detected face receives
which source, and which faces are left alone* -- can be exercised with synthetic
embeddings, deterministically, with no GPU and no detector.

It is a decision only. It reads no globals and touches no model: identity is
supplied as two callables so a test can hand it cosine-on-synthetic-vectors and
production hands it the AdaFace/w600k recogniser. ``ProcessMgr`` keeps ownership
of the audit counters and the compositing; it drives both from this result, so
the numbers a render reports are unchanged.

Routing contract:

* only the captured angles of the SELECTED person(s) are considered
  (``selected_target_groups``);
* a face whose recognition crop is shared with its neighbour (``unreliable``)
  is offered to nobody -- there is no track to fall back on in this mode;
* every remaining (face, selected-person) pair within ``id_threshold`` is a
  candidate; the route globally maximizes feasible one-to-one matches, then
  minimizes their total distance. A globally ambiguous alternative abstains, and
  so does every contested pair unless a calibrated global margin is supplied;
* the source is ``selected_index`` when a single person is selected, else the
  person's rank; a face whose person has no source faceset is refused, not
  redirected to person zero.

A pair is contested when its face also fits another selected person, or its
person also fits another face. Contested pairs require an explicitly calibrated
global near-tie margin; without one they are recorded and withheld, for one
selected person or several. An uncontested pair has no alternative for a margin
to compare, so it binds on the identity gate alone. One addition to the contract is
``track_binding``. Identity is a property of a
PERSON, not of a frame, and a single frame's embedding is a noisy reading of it
-- a turned head, motion blur or a shadow moves it well past the gate on a face
the run swapped a frame earlier and swaps again a frame later. Answering that
noise with "do not paint this face" is what the user sees as the swap blinking
on and off. So a face whose TRACK the whole-clip pre-pass already bound to this
person is held through those frames, as a second tier that claims only after
every confirmed match has: the per-frame gate still decides who is who, and the
track only keeps a decision already made from being dropped by one bad frame.

The hold is not unconditional. It needs the track binding (evidence from every
frame of that track, not this one), the face must still be within
``hold_threshold`` -- a deliberately looser gate, the same relationship the
track veto has to the match threshold -- and no other selected person may fit
it better. A track whose identity really did change therefore stops being held
as soon as the face stops resembling the person at all.

REJECTED, 2026-09-22: deciding a face in CONTACT by its track binding.

When two faces touch, the neighbour is inside this face's aligned recognition
crop (roop/face_contact.py measures the fraction), so the distance stops
measuring the person: that module's table has d(own) climbing 0.05 -> 0.63
across the coverage bands on the SAME person. The refusals that follow are
large and real -- on the reported clip's densest contact window, 886 of 1485
detected faces were refused as "crop shared", 406 of them on a track the
pre-pass had bound to the selected person, and 79% of faces went un-swapped.

So a third tier was built: a face too contaminated to measure is claimed by the
person its track is bound to. It was measured three ways and rejected.

    tests/diag_contact_identity.py asks the output, per face, "is this the
    source now?", and the plate, per face, "was this the selected person?" --
    the only non-circular form of the question, since the target-side crop in
    these frames is the contaminated one.

    binding alone            21 faces painted, 14 NOT the selected person
    + distance cap 0.85,
      no gap-filled faces     8 faces painted,  2 NOT the selected person
    + claimed closest-first   8 faces painted,  2 NOT the selected person

The cause is upstream and no rule here can see past it: during the contact the
detector loses the occluded face, the neighbour's detection is associated to
the bound track on position alone, and every rule that trusts the track then
paints through that error. The distance cannot catch it either -- contamination
drags the WRONG face's reading toward the target (0.98 measured on the plate,
under 0.85 inside the pipeline on the same face). Claiming closest-first, which
is the relative comparison face_contact recommends, changed nothing, because on
the failing frames the neighbour is the only candidate there is.

Un-swapped is a bad frame; wrong-person is a worse one. The fix belongs in the
track association (and in detection recall on the occluded face), not in this
function -- and the audit now counts the population it would have to fix:
`of those, on an UNBOUND track that still looks like this person`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple


# reason strings -- identical to the audit-bucket names ProcessMgr prints, so a
# caller can map them straight onto _audit_hit without a translation table.
SWAPPED = "swapped (identity match)"
# A face the per-frame gate refused and the track binding held. Counted as a
# swap (ProcessMgr's audit sums every bucket starting with "swapped"), and named
# apart from the per-frame match so the two populations stay separable in the
# audit -- the whole point of the change is that this number is not zero.
SWAPPED_TRACK_HOLD = "swapped (track continuity)"
REFUSED_NO_SOURCE = "refused: no source faceset for that person"
REFUSED_CONTAMINATED = "refused: crop shared with the face beside it"
REFUSED_OVER_THRESHOLD = "refused: over the identity threshold"
REFUSED_CLOSER_FACE = "refused: that person matched a closer face"
REFUSED_AMBIGUOUS = "refused: global identity assignment is ambiguous"
REFUSED_GLOBAL_CONFLICT = "refused: pair lost in global one-to-one assignment"
REFUSED_MARGIN_UNCALIBRATED = "refused: assignment margin is uncalibrated"


def global_assignment_with_margin(edges, margin=0.0):
    """Return forced pairs and the row/column endpoints of ambiguous pairs.

    ``edges`` contains ``(cost, row_id, column_id)`` candidate triples. The
    solver first maximizes the number of feasible pairs, then minimizes their
    total cost; each row has explicit unmatched choices. A selected edge is
    withheld when forbidding it produces a same-cardinality assignment whose
    mean cost is within ``margin`` of the best assignment. This makes exact
    global ties abstain even when a solver's deterministic tie-break would pick
    one of them.

    The margin uses the cost units supplied by the caller. A zero margin is
    suitable for deterministic exact-tie tests; production callers need
    separate calibration evidence before using a nonzero margin.
    """
    import math
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    costs = {}
    rows = []
    cols = []
    row_seen = set()
    col_seen = set()
    for cost, row, col in edges or ():
        try:
            cost = float(cost)
            valid = math.isfinite(cost) and cost >= 0.0
            hash(row)
            hash(col)
        except (TypeError, ValueError, OverflowError):
            continue
        if not valid:
            continue
        if row not in row_seen:
            rows.append(row)
            row_seen.add(row)
        if col not in col_seen:
            cols.append(col)
            col_seen.add(col)
        key = (row, col)
        if key not in costs or cost < costs[key]:
            costs[key] = cost
    if not costs or not rows or not cols:
        return [], set(), set(), {
            'cardinality': 0, 'best_cost': 0.0, 'next_cost': None,
            'total_cost_gap': None, 'mean_cost_gap': None, 'margin': margin}

    row_index = {value: i for i, value in enumerate(rows)}
    col_index = {value: i for i, value in enumerate(cols)}
    n_rows, n_cols = len(rows), len(cols)
    max_cost = max(costs.values())
    # One additional real pair must beat every possible change in the costs of
    # the other pairs, so unmatched choices cannot hide a feasible assignment.
    unmatched_cost = (n_rows + 1) * (max_cost + 1.0)
    invalid_cost = unmatched_cost * (n_rows + 2)
    matrix = np.full((n_rows, n_cols + n_rows), invalid_cost, dtype=np.float64)
    for (row, col), cost in costs.items():
        matrix[row_index[row], col_index[col]] = cost
    matrix[:, n_cols:] = unmatched_cost

    def solve(blocked=None):
        work = matrix.copy()
        if blocked is not None:
            work[blocked] = invalid_cost
        rs, cs = linear_sum_assignment(work)
        pairs = []
        total = 0.0
        for ri, ci in zip(rs.tolist(), cs.tolist()):
            if ci < n_cols and work[ri, ci] < invalid_cost:
                pairs.append((rows[ri], cols[ci]))
                total += float(work[ri, ci])
        return pairs, total

    best_pairs, best_cost = solve()
    if not best_pairs:
        return [], set(), set(), {
            'cardinality': 0, 'best_cost': 0.0, 'next_cost': None,
            'total_cost_gap': None, 'mean_cost_gap': None, 'margin': margin}

    try:
        margin = max(0.0, float(margin))
        if not math.isfinite(margin):
            margin = 0.0
    except (TypeError, ValueError, OverflowError):
        margin = 0.0
    tolerance = 1e-10 * max(1.0, abs(best_cost))
    ambiguous_rows = set()
    ambiguous_cols = set()
    next_cost = None
    for row, col in best_pairs:
        edge = (row_index[row], col_index[col])
        alternative, alt_cost = solve(edge)
        if len(alternative) != len(best_pairs):
            continue
        gap = max(0.0, alt_cost - best_cost)
        if next_cost is None or alt_cost < next_cost:
            next_cost = alt_cost
        if gap / len(best_pairs) > margin + tolerance:
            continue
        best_set = set(best_pairs)
        alt_set = set(alternative)
        for changed_row, changed_col in best_set.symmetric_difference(alt_set):
            ambiguous_rows.add(changed_row)
            ambiguous_cols.add(changed_col)

    forced = [(row, col) for row, col in best_pairs
              if row not in ambiguous_rows and col not in ambiguous_cols]
    total_gap = None if next_cost is None else max(0.0, next_cost - best_cost)
    evidence = {
        'cardinality': len(best_pairs),
        'best_cost': float(best_cost),
        'next_cost': None if next_cost is None else float(next_cost),
        'total_cost_gap': total_gap,
        'mean_cost_gap': (None if total_gap is None
                          else total_gap / len(best_pairs)),
        'margin': margin,
    }
    return forced, ambiguous_rows, ambiguous_cols, evidence


@dataclass
class CandidateDistance:
    """One (face, selected-person) identity comparison -- the assertion-8 log."""
    face_index: int
    group: int
    rank: int
    best_reference_angle: Optional[int]
    distance: Optional[float]
    eligible: bool
    contaminated: bool


@dataclass
class SelectedAssignment:
    # (source_index, face_index), in the order they were claimed.
    pending: List[Tuple[int, int]] = field(default_factory=list)
    # (distance, group, face_index), sorted closest-first -- the eligible pairs.
    candidates: List[Tuple[float, int, int]] = field(default_factory=list)
    # the same shape for pairs admitted by track continuity alone: over the
    # per-frame gate, inside the hold gate, on a track already bound to that
    # person. They claim only after every entry in `candidates` has.
    held: List[Tuple[float, int, int]] = field(default_factory=list)
    # one row per (face, selected-person) comparison actually evaluated, plus a
    # contaminated marker row per contaminated face. This is what assertion 8
    # ("log the identity distance for every detected candidate") reads.
    distances: List[CandidateDistance] = field(default_factory=list)
    # Independent views of the live decision and its output, keyed by
    # (face_index, target_group). Candidate eligibility is pre-allocation;
    # eligible_swap_matrix is final and true only for a pair in pending.
    association_matrix: Dict[Tuple[int, int], Optional[float]] = field(default_factory=dict)
    candidate_eligible_matrix: Dict[Tuple[int, int], bool] = field(default_factory=dict)
    eligible_swap_matrix: Dict[Tuple[int, int], bool] = field(default_factory=dict)
    assignment_decisions: Dict[Tuple[int, int], str] = field(default_factory=dict)
    assignment_margin_evidence: List[Dict[str, Any]] = field(default_factory=list)
    # face_index -> reason it was or was not swapped. Every face appears once.
    reasons: Dict[int, str] = field(default_factory=dict)
    ambiguous_faces: set = field(default_factory=set)
    ambiguous_persons: set = field(default_factory=set)
    single_person: bool = False
    persons: Dict[int, List[int]] = field(default_factory=dict)

    def swapped_face_indices(self) -> List[int]:
        return [fidx for _src, fidx in self.pending]

    def source_for_face(self, face_index: int) -> Optional[int]:
        for src, fidx in self.pending:
            if fidx == face_index:
                return src
        return None


def compute_selected_assignment(
    faces: List[Any],
    target_face_datas: List[Any],
    target_face_groups: List[int],
    selected_target_groups,
    selected_index: int,
    num_sources: int,
    id_threshold: float,
    *,
    identity_match: Callable[[List[Any], Any], Tuple[Optional[int], Optional[float]]],
    unreliable: Callable[[Any], bool],
    track_binding: Optional[Callable[[Any], Optional[int]]] = None,
    hold_threshold: Optional[float] = None,
    frozen: Callable[[Any], bool] = lambda face: False,
    assignment_margin: Optional[float] = None,
    assignment_margin_calibrated: bool = False,
) -> SelectedAssignment:
    """Pure Selected-Face routing.

    ``identity_match(reference_faces, probe_face) -> (best_angle_index, distance)``
    is ``recognizer_adaface.best_identity_match`` with the frame bound; a test
    supplies a cosine over synthetic embeddings. ``unreliable(face) -> bool`` is
    ``face_contact.unreliable``; a test supplies a lambda. Neither is called with
    a frame here -- production binds the frame before passing them in -- so this
    function is trivially deterministic.

    ``track_binding(face) -> source index | None`` reports which source the
    whole-clip pre-pass bound this face's TRACK to, and ``hold_threshold`` is
    the looser gate such a face is still required to pass. Both absent (or a
    binding that answers None, which is every face on a run with no pre-pass)
    leaves the decision exactly as it was.

    ``frozen(face)`` (``identity_lock.verification_frozen``): the face is covered,
    blurred or in profile, so its distance may not break the binding.

    A contested pair is withheld unless the global alternative-cost margin is
    both supplied and explicitly calibrated. Synthetic tests can
    exercise the solver without making that claim for production data.

    """
    selected = set(selected_target_groups or ())

    # person group id -> its captured target-face (angle) indices, restricted to
    # the captured angles that actually have a datum, then to the selected
    # person(s). An empty selection yields no persons and therefore no swaps.
    persons: Dict[int, List[int]] = {}
    for i, g in enumerate(target_face_groups[:len(target_face_datas)]):
        persons.setdefault(g, []).append(i)
    persons = {g: tis for g, tis in persons.items() if g in selected}

    uniq = sorted(set(target_face_groups)) if target_face_groups else []
    rank = {g: r for r, g in enumerate(uniq)}
    single_person = len(persons) <= 1

    result = SelectedAssignment(single_person=single_person, persons=dict(persons))

    source_of = {g: (selected_index if single_person else rank[g])
                 for g in persons}
    try:
        numeric_margin = float(assignment_margin)
    except (TypeError, ValueError, OverflowError):
        numeric_margin = None
    margin_ready = (
        type(assignment_margin_calibrated) is bool
        and assignment_margin_calibrated
        and type(assignment_margin) in (int, float)
        and numeric_margin is not None
        and math.isfinite(numeric_margin)
        and numeric_margin >= 0.0
    )
    if not margin_ready:
        assignment_margin = None
    else:
        assignment_margin = numeric_margin
    hold_enabled = (track_binding is not None and hold_threshold is not None
                    and hold_threshold > id_threshold)

    candidates: List[Tuple[float, int, int]] = []
    held: List[Tuple[float, int, int]] = []
    contaminated: set = set()
    within_gate: set = set()
    for fidx, face in enumerate(faces):
        if unreliable(face):
            contaminated.add(fidx)
            for g in persons:
                result.association_matrix[(fidx, g)] = None
                result.candidate_eligible_matrix[(fidx, g)] = False
                result.eligible_swap_matrix[(fidx, g)] = False
                result.assignment_decisions[(fidx, g)] = 'contaminated'
            result.distances.append(CandidateDistance(
                face_index=fidx, group=-1, rank=-1, best_reference_angle=None,
                distance=None, eligible=False, contaminated=True))
            continue
        bound = track_binding(face) if track_binding is not None else None
        measured: List[Tuple[int, Optional[float]]] = []
        for g, tis in persons.items():
            best_angle, d = identity_match(
                [target_face_datas[ti] for ti in tis], face)
            actual_angle = tis[best_angle] if best_angle is not None else None
            # In multi-person runs, if this face is on a track bound to another person's source,
            # person g must not steal this track (anti identity-flip / anti hopping).
            cross_bound = (bound is not None and not single_person and source_of.get(g) != bound)
            if d is not None and d <= id_threshold:
                within_gate.add((fidx, g))
            eligible = (fidx, g) in within_gate and not cross_bound
            result.distances.append(CandidateDistance(
                face_index=fidx, group=g, rank=rank[g],
                best_reference_angle=actual_angle,
                distance=(None if d is None else float(d)),
                eligible=bool(eligible), contaminated=False))
            result.association_matrix[(fidx, g)] = (
                None if d is None else float(d))
            result.candidate_eligible_matrix[(fidx, g)] = bool(eligible)
            result.eligible_swap_matrix[(fidx, g)] = False
            result.assignment_decisions[(fidx, g)] = (
                'eligible' if eligible else
                'track-bound-to-other-person' if cross_bound else
                'over-threshold-or-missing-evidence')
            measured.append((g, None if d is None else float(d)))
            if eligible:
                candidates.append((float(d), g, fidx))

        if not hold_enabled:
            continue
        # Track continuity. Only for a person this face's own gate refused:
        # everything the gate accepted is already a candidate above.
        bound = track_binding(face)
        if bound is None:
            continue
        scored = [(d, g) for g, d in measured if d is not None]
        if not scored:
            continue
        nearest = min(scored)[1]        # the selected person this face fits best
        for g, d in measured:
            if d is None or d <= id_threshold:
                continue                # not refused, or nothing to compare
            if source_of.get(g) != bound:
                continue                # the pre-pass bound the track elsewhere
            if d > hold_threshold and not frozen(face):
                continue                # not this person on this frame at all
            if g != nearest and not frozen(face):
                continue                # another selected person fits better
            held.append((float(d), g, fidx))
            result.candidate_eligible_matrix[(fidx, g)] = True
            result.assignment_decisions[(fidx, g)] = 'eligible-track-hold'

    candidates.sort(key=lambda c: c[0])
    held.sort(key=lambda c: c[0])
    result.candidates = list(candidates)
    result.held = list(held)

    claimed_faces: set = set()
    claimed_persons: set = set()
    # Rivals are judged on the distances themselves. A held face is one, and so is a
    # face whose track is bound to someone else: that binding may be the mistake.
    pairs_seen = within_gate | {(fidx, g) for _d, g, fidx in held}
    face_rivals = Counter(fidx for fidx, _g in pairs_seen)
    person_rivals = Counter(g for _fidx, g in pairs_seen)

    def withheld(fidx, g):
        return (assignment_margin is None
                and (face_rivals[fidx] > 1 or person_rivals[g] > 1))

    # Tier order, not one merged solve: confirmed per-frame matches must not
    # lose a source to a face admitted only by track continuity. Each tier is
    # globally assigned, and exact/global-margin ties abstain.
    for tier, reason in ((candidates, SWAPPED), (held, SWAPPED_TRACK_HOLD)):
        for _d, g, fidx in tier:
            if fidx in result.ambiguous_faces or g in result.ambiguous_persons:
                result.assignment_decisions[(fidx, g)] = REFUSED_AMBIGUOUS
            elif fidx in claimed_faces or g in claimed_persons:
                result.assignment_decisions[(fidx, g)] = REFUSED_GLOBAL_CONFLICT
        available = [(d, g, fidx) for d, g, fidx in tier
                     if fidx not in claimed_faces
                     and fidx not in result.ambiguous_faces
                     and g not in claimed_persons
                     and g not in result.ambiguous_persons]
        pairs, ambiguous_faces, ambiguous_persons, margin_evidence = global_assignment_with_margin(
            [(d, fidx, g) for d, g, fidx in available],
            margin=assignment_margin if assignment_margin is not None else 0.0)
        margin_evidence['tier'] = reason
        margin_evidence['margin_calibrated'] = assignment_margin is not None
        margin_evidence['assignment_status'] = (
            'withheld_uncalibrated' if any(
                withheld(fidx, g) for _d, g, fidx in available) else
            'single_person' if single_person else
            'evaluated' if assignment_margin is not None else 'uncontested')
        result.assignment_margin_evidence.append(margin_evidence)
        result.ambiguous_faces.update(ambiguous_faces)
        result.ambiguous_persons.update(ambiguous_persons)
        claimed_faces.update(ambiguous_faces)
        claimed_persons.update(ambiguous_persons)
        chosen_pairs = set(pairs)
        for d, g, fidx in available:
            if fidx in ambiguous_faces or g in ambiguous_persons:
                result.assignment_decisions[(fidx, g)] = REFUSED_AMBIGUOUS
            elif withheld(fidx, g) and not (0 <= source_of[g] < num_sources):
                result.assignment_decisions[(fidx, g)] = REFUSED_NO_SOURCE
                result.reasons.setdefault(fidx, REFUSED_NO_SOURCE)
            elif withheld(fidx, g):
                result.assignment_decisions[(fidx, g)] = REFUSED_MARGIN_UNCALIBRATED
                result.reasons[fidx] = REFUSED_MARGIN_UNCALIBRATED
            elif (fidx, g) not in chosen_pairs:
                result.assignment_decisions[(fidx, g)] = REFUSED_GLOBAL_CONFLICT
        distance_by_pair = {(fidx, g): d for d, g, fidx in available}
        for fidx, g in sorted(pairs, key=lambda pair: distance_by_pair[pair]):
            if withheld(fidx, g):
                continue
            claimed_faces.add(fidx)
            claimed_persons.add(g)
            src_index = selected_index if single_person else rank[g]
            if 0 <= src_index < num_sources:
                result.pending.append((src_index, fidx))
                result.reasons[fidx] = reason
                result.eligible_swap_matrix[(fidx, g)] = True
                result.assignment_decisions[(fidx, g)] = reason
            else:
                # A selected person with no source faceset is refused here,
                # never silently redirected to person zero -- that redirect was
                # the bug.
                result.reasons[fidx] = REFUSED_NO_SOURCE
                result.assignment_decisions[(fidx, g)] = REFUSED_NO_SOURCE

    paired = {fidx for _d, _g, fidx in candidates}
    paired |= {fidx for _d, _g, fidx in held}
    for fidx in range(len(faces)):
        if fidx in result.reasons:
            continue
        if fidx in contaminated:
            result.reasons[fidx] = REFUSED_CONTAMINATED
        elif fidx in result.ambiguous_faces:
            result.reasons[fidx] = REFUSED_AMBIGUOUS
        elif fidx not in paired:
            result.reasons[fidx] = REFUSED_OVER_THRESHOLD
        else:
            result.reasons[fidx] = REFUSED_CLOSER_FACE

    return result


def format_distance_log(result: SelectedAssignment, frame_idx=None) -> str:
    """The assertion-8 line: identity distance for every detected candidate.

    One compact, stable line per frame. Emitted by ProcessMgr when
    ``ROOP_LOG_SELECTED_ROUTE`` is set (and always available to the harness),
    so a routing decision can be audited from a log without a screenshot.
    """
    head = "[SelectedRoute]"
    if frame_idx is not None:
        head += f" frame={frame_idx}"
    head += (f" persons={sorted(result.persons)}"
             f" single_person={result.single_person}"
             f" swapped={result.swapped_face_indices()}"
             f" held={[f for _d, _g, f in result.held]}")
    if result.assignment_margin_evidence:
        gaps = []
        for evidence in result.assignment_margin_evidence:
            gap = evidence.get('mean_cost_gap')
            gaps.append(f"{evidence.get('tier', 'tier')}="
                        f"{'none' if gap is None else f'{gap:.6f}'}"
                        f"(calibrated={str(bool(evidence.get('margin_calibrated'))).lower()})")
        head += " global_mean_cost_gaps=[" + ",".join(gaps) + "]"
    rows = []
    for cd in result.distances:
        if cd.contaminated:
            for g in result.persons:
                rows.append(
                    f"face={cd.face_index}->person{g}:contaminated"
                    f" candidate_eligible=false eligible_swap=false"
                    f" decision={result.assignment_decisions.get((cd.face_index, g), 'unavailable')}")
            continue
        dist = "none" if cd.distance is None else f"{cd.distance:.3f}"
        rows.append(
            f"face={cd.face_index}->person{cd.rank}(g{cd.group})"
            f" angle={cd.best_reference_angle} d={dist}"
            f" identity_eligible={str(cd.eligible).lower()}"
            f" candidate_eligible={str(result.candidate_eligible_matrix.get((cd.face_index, cd.group), False)).lower()}"
            f" eligible_swap={str(result.eligible_swap_matrix.get((cd.face_index, cd.group), False)).lower()}"
            f" decision={result.assignment_decisions.get((cd.face_index, cd.group), 'unavailable')}")
    return head + " | " + " ; ".join(rows) if rows else head + " | (no faces)"
