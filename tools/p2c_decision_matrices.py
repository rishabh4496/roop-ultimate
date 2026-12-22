"""Write the two P2C decision matrices from synthetic faces: association, and actual eligible swaps.

    python tools/p2c_decision_matrices.py <output folder>

Synthetic distances only: this shows what the selected-face router decides, not how real people score.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from roop.selected_routing import compute_selected_assignment  # noqa: E402

GATE, HOLD = 0.50, 0.75
# name: (selected people, sources, distances[face][person], options)
CASES = {
    "none_selected": ([], 2, [[0.1, 0.9]], {}),
    "one_actor": ([0], 1, [[0.1, 0.9]], {}),
    "one_actor_and_bystander": ([0], 1, [[0.1, 0.9], [0.9, 0.9]], {}),
    "one_actor_lookalike_bystander": ([0], 1, [[0.20, 0.9], [0.21, 0.9]], {}),
    "two_actors_and_bystander": ([0, 1], 2, [[0.1, 0.9], [0.9, 0.2], [0.9, 0.9]], {}),
    "two_actors_one_contested_by_bystander": ([0, 1], 2, [[0.1, 0.9], [0.9, 0.2], [0.9, 0.45]], {}),
    "two_actors_exact_tie": ([0, 1], 2, [[0.2, 0.2], [0.2, 0.2]], {}),
    "three_actors": ([0, 1, 2], 3, [[0.1, 0.9, 0.9], [0.9, 0.2, 0.9], [0.9, 0.9, 0.3]], {}),
    "second_actor_has_no_source": ([0, 1], 1, [[0.1, 0.9], [0.9, 0.2]], {}),
    "actor_drifts_on_a_bound_track": ([0, 1], 2, [[0.6, 0.9], [0.9, 0.2]], {"bound": {0: 0}}),
    "track_bound_to_the_other_actor": ([0, 1], 2, [[0.1, 0.9]], {"bound": {0: 1}}),
    "crop_shared_with_neighbour": ([0], 1, [[0.1, 0.9]], {"shared": {0}}),
}


def decide(selected, sources, distances, options):
    bound, shared = options.get("bound", {}), options.get("shared", ())
    people = len(distances[0])
    return compute_selected_assignment(
        list(range(len(distances))), list(range(people)), list(range(people)), set(selected), 0, sources, GATE,
        identity_match=lambda refs, face: (0, distances[face][refs[0]]),
        unreliable=lambda face: face in shared,
        track_binding=bound.get, hold_threshold=HOLD)


def matrices():
    association, eligible = {}, {}
    for name, case in CASES.items():
        result = decide(*case)
        association[name] = [
            {"face": f, "person": p, "distance": d, "candidate": result.candidate_eligible_matrix[f, p]}
            for (f, p), d in sorted(result.association_matrix.items())]
        eligible[name] = [
            {"face": f, "source": result.source_for_face(f), "swap": result.source_for_face(f) is not None,
             "reason": result.reasons[f]} for f in range(len(case[2]))]
    return association, eligible


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, data in zip(("association", "eligible-swap"), matrices()):
        path = out / f"P2C.{name}-matrix.synthetic.20261222.json"
        path.write_text(json.dumps({"evidence": "synthetic distances, no real faces", "identity_gate": GATE,
                                    "hold_gate": HOLD, "margin_calibrated": False, "cases": data}, indent=1) + "\n",
                        encoding="utf-8")
        print(path)
