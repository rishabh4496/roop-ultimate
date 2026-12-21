"""Synthetic/oracle quality summaries; production claims require independently labelled media."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

_VISIBILITY = {"visible", "not_visible", "unknown"}
_ELIGIBILITY = {"eligible", "ineligible", "unknown"}


def _percentile(values: List[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


def _clustered_rate(
    rows: List[Mapping[str, Any]],
    numerator: Callable[[Mapping[str, Any]], bool],
    denominator: Callable[[Mapping[str, Any]], bool],
    *,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    totals: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        group = totals[row["cluster_id"]]
        if denominator(row):
            group[1] += 1
            group[0] += int(numerator(row))
    clusters = [(wins, count) for wins, count in totals.values() if count]
    denominator_total = sum(count for _, count in clusters)
    estimate = sum(wins for wins, _ in clusters) / denominator_total if denominator_total else None
    lower = upper = None
    if len(clusters) >= 2:
        rng = random.Random(seed)
        samples = []
        for _ in range(bootstrap_samples):
            wins_total = count_total = 0
            for _ in clusters:
                wins, count = clusters[rng.randrange(len(clusters))]
                wins_total += wins
                count_total += count
            samples.append(wins_total / count_total)
        samples.sort()
        lower, upper = _percentile(samples, 0.025), _percentile(samples, 0.975)
    return {
        "resampling_unit": "clip_subject_scene_cluster",
        "clusters_total": len(totals),
        "clusters_used": len(clusters),
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "confidence_level": 0.95,
        "resamples": bootstrap_samples,
        "seed": seed,
    }


def summarize_face_outcomes(
    annotations: Iterable[Mapping[str, Any]], *, bootstrap_samples: int = 2000, seed: int = 0
) -> Dict[str, Any]:
    """Count outcomes using annotated visible/eligible intent, with CIs resampled by independent clusters.

    ``cluster_id`` must identify a whole clip/subject/scene group, never a frame. A row is one annotated face or
    explicit negative opportunity; non-faces/background negatives use ``eligibility='ineligible'``. Unknown labels
    remain visible in coverage counts and are not silently treated as success or a false positive.
    """
    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    rows = list(annotations)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError("annotation %d must be a mapping" % index)
        if not isinstance(row.get("cluster_id"), str) or not row["cluster_id"].strip():
            raise ValueError("annotation %d needs a clip/subject/scene cluster_id" % index)
        if row.get("visibility") not in _VISIBILITY or row.get("eligibility") not in _ELIGIBILITY:
            raise ValueError("annotation %d has an unknown visibility or eligibility label" % index)
        for key in ("selected", "detected", "edited"):
            if type(row.get(key)) is not bool:
                raise ValueError("annotation %d needs boolean %s" % (index, key))

    visible = lambda r: r["visibility"] == "visible"
    eligible_target = lambda r: visible(r) and r["eligibility"] == "eligible" and r["selected"]
    intent = lambda r: visible(r) and r["selected"]
    ineligible_visible = lambda r: visible(r) and r["eligibility"] == "ineligible"
    known_non_target = lambda r: visible(r) and r["eligibility"] != "unknown" and not eligible_target(r)
    unknown_eligibility = lambda r: visible(r) and r["eligibility"] == "unknown"

    visible_count = sum(visible(row) for row in rows)
    target_denominator = sum(eligible_target(row) for row in rows)
    intent_count = sum(intent(row) for row in rows)
    detected_target_count = sum(eligible_target(row) and row["detected"] for row in rows)
    missed_count = sum(eligible_target(row) and not row["detected"] for row in rows)
    edited_target_count = sum(eligible_target(row) and row["edited"] for row in rows)
    abstention_denominator = sum(ineligible_visible(row) for row in rows)
    abstention_count = sum(ineligible_visible(row) and not row["edited"] for row in rows)
    non_target_denominator = sum(known_non_target(row) for row in rows)
    false_positive_count = sum(known_non_target(row) and row["edited"] for row in rows)
    unknown_count = sum(unknown_eligibility(row) for row in rows)
    unknown_visibility_count = sum(row["visibility"] == "unknown" for row in rows)
    unknown_opportunity_count = visible_count + unknown_visibility_count
    unknown_annotation_count = unknown_count + unknown_visibility_count
    unclassified_edits = sum(
        row["edited"] and (not visible(row) or row["eligibility"] == "unknown") for row in rows
    )

    def rate(count: int, denominator: int) -> Optional[float]:
        return count / denominator if denominator else None

    ci = {
        "swap_intent": _clustered_rate(rows, intent, visible, bootstrap_samples=bootstrap_samples, seed=seed),
        "missed_target": _clustered_rate(
            rows, lambda r: eligible_target(r) and not r["detected"], eligible_target,
            bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "eligible_target_detection_coverage": _clustered_rate(
            rows, lambda r: eligible_target(r) and r["detected"], eligible_target,
            bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "actual_target_edit": _clustered_rate(
            rows, lambda r: eligible_target(r) and r["edited"], eligible_target,
            bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "correct_abstention": _clustered_rate(
            rows, lambda r: ineligible_visible(r) and not r["edited"], ineligible_visible,
            bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "false_positive_non_target_edit": _clustered_rate(
            rows, lambda r: known_non_target(r) and r["edited"], known_non_target,
            bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "unknown_eligibility_coverage": _clustered_rate(
            rows, unknown_eligibility, visible, bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "unknown_visibility_coverage": _clustered_rate(
            rows, lambda r: r["visibility"] == "unknown", lambda r: r["visibility"] != "not_visible",
            bootstrap_samples=bootstrap_samples, seed=seed,
        ),
        "unknown_coverage": _clustered_rate(
            rows, lambda r: r["visibility"] == "unknown" or unknown_eligibility(r),
            lambda r: r["visibility"] != "not_visible", bootstrap_samples=bootstrap_samples, seed=seed,
        ),
    }
    return {
        "visible_face_opportunities": visible_count,
        "visible_eligible_selected_denominator": target_denominator,
        "swap_intent_count": intent_count,
        "missed_target_count": missed_count,
        "detected_target_count": detected_target_count,
        "actual_target_edit_count": edited_target_count,
        "quality_successful_edit_denominator": edited_target_count,
        "correct_abstention_count": abstention_count,
        "correct_abstention_denominator": abstention_denominator,
        "false_positive_non_target_edit_count": false_positive_count,
        "false_positive_non_target_edit_denominator": non_target_denominator,
        "unknown_eligibility_count": unknown_count,
        "unknown_visibility_count": unknown_visibility_count,
        "unknown_annotation_count": unknown_annotation_count,
        "unclassified_edit_count": unclassified_edits,
        "rates": {
            "swap_intent": rate(intent_count, visible_count),
            "missed_target": rate(missed_count, target_denominator),
            "eligible_target_detection_coverage": rate(detected_target_count, target_denominator),
            "actual_target_edit": rate(edited_target_count, target_denominator),
            "correct_abstention": rate(abstention_count, abstention_denominator),
            "false_positive_non_target_edit": rate(false_positive_count, non_target_denominator),
            "unknown_eligibility_coverage": rate(unknown_count, visible_count),
            "unknown_visibility_coverage": rate(unknown_visibility_count, unknown_opportunity_count),
            "unknown_coverage": rate(unknown_annotation_count, unknown_opportunity_count),
        },
        "clustered_ci": ci,
    }
