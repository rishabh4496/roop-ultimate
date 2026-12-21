
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.p0c_quality_metrics import summarize_face_outcomes


class FaceOutcomeSummaryTests(unittest.TestCase):
    def test_counts_use_visible_annotated_target_denominators(self):
        rows = [
            {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": True, "edited": True},
            {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": False, "edited": False},
            {"cluster_id": "clip-b/subject-2/scene-3", "visibility": "visible", "eligibility": "ineligible",
             "selected": False, "detected": False, "edited": False},
            {"cluster_id": "clip-b/subject-2/scene-3", "visibility": "visible", "eligibility": "ineligible",
             "selected": True, "detected": True, "edited": True},
            {"cluster_id": "clip-c/subject-1/scene-4", "visibility": "visible", "eligibility": "eligible",
             "selected": False, "detected": False, "edited": False},
            {"cluster_id": "clip-c/subject-1/scene-4", "visibility": "visible", "eligibility": "unknown",
             "selected": False, "detected": True, "edited": True},
            {"cluster_id": "clip-d/subject-2/scene-5", "visibility": "unknown", "eligibility": "eligible",
             "selected": True, "detected": False, "edited": True},
            {"cluster_id": "clip-c/subject-1/scene-4", "visibility": "not_visible", "eligibility": "eligible",
             "selected": True, "detected": False, "edited": False},
        ]

        result = summarize_face_outcomes(rows, bootstrap_samples=100, seed=17)

        self.assertEqual(result["visible_face_opportunities"], 6)
        self.assertEqual(result["visible_eligible_selected_denominator"], 2)
        self.assertEqual(result["swap_intent_count"], 3)
        self.assertEqual(result["missed_target_count"], 1)
        self.assertEqual(result["detected_target_count"], 1)
        self.assertEqual(result["actual_target_edit_count"], 1)
        self.assertEqual(result["quality_successful_edit_denominator"], 1)
        self.assertEqual(result["correct_abstention_count"], 1)
        self.assertEqual(result["correct_abstention_denominator"], 2)
        self.assertEqual(result["false_positive_non_target_edit_count"], 1)
        self.assertEqual(result["false_positive_non_target_edit_denominator"], 3)
        self.assertEqual(result["unknown_eligibility_count"], 1)
        self.assertEqual(result["unknown_visibility_count"], 1)
        self.assertEqual(result["unknown_annotation_count"], 2)
        self.assertEqual(result["unclassified_edit_count"], 2)
        self.assertEqual(result["rates"]["missed_target"], 0.5)
        self.assertEqual(result["rates"]["eligible_target_detection_coverage"], 0.5)
        self.assertEqual(result["rates"]["actual_target_edit"], 0.5)
        self.assertEqual(result["rates"]["correct_abstention"], 0.5)
        self.assertAlmostEqual(result["rates"]["false_positive_non_target_edit"], 1 / 3)
        self.assertAlmostEqual(result["rates"]["unknown_eligibility_coverage"], 1 / 6)
        self.assertAlmostEqual(result["rates"]["unknown_visibility_coverage"], 1 / 7)
        self.assertAlmostEqual(result["rates"]["unknown_coverage"], 2 / 7)

    def test_zero_denominators_are_unmeasured_not_perfect(self):
        result = summarize_face_outcomes([
            {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "ineligible",
             "selected": False, "detected": False, "edited": False},
        ], bootstrap_samples=10)

        self.assertIsNone(result["rates"]["missed_target"])
        self.assertIsNone(result["rates"]["actual_target_edit"])
        self.assertIsNone(result["clustered_ci"]["missed_target"]["estimate"])

    def test_confidence_intervals_resample_independent_clusters(self):
        rows = [
            {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": True, "edited": True},
            {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": True, "edited": False},
            {"cluster_id": "clip-b/subject-2/scene-2", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": False, "edited": False},
            {"cluster_id": "clip-c/subject-3/scene-3", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": True, "edited": True},
        ]

        first = summarize_face_outcomes(rows, bootstrap_samples=200, seed=5)
        second = summarize_face_outcomes(rows, bootstrap_samples=200, seed=5)

        self.assertEqual(first["clustered_ci"], second["clustered_ci"])
        ci = first["clustered_ci"]["actual_target_edit"]
        self.assertEqual(ci["clusters_used"], 3)
        self.assertEqual(ci["resampling_unit"], "clip_subject_scene_cluster")
    def test_clustered_ci_matches_the_pooled_rate_under_uneven_cluster_sizes(self):
        rows = [
            {"cluster_id": "clip-many/subject-a/scene-a", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": True, "edited": False}
            for _ in range(100)
        ]
        rows.append({
            "cluster_id": "clip-one/subject-b/scene-b", "visibility": "visible", "eligibility": "eligible",
            "selected": True, "detected": False, "edited": False,
        })

        result = summarize_face_outcomes(rows, bootstrap_samples=2000, seed=5)
        rate = result["rates"]["missed_target"]
        ci = result["clustered_ci"]["missed_target"]

        self.assertAlmostEqual(rate, 1 / 101)
        self.assertAlmostEqual(ci["estimate"], rate)
        self.assertLessEqual(ci["lower"], rate)
        self.assertGreaterEqual(ci["upper"], rate)

        self.assertLessEqual(ci["lower"], ci["estimate"])
        self.assertGreaterEqual(ci["upper"], ci["estimate"])

    def test_single_cluster_does_not_claim_a_confidence_interval(self):
        result = summarize_face_outcomes([
            {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "eligible",
             "selected": True, "detected": True, "edited": True},
        ], bootstrap_samples=20)

        ci = result["clustered_ci"]["actual_target_edit"]
        self.assertEqual(ci["clusters_used"], 1)
        self.assertIsNone(ci["lower"])
        self.assertIsNone(ci["upper"])

    def test_invalid_annotations_fail_instead_of_becoming_a_pass(self):
        base = {"cluster_id": "clip-a/subject-1/scene-1", "visibility": "visible", "eligibility": "eligible",
                "selected": True, "detected": True, "edited": True}
        for field, value in (("selected", 1), ("visibility", "maybe"), ("eligibility", None)):
            row = dict(base, **{field: value})
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    summarize_face_outcomes([row], bootstrap_samples=10)


if __name__ == "__main__":
    unittest.main()
