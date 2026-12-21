import json
from pathlib import Path

CORPUS = Path(__file__).parents[1] / "docs/audits/2027-v5/evidence/P0C-synthetic-corpus.json"


def test_calibration_and_holdout_are_disjoint_by_whole_group():
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    groups = corpus["groups"]
    calibration = [g for g in groups if g["split"] == "calibration"]
    held_out = [g for g in groups if g["split"] == "held_out"]

    assert calibration and held_out
    for key in ("group_id", "clip_id", "subject_id", "scene_id"):
        assert {g[key] for g in calibration}.isdisjoint({g[key] for g in held_out})
    assert all("frame" not in g for g in groups)
    assert "whole clip/subject/scene" in corpus["split_unit"]


def test_bootstrap_estimand_matches_opportunity_weighted_rates():
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    policy = corpus["pre_registered_policy"]["confidence_intervals"].lower()

    assert "opportunity-weighted pooled rate" in policy
    assert "whole clip/subject/scene clusters" in policy
    assert "not equally weighted rate contributions" in policy
    assert corpus["policy_revision"]["changed_before_evaluation"] is True


def test_synthetic_corpus_covers_required_positive_and_negative_strata():
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    strata = {item for group in corpus["groups"] for item in group["strata"]}

    assert {
        "frontal", "roll-0-20", "roll-20-45", "roll-45-75", "roll-75-plus",
        "yaw-visible-0-20", "yaw-visible-45-75", "yaw-profile", "pitch-down", "pitch-up",
        "partially-visible", "small-face", "blur", "low-light", "object-overlap",
        "multiple-subjects", "shot-cut", "variable-frame-rate", "lip-movement",
        "target-absent", "non-face-negative", "bystander-negative", "positive-control",
        "positive-control-known-edit", "null-control", "null-control-same-config-repeat", "failure-control",
        "failure-disabled-branch", "failure-wrong-target", "failure-no-swap", "failure-stale-event",
        "failure-wrong-model", "failure-oom", "failure-corrupt-output",
    } <= strata
    assert corpus["media_assets"] == []
    assert corpus["real_media_authorized"] is False
    policy = corpus["pre_registered_policy"]
    assert "UNVERIFIED" in policy["real_media_margin"]
    assert policy["reference_model_hashes"]["status"] == "UNVERIFIED"
    assert set(policy["matched_render_axes"]) == {
        "configuration_sha256", "provider", "precision", "stabilizer_chunk", "codec", "source_sha256",
    }
    assert set(policy["failure_controls"]) == {
        "disabled-branch", "wrong-target", "no-swap", "stale-event", "wrong-model", "oom", "corrupt-output",
    }
    unknown_coverage = policy["unknown_coverage"].lower()
    assert "unknown visibility" in unknown_coverage
    assert "unknown eligibility" in unknown_coverage
    assert "not-visible" in unknown_coverage
    targets = policy["pre_registered_synthetic_targets"]
    assert targets["known_answer_positive_exact_match_rate"] == 1.0
    assert targets["absent_target_edit_rate_max"] == 0.0
    assert targets["failure_control_false_success_rate_max"] == 0.0
    assert targets["protected_pixel_pre_lossy_mismatch_rate_max"] == 0.0
    assert targets["hard_invariant_noninferiority_margin"] == 0.0
