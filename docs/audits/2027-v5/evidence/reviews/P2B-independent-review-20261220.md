# P2B independent review

- Reviewer: P2ABReviewer_20261220
- Writer: claude-p2b-writer
- Decision: **FAIL**

## Commands (worktree root, app venv via run_pytest.py)

1. Required `P2B.alignment-tests` (8 files): **162 passed, 265 subtests passed, exit 0.**
2. Read-only probe (scratchpad p2b_probe.py, loads visibility_alignment.py by file path): five collinear points returned a matrix; a two-point fit returned a matrix; a reversed collinear target returned scale c = -2.

## Per-check table

| Check ID | Verdict | Evidence |
|---|---|---|
| P2B.VISIBLE_SUPPORT | **FAIL** | Artifact `P2B.VISIBLE_SUPPORT.json` absent. Rebuilt keypoints get weight 0.6 with no predicted/imputed flag (visibility_alignment.py:200-205). No provenance test. |
| P2B.CROP_CONSUMER | **FAIL** | Artifact `P2B.CROP_CONSUMER.json` absent. Production crop is unweighted estimate_norm via align_crop (face_util.py:3264-3320). visibility_alignment is not imported by production code. No test of crop assembly against rendered landmarks. |
| P2B.ALIGNMENT_QUALIFICATION | **FAIL** | No AlignmentQualification type or record. weighted_similarity has no rank, collinearity or sparse-support gate (visibility_alignment.py:66-93) and no positive-scale gate (:91-93). Artifact absent. |
| P2B.INDEPENDENT-REVIEW | **FAIL** (this record; must-fix open) | This review. |

## Resolved items (checked, hold)

- Weighted Umeyama core is correct for its objective, with reflection excluded (visibility_alignment.py:66-93), and has exact round-trip and corrupted-landmark tests (test_visibility_alignment.py:64-89).
- Weight clamp, off-map sampling and IRLS with a declared pixel residual unit (visibility_alignment.py:45-63, :114-164).

## Must-fix (blocked)

1. Wire visibility_alignment into production with a mapped callsite list (face_analyser.py, face_util.align_crop, procmgr_tracking.py) or record that it stays unwired and is not a P2B deliverable.
2. Add a collinearity and rank gate, a minimum-support gate, and a positive-scale check to weighted_similarity, with abstention returned to the caller (visibility_alignment.py:66-93). Add tests for collinear, two-point and negative-scale inputs.
3. Return provenance (predicted=true) for rebuilt keypoints from reconstruct_keypoints (visibility_alignment.py:200-205) and test that rebuilt points never add to measured coverage.
4. Create the three P2B evidence artifacts and an AlignmentQualification record.
5. Add a crop-assembly test that checks rendered landmarks, not only solver output.

## UNVERIFIED (not reviewed in this pass)

6D pose orthogonalization (engine3d/kinematics.py:299-409), quaternion geodesic angle, dt and time-base resets, and the real authorized partial-profile clip evidence required at the stage exit.
