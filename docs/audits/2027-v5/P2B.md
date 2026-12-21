# P2B — Visibility-qualified alignment and observed-versus-predicted facial geometry

**Disposition:** `PASS_WITH_LIMITS` (20261220T185551Z). Acceptance is decided by the whole-prefix validator, not by this file.

Visibility-qualified 2D alignment, non-finite/collinearity/shape abstention, SAR display-space crop fitting and forwarding across estimate_norm/align_crop/canonicalize_face_alignment, abstention fallback logging, and angle-wrapped KinematicClamp. Bound as PASS_WITH_LIMITS because no production caller supplies real occlusion weights before align (ProcessMgr.py:5878 runs before process_mask at 6400), no authorized real partial/profile footage test was executed, and CANONICAL_FACE_3D_5[2,1]=-0.095 (P2B-01) is kept unchanged as the archived angle_maths.md constant.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P2B.VISIBLE_SUPPORT | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2B.VISIBLE_SUPPORT.json |
| P2B.CROP_CONSUMER | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2B.CROP_CONSUMER.json |
| P2B.ALIGNMENT_QUALIFICATION | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2B.ALIGNMENT_QUALIFICATION.json |
| P2B.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2B.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest app/tests/test_head_pose.py app/tests/test_pose_canonicalization.py app/tests/test_pose_quality.py app/tests/test_pose_shape.py app/tests/test_stage3_single_resample_paste.py app/tests/test_nonfrontal_mask_path.py app/tests/test_face_pose_source.py app/tests/test_engine3d_projection.py -q` (cwd repo root): exit 0, 162 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P2B-alignment-tests-20261220T185551Z.log`

## Limits

- No production caller passes real occlusion weights= or predicted= yet: app/roop/ProcessMgr.py:5878 calls canonicalize_face_alignment before self.process_mask runs at line 6400.
- No authorized real partial-occlusion or profile-footage render test was executed; evidence covers unit/synthetic-pixel tests only.
- P2B-01 (high -> P4C): CANONICAL_FACE_3D_5[2,1] = -0.095 is unchanged because it is the exact archived constant from angle_maths.md:1530 and pinned by tests/test_angles.py; retains -35.0 deg frontal pitch bias vs ArcFace 5pt template in estimate_head_pose_pnp and inverted Z sign relative to OpenCV +Z away (matching _REF3D_68).
- Isolated app/roop/engine3d remains disabled (zero imports across app/roop/*.py and app/roop/processors/*.py).
- P2B-05 (medium -> P8G): Shape mismatch and src/dst finiteness checks added in weighted_umeyama_alignment; collinearity check and scale=1.0 fallback remain carried forward (not on the qualify_alignment/estimate_norm crop-fit path).
- P2B-07 (low -> P8G): Test comment fixed; scaled floor 0.05/n still lets [1,1,0.05,0,0] pass weighted_similarity at n=5 while qualify_alignment rejects it via OCCLUDED_BELOW=0.50.
- P2B-10 (low -> P8G): _lmeds_similarity docstring mentions weighted median while computing unweighted np.median(r); sample_probability lacks h<2/w<2 and NaN guards.
- CANONICAL_FACE_3D_5[2,1] = -0.095 is unchanged because it is the exact archived constant from angle_maths.md:1530 and pinned by tests/test_angles.py; retains -35.0 deg frontal pitch bias vs ArcFace 5pt template in estimate_head_pose_pnp and inverted Z sign relative to OpenCV +Z away (matching _REF3D_68).
- Shape mismatch and src/dst finiteness checks added in weighted_umeyama_alignment; collinearity check and scale=1.0 fallback remain carried forward (not on the qualify_alignment/estimate_norm crop-fit path).
- Test comment fixed; scaled floor 0.05/n still lets [1,1,0.05,0,0] pass weighted_similarity at n=5 while qualify_alignment rejects it via OCCLUDED_BELOW=0.50.
- _lmeds_similarity docstring mentions weighted median while computing unweighted np.median(r); sample_probability lacks h<2/w<2 and NaN guards.
