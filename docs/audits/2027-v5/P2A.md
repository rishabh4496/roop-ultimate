# P2A — Observation protocol, forensic detector baseline, and safe rotation / scale rescue

**Disposition:** `PASS_WITH_LIMITS` (20261220T185534Z). Acceptance is decided by the whole-prefix validator, not by this file.

Observation DTO, bounded thread-safe rescue budget, holdout scoring helpers, exact rotation/SAR coordinate math, and passing detection/rotation/oracle suites. Bound as PASS_WITH_LIMITS because no authorized real-media 270-degree/mixed-roll/clip-edge baseline, sealed holdout run, or live latency/VRAM measurements were executed; independent review found 0 HIGH/MEDIUM defects and 6 LOW hardening/wiring notes.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P2A.OBSERVATION_BASELINE | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2A.OBSERVATION_BASELINE.json |
| P2A.ROTATION_COORDINATES | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2A.ROTATION_COORDINATES.json |
| P2A.RESCUE_HOLDOUT | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2A.RESCUE_HOLDOUT.json |
| P2A.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P2A.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest app/tests/test_detection_interaction_improvements.py app/tests/test_detector_fixed_size.py app/tests/test_detector_failure_visibility.py app/tests/test_detector_resolution_options.py app/tests/test_stage8_border_and_roll_geometry.py app/tests/test_stage8_roi_derotation.py app/tests/test_nms.py -q` (cwd repo root): exit 0, 86 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P2A-detection-tests-20261220T185534Z.log`

## Limits

- NO authorized real-media 270-degree, mixed-roll, or clip-edge baseline or sealed holdout run was executed; evidence covers unit/mock/oracle tests only.
- Real-media latency and VRAM numbers per active provider are NOT measured; worktree app/models lacks production ONNX weights.
- P2A rescue budget defaults (per_frame=3, max_review=1000, per_job=None, max_concurrent=None) are proposed values, not holdout-calibrated.
- P2A-R2-01 (low -> P4C): _detect_faces constructs a fresh local RescueBudget(per_frame=3) without calling start_frame(frame_index), setting per_job, or setting max_concurrent; _rescue_rotated calls request() sequentially rather than acquire_lease()/release_lease().
- P2A-R2-02 (low -> P8G): needs_review uses list.pop(0) (O(n) for large max_review); direct attribute reads are unlocked; release_lease() clamps silently at 0.
- P2A-R2-03 (low -> P8G): detector_config is shallow-frozen via MappingProxyType(dict(...)); bbox/unclipped_bbox call len() before checking sequence type; _finite rejects numpy float32 scalars.
- P2A-R2-04 (low -> P8G): _nonneg_int misses OverflowError and accepts exact float integers; _valid_box accepts 4-char numeric strings; match_one_to_one iterates candidates/truths twice.
- P2A-R2-06 (low -> P8G): Comment wording in test_control_rotating_only_min_max_corners_is_wrong can be clearer; assertion (0, 2) != (0, 1) is mathematically valid.
- _detect_faces constructs a fresh local RescueBudget(per_frame=3) without calling start_frame(frame_index), setting per_job, or setting max_concurrent; _rescue_rotated calls request() sequentially rather than acquire_lease()/release_lease().
- needs_review uses list.pop(0) (O(n) for large max_review); direct attribute reads are unlocked; release_lease() clamps silently at 0.
- detector_config is shallow-frozen via MappingProxyType(dict(...)); bbox/unclipped_bbox call len() before checking sequence type; _finite rejects numpy float32 scalars.
- _nonneg_int misses OverflowError and accepts exact float integers; _valid_box accepts 4-char numeric strings; match_one_to_one iterates candidates/truths twice.
- Comment wording in test_control_rotating_only_min_max_corners_is_wrong can be clearer; assertion (0, 2) != (0, 1) is mathematically valid.
