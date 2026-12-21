# P2 open items vs current code

Checked against worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` (branch feat/roop-ultimate-2027). Read-only; nothing edited, no tests run.

Receipt status: P2A PASS_WITH_LIMITS (4 checks, none UNVERIFIED). P2B PASS_WITH_LIMITS (4 checks). P2C PASS_WITH_LIMITS: identity-tests PASS, calibrated-association UNVERIFIED, real-multi-actor-clips NOT_RUN. P2D PASS_WITH_LIMITS: ownership-tests PASS, new-contract-tests PASS, hard-protection-on-final-output UNVERIFIED, adverse-fixtures-and-review UNVERIFIED.

Line numbers in P2B.md are stale: ProcessMgr canonicalize is now at `app/roop/ProcessMgr.py:6072` (not 5878) and process_mask at `:6635` (not 6400).

Classes: (a) already fixed, (b) code fix needed, (c) needs owner data/hardware/models, (d) policy decision.

| # | Stage | Open item | Class | Evidence / fix (file:function) | Covering test |
|---|---|---|---|---|---|
| 1 | P2A | Rescue lock, max_concurrent lease cap, bounded needs_review | (a) | `app/roop/rescue_budget.py:37` lock, `:56` lease cap, `:45` bound | `app/tests/test_p2a_rescue_budget.py` |
| 2 | P2A | P2A-R2-01: `_detect_faces` builds fresh `RescueBudget(per_frame=3)` with no `start_frame`/per_job/max_concurrent | (b) | `app/roop/face_util.py:2716,2729` construct budget; `:1788` `_rescue_rotated` calls `budget.request()` not `acquire_lease()`. Fix: call `start_frame(frame_index)` per frame and use `acquire_lease`/`release_lease` in `_rescue_rotated` | `app/tests/test_p2a_rescue_budget.py` |
| 3 | P2A | P2A-R2-02: `needs_review` uses `list.pop(0)`; `release_lease` clamps silently | (b) | `app/roop/rescue_budget.py:46` pop(0). Fix: `collections.deque(maxlen=max_review)` and count drops; `:91-92` count or raise on underflow. (Unlocked reads: attributes are public with no accessor, so the note is moot until accessors exist.) | `app/tests/test_p2a_rescue_budget.py` |
| 4 | P2A | P2A-R2-03: shallow-frozen `detector_config`; `len()` before type check; `_finite` rejects numpy float32 | (b) | `app/roop/observation_dto.py:104` shallow `MappingProxyType(dict(...))`; `:73,:80` `len()` first; `:14-17` `_finite`. Fix: recursive freeze like `app/roop/applied_face.py:69`; check `Sequence` type before `len`; accept `numbers.Real` | `app/tests/test_p2a_observation_dto.py` |
| 5 | P2A | P2A-R2-04: `_nonneg_int` misses OverflowError and accepts `3.0`; `_valid_box` accepts `"1234"`; double validation loop | (b) | `app/roop/detection_holdout.py:33-42` (`int(inf)` raises OverflowError, not caught; `iv != value` passes for 3.0), `:9-30` (string coordinates), `:62-64` loop. Fix: catch OverflowError, require `isinstance(value, int)`, reject str in `_valid_box` | `app/tests/test_p2a_detection_holdout.py` |
| 6 | P2A | P2A-R2-06: unclear comment in rotation test | (b) | Cosmetic. `app/tests/test_p2a_rotation_oracle.py` `test_control_rotating_only_min_max_corners_is_wrong`: reword comment | `app/tests/test_p2a_rotation_oracle.py` |
| 7 | P2A | Real-media 270/mixed-roll/clip-edge baseline, sealed holdout, latency/VRAM not run; no production ONNX weights in worktree | (c) | Needs authorized real clips with ground-truth labels, a sealed holdout set, and the production ONNX detector weights, plus GPU for latency/VRAM | n/a |
| 8 | P2A | Rescue budget defaults (per_frame=3, max_review=1000) are proposed, not calibrated | (c) | Needs the sealed holdout run from row 7 to calibrate | n/a |
| 9 | P2B | P2B-02,03,04,06,08,09,11 resolved per independent review (not re-traced line by line) | (a) | Per `docs/audits/2027-v5/evidence/checks/P2B.INDEPENDENT-REVIEW.json`; shape-mismatch and finiteness checks present at `app/roop/face_analyser.py:262-265` | `app/tests/test_p2b_visibility_alignment.py` |
| 10 | P2B | P2B-05 remainder (medium): no collinearity check; scale=1.0 fallback | (b) | `app/roop/face_analyser.py:~300-305` only checks `var_X < 1e-9`; `scale = 1.0` fallback at `:304-305`. Fix: SVD min-singular-value check like `app/roop/visibility_alignment.py:97-99`; abstain instead of scale 1.0 | `app/tests/test_p2b_visibility_alignment.py` |
| 11 | P2B | No production caller passes occlusion weights (blocks P2B visible-support claim) | (b) | `app/roop/ProcessMgr.py:6072` canonicalize runs before `process_mask` at `:6635`. Fix: sample the occluder map with `visibility_alignment.sample_probability` and pass `weights=` into canonicalize at `:6072`. Largest fix in this list | `app/tests/test_p2b_crop_consumer.py` |
| 12 | P2B | P2B-10 (low): `_lmeds_similarity` docstring says weighted median but uses `np.median`; `sample_probability` lacks h<2/w<2 and NaN guards | (b) | `app/roop/visibility_alignment.py:142-168` (`:164` unweighted median); `:45-58` (`:48` `w-1.001` goes negative for w<2). Fix: correct docstring, add guard | `app/tests/test_p2b_visibility_alignment.py` |
| 13 | P2B | P2B-07 (low): floor 0.05/n lets `[1,1,0.05,0,0]` pass `weighted_similarity` at n=5 | (d) | `app/roop/visibility_alignment.py:67` threshold. `qualify_alignment` already rejects it via `OCCLUDED_BELOW=0.50` (`:41`). Owner picks whether to tighten the floor | `app/tests/test_p2b_visibility_alignment.py` |
| 14 | P2B | P2B-01 (high): `CANONICAL_FACE_3D_5[2,1] = -0.095` (-35 deg frontal pitch bias, inverted Z) | (d) | Pinned by `tests/test_angles.py` as archived constant. Changing it is a calibration decision | `app/tests/test_angles.py` |
| 15 | P2B | Real partial-occlusion / profile footage render not executed | (c) | Needs authorized real clips with partial occlusion and profile poses | n/a |
| 16 | P2B | `engine3d` remains disabled (zero imports) | (d) | Whether to enable is a product decision | n/a |
| 17 | P2C | Calibrated association margins, FAR/FRR (UNVERIFIED) | (c) | Needs rights-authorized, subject-disjoint consented calibration corpus | n/a |
| 18 | P2C | Real multi-actor / bystander clips (NOT_RUN, L4) | (c) | Needs authorized held-out multi-actor clips | n/a |
| 19 | P2C | Default w600k recognition artifact blocked, no restricted fallback | (d) | Rights/licensing decision on the w600k weights | n/a |
| 20 | P2C | Earlier independent review FAIL not re-run under lenient bar | (c) | Needs an independent reviewer run on the final snapshot | n/a |
| 21 | P2C | No stage report file `docs/audits/2027-v5/P2C.md` (only P2C.json) | (b) | Doc gap: write the stage report from `P2C.json` | n/a |
| 22 | P2D | `OwnershipReceipt` / `classify_ownership` / `allowed_edit_mask` have no caller outside their module | (b) | Only `app/roop/ownership_receipt.py` references them. Fix: call `classify_ownership` in the compose step of `app/roop/compositor.py` (or the ProcessMgr `process_mask` path around `:6635`) | `app/tests/test_p2d_ownership_receipt.py` |
| 23 | P2D | `ContactHysteresis` (`app/roop/face_contact.py:548`) has no non-test caller | (b) | Wire into the per-frame tracker/selected routing so hysteresis applies in production | `app/tests/test_face_contact.py` |
| 24 | P2D | HARD_PROTECTION UNVERIFIED: no exact protected-pixel equality on composed output; existing black-bar test uses mean-intensity thresholds | (b) | `app/tests/test_occlusion_mask.py:178-214` uses `.mean()` thresholds. Fix: new test feeding protected pixels through `app/roop/compositor.py` and asserting exact equality | new `app/tests/test_p2d_hard_protection.py` |
| 25 | P2D | OWNERSHIP_RECEIPT UNVERIFIED: no generation-matching or observed/protected/uncertain tri-state test in production path | (b) | Covered once row 22 is wired. Add generation-match and tri-state assertions | `app/tests/test_p2d_ownership_receipt.py` |
| 26 | P2D | CONTACT_MASK_ADVERSE: real hand/object partial-face and mixed/multi-person media not qualified; independent review not run | (c) | Synthetic phantom-junction, small-face and separation fixtures already pass (`app/tests/test_face_contact.py`). Real footage and an independent review are still needed | n/a |
| 27 | P2D | SAM2/depth support, cross-resolution resample, performance measurement not built | (d) | Optional scope: keep out or schedule | n/a |
| 28 | P2D | Occlusion masking default-ON is pre-existing behaviour | (d) | No action; policy confirmation only | n/a |

## Counts

- (a) already fixed: 2 (rows 1, 9)
- (b) code fix needed: 13 (rows 2-6, 10-12, 21-25)
- (c) needs owner data/hardware/models: 7 (rows 7, 8, 15, 17, 18, 20, 26)
- (d) policy decision: 6 (rows 13, 14, 16, 19, 27, 28)

Total: 28 rows.

## Three most important code fixes

1. Row 11: pass occlusion weights into `canonicalize_face_alignment` at `app/roop/ProcessMgr.py:6072`. Without it the P2B visibility claim has no production effect.
2. Row 2: use `acquire_lease`/`release_lease` and `start_frame` in `app/roop/face_util.py` `_detect_faces` and `_rescue_rotated` (`:1788`, `:2716`, `:2729`). Without it the rescue cap is not enforced in the live path.
3. Row 22 (with row 23): wire `OwnershipReceipt` and `ContactHysteresis` into the compose path (`app/roop/compositor.py`, `ProcessMgr.py:6635`). Their tests pass only in isolation.

Note: `P2C.md` is missing, and the P2 receipts are lenient-mode PASS_WITH_LIMITS. Every PASS in the receipts is synthetic/unit-level only.
