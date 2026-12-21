# ORIENTATION RESTORE - RESUME HERE (Claude Code paused 2026-12-20 12:44 UTC)

Work paused so the owner can continue in Codex. This file says exactly where the restoration of the remaining orientation code from `angle_maths.md` stopped. Everything below is a claim to VERIFY against the live files before you rely on it.

- Worktree (feature code ONLY here): `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; branch `feat/roop-ultimate-2027`; HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (nothing committed). Changed/untracked paths at pause: 412.
- Archive of the removed code: `<worktree>\angle_maths.md` (26,474 lines, verbatim removed code, UTF-8). It is CODE, not prose.
- Playbook (authoritative): `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md`, 6007 lines, SHA-256 `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`. Lines 1-2497 are V5 (authoritative); line 2498 onward is the V4 historical archive (non-executable, not authoritative).
- Live validator at pause: exit 0, valid=true, errors=[], next_stage=P1C. Accepted prefix P0A-P1B (6 of 42). Log `logs/ledger-validation-at-orientation-pause-20261220.log` SHA-256 `d266d1d7f1c2f847306aad4448a2fa93f3895a07ca5d1484e22dfbf65dd060fa`. Ledger SHA-256 `2af8c932cf1a533d5f47ada25ced088d963524d5305637b1ec456937386d3843`; manifest SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`; P1B receipt SHA-256 `aed317fa5c7409122c499352431c48a4852ca0f3dbc73409a73468653d97cf5c`.
- P2A is NOT registered or accepted. P2A depends on P1G, which depends on the unaccepted P1C chain (P1C needs clean installs on real hosts). Do not claim any stage past P1B accepted unless the live validator says so.

## DONE in this stretch (all uncommitted; app paths relative to the worktree)

1. `app/roop/face_util.py` (CRLF file; edit with CRLF preserved), inserted before `def _detect_faces(`:
   - constants `FACE_ROLL_LOWER=54.5`, `FACE_ROLL_UPPER=135.0`, `PRESCAN_TURNS`, `LM68_DISAGREE_DEG=45.0`, env-driven `LM68_ARM_DEG` (20), `LM68_PROBE` (12), `LM68_HOLD` (90), `UPRIGHT_REMEASURE` (on unless ROOP_UPRIGHT_REMEASURE=0). Defaults are the ones documented in `docs/ENV_FLAGS.md` (lines ~744-764).
   - latch state + `reset_lm68_state()`, `_lm68_arm`, `_lm68_should_measure`, `ensure_landmark_3d_68` (RECONSTRUCTED - the archive only calls it; it is a no-op unless `roop.globals.lm68_lazy`).
   - `offaxis_deg`, `_axis_from_68`, `_axis_from_kps`, `_tilt_from_axis`, `face_down_axis` (68-point source read first), `face_roll_tilt`, `_action_for_down_axis`, `face_rotation_action`, `rotation_improves_upright` (uses `solve_pose_5pt`; handles None), `_upright_remeasure` (deviation from the archive: a candidate whose un-rotation raises ValueError is dropped).
   - `_enrich_detected_faces`: lm68 measure + probe-arm block and the `_upright_remeasure` call inserted BEFORE `face_contact.stamp_contamination`.
   - `detect_faces_for_prescan`: now honours `turn` (raises ValueError on an unknown turn) and embeds a rolled face on a frame turned to stand it up.
   - Earlier this session (P2A): `_unrotate_face_coords`, `_Geometry`, `_rotated_pass`, `_rescue_rotated`, the rotated-rescue wiring in `_detect_faces`, `kps_pose_ratios`, `solve_pose_5pt`.
2. `app/roop/ProcessMgr.py` `initialize`: `autorotate = bool(roop.globals.autorotate_faces)`; the landmark_3d_68 module is requested when pose features OR autorotate want it; `lm68_lazy = (not pose_features_need_68 and autorotate)`; calls `face_util.reset_lm68_state()`. `app/api.py` (live-swap analyser module list) got the same lazy logic. BEHAVIOUR CHANGE: autorotate_faces defaults True, so the analyser pool now loads the 68-point model lazily by default. UNVERIFIED on real media.
3. `app/roop/sparse_range_scan.py` `FaceAnalyserProbe.positive`: upright pass, then (when `rescue`) one pass per `face_util.PRESCAN_TURNS` until one is positive.
4. `app/roop/nonfrontal.py`: NEW file, restored verbatim from `angle_maths.md` lines 5275-5593 (`nonfrontal_score`, `NonFrontalRouter`).
5. `app/tests/test_p2a_rotation_contract.py`: new contract tests; `solve_pose_5pt` is checked against the repo's own `tests/facegeom.py`.

### CORRECTION (do not repeat my earlier mistake)
An earlier WORK_LOG entry says I flipped the roll sign of `solve_pose_5pt` to "+roll = clockwise". That was WRONG and has been REVERTED. The repo pins the archive convention in `tests/facegeom.py` + `tests/test_alignment.py::TestPoseSolve`: `roll = atan2(r1y, r2y)`, and **+roll = right eye ABOVE the left eye (counter-clockwise on screen)**. `face_analyser.face_roll_degrees` has the opposite sign (+ = right eye lower). Never "fix" one to match the other.

## START HERE - what is still missing (the 14 failing tests are the exact worklist)

Last run (cwd = worktree, via the guarded runner, see CODEX_PROMPT.md): files `app/tests/test_detect_cost.py app/tests/test_alignment.py app/tests/test_7_boost_fixes.py app/tests/test_face_sanity.py app/tests/test_sparse_range_scan.py app/tests/test_recognition_crop_keypoints.py app/tests/test_p2a_rotation_contract.py app/tests/test_rotated_pass.py app/tests/test_small_card_prepass.py` -> exit 1, **14 failed, 238 passed**. Log `logs/P2A-orientation-supplemental-20261220.log`, SHA-256 `c286782f099f0a8be83ce01722dda8324cafcc1e6d1bf8b0dec30de77c680f08`. The P2A manifest command (from the worktree root) -> exit 0, 85 passed, 11 subtests; log `logs/P2A-detection-tests-after-orientation-20261220.log`, SHA-256 `ccb6fd4a7d4e6e9d14bc9cfb9bbc6bb0a92873e58e62dc4fec1495a6f4de71f7`.

Failing ids and what each needs:
- `test_detect_cost.py::OutcomeGuardIsPreFiltered` x5 (test_gate_exists_and_is_consulted, test_rolled_faces_are_always_checked, test_the_guard_is_profiled, test_the_guard_takes_the_gpu_guard, test_unreadable_pose_falls_back_to_checking): need `ProcessMgr._verify_worth_it` and the call site `if _vs is not None and self._verify_worth_it(` followed by `with _prof('verify'), _gpu_guard(pooled=analysis_pooled(), owner='analysis'):`.
- `test_alignment.py::TestRotationStandsTheFaceUp` x5 and `TestRotatedFaceHandling::test_every_rescue_angle_round_trips_through_the_real_helpers`: need the static `ProcessMgr.apply_rotation`.
- `test_alignment.py::TestRotationActionIsSharedNotDuplicated` x3: need `ProcessMgr.rotation_action` (delegating to `face_rotation_action`), `core.get_face_crop_from_frame` using `face_rotation_action` and `rotation_improves_upright`, the source of `ProcessMgr.process_face` containing `rotation_improves_upright`, and `ui/tabs/faceswap_tab.py` containing `rotation_improves_upright`.

Archive locations (line numbers in `angle_maths.md`; re-grep them, they are claims):
- `rotation_action` method tail: 11482-11489 (its `def` line is just above; read from about 11440). Then `_verify_before` 11493, `_track_identity_distance` 11524, `_verify_worth_it` 11549, `_verify_after` 11606, `_resolved_roll` 11633, `apply_rotation` 11646, `auto_unrotate_frame` 11658, `_unrotate_points` 11668, `_unrotated_bbox` 11686, `_ROTATED_MATCH_MIN_IOU` 11697, `_match_rotated_face` 11699, `_unrotate_face_to_parent` 11741.
- process_face autorotate cut + verify call site: 12030-12160 (verify call site 12091-12121; the outcome gate that commits a rotation is near 12139: `rotation_improves_upright(target_face, rotface)`). The start of the autorotate cut block is above 12126: read upward from 12139 until the block begins. `_head_angles` is at 12297 and calls `solve_pose_jaw_5pt`, which is NOT restored (archive face_util section, lines 251-920): either restore it or use the archive's own fallback `return tgt_yaw_deg, tgt_pitch_deg`.
- core crop: 10829-10883. faceswap_tab `_rotation_action` + autorotation: 10883-10980.
- HEAD already has in `app/roop/procmgr_runtime.py`: `VERIFY_SWAP`, `VERIFY_MIN_OFFAXIS`, `VERIFY_AWAY_YAW`, `VERIFY_AWAY_MOVED_TOL`, `VERIFY_AWAY_SHAPE_TOL`, `AUDIT_SWAP_MOVED`, `_prof`, `_gpu_guard`, `_audit_hit`; and `face_util.swap_moved_the_face(..., rotation_action=, shape_tol=)`. Check the HEAD `ProcessMgr.py` imports before adding any (`rotate_clockwise`, `rotate_anticlockwise`, `rotate_image_180`, `face_rotation_action`, `rotation_improves_upright`, `orientation`, `swap_moved_the_face`, `_swap_verify_tol_for`; the last one was not found in HEAD).
- HEAD `process_face` (ProcessMgr.py, about line 4244) currently has NO rotation_action / `_vs` variables. Integrating the archived block means reconciling it with HEAD's V5 canonicalize/alignment code, not pasting it. Do not invent code paths the archive does not contain (playbook P2A: "Do not invent code paths").

Out of scope for orientation but seen: `app/tests/test_face_pose_source.py` fails at collection (`roop.face_3d_recon` absent; archive lines 2616-2977); 6 `test_identity_lab.py` pose-binning tests also fail at a clean HEAD.

## After any code edit (ledger discipline)
1. The accepted P1B receipt pins `app/roop/face_util.py`. After ANY edit to it, run (cwd = worktree): `py -3.15 G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\register_p1b.py <worktree> docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-20261220T1057Z.json docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-20261220T1057Z.md`
2. Other edited deferred-owned files: `tools\refresh_deferred.py <worktree> <paths...>`. New rows for tracked files: `tools\add_deferred.py <worktree> <stage> <role> <reason> <paths...>`; for NEW untracked files: `tools\add_deferred_untracked.py` (same arguments). Use ABSOLUTE worktree paths. Never leave temp files inside the worktree (the validator flags untracked files).
3. Re-run the validator; it must stay exit 0 / valid. Save logs outside the worktree (UTF-8 no BOM, header COMMAND / CWD / EXIT=).
4. Update the handoff files and APPEND to WORK_LOG.md (see UPDATE_PROTOCOL.md).

NOT checked / UNVERIFIED: any GPU render or real media, latency/VRAM, the default-on lazy 68-point model on real clips, `ensure_landmark_3d_68` against a real analyser pool, the full test suite, P1C clean installs, the FFmpeg binaries.
