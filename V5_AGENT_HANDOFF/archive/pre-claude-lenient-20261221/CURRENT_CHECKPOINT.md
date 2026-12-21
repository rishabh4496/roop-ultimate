# Current checkpoint — 2026-12-20T22:10:41Z (PAUSED FOR CLAUDE CODE; 13/42 accepted; P2C open)

This is the live handoff checkpoint. Read root `AGENTS.md` and both full playbook copies. Root original SHA-256: `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`. Owner-amended `V5_AGENT_HANDOFF/roop_ultimate_2027_master_upgrade_playbook_v5.md` SHA-256: `205bf42b842aff7183c217cdd64e8510877b05d297539e65d14b48e9d9f08614`. P2C anchors are lines 408–420 in the root original and 417–429 in the amended handoff copy. Existing stage ledger/manifest remain pinned to the root original until a reviewed hash-chain amendment is made.

## Verified project position at pause

- **Formal progress:** 13/42 receipts accepted: P0A–P0D, P1A–P1G, P2A, P2B. P0 and P1 are complete (2/9 pillars); P2 is 2/4. P2C is next; P3–P8 have no accepted stages.
- **Gate policy:** the handoff copy now says to scope non-critical evidence gaps to safely disabled/unqualified capabilities and continue independent work. Critical rights, consent, privacy/security, identity authorization, protected-pixel, data-integrity, and enabled-default-path correctness gates remain hard. The executable validator/manifest are unchanged and may still reject this policy; `VALIDATION_GATE.md` records the exact next step. Do not call a stage accepted from prose alone.
- **Validator:** last run 2026-12-20T21:39Z: exit 0, `valid=true`, 0 errors, 203 warnings, next P2C. Stale after later edits/evidence. It is not a P2C pass.
- **Worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`, HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`, 672 changed/untracked paths (`git status --porcelain=v1 -uall`). Preserve all; no commits/pushes. Parent checkout is not the app-code workspace.
- **P2C evidence:** baseline exact 11-file suite 199 passed/5 skipped; expanded baseline 489/5; both predate recent fixes. Selected-route near-tie regression file passed 24 tests after the fix. Independent review is FAIL on its pre-fix snapshot. Interrupted durable-association/prepass/tracker work and other P2C edits require live diff review, exact suite rerun, regenerated matrices, and independent delta review. Do not assume partial edits/tests passed.
- **P2D/P3B:** exact suites passed earlier: P2D 146/8, P3B 188 with one warning. P2D `CONTACT_MASK_ADVERSE=PASS_WITH_LIMITS`, `HARD_PROTECTION=UNVERIFIED`, `OWNERSHIP_RECEIPT=UNVERIFIED`. P3B protected-pixel, edge-reference, and partial/frontal noninferiority checks remain `UNVERIFIED`. Neither stage has a receipt.
- **Rights/calibration:** no rights-authorized subject-disjoint calibration corpus is available; the default w600k artifact remains blocked/incompatible. Do not invent calibration or use a restricted fallback. Keep multi-person routes without qualified margins withheld.
- **Agents/processes:** zero active child agents at pause (previous lanes completed or were interrupted). Check for any still-running test process before starting one. Do not exceed five active children.
- **Dashboard:** portable bundle remains under `progress-dashboard/`; server stopped at pause. Start from that folder with `python server.py --port 8765`, then open `http://127.0.0.1:8765/`. It is local/manual, not connected to client agent APIs.

## Claude Code resume sequence

1. Read `AGENT_START.md`, the two full playbooks, this checkpoint, and the current validation/status files. Verify both playbook hashes.
2. In the feature worktree, inventory HEAD/status with all untracked paths, running commands, and the diffs left by interrupted lanes. Preserve everything. Do not rerun stale status claims.
3. Resume at P2C. Resolve the durable association safety case with fail-closed behavior or a safe disabled capability; run the manifest suite once after final changes, regenerate matrices, and request one independent review of the final diff.
4. If the current manifest/validator blocks only a safely contained non-safety gap contrary to the amended policy, implement one reviewed and tested manifest/validator/hash-chain amendment. Do not edit receipts around the validator.
5. Only bind P2C if actual evidence and the updated executable contract pass. Then proceed in manifest order, carrying bounded unqualified capabilities without claiming they work. Keep the handoff/dashboard current.

---

# Historical checkpoint — 2026-12-20T20:22:04Z (superseded; 13/42 accepted; P2C in progress)

This historical section is retained for audit context only. Do not use its agent count, dirty count, test state, or validator warning count as current.

## Verified current state

- **Authoritative playbook:** `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md` (SHA-256 `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`). The tracked handoff copy was verified byte-identical. P2C requirements are lines 408–420.
- **Code worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`
- **Branch / HEAD:** `feat/roop-ultimate-2027` / `0a1581153bab653d8c7257df8d6b3fd2736d8c83`. Work remains uncommitted; preserve every dirty path.
- **Dirty path count at snapshot:** `302` (live count changes while workers edit).
- **Formal ledger:** 13 of 42 accepted: P0A–P0D, P1A–P1G, P2A, P2B. **P2C is the next stage and is not accepted.** The stored ledger pointer is P2C; current whole-prefix validation is stale.
- **Last known validator result before current P2C edits:** valid=true, exit 0, 0 errors, 145 warnings, next P2C. It must be rerun after writes stabilize. Dashboard shows LEDGER UNKNOWN until then.
- **Child agents:** 3 active of 5 allowed (global assignment writer; permission DTO full-namespace correction; independent namespace/swapper review). Permission DTO, bystander namespace and swapper contract writers completed; the read-only evidence map also completed. Codex orchestrator is a fourth total thread. No child agent may be started above the five-child ceiling.
- **Test state:** the first focused ProcessMgr continuity run had 11 passed / 1 failed because bounded, track-bound one-frame coast was refused. The fix was applied and the follow-up command covering `test_track_permission.py` + `test_identity_confidence_track.py` passed: 25 passed, 1 warning, 2 subtests, exit 0. Log: `docs/audits/2027-v5/evidence/logs/P2C-track-permission-focused-20261220T200900Z.log`, SHA-256 `{log_sha}`. This focused result does not replace the mandatory full P2C suite. No current full P2C manifest suite has been run after the active edits. Earlier 185 passed / 5 skipped is stale. The namespace lane reported 43 focused passes and the P2C pin lane reported 27 focused passes, but those reports are not stage acceptance evidence. The new accumulator and DTO tests still need a fresh combined P2C run; the DTO suite itself has the passing focused run recorded below. Shared test runs are to be serialized after active edits stabilize.
- **P2C acceptance artifacts:** no current P2C spec, check JSONs, independent review, or fresh two-matrix evidence exists. Required checks are `P2C.NAMESPACE_TENSOR`, `P2C.ASSOCIATION_NEGATIVES`, `P2C.SWAP_DECISION_MATRIX`, and `P2C.INDEPENDENT-REVIEW`; all are non-UNVERIFIED. The mandatory command is the exact `P2C.identity-tests` manifest command (11 test files).
- **Rights boundary:** the default w600k recognition weights are marked blocked/incompatible in the worktree artifact registry; a same-hash cached model in the main checkout does not establish rights or worktree admission. Keep `require_admitted_model_file()` fail-closed; no fallback to restricted weights and no rights/registry edits.
- **Dashboard:** `http://127.0.0.1:8765/` serves the pixel-art office snapshot. The snapshot now shows 3/5 active child lanes, one completed lane, and ledger UNKNOWN while revalidation is pending. It is a local status snapshot, not a live agent API.
- **Commit/push:** none.

## Work in progress

Completed earlier within the unaccepted P2C scope: recognition namespace pinning and exact pin-input checks; tracker unmatched-assignment and selected-route geometry fail-closed tests; an accumulator test was added but not run. The global-assignment writer is finishing best-versus-next feasible assignment and matrix semantics. A separate reviewer is checking the completed registry/bystander/swapper provenance lanes; DTO and bystander namespace implementations are complete. The evidence review also established that P2C requires separate, executable association and actual eligible-swap matrices with abstentions and reasons; these cannot be inferred from intent counters.

## Next actions

1. Wait for the three writers to finish; inspect their exact diffs and confirm no writer overlaps or rights bypass.
2. Confirm no shared test process is active, then run P2C supplemental focused tests sequentially and save logs/hashes.
3. Run the exact mandatory `P2C.identity-tests` command after all edits settle. Fix actual failures; do not count an exit code from an old tree.
4. Generate separate machine-backed association and eligible-swap matrices from the actual tested decision paths, including refusals and reasons.
5. Obtain an independent read-only P2C review of the final diff and machine output. Create the P2C spec/check records only after evidence is in place.
6. Bind P2C with `tools/bind_stage.py` only if every required check is supported; rerun the whole-prefix ledger validator and update all handoff/dashboard files. If any gate is unsupported, document the exact unverified fact and leave P2C open.
7. Continue strictly in manifest order with P2D, then P3A and later stages. Do not bind later stages based on old suite results alone.


---

## Prior checkpoint history (superseded)

# Current checkpoint — 2026-12-20 19:05 UTC (PAUSED: 13/42 accepted, P2A & P2B bound; P2C next)

Updated by Antigravity at user-requested pause. Do NOT redo accepted stages `P0A–P2B`; re-verify live state before editing.

## Live State (verified at pause)

- **Worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`
- **Branch:** `feat/roop-ultimate-2027`
- **HEAD:** `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (all work is uncommitted)
- **`git status --porcelain --untracked-files=all` count:** `625`
- **Validator (lenient mode, unpiped):** **exit `0`, `valid=true`, `errors=0`, `warnings=137`, `next_stage=P2C`**
  - Ledger SHA-256: `7954a00a0e6c01d7777680f3a96d9540fe661fa6b72cb623f532bab61bf20b90`
  - Manifest SHA-256: `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`
  - Playbook SHA-256: `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`
  - `P2A.json` SHA-256: `8bc263e9dc80673c09a210d289bcffee25fd9af3a5c2931bc795fb6187e0f70f`
  - `P2B.json` SHA-256: `ee216d4cca066bc407df58f1ab43f4f92c5fa1713016bc3665a2add07e985628`
  - `P2A` review SHA-256: `fa0362228ff79a5f7fdec20689963809b3007b0fe85c20505bc9ac6ae418502f`
  - `P2B` review SHA-256: `1c021c75cc1950d91f8e2b2cacf0fe07b7e1e73c3bbd93598acf8f9ee2dd3822`
- **Accepted 13 of 42:** `P0A`, `P0B`, `P0C`, `P0D`, `P1A`, `P1B`, `P1C`, `P1D`, `P1E`, `P1F`, `P1G`, **`P2A`**, **`P2B`**.
- **Next stage in manifest order:** **`P2C`**.
- **Background tasks / active sub-agents:** **0 running** (`task-1233` full-suite rerun was cancelled cleanly at pause; all sub-agents idle).
- **`STAGE_MATRIX.md`:** regenerated (`make_stage_matrix.py` exit `0`, `True P2C 13`).

## Completed in this session (since P1G checkpoint)

1. **Accepted & bound `P2A` (`PASS_WITH_LIMITS`)** via `tools/bind_stage.py tools/spec_P2A.json` → exit `0`, `valid=True`, `errors=0`, `next_stage=P2B`.
   - Added edge-case regression tests in `test_p2a_rescue_budget.py`, `test_p2a_observation_dto.py`, `test_p2a_detection_holdout.py`.
   - Independent read-only review + delta re-review (`P2A_FinalReviewer_20261220`): `PASS_WITH_LIMITS`, 0 HIGH/MEDIUM, `P2A-R2-05` resolved, `P2A-R2-01..04, 06` carried forward (`P4C`/`P8G`).
   - Verified logs: `P2A-detection-tests-20261220T185301Z.log` (exit `0`, `86 passed, 1 warning, 11 subtests passed`); `P2A-supplemental-20261220T184854Z.log` (exit `0`, `89 passed, 1390 subtests passed`).
2. **Accepted & bound `P2B` (`PASS_WITH_LIMITS`)** via `tools/bind_stage.py tools/spec_P2B.json` → exit `0`, `valid=True`, `errors=0`, `next_stage=P2C`.
   - First independent review caught real defects (`P2B-01..11`). Fixed `P2B-02` (`weighted_umeyama_alignment` `sar` sanitization), `P2B-03` (`sar=None` forwarding on `align_crop` and `canonicalize_face_alignment`), `P2B-04` (non-finite `src`/`dst` guard in `weighted_similarity`), `P2B-05` (shape/finiteness checks), `P2B-06` (`roop.degrade.swallowed` fallback log + `info` qualification fields), `P2B-08` (float64 `lmk_display` copy), `P2B-09` (finite check before `visible_support`), and `P2B-11` (added unit tests in `test_p2b_visibility_alignment.py`). Kept `CANONICAL_FACE_3D_5[2,1]=-0.095` unchanged (archived constant from `angle_maths.md:1530`, pinned by `tests/test_angles.py`, carried forward as `P2B-01` → `P4C`).
   - Independent delta re-review (`P2B_FinalReviewer_20261220`): `PASS_WITH_LIMITS`.
   - Verified logs: `P2B-alignment-tests-20261220T185230Z.log` (exit `0`, `162 passed, 1 warning, 265 subtests passed`); `P2B-supplemental-20261220T185301Z.log` (exit `0`, `47 passed, 1 warning, 5 subtests passed`, includes `tests/test_angles.py`).
3. **Fixed additional real bugs & verified `react-ui-v2`:**
   - `app/roop/face_quality.py`: restored `W_POSE`, `_pose_score`, and `frontality` in `score_face` (from `angle_maths.md:21602-21660`); `image_quality` still pops `frontality`.
   - `app/roop/procmgr_tracking.py`: wired `ConfidenceAwareInterpolator.check_discontinuity` in `_build_temporal_faces` (`test_identity_confidence_track.py` green).
   - `app/roop/temporal_state_machine.py`: wired `PROFILE_YAW_THRESH` / `profile_turns_handled` transition.
   - `app/api.py`: replaced stubbed `POST /api/target/auto_angles` with working pose-binned angle harvesting reusing `image_quality`, `blur_outlier`, and `head_pose_from_kps` (with `hp is not None` guard). Verified `tests/test_stage9_temporal_tracking.py` + `app/tests/test_auto_angles_intake.py` (`38 passed`, exit `0`) and `check_api_mock_parity.py` (`OK`, backend 214 / mock 164).
   - `react-ui-v2`: `types:check` (`0`), `test:render-checks` (`0`), `build` (`0`, 454 ms), `verify:offline` (`0`, 198 files scanned). (`typecheck`, `atier:check`, `verify:atier` fail solely because `typescript` is absent from `node_modules`.)
4. **Independent read-only reviews ran for `P2C` (`FAIL`), `P2D` (`FAIL`), and `P3B` (`PASS_WITH_LIMITS`); highest-impact fixes applied (NOT yet re-reviewed):**
   - `P2C`: `app/roop/ProcessMgr.py` (skip `_lock.update` on dirty/carried/pinned/`VETO_SOURCE_REUSED`), `app/roop/procmgr_tracking.py` (`_resolve_target_person_source` in Pass 2 + finite filter on `ret_dists`), `app/roop/association_cost.py` (`cosine_distance` finite/shape checks + `[0, 2]` clamp), `app/roop/swap_identity.py` (finite float64 norm overflow guard).
   - `P2D`: `app/roop/procmgr_masking.py` (exclude `mask_occluder`/`mask_xseg3` from `_recover_undersized_mask` + guard `self._temporal_engine` callable), `app/roop/ProcessMgr.py` (`confidence_flow=True` on `FusionMaskStabilizer`), `app/roop/mask_fusion.py` (float `[0, 1]` guide scaling before `cvtColor`), `app/roop/face_contact.py` (`reshape(5, 2)` guard in `_crop_quad` & `_fit_reflected`, returning `False` in `_fit_reflected`).
   - `P3B`: `app/roop/procmgr_masking.py` (`paste_upscale` honors `temporal_compositor` arg & guards `mox == 0 and moy == 0`), `app/roop/ProcessMgr.py` (use `_restore_mouth` for expression/oral-cavity mutual exclusion).

## Immediate Failing Tests to Fix on Resume (3 exact regressions from last edits)

Latest re-run logs (post-`P2C`/`P2D`/`P3B` edits):
- **`P2D-ownership-tests-20261220T185911Z.log`: EXIT `0`** (`145 passed, 8 skipped, 1 warning`) — GREEN!
- **`P2C-identity-tests-20261220T185911Z.log`: EXIT `1`** (`2 failed, 183 passed, 5 skipped, 1 warning, 6 subtests passed`):
  - `app/tests/test_swap_identity_isolation.py::TestValidate::test_rejects_non_finite_zero_and_non_numeric`
  - `app/tests/test_swap_identity_isolation.py::TestSourceCache::test_zero_embedding_no_longer_becomes_a_cached_zero_latent`
  - Likely caused by changing error wording `"zero vector"` → `"zero or overflowing vector"` in `app/roop/swap_identity.py:49`. Restore `"zero vector"` wording (or split separate message for `not np.isfinite(_norm)`).
- **`P3B-compositor-tests-20261220T185911Z.log`: EXIT `1`** (`1 failed, 187 passed, 1 warning`):
  - `app/tests/test_mouth_custody.py::SilentVideoFallbackTest::test_processmgr_decides_its_fallback_through_that_function`
  - Likely a source-string check expecting `not _mouth_fallback` on lines 7236 / 7316 of `app/roop/ProcessMgr.py` where it was replaced by `not _restore_mouth`. Keep `and not _mouth_fallback` explicit alongside `not _restore_mouth` (or check the exact assertion first).

## Exact Next Actions on Resume

1. Re-verify `git status`, HEAD, and unpiped validator (`valid=true, errors=0, next_stage=P2C`).
2. Fix the **3 regressions above** in `app/roop/swap_identity.py` and `app/roop/ProcessMgr.py`, then re-run `P2C.identity-tests` and `P3B.compositor-tests` (and fix any remaining open items you choose to address from the `P2C`/`P2D`/`P3B` reviews).
3. Run independent read-only delta re-reviews for **`P2C`**, **`P2D`**, and **`P3B`** (save JSON + MD under `docs/audits/2027-v5/evidence/reviews/`). Note remaining unfixed review items:
   - `P2C`: `P2C-05` (pin lifecycle/staleness), `P2C-06` (`ada_mean` outlier gate), `P2C-08` (dummy slack / Joseph-form Kalman), `P2C-09..12` (low).
   - `P2D`: `P2D-03` (`TemporalOcclusionEngine.observe()` never called / `_occlusion_decision` unread), `P2D-05` (`face_overlap` `claims[j]=None` fallback), `P2D-06` (`mask_occluder` unconditional zero on contact), `P2D-07` (`arbitrate_multi_face_tracks`), `P2D-09` (no `mask_occlusion.py` file), `P2D-11..12` (low).
   - `P3B`: `P3B-3..6` (low; `engine3d` isolation verified).
4. Bind stages **strictly in manifest order**: `P2C` → `P2D` → `P3A` (check `test_swap_batch_equivalence.py` missing ONNX models env gap) → `P3B` → `P3C` → `P4A`–`P8G`.
5. Run one fresh clean full non-GPU suite (`app/tests tests -q -p no:cacheprovider --continue-on-collection-errors`) once `P2C`/`P2D`/`P3B` settle, and run one short real render if owner provides media.
