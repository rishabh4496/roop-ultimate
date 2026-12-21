# CURRENT OVERRIDE — 2026-12-21T08:09:58Z

Use [`LIVE_STATUS.md`](LIVE_STATUS.md) as the current source of truth; all prompt/status blocks below are historical and superseded. Read `AGENTS.md` and the complete root lenient playbook at `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md`. Keep all product edits in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`. Preserve every dirty path. One P7C source writer is active under the four-child cap; the P8B–P8G inventory is complete and read-only. P7C is unbound; the ledger currently fails validation with 3 errors/132 warnings. Resume at the P7C writer’s stable checkpoint, verify all fixes, run its current gates, get independent review, reconcile ledger ownership, and proceed through P7D/P8A–P8G in order. Do not fabricate passes or mark unavailable evidence as passed.

---

# Historical override — 2026-12-21T07:17:00Z (superseded)

You are continuing in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; handoff is `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. Preserve every dirty path. Read `AGENTS.md` and the full root lenient playbook `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md` (SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`). Pinned stage manifest SHA-256 is `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.

Current formal position: receipt records exist for P0A–P6D, P7A and P7B (33/42); stored next stage is P7C and P7B is `PASS_WITH_LIMITS`. The latest validator after manifest regeneration is invalid with three errors: `docs/development/CONTRIBUTING.md` unowned, `update_manifest.json` unowned, and computed next stage P0A versus stored P7C. Do not report a valid ledger. P7C has no receipt.

P7C’s exact combined suite most recently reported 53 passed, 6 failed and 1 skipped using app Python 3.10.20 plus pytest 8.3.4 from `C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221` on `PYTHONPATH`. The six failures are Windows `SyncBranchTests` setup: Git interprets local temporary-origin paths as SSH before updater assertions. A fixture fix is active. An independent review also found: (1) unsigned candidate is still `SAFE`/applicable, (2) no held runtime job-admission fence, (3) dependency mutations are not covered by source rollback, (4) staging root is not confined against symlinks/outside paths, and (5) direct `sync` remains an ungated update route. A single source writer is addressing these findings under the maximum four-child limit.

Earlier SBOM tests passed 9 cases with declared-inventory-only scope. Manifest checks passed before the latest safety edits, so rerun. P7D CI/docs static review found no blocker, but the required Python/integration/React tests, support matrix, readiness receipt, evidence, and independent review are still incomplete. The 9,559/52/4 full-suite report is historical and stale. No commit or push.

Next: finish and independently review P7C remediation, rerun its exact combined suite plus manifest/SBOM checks, create only evidence-backed P7C artifacts and bind it; then run P7D’s mandatory gates and continue P8A–P8G sequentially. Keep all hardware, live backend, clean-host and real-media evidence that was not run explicitly `UNVERIFIED`. Preserve all prior sections below as historical only.

The prompt text immediately below is the superseded 06:24Z checkpoint. It says the ledger was valid and two code lanes were active; both statements are stale. Use only the live override above and `CURRENT_CHECKPOINT.md`.

Continue from `CURRENT_CHECKPOINT.md`. Read the full current lenient root playbook (SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`) and `AGENTS.md` before changing code. Work only in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; preserve every existing dirty path. The ledger is valid at 33/42, zero errors, 114 warnings, `next_stage=P7C`. P7B is accepted with explicit limitations; no release is qualified.

At this checkpoint two child agents are active (max four): one owns `app/update_manager.py` and its direct tests; one owns `tools/gen_update_manifest.py`, `tools/gen_sbom.py`, and direct tests. Parent owns `update.js`, integration, evidence and orchestration. Do not overlap file ownership. The P7C independent baseline review has completed; request its final read-only review after integration settles.

`update.js` now calls `python update_manager.py apply` instead of `sync`, retaining the existing Pinokio `[update] FAIL` `break` event. Confirm the manager always prints this marker on failure and Pinokio stops before install/build steps. Current P7C core findings were a missing transaction recovery reader, no rollback on unexpected exceptions, release-input omissions (React V2 package/lock and rights registry), and SBOM scope limited to declared Python/npm inputs. Do not loosen gates or claim coverage not present in tests.

Run the exact P7C manifest suite after final code edits, verify generator help then its supported `--check`, test rollback/recovery and SBOM outputs, and obtain an independent final review. Create artifacts and bind P7C only from actual passing evidence. Then continue P7D and P8A–P8G in manifest order, retaining `UNVERIFIED` for unavailable GPU, clean-host, real media and live deployment evidence. Preserve the historical full-suite failure record; do not commit or push.

---

# Historical override — 2026-12-21T05:10:20Z (superseded; P7B next)

Use the worktree and handoff paths above. Re-read the current full lenient playbook at `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md`, AGENTS.md, then this live checkpoint. Do not start from P0 or P7A. The ledger has 32 accepted receipts and validator next stage P7B. Keep at most four active child agents and avoid overlapping writes.

P7B must implement Ed25519 + RFC 8785 canonical detached receipts over exact finalized output bytes, retain v1 only as legacy metadata status, wire final signing after all post-processing, prevent completion/listing/serving without valid publication evidence, and test actual callers/consumers. Verify key trust handling and crash recovery. The mandatory P7B tests do not prove this integration; add focused tests and record exactly what ran. Do not change the pinned manifest without a reviewed hash-chain update. Preserve the 52-failure/4-error full-suite record and all other dirty state. No commit or push until required suites and reviews pass.

---

# CURRENT OVERRIDE — 2026-12-21T03:00:14Z (read before the older paused prompt below)

Continue from the existing feature worktree at `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; keep product changes out of the parent checkout. Read the complete current lenient playbook at `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md` and live `AGENTS.md`. Do not use the backup strict playbook. Child-agent cap is **four active children maximum**.

The ledger currently accepts 31/42 through P6D, `next_stage=P7A`, with 121 warnings and no errors. P7A is implemented but not accepted. Review found two high-severity consent issues: project revocation can race render dispatch, and project revocation does not invalidate independent preview/sweep/upscale tokens. Review also found project restore bypasses the decode admission guards. Fix and add deterministic tests for all three before binding. Prior P7A test/build results listed below are provisional and predate these changes. Preserve all dirty files and the retained ONNX Runtime crash log.

Immediate order: close render-start revocation race → tie ephemeral previews to durable project consent and revoke preview/sweep/upscale grants → rerun the already-fixed shared project-restore decode admission tests with the full P7A set → run required P7A suite and expanded threat tests sequentially through `V5_AGENT_HANDOFF/tools/run_pytest.py` with the app Python 3.10 environment → rerun React checks/lint/build and static checks → obtain final threat review → replace stale P7A spec/evidence with actual results → bind with `claim_unowned_changes:false` → validate ledger next stage P7B. Do not auto-claim any unrelated paths. Record unresolved limits accurately. Then continue P7B, P7C, P7D, P8A–P8G in ledger order; no stage can be marked complete from planning or a prior agent summary alone.

---

# Prompt for the next agent (paste the block below)

Written 2026-12-21 by Claude Code at the owner's request to pause. It replaces `CLAUDE_CODE_PROMPT.md`, `ANTIGRAVITY_PROMPT.md` and
`CODEX_PROMPT.md` (those are now pointers; the old texts are in `archive/pre-claude-lenient-20261221/`).

```text
You are taking over the ROOP Ultimate 2027 V5 upgrade from Claude Code, which paused on 2026-12-21. Continue exactly where it stopped.
Do not start over. Do not redo anything listed as DONE below. Do not believe any status, hash, count or "PASS" until you have checked it
against the live files. Never invent a test result: if you did not run it, write UNVERIFIED or NOT_RUN.

=== 1. WHERE THINGS ARE ===
Repo root (branch main, do NOT edit app code here): G:\pinokio\api\roop-ultimate
Feature worktree (ALL code work happens here):     G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
  branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83. About 768 changed/untracked paths, ALL UNCOMMITTED.
Handoff folder (read it, keep it current):         G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF
Playbook (the requirements) = the LENIENT edition: G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md
  SHA-256 95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b (same bytes as V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5_lenient_gates.md).
  The ORIGINAL strict playbook (SHA-256 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c) is only a backup at
  V5_AGENT_HANDOFF\backups-pre-lenient-playbook\. The ledger and the older receipts still pin the original hash on purpose; the validator accepts both.
App Python (for pytest): G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe   (3.10, NumPy 1.26.4)
Validator Python: py -3.15

=== 2. READ FIRST, IN THIS ORDER ===
1. AGENTS.md, PRECISION_POLICY.md, CUDA_EXECUTION_POLICY.md (repo root; AGENTS.md wins any conflict)
2. V5_AGENT_HANDOFF\CURRENT_CHECKPOINT.md (first section = live state), STATUS.md, BLOCKERS.md, TESTING.md
3. The worktree file docs\audits\2027-v5\RELEASE_VERIFICATION.md (generated; stage table, carried-forward list, known failures)
4. The playbook sections: START HERE, Resume & Re-Verification Protocol, Lenient Gate Validation Mode, Section 1, then the stage text of the stage you start.
Do not read the old archive folders for current state; they are history.

=== 3. THE LENIENT PASS BAR (what "done" means for a stage) ===
Core deliverables exist; changed files compile; the locally runnable tests of the stage run ONCE after the final edit with failed == 0 (skips are fine);
anything unavailable (GPU, models, real media, Playwright, TypeScript, soak) is recorded UNVERIFIED/NOT_RUN in carried_forward_unverified and the stage is
PASS_WITH_LIMITS. FAIL only for a reproducible crash, a syntax/import break, or a failing test in newly changed core code. A stage pass is NOT permission to ship.

=== 4. FORMAL STATE (verified 2026-12-21) ===
Ledger docs\audits\2027-v5\stage-ledger.json: 31 of 42 stages accepted, in manifest order. Validator: exit 0, valid=true, errors 0, warnings 94, next_stage P7A.
  DONE and bound: P0A P0B P0C P0D | P1A..P1G | P2A P2B P2C P2D | P3A P3B P3C | P4A P4B P4C | P5A..P5F | P6A P6B P6C P6D.
  NOT bound (11): P7A P7B P7C P7D | P8A P8B P8C P8D P8E P8F P8G.
Every bound stage has a receipt docs\audits\2027-v5\<ID>.json. Receipts for P2C..P6D are receipt_mode "lenient" (PASS_WITH_LIMITS, except P3C which is
PASS_CORE_WITH_OPTIONAL_BLOCKERS). Read a receipt's carried_forward_unverified before saying a stage is "complete": most new modules below are tested
contracts with NO production caller yet. Per AGENTS.md "a function nothing calls is not shipped".

=== 5. WHAT EXISTS (do not rebuild) ===
P7-P8 CODE EXISTS AND ITS OWN TESTS PASS, BUT THE STAGES ARE NOT BOUND:
  P7A app/roop/consent_record.py; check_decode_limits is wired into POST /api/target/add_path (app/api.py ~2429/2507); tests test_p7_consent_record.py, test_p7a_decode_limit_wiring.py
  P7B app/roop/provenance_v2.py (no caller; export still writes v1); test_p7_provenance_v2.py
  P7C tools/gen_sbom.py; test_p7_gen_sbom.py. (A SENSITIVE_FILES edit was reverted: it made update_manifest.json stale.)
  P7D docs/audits/V5_READINESS_RECEIPT.md (old, says NOT READY) and docs/audits/2027-v5/RELEASE_VERIFICATION.md (generated, current)
  P8A hardware_key.py, P8B byte_budget.py, P8C interval_algebra.py, P8D transfer_telemetry.py, P8E governor_math.py, P8F segment_commit.py
      (all in app/roop/, tests app/tests/test_p8_*.py). Only segment_commit.check_partition is wired (distributed_render.plan_chunks; test_p8f_partition_gate_wiring.py).
UI (react-ui-v2): Model Center (Alt M), Render Observatory, Recovery Desk, Review Desk (all read-only), style deck, two-step bulk delete, snapshot_seq consumed in
  src/engine/run.js, offline shell/skip link. typecheck cannot run: the TypeScript package is not installed (installing is forbidden here).
Other new tested-but-unwired modules: ownership_receipt.py/ContactHysteresis (P2D), validate_swap_output (P3A), compositor.protected_compose (P3B), EngineAdapter and
  disabled CanonSwap/3DGS/DreamID-V slots (P3C), decide_temporal_step (P4A), QualityEvent (P4B), render_plan.py (P6A), queue_transitions.py (P6B), review_events.py (P6C),
  pts_rescale.py (P6D). Full list with wiring contracts: RELEASE_VERIFICATION.md and the receipts.

=== 6. THE OPEN BLOCKER — READ THE ATTRIBUTION FIRST ===
The full non-GPU suite after the last edit FAILED: 52 failed, 4 errors, 9559 passed, 132 skipped (logs\final\full-suite-not-gpu.log). It was ATTRIBUTED at 2026-12-20T23:52:01Z: see the UPDATE block at the top of BLOCKERS.md and logs\final\ATTRIBUTION.md.
Summary: 30 failing IDs also fail at the clean base checkout (.worktrees\base-check, same commit); 41 fail only in the feature worktree; 3 are in files absent at base. Workers fixed 3 (face_util.py admission order, procmgr_tracking.py literal) but those fixes were NOT re-verified and the suite was NOT re-run.
Most of the rest are OWNER DECISIONS (P2C fail-closed association vs old tests; P1B admission blocking scrfd/retinaface; stale tests; WIP modules; missing buffalo_l/kornia). Do NOT edit tests or loosen admission to make them green; ask the owner.
Your job here: (1) re-run the files named in BLOCKERS.md once to confirm the 3 fixes (also test_p1b_faceanalysis_admitted_bundle.py, test_track_reid.py); (2) put the owner decisions to the owner in one list; (3) apply the owner's answers; (4) re-run the full command once. Never run suites in parallel.

=== 7. THEN BIND P7A..P8G, IN MANIFEST ORDER ===
Tools (all in V5_AGENT_HANDOFF\tools; run from the worktree root):
  audit_stages.py <IDs...>        run each stage's manifest pytest commands once -> logs\<AUDIT_DIR>\<ID>.<cmd>.log  (set env AUDIT_DIR=stage-audit-r3). It passes -k "not Endpoints"
                                  with literal quotes, so P0D.safe-path-tests shows exit 4; run that one by hand (13 passed). P1D/P1F manifest test paths lack the app/ prefix (manifest typo): run app/tests/... by hand.
  make_specs.py <IDs...>          builds specs\<ID>.lenient.json from specs\limits.json + the logs (limits for P7A..P8G are already written; edit logs dir via "dir" if you use r3)
  bind_lenient.py <spec.json>     copies logs, writes receipt, appends ledger entry, moves deferred paths, validates, and REVERTS if invalid
  make_stage_matrix.py            refreshes STAGE_MATRIX.md, SNAPSHOT.json, LEDGER_VALIDATION_CURRENT.json
  make_release_verification.py --notes specs\release_notes.md   regenerates docs\audits\2027-v5\RELEASE_VERIFICATION.md
Procedure per stage: re-run that stage's exact manifest suite ONCE (stage logs for P7A-P8F in logs\stage-audit-r2 predate the wiring edits to app/api.py and distributed_render.py, so re-run);
GPU/model-marked suites that error at setup (P8D.gpu-tests, P8F.gpu-tests) and perf-marked suites that skip (P8E.performance-regression) are recorded UNVERIFIED via specs\limits.json "unverified_ids";
bind with bind_lenient.py; confirm the validator prints valid=true. Never hand-edit the ledger or a receipt hash. Bind P7D and P8G last, only after Section 6 is resolved.
P8G: finish RELEASE_VERIFICATION.md (the release decision stays BLOCKED/UNVERIFIED unless real hardware evidence exists; the stage itself may be PASS_WITH_LIMITS), then run the validator with --strict once
and report what it says (expect it to flag unlisted source; the owner decided strict is only for P8G).

=== 8. AFTER THE 42 STAGES: GAPS THE RECEIPTS NAME (not required for the lenient bar, but not "shipped" until done) ===
Wire the unwired modules to real callers (P2D ownership receipt, P3A/P3B output gates, P4A temporal decision, P6 queue/export/review, P7B provenance v2, P8A-P8E). Close the open consent entry points
(/api/target/add upload, routes_queue.queue_start bypass of the /api/swap intended-use gate, CLI, livecam). Build what P5 left: layout-topology styles, kinetic/diagnostic instrumentation, Model Center install/repair, per-frame QC endpoint.
Physical 4070 / 3060 / CPU-only / multi-GPU runs, 600-frame A/B with null controls, soak, clean-host install, independent review: all UNVERIFIED and need the owner's hardware/media.

=== 9. HARD RULES ===
- Preserve all dirty and untracked files. Never git reset/clean/checkout --/stash(bare)/force-push. Never commit or push unless the owner says so. No destructive cleanup, no deleting user data/models/facesets.
- Do not install packages, download models, touch owner media, or modify the shared venv. Do not edit app/default_config.yaml. Do not edit tests to hide a failure.
- Files use CRLF; detect line endings before editing. Run pytest only with explicit file paths through V5_AGENT_HANDOFF\tools\run_pytest.py (never put Python310 on PYTHONPATH).
- Sub-agents: HAIKU model only, at most 6-7 at once (owner's latest limit), disjoint file ownership, they must not commit/install/clean; you review their reports and re-run their tests yourself before trusting them
  (one earlier worker left a test unproven until it was re-run with the gate patched out).
- Only one agent writes V5_AGENT_HANDOFF at a time. After each bound stage run make_stage_matrix.py, update CURRENT_CHECKPOINT.md/BLOCKERS.md/TESTING.md, append WORK_LOG.md. Move old versions to archive/, never delete.
- Report outcomes with command, exit code, counts and file:line. End every report with what was skipped or not checked.

=== 10. YOUR FIRST REPLY MUST SAY ===
(a) the hashes you verified (playbook, validator, ledger), (b) validator result (expect valid=true, next_stage P7A), (c) git status count, (d) whether the 52 failures reproduce, and (e) your plan for Section 6, before you edit anything.
```
