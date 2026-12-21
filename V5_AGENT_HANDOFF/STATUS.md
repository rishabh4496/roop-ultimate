**CURRENT (2026-12-21, paused): read [PAUSED_CHECKPOINT_20261221_CLOSURE.md](PAUSED_CHECKPOINT_20261221_CLOSURE.md), then paste [NEXT_AGENT_PROMPT.md](NEXT_AGENT_PROMPT.md). Everything older below is history.**

# Current checkpoint notice — 2026-12-21 10:35 UTC (PAUSED, 42/42 BOUND)

Read [PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md](PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md) and [LIVE_STATUS.md](LIVE_STATUS.md) first. They supersede every older status in this file.

- **Current ledger:** `valid=true`, `0` errors, `166` warnings, **42/42 accepted (`P0A–P8G`)**, `next_stage=null`. Ledger SHA-256 `d383472cb2c957cddcec389e7b76d853d6240a6a781a7dd03832103c6825e05e` ([LEDGER_VALIDATION_CURRENT.json](LEDGER_VALIDATION_CURRENT.json)).
- **Post-bind hardening complete:** `provenance.py`, `procmgr_batch.py`, `graph_tune.py`, `journal.py`, `project_checkpoint.py` hardened; **18** silent broad `except` handlers instrumented with `_swallowed(..., strict=False)` (`ACCEPTED_SILENT` untouched); `test_target_path_resolution.py` valid 4×4 PNG probe fixed; CI `.github/workflows/ci.yml` updated (`CI_YAML_OK`); `update_manifest.json` regenerated (`HEAD=0`, `WT=0`, `test_update_manifest_head.py` 9/9 passed). `test_exception_visibility.py` + `test_graph_tune.py`: **59 passed, 0 failed, exit 0**.
- **Worktree:** `feat/roop-ultimate-2027` at HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`, `904` dirty/untracked entries preserved, no commits/pushes, `0` active subagents, `0` background tasks.
- **Shipping status:** **BLOCKED / UNVERIFIED** pending `STRICT_FREE` or owner-approved model weights, network root `npm ci` (44 missing tarballs incl. `typescript@5.9.3`, `ws@8.21.3`), and physical hardware/live-media/clean-host/publisher-trust qualification.
- **Resume prompt:** [NEXT_AGENT_PROMPT.md](NEXT_AGENT_PROMPT.md).

---

## Historical notice (superseded by PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md) — 2026-12-21 09:38 UTC

Read [PAUSED_CHECKPOINT_20261221_P7D.md](PAUSED_CHECKPOINT_20261221_P7D.md) first. It supersedes every older status in this file. Current ledger: valid=true, 0 errors, 146 warnings, 34/42 accepted, next P7D; P7C is bound PASS_WITH_LIMITS. P7D broad non-GPU suite: 178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 4 errors, exit 1. The exact failure index is P7D_FAILURE_TRIAGE.md. Preserve the worktree and do not start P8 before P7D acceptance.

---

# Live status — 2026-12-21T07:17:00Z (historical; superseded by LIVE_STATUS.md)

> Current status authority: [`LIVE_STATUS.md`](LIVE_STATUS.md), updated 2026-12-21 08:27 UTC. The 33 ledger rows are not validator-confirmed while the latest validation has 3 errors.

## Live override — 2026-12-21T07:17:00Z

This status supersedes the earlier “verified” sections below. The current root lenient playbook is SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; the pinned stage manifest is SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`. Preserve all dirty work in the feature worktree; no commits or pushes.

- Receipt records exist for P0A–P6D, P7A and P7B (33/42); stored next stage is P7C. P7B is `PASS_WITH_LIMITS`.
- The latest validator result after manifest regeneration is **invalid**: 3 errors (unowned `docs/development/CONTRIBUTING.md`, unowned `update_manifest.json`, and computed `next_stage=P0A` versus stored `P7C`). Do not report a valid ledger.
- P7C is unbound. Its latest combined suite result is **53 passed, 6 failed, 1 skipped**. The six failures occur in Windows local-origin clone setup and are not updater assertions; a test-fixture repair is active. Independent review found five P7C blockers: unauthenticated candidate admission, missing active-job fence, dependency/source rollback mismatch, unconfined staging root, and the ungated `sync` command.
- One source writer is active under the four-child limit. Earlier SBOM tests passed 9 tests but cover declared inventories only. Manifest checks passed before the safety fixes and need rerunning.
- P7D CI/docs passed static review only; its Python/integration/React gates and support/readiness/review artifacts are not complete. The 9,559/52/4 full-suite report is historical, not current.

Continue from P7C remediation. Every older status block below is history and must not be used as current state.

## Verified live update — 2026-12-21T06:24:37Z

- Product code remains in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; handoff is `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. All existing dirty work is preserved. Nothing was committed or pushed.
- The current lenient root playbook is SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`. The pinned stage manifest remains unchanged at SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.
- P7B is now formally accepted as `PASS_WITH_LIMITS`. The ledger has **33/42** accepted, validator `valid=true`, **0 errors**, **114 warnings**, next stage **P7C**. Receipt: `docs/audits/2027-v5/P7B.json`.
- Current P7B evidence was rerun against the feature worktree: exact manifest command **21 passed, 0 skipped**; supplemental provenance/API access suite **55 passed, 1 skipped**. The independent review accepts the transaction/routing delta with explicit limits. No real completed-job image/video was signed end to end.
- P7B carries the verified-path-to-stream-open race and the untested stale-v1 recovery branch to P8G. The local key proves integrity for that key, not publisher identity or consent. `RELEASE_VERIFICATION.md` was regenerated and remains blocked for shipping.
- P7C is in progress. The Pinokio `Update` script now invokes `update_manager.py apply`, leaving its existing fail-marker `break` handler in place. Two child agents are active under the four-child cap: update transaction/rollback and manifest/SBOM. A separate baseline review completed. The independent reviewer will be asked to inspect the final P7C delta.
- Current blockers for P7C: transaction recovery consumer, rollback on unexpected exceptions, P7C manifest inputs including React V2 locks and rights registry, and truthful SBOM coverage. Do not bind P7C until its required suites and independent review pass.

---

## Historical verified update — 2026-12-21T05:10:20Z (superseded)

## Verified live update — 2026-12-21T05:10:20Z

- Product worktree: `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`. Handoff: `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. Preserve all dirty work; no commit or push has been made.
- The ledger now accepts **32/42 stages**: P0A–P6D plus P7A. Current validator: `valid=true`, `errors=0`, **112 warnings**, `next_stage=P7B`. This confirms structural acceptance; inherited warnings mean earlier artifact drift is still recorded and not freshly revalidated.
- P7A accepted `PASS_WITH_LIMITS`. Required API/offline suite: **35 passed, 0 skipped**. Expanded backend threat suite: **147 passed, 1 skipped**, with 43 subtests. Independent review found no high/medium default bypass; residual TOCTOU, in-flight revocation, upload cleanup, OS isolation, and remote proxy limits remain documented. Receipt: `docs/audits/2027-v5/P7A.json`.
- **P7B is next, not complete.** Existing v2 helper is HMAC and has no production caller. Current image/video paths write v1 metadata in `app/roop/core.py`; API post-upscale/interpolation runs after that; `/api/output`, output listing, and media routes do not require verified final-byte receipts. P7B implementation must bind exact post-processing output bytes, make the signature/public-key trust status explicit, and gate completion/publication on a durable receipt.
- The P7B preflight also found stale manifest playbook anchors (P7B 984–995; actual heading 1052) and its mandatory test command does not exercise v2 production wiring. The manifest hash is pinned; do not edit it casually. Resolve the anchor and evidence-contract issue through a reviewed hash-chain change if required for honest binding.
- Full-suite release evidence is still red/stale: the last recorded non-GPU run was 9,559 passed, 52 failed, 4 errors, 132 skipped; it predates the latest edits. Do not call release-ready or claim GPU/clean-host/real-media validation.
- Current child-agent ceiling: **four**. At this checkpoint one bounded P7B crypto helper lane is active; check live status before assigning more.

---

# Live status — 2026-12-21T03:00:14Z

- First unaccepted stage: **P7A**. Ledger: 31/42 accepted, `next_stage=P7A`; validator `valid=true`, no errors, 121 warnings. The warnings are tracked reconciliation debt; they do not prove the old artifacts were freshly verified.
- P7A code changes are present but **not accepted**. Review found two high-severity issues: a consent revocation/render-start race and project revocation failing to invalidate preview/sweep/upscale tokens. The medium saved-project restore decode-limit bypass is fixed in the common loader; its focused route tests passed 3/3 and the reviewer confirmed project-render/headless shares the loader. Do not bind P7A until the high issues are fixed, the final suite reruns, and the combined diff is independently re-reviewed.
- Current passing evidence (provisional until race fix): required backend suite 35 passed; expanded security set 244 passed, 3 skipped, 101 subtests; React chain, direct authorization check, lint, and build pass. Historical failing log from the first expanded run records a Windows ONNX Runtime preflight crash; test isolation was corrected and focused test passes.
- Current child agent count: **2 active**, maximum **4**. They own only the race fix and independent final review.
- The authoritative lenient playbook is the repo-root `roop_ultimate_2027_master_upgrade_playbook_v5.md` (SHA-256 `95855a9b…89cc2b`). Do not follow the backup strict version.

## Resume

Finish and verify the revocation race and project-linked preview invalidation in the feature worktree. Rerun final P7A checks (including project-restore decode admission), update evidence and bind P7A carefully with no unrelated path auto-claims. Then move to P7B and continue the 42-stage order. Do not rely on `docs/audits/2027-v5/RESUME.md` older P1A prose until it is refreshed.

---

# Paused handoff status — 2026-12-20T23:32:07Z (Claude Code, lenient-gate edition)

## Live update 2026-12-21T02:35:30Z — P7A active

- Ledger: 31/42 accepted, `next_stage=P7A`; P7A has **not** been bound.
- Current lenient playbook SHA-256: `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; manifest SHA-256: `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.
- P7A route/offline suite last passed 35/0/0; expanded backend suite last passed 130/0/1 skipped, 15 subtests. These runs predate the in-progress still-image and HTTPS-proxy fixes, so they are **not final gate evidence**.
- Final independent review, current React render/lint/build logs, P7A evidence records, binder run, and ledger validation remain pending.
- Three child agents are active under the user’s four-child cap. Preserve the feature worktree and all existing changes. Do not bind with the stale P7A spec or allow the binder to claim unrelated paths.

## Next

Finish the still-image decoder ceiling and share-mode HTTPS boundary, rerun final stage checks, obtain a final read-only threat review, then bind P7A and continue at P7B.

---

## UPDATE 2026-12-20T23:52:01Z — the 52 failures are now ATTRIBUTED (read this before the older text below)

Work stopped here at the owner's request. Nothing after this block was run. Evidence: `logs/final/ATTRIBUTION.md`, `fails-at-base-too.txt`, `caused-by-branch.txt`, `failing-files-BASE.log`.
Base check = clean detached checkout of the SAME commit (0a15811) at `.worktrees/base-check` (do not remove without asking the owner). "Passes at base" therefore means old tracked test + old code; many of these tests are uncommitted edits in the feature worktree.

Of 74 failing test IDs (the 41 failing files re-run alone): **30 fail at base too (pre-existing)**; **41 fail only in the feature worktree**; 3 are in test files that do not exist at base.
Four Haiku workers examined the attributable ones. **Fixed (uncommitted, NOT re-verified by me afterwards; the full suite was NOT re-run):**
1. `app/roop/face_util.py` ~290-300 (`_admit_buffalo_l_embedding_namespace`): admission loop now runs before the bundle-membership check. Fixes `test_p1b_admission_loaders.py` and `test_p1b_builtin_loader_admission.py` (each passed alone by node id). Adjacent file `test_p1b_faceanalysis_admitted_bundle.py` was NOT re-run.
2. `app/roop/procmgr_tracking.py` 1166-1168: literal `if dist <= 0.5:` restored (the helper `_embedding_update_allowed` is still used by the ada branch). Fixes `test_track_reid::GateRelationTest`. Worker says the file is LF, not CRLF: check.

**Remaining = OWNER DECISIONS, not mechanical fixes (nothing was changed for them):**
- **P2C fail-closed association vs old tests** (8 tests): `test_track_reid::NewcomerAbsorptionTest::test_stranger_does_not_join_the_targets_track`, `test_track_crossshot` x3, `test_track_stitch::...inherits_the_owners_source`, `test_selected_track_hold` x2. New behaviour: with no calibrated margin, same-shot alternatives abstain (`non-unique-alternative-abstained`) and `selected_routing` withholds (`REFUSED_MARGIN_UNCALIBRATED`). Decide: update the tests to the fail-closed contract, or revert P2C behaviour. Risk: with a single selected person, any other same-shot candidate within 0.75 now stops locking entirely (broad on real footage). Uncommitted edits already changed `test_track_crossshot.py` (renamed a class, removed `test_the_rescaled_floor_would_have_refused_the_kiss_track`) and `test_selected_track_hold.py`; review that they did not weaken coverage.
- **P1B strict-free admission** blocks `scrfd_10g_bnkps` and `retinaface_r50` (`BLOCKED_UNKNOWN` in `app/artifact_registry.json`): 23 setup errors in `face_engine/tests/test_pipeline.py` + 2 in `test_boosted.py`. Not fixable without loosening P1B; needs a rights decision. `kornia` is missing from the app venv (3 `test_boosted` tests fail at base too).
- **Stale tests vs intentional new behaviour:** `test_stage3_dfm_adapter::test_feed_is_bgr_nhwc` (dfm_swapper now rejects blobs outside [0,1]), `test_stage27...::test_target_faces_info_dimensions` (pose label "unknown" instead of "Front"), `test_nvof_pipeline` (expects `TemporalMaskSmoother(flow_tier=...)`; flow tiers live in `temporal_smart_skip.py`), `test_p1g_asset_privacy::...library_embedding_cache_invalidates...` (fixture lacks `embedding_space_id`, result is now a tuple).
- **WIP / unimplemented:** `test_source_portfolio` (`ProcessMgr._route_source` missing; `source_portfolio.py` untracked), `test_stereo_epipolar_disparity` (`compute_roll_angle`, `geometric_alignment` missing), `test_temporal_identity` (`TemporalIdentityStabilizer.from_env()` not in ProcessMgr).
- **Environment:** `buffalo_l` absent from the feature `app/models` (`test_recognition_pipeline`, `test_stage0_benchmark`).

Consequence: the full suite is still red and P7D/P8G still cannot bind (the binder refuses a FAIL gate; do not relabel it). P7A-P8F can be bound once their manifest suites are re-run.
Stray files from a worker, outside the repo and not deleted: `G:\pinokio\tmp_run1.txt tmp_run2.txt tmp_n1.txt tmp_n1b.txt tmp_n2.txt tmp_n2b.txt tmp_n3.txt`.


- **Formal progress:** 31/42 stage receipts accepted. Fully bound pillars: P0, P1, P2, P3, P4, P5, P6 (7 of 9). P7 (P7A-P7D) and P8 (P8A-P8G) have NO accepted stage.
  Validator (2026-12-21): exit 0, valid=true, errors 0, warnings 94, next_stage P7A. Live proof: `logs/final/validator-live.json`.
- **Playbook:** the repo-root playbook is now the LENIENT edition, SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`. The original strict file (`23165f0a...`) is backed up in `backups-pre-lenient-playbook/`; the ledger and older receipts still pin it and the validator accepts both.
- **OPEN BLOCKER:** the full non-GPU suite run after the last edit FAILED: **52 failed, 4 errors, 9559 passed, 132 skipped** (exit 1). The failures reproduce in isolation and are NOT attributed (pre-existing vs caused by uncommitted branch work). P7D and P8G cannot be bound until this is resolved. Details: `BLOCKERS.md`.
- **P7A-P8F code exists** and its own new tests pass (P7 bundle 29 passed, P8 bundle 129 passed) but those stages are not bound; their manifest-suite logs predate the last wiring edits and must be re-run.
- **Release decision:** BLOCKED/UNVERIFIED for shipping (no physical GPU/CPU runs, no A/B, no soak, no clean install, no independent review). See `docs/audits/2027-v5/RELEASE_VERIFICATION.md` in the worktree.
- **Worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`, HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`, 768 changed/untracked paths (`git status --porcelain --untracked-files=all`). Nothing committed or pushed. Preserve every path.
- **Agents:** none running at pause. Sub-agent policy: Haiku only, at most 6-7 at once, disjoint files.
- **Start here:** `NEXT_AGENT_PROMPT.md` (paste-ready), then `CURRENT_CHECKPOINT.md`.
