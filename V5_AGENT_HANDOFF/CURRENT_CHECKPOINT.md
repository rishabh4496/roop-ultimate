# Current checkpoint notice — 2026-12-21 09:38 UTC

Read [PAUSED_CHECKPOINT_20261221_P7D.md](PAUSED_CHECKPOINT_20261221_P7D.md) first. It supersedes every older status in this file. Current ledger: valid=true, 0 errors, 146 warnings, 34/42 accepted, next P7D; P7C is bound PASS_WITH_LIMITS. P7D broad non-GPU suite: 178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 4 errors, exit 1. The exact failure index is P7D_FAILURE_TRIAGE.md. Preserve the worktree and do not start P8 before P7D acceptance.

---

# Live checkpoint — 2026-12-21T07:17:00Z (historical; superseded by LIVE_STATUS.md)

> Current status authority: [`LIVE_STATUS.md`](LIVE_STATUS.md), updated 2026-12-21 08:27 UTC. Do not use the superseded statements below as current evidence.

## Live override — 2026-12-21T07:17:00Z

This override supersedes every older live-status claim below. Work only in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; handoff files stay in `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. Preserve every dirty path. The authoritative root lenient playbook SHA-256 is `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; the pinned stage manifest SHA-256 is `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.

- P0A–P6D, P7A and P7B have 33 receipt records out of 42; the stored next stage is P7C. P7B is `PASS_WITH_LIMITS`. Do not call the current ledger valid: the latest validator run after manifest regeneration returned `valid=false` with three errors—`docs/development/CONTRIBUTING.md` and `update_manifest.json` are unowned paths, and computed `next_stage=P0A` disagrees with stored `P7C`.
- P7C has no receipt and is not bound. The combined required suite most recently ran with app Python 3.10.20 and pytest 8.3.4 from the existing temporary `PYTHONPATH`: **53 passed, 6 failed, 1 skipped**. All six failures are `SyncBranchTests` failing to clone local Windows temporary origins as SSH remotes, before updater assertions. A test-harness fix is active.
- Independent P7C review rejected the current delta for unsigned candidates being treated `SAFE`/applicable, no held active-job admission fence, dependency mutations not covered by source rollback, an unconfined staging root, and the ungated `sync` CLI path. One source writer is active under the four-child cap. Earlier SBOM tests had 9 passes and cover declared dependency/rights inventories only; generated-manifest checks passed before current safety fixes and must be rerun.
- P7D CI/docs static review found no blocker, but its mandatory Python, integration, React checks, support matrix, readiness receipt, and independent receipt review remain incomplete. The historical full-suite result (9,559 passed, 52 failed, 4 errors) is stale and is not a current result.
- No commit or push has been made. Do not bind P7C until the safety findings are fixed, the exact suite passes, and a fresh independent review and validator run support the receipt.

Continue with the P7C remediation and verification before advancing to P7D. All prior sections below are retained as history and superseded where they conflict with this override.

## Verified live checkpoint

- Code worktree: `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`. Handoff: `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. Keep all changes in the worktree, preserve every dirty path, and make no commit or push.
- Read the current lenient playbook at `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md`; SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`. Do not follow archived strict playbook copies. The stage manifest is pinned and unchanged.
- Formal progress: **33/42** receipts accepted. Validator is valid with zero errors and 114 warnings; next stage is **P7C**. Warnings record inherited drift/unowned paths; they do not mean earlier stages were freshly reverified.
- P7B is bound as `PASS_WITH_LIMITS`. Exact pinned suite: 21 passed/0 skipped/0 failed. Supplemental provenance and API access suite: 55 passed/1 skipped/0 failed. Receipt and review are in `docs/audits/2027-v5/P7B.json` and `evidence/reviews/P7B-independent-review-20261221.*`.
- P7B limits: no real completed-job media/API/UI end-to-end run; route verifies a path then the streaming generator reopens it (narrow same-user replacement race); stale-v1 transaction recovery lacks a direct regression test; local signing is not publisher authentication/consent; key rotation/revocation and C2PA are absent.
- P7C work is active. `update.js` now calls `python update_manager.py apply` and retains the current `[update] FAIL` stop handler. Two children currently own disjoint code lanes: `app/update_manager.py` and its tests; `tools/gen_update_manifest.py`, `tools/gen_sbom.py` and their direct tests. The parent owns `update.js` and P7C integration/review. Keep child count at or below four.

## Resume from here

1. Reconcile the two P7C code lanes before any overlapping edits. Ensure the `apply` command emits the marker consumed by Pinokio and that failure prevents dependency/build steps.
2. Run the exact P7C manifest suite from the root playbook after the final P7C edits, plus `python tools/gen_update_manifest.py --check` and focused tests for generated manifest/SBOM behavior. Capture exact counts and exit codes.
3. Ask a separate read-only reviewer to inspect the final P7C source/tests; then create P7C check/review artifacts, bind using `V5_AGENT_HANDOFF/tools/bind_lenient.py`, and rerun ledger validation.
4. Continue P7D, then P8A–P8G in manifest order. Do not call a stage complete from module existence, old logs, or planning. Keep unavailable physical-device, clean-host, live-update, full-suite and real-media work `UNVERIFIED`.

---

# Historical checkpoint — 2026-12-21T05:10:20Z (superseded; P7A accepted, P7B next)

## Verified live update — 2026-12-21T05:10:20Z

- Product worktree: `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`. Handoff: `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. Preserve all dirty work; no commit or push has been made.
- The ledger now accepts **32/42 stages**: P0A–P6D plus P7A. Current validator: `valid=true`, `errors=0`, **112 warnings**, `next_stage=P7B`. This confirms structural acceptance; inherited warnings mean earlier artifact drift is still recorded and not freshly revalidated.
- P7A accepted `PASS_WITH_LIMITS`. Required API/offline suite: **35 passed, 0 skipped**. Expanded backend threat suite: **147 passed, 1 skipped**, with 43 subtests. Independent review found no high/medium default bypass; residual TOCTOU, in-flight revocation, upload cleanup, OS isolation, and remote proxy limits remain documented. Receipt: `docs/audits/2027-v5/P7A.json`.
- **P7B is next, not complete.** Existing v2 helper is HMAC and has no production caller. Current image/video paths write v1 metadata in `app/roop/core.py`; API post-upscale/interpolation runs after that; `/api/output`, output listing, and media routes do not require verified final-byte receipts. P7B implementation must bind exact post-processing output bytes, make the signature/public-key trust status explicit, and gate completion/publication on a durable receipt.
- The P7B preflight also found stale manifest playbook anchors (P7B 984–995; actual heading 1052) and its mandatory test command does not exercise v2 production wiring. The manifest hash is pinned; do not edit it casually. Resolve the anchor and evidence-contract issue through a reviewed hash-chain change if required for honest binding.
- Full-suite release evidence is still red/stale: the last recorded non-GPU run was 9,559 passed, 52 failed, 4 errors, 132 skipped; it predates the latest edits. Do not call release-ready or claim GPU/clean-host/real-media validation.
- Current child-agent ceiling: **four**. At this checkpoint one bounded P7B crypto helper lane is active; check live status before assigning more.

---

# Live checkpoint — 2026-12-21T03:00:14Z (P7A still in progress; do not bind)

- Product code remains in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; handoff is `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. The root lenient playbook and handoff copy match at SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`.
- Validator currently accepts **31/42** stages through P6D, `next_stage=P7A`, with `errors=[]` and **121 warnings**. Those warnings include stale historical artifact hashes and unowned/mismatched changed paths; structural acceptance is not fresh re-verification of all 31 stages. P7A has no receipt yet.
- P7A fixes now include consent scope/revalidation and revocation, API origin/output-token protections, remote cleartext refusal with loopback-only proxy trust, still and animated GIF/WebP decode-limit checks, and cleanup of rejected source uploads. Review found two high-severity gaps: revocation can race render dispatch, and project revocation does not invalidate independent preview/sweep/upscale tokens. A deterministic race fix is in progress; project-linked preview revocation is still queued. The shared project restore loader now checks source and target decode limits before extraction/frame refresh; focused project-load/resume tests passed 3/3 and independent review confirmed the shared headless caller is covered. **Do not accept P7A until the high issues are fixed/tested and the complete surface has a current independent review**.
- Test evidence so far: required route/offline suite 35 passed (one dependency deprecation warning); broad backend threat run 244 passed, 3 skipped, 101 subtests passed, exit 0, but it predates the revocation-race fix and is provisional. A prior broad run crashed in ONNX Runtime because `test_preview_render_lockout` imported `roop.core` just to patch it; the test was corrected to inject a fake module, and its focused suite then passed 6/6. Keep the crash log as historical failure evidence.
- React render checks pass; the direct render-authorization check (omitted by the normal chain), lint, and build pass. Build has the existing 508.92 kB main-chunk advisory. These UI checks are current but will be rerun with the final P7A suite.
- Active agents are limited to four child agents. Current active lanes: revocation-race implementation and independent P7A re-review. Preserve all dirty work and never auto-claim unrelated stage paths.

## Next exact actions

1. Finish the revoke/start synchronization and deterministic regression; verify `stop_swap` cannot be reset or bypassed at the pipeline entry.
2. Tie preview sessions to durable project consent, invalidate them during project revocation, and reject new preview authorization while the durable grant is revoked; test preview, sweep, and upscale calls after revoke.
3. Project restore decode admission is implemented and focused tests passed; include it in the final rerun and verify no caller bypasses the shared loader.
4. Run the mandatory P7A route/offline command, expanded P7A backend set, React render checks plus direct authorization check, lint/build, `py_compile`, and `git diff --check` after the last edit.
5. Obtain a final read-only threat review. Record local-origin assumptions, self-attestation, proxy configuration, already-produced-output revocation limits, multipart aggregate-cap and OS decoder/egress limits honestly.
6. Replace stale `specs/P7A.lenient.json`, add the three manifest-required evidence records, bind only explicitly owned P7A paths with `claim_unowned_changes:false`, then verify validator `next_stage=P7B`.
7. Continue sequentially P7B, P7C, P7D, P8A–P8G. The current P7C read-only preflight found important actual update-path and rollback gaps; do not claim those fixed from the plan alone.

---

# Current checkpoint — 2026-12-20T23:32:07Z (PAUSED by Claude Code; 31/42 accepted; next P7A; full suite RED)

## Live update 2026-12-21T02:35:30Z — P7A resume in progress (do not bind yet)

- Product code stays in `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`; root handoff is `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF`. Current authoritative playbook and handoff copy both hash to `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`.
- Ledger remains **31/42 accepted; P7A is next**. The previous validator snapshot is stale. The old ledger top-level playbook hash is intentionally accepted alongside the lenient hash; manifest SHA stays `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.
- P7A fixes already made: project/queue consent revalidation and revocation, preview authorization and input binding, live-camera authorization, DNS-rebinding-resistant Origin handling, and token checks for `/outputs` and `/static/outputs`. Independent review found and prompted follow-up work on still-image decode ceilings and plaintext share-token transport; those two fixes and a final review are still pending.
- Latest P7A test evidence **before those two pending fixes**: required route/offline suite 35 passed, 0 failed, 0 skipped; expanded backend threat suite 130 passed, 1 skipped, 15 subtests, 0 failures. React render checks/lint/build passed after the earlier consent UI; rerun and persist all logs after final edits. Do not treat these provisional results as the final gate.
- The binder now supports `claim_unowned_changes:false`; the old P7A spec remains stale and must be replaced. Do not run it unchanged: it would auto-claim unrelated stage files. P7A required check IDs are `P7A.security-regressions`, `P7A.backend-threat-cases`, `P7A.threat-review`; required command ID is `P7A.security-tests`.
- Three child agents are currently active (still-image decode fix, share-mode transport boundary, and read-only P7B preparation); the user’s cap is **four active child agents maximum**. No stage receipt, commit, or push has been created for this active work. Preserve all dirty changes.
- Immediate next action: finish both pending fixes, rerun final P7A tests/logs, get independent review, write all three check artifacts, bind P7A with only explicitly owned paths, validate the ledger, then continue sequentially at P7B.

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


This is the live checkpoint. The paste-ready prompt is `NEXT_AGENT_PROMPT.md`. Everything below was checked against live files on 2026-12-21.

## Verified position

| Fact | Value | Evidence |
|---|---|---|
| Accepted stages | 31 of 42 (P0A-P6D) | `docs/audits/2027-v5/stage-ledger.json` (SHA-256 `bd57ec1361d2a9269c18d1ef4356c6ac5284b8c48dcc2f0a78097b3add2908f0`) |
| Validator | exit 0, valid=true, errors 0, warnings 94, next P7A | `logs/final/validator-live.json` |
| Validator file SHA-256 | `9107f2e30569683dc1de6e040e5d5f5911aca6f31b8c66fc07e356cad669b11f` | worktree `scripts/verification/validate_v5_stage_ledger.py` |
| Manifest SHA-256 (pinned in validator) | `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39` | `docs/audits/2027-v5/evidence/v5-stage-manifest.json` |
| Playbook (repo root) | lenient edition `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`, 690489 bytes | original strict `23165f0a...` kept in `backups-pre-lenient-playbook/` |
| Embedded oracles | 6 scripts, 105 tests, all exit 0 | `logs/final/oracles.log` (sha256 `3ad1293321f218824324c9533ec51fffbb8c98e3043254ed670c682eb65737e7`), run before any binding |
| Full non-GPU suite | **52 failed, 4 errors, 9559 passed, 132 skipped, 457 deselected, exit 1, 12:02** | `logs/final/full-suite-not-gpu.log` (sha256 `42b123d05431d69ee60c1a1c49fd1f17e489f5c2972101230d3579ce16ba7032`) |
| React gates | lint, types:check, test:render-checks (216 PASS), build, verify:offline: all exit 0 | `logs/final/npm_*.log` |
| React gates NOT run/unrunnable | typecheck, atier:check, verify:atier (no `typescript` package), test:e2e, npm ci | UNVERIFIED |
| Worktree | branch `feat/roop-ultimate-2027`, HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`, 768 changed/untracked paths, nothing committed | `git status --porcelain --untracked-files=all` |

## Per-pillar continuation (what is done, what is open, where to start)

"Bound" = receipt in the ledger. "Contract only" = module + tests exist but no production caller (AGENTS.md: not shipped).

| Pillar | Stages | State | Done (bound) | Open / start here |
|---|---|---|---|---|
| P0 Audit, hygiene, oracles, validator | P0A-P0D | **complete** | Audit, quality metrics, ledger validator, env gates. Older receipts show historic failed counts (git submodule exit 66, npm absent, typecheck absent); re-verified: `tests/test_core_import_surface.py` 6 passed, `app/tests/test_safe_paths.py -k "not Endpoints"` 13 passed | Nothing required. TypeScript still not installed. |
| P1 Models, install, assets | P1A-P1G | **complete** | Model admission + safe download, offline installer, safe archives, facesets, 3D geometry gate, source-gallery privacy | Re-run after fixes: stale AdaFace message guard fixed in 3 tests; faceset guard now expects `source_gallery.py` (P1G). Offline bundle text in `OFFLINE_BUNDLE.md` is unchanged and not re-verified. |
| P2 Detection, alignment, identity, ownership | P2A-P2D | **complete (with limits)** | Observation DTO, alignment, recognition namespaces, target lock/association, ownership receipt + hysteresis | **Contract only:** `ownership_receipt.py`, `ContactHysteresis`. Hard protection on the final output UNVERIFIED. P2C real calibration corpus absent: abstain/fail-closed stays. |
| P3 Swap, compositing, 3D | P3A-P3C | **complete (with limits)** | Swap contract + registry, protected compose algebra, route/capability registry, EngineAdapter ABC | **Contract only:** `validate_swap_output`, `compositor.protected_compose`, optional engines (CanonSwap/3DGS/DreamID-V = unavailable, UNREVIEWED). `engine3d_bridge_enabled` (default False) is read by no runtime path. |
| P4 Temporal, quality, source proof | P4A-P4C | **complete (with limits)** | Temporal contract (restart trigger), `QualityEvent`, quality lock tool | **Contract only:** `decide_temporal_step` (no caller), `QualityEvent` (no emitter). `P4C.QUALITY_LOCK.json` digests the working tree and goes stale on any listed-file change. |
| P5 UI (react-ui-v2) | P5A-P5F | **complete (with limits)** | Transactions, offline shell + skip link, 12 token-tier styles + deck, motion governor, two-step delete, pixel math, Model Center, Observatory, Recovery Desk, Review Desk, `snapshot_seq`, Python UI oracle (25 tests) | Styles are tokens not layout topologies; no kinetic/diagnostic instrumentation; Model Center has no install/repair; Review Desk has no per-frame data (endpoint does not exist); `toBacking/fitRect/imageToScreen` have no caller; 120-cell screenshot tour, e2e, typecheck NOT run. The P5F receipt was bound BEFORE the oracle port existed (its text still says "not produced"; evidence is `evidence/checks/P5F.UI_ORACLE.json`, the manifest id is `P5F.oracle-port` so the filename differs). |
| P6 Project, queue, review, export | P6A-P6D | **complete (with limits)** | `render_plan`, `queue_transitions`, `review_events`, `pts_rescale` (43 tests) | **All contract only.** Wiring contracts are in the receipts: `migrate_project` must NOT go in `project_io.load_project` as-is (it would reject today's project_version 0 files). |
| P7 Security, provenance, update, readiness | P7A-P7D | **NOT BOUND** | Code + tests exist (consent_record, decode-limit wiring in `POST /api/target/add_path`, provenance_v2, gen_sbom, readiness doc). Their own bundles pass (29). Manifest suites passed earlier: P7A 35, P7B 13, P7C 46, P7D integration 72 passed/2 skipped (re-run after the types fix) | Re-run manifest suites, then `bind_lenient.py` P7A, P7B, P7C. P7D waits on the full-suite blocker. Open consent entry points listed in the P7A spec. |
| P8 Portability, resources, S1-S4, release | P8A-P8G | **NOT BOUND** | Pure modules + 129 bundle tests pass; manifest suites passed earlier: P8A 90, P8B 127, P8C 167, P8D 132, P8E 191, P8F 160. `check_partition` is wired into `distributed_render.plan_chunks` (proved by patching the gate out: the corruption test then fails) | Re-run suites, bind P8A-P8F. GPU-marked suites (P8D, P8F) error at setup: UNVERIFIED. P8G: release decision doc generated; stage stays unbound until the full suite is green or fully attributed; run `--strict` once. |

## What to do next, in order

1. **Attribute the 52 full-suite failures** (see `BLOCKERS.md` and Section 6 of `NEXT_AGENT_PROMPT.md`). Nothing else is bindable that touches P7D/P8G until then.
2. Re-run the manifest suites for P7A-P8F once (`AUDIT_DIR=stage-audit-r3 ... tools/audit_stages.py`), regenerate specs (`tools/make_specs.py`; set `"dir"` in `specs/limits.json` if you use r3), bind in order with `tools/bind_lenient.py`.
3. P7D then P8G last. Regenerate `RELEASE_VERIFICATION.md`. Run the validator once with `--strict` and report.
4. Only then the wiring/gap work listed per pillar above.

## Evidence map

- Stage suites after the last pre-wiring edit: `logs/stage-audit-r2/<ID>.<command>.log` (P2D-P4C, P6A-P6D, P7*, P8*), new-contract logs `logs/stage-audit-r2/*.new-contract.log`.
- First audit of all 42 stages: `logs/stage-audit/` + `logs/stage-audit-summary.json`.
- Final gates: `logs/final/` (full suite, npm, validator, failing lists, release generation).
- P5 UI gate logs: `logs/p5/`. Binding specs: `specs/`. Backups taken before changing the validator or ledger: `backups-pre-lenient-playbook/`.
- Worktree evidence copied by the binder: `docs/audits/2027-v5/evidence/logs/<ID>-<gate>.log` with sha256 in each receipt.

## Changes made to existing files this session (all uncommitted; list is not exhaustive for earlier sessions)

`app/roop/ProcessMgr.py` (one loop-variable rename for an AST guard), `app/roop/compositor.py` (+`protected_compose`), `app/roop/applied_face.py`, `app/roop/face_contact.py`, `app/roop/temporal_generation.py`, `app/roop/engine3d/{capabilities,contracts}.py`, `app/settings.py` + `settings.schema.json` (+`engine3d_bridge_enabled`), `react-ui-v2/src/engine/types.generated.ts` (regenerated by `npm run types:export`), `app/api.py` (snapshot_seq on /api/progress and /api/preview; decode-limit helper), `app/roop/distributed_render.py` (+5 lines, partition gate), `app/roop/consent_record.py` (decode limits raised), `react-ui-v2/src/{App.jsx,engine/run.js,engine/studio.js,screens/Outputs.jsx,studio/preview/Loupe.jsx,fx/*,styles/app.css}`, `react-ui-v2/package.json`, `scripts/verification/validate_v5_stage_ledger.py` (lenient receipt mode), and tests `test_new_swap_models.py`, `test_swap_batch_equivalence.py`, `test_faceset_manager.py`, `tests/test_ui_v2_api_contract.py`. New modules/tests are listed in `CODE_CHANGES.md`.

---

# Historical checkpoint (2026-12-20T22:10:41Z, superseded) — kept for audit context only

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
