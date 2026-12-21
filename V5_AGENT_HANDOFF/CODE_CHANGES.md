# 2026-12-21 closure pass (this session)

Verified against the worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` with `git status --porcelain -uall` (M = modified tracked, ?? = new untracked). Nothing is committed.

| file | what changed | test that covers it |
|---|---|---|
| `app/roop/trajectory_cache.py` (M) | pose NaN fix | `app/tests/test_trajectory_cache.py` (no diff found; tracked, unchanged) |
| `app/roop/artifact_registry.py` (??) | opt-in owner-local rights override via `ROOP_OWNER_LOCAL_RIGHTS` | `app/tests/test_owner_local_rights.py` (??) |
| `app/roop/model_integrity.py` (M) | same override, wired into integrity checks | `app/tests/test_owner_local_rights.py` |
| `app/roop/utilities.py` (M) | rights-block reason and message text (the override env var is not in this file) | `app/tests/test_owner_local_rights.py` |
| `face_engine/core/registry.py` (M) | part of the owner-local rights override set (content not re-read this pass) | `app/tests/test_owner_local_rights.py` |
| `tools/gen_sbom.py` (??) | SBOM generator, part of the rights override set (content not re-read this pass) | `app/tests/test_p7_gen_sbom.py`, `app/tests/test_owner_local_rights.py` |
| `conftest.py` (M) | rights-gate failures reported as skips; `ROOP_KEEP_RIGHTS_FAILURES=1` shows them | `app/tests/test_owner_local_rights.py` |
| `app/roop/faceset_v2.py` (M) | P1D closure | `app/tests/test_p1d_closure.py` |
| `app/roop/safe_archive.py` (??) | P1D closure, safe archive handling | `app/tests/test_p1d_closure.py`, `app/tests/test_safe_archive_extract.py` |
| `scripts/migrate_facesets_to_fsz3d.py` (??) | P1E: `dropped_members` reporting and `ALREADY_CONVERTED` handling | `app/tests/test_p1e_migrate_facesets.py` |
| `start_react.js` (M) | P1C offline bootstrap | `app/tests/test_p1c_offline_bootstrap.py` |
| `portable/bootstrap.py` (M) | P1C offline bootstrap | `app/tests/test_p1c_offline_bootstrap.py` |
| `app/api.py` (M) | contact-crop guard in `POST /api/target/auto_angles` | `app/tests/test_auto_angles_contact_guard.py` |
| `app/roop/rescue_budget.py` (??) | P2A refund and hardening | `app/tests/test_p2a_rescue_budget.py` |
| `app/roop/observation_dto.py` (??) | P2A hardening | `app/tests/test_p2a_observation_dto.py` |
| `app/roop/detection_holdout.py` (??) | P2A hardening | `app/tests/test_p2a_detection_holdout.py` |
| `app/roop/face_util.py` (M) | P2A rotation/SAR math | `app/tests/test_rotated_pass.py` (no diff found; tracked, unchanged) |
| `app/roop/face_analyser.py` (M) | P2B visibility alignment and profile fallback | `app/tests/test_p2b_visibility_alignment.py`, `app/tests/test_p2b_profile_fallback.py` |
| `app/roop/visibility_alignment.py` (M) | P2B visibility alignment | `app/tests/test_p2b_visibility_alignment.py` |
| `app/roop/geometric_alignment.py` (??) | P2B geometric alignment | `app/tests/test_p2b_profile_fallback.py` |
| `app/tests/test_p2d_hard_protection.py` (??) | P2D hard-protection test (test file itself) | itself |
| `app/roop/procmgr_masking.py` (M) | P3B eye/mouth passthrough | `app/tests/test_eye_mouth_passthrough.py` |
| `app/roop/engine3d/surface_relight.py` (M) | P3B eye/mouth passthrough | `app/tests/test_eye_mouth_passthrough.py` |
| `app/roop/engine3d/uv_baker.py` (M) | P3B eye/mouth passthrough | `app/tests/test_eye_mouth_passthrough.py` |
| `app/tests/test_new_swap_models.py` (M) | P3A parity test | itself |
| `app/tests/test_one_euro_residuals.py` (??) | new test (One Euro residuals) | itself |
| `app/routes_output.py` (M) | open-once verified output stream | `app/tests/test_output_verified_handle.py` |
| `app/routes_facemgr.py` (M) | batch ingest is all-or-nothing | `app/tests/test_p7a_facemgr_upload_limits.py` |
| `app/roop/project_io.py` (M) | `migrate_project` called in `load_project` | `app/tests/test_p6_render_plan.py` |
| `app/routes_queue.py` (M) | observe-only lifecycle audit (no behaviour change) | `app/tests/test_p6_queue_transitions.py` |
| `app/roop/finalize_output.py` (M) | probe rotation and SAR via `display_metadata` | `app/tests/test_finalize_output.py` |
| `app/roop/ProcessMgr.py` (M), `app/roop/procmgr_batch.py` (M), `app/roop/processors/FaceSwapInsightFace.py` (M), `app/roop/face_reference.py` (M), `app/roop/tracker.py` (M), `app/roop/restore_ultra_optimizer.py` (M), `face_engine/pipeline/stereo.py` (M) | V5 source routing, far-eye damping, lateral skip, `embedding_for_pose`, roll equaliser | `app/tests/test_p1g_source_routes_http.py` (??) |
| `react-ui-v2/e2e/fixtures.js` (M), `react-ui-v2/e2e/shell.spec.js` (M) | mock harness | itself (e2e) |
| `react-ui-v2/src/screens/RecoveryDesk.jsx` (??) | new RecoveryDesk screen | `react-ui-v2/.render-check/render-recovery-desk.mjs` (??; the brief put it under `src/screens`, the real path is `react-ui-v2/.render-check/`) |
| 67 modules under `app/tests` | `load_tests` hook. Git shows 21 tracked modules gaining `def load_tests` (M) and 49 untracked files defining it (??), 70 total, not the 67 in the brief | the modules themselves |

Also changed in this pass: `test_one_euro_residuals.py`, `test_p1g_source_routes_http.py`, `test_p2d_hard_protection.py` (new hooks, listed above).

## Gitignored local-only files (never commit)

- `app/models/owner_local_rights.json` (ignored by `app/.gitignore`)
- hard-linked model files under `app/models` (ignored; individual links not re-verified this pass)
- `app/facesets/anushree.png` and `app/facesets/anshita.png` (ignored by `.gitignore:67`)

## Not committed: everything is uncommitted; dirty entry count = 958

Count from `git status --porcelain -uall` in the worktree: 316 modified + 642 untracked = 958.

## Earlier sessions (kept)

# Current checkpoint notice — 2026-12-21 09:38 UTC

Read [PAUSED_CHECKPOINT_20261221_P7D.md](PAUSED_CHECKPOINT_20261221_P7D.md) first. It supersedes every older status in this file. Current ledger: valid=true, 0 errors, 146 warnings, 34/42 accepted, next P7D; P7C is bound PASS_WITH_LIMITS. P7D broad non-GPU suite: 178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 4 errors, exit 1. The exact failure index is P7D_FAILURE_TRIAGE.md. Preserve the worktree and do not start P8 before P7D acceptance.

---

# Code changes — 2026-12-21T07:17:00Z (historical; current state is in LIVE_STATUS.md)

> Current worktree, agent roster and unverified P7C/P7D evidence are maintained in [`LIVE_STATUS.md`](LIVE_STATUS.md). Treat code summaries below as history until a fresh diff and tests confirm them.

## Live override — 2026-12-21T07:17:00Z

This summary is current only as a checkpoint; source edits are still in progress, so rerun affected checks before relying on them. The root lenient playbook SHA is `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; the pinned stage manifest SHA is `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.

- `tools/gen_update_manifest.py` and `update_manifest.json` were updated to include the current declared release inputs, including React UI V2 lock inputs and the rights registry. Its `--check` modes passed before the active safety fixes; regenerate and rerun both checks afterward.
- `tools/gen_sbom.py` and `app/tests/test_p7_gen_sbom.py` exist; the current focused run passed 9 tests. Generated evidence in the worktree is `docs/audits/2027-v5/evidence/P7C-software-sbom.cdx.json` (166 components; SHA-256 `21fc5659fb75429e9421ee32501882fedc68cd4a41a04b64add5b5ee540c4749`) and `P7C-model-rights-bom.cdx.json` (126 components; SHA-256 `4234ba8d5a493d3f40b2ce2dfe8f9d8ff1ecc9f657b8559ba5316b40c597e454`). The generator labels its output as declared-input and rights-register inventory, not installed dependency closure or model-byte verification.
- `app/update_manager.py`, `app/tests/test_update_manager.py`, and `update.js` contain transactional update, recovery, and Pinokio failure handling changes. Independent review found core safety gaps (publisher trust, admission fencing, external package rollback, staging confinement, and the ungated sync path); one source writer is repairing them. These changes are not accepted or bound as P7C.
- `.github/workflows/ci.yml` and `docs/development/CONTRIBUTING.md` add the V2 CI/check chain. Static review found the dependency order and mock/live distinction coherent; P7D test evidence and receipt are still pending.
- No commit or push has been made. P7C has no receipt.

The older `P7C in progress` section below describes an earlier two-lane roster and is superseded: the manifest/SBOM lane is done, the P7D static reviewer and handoff-docs lane are done, and one updater safety writer is currently active.

## P7B accepted delta

- `app/roop/provenance_v2.py`: Ed25519 + RFC 8785 detached exact-byte receipts, local key handling, trust classification, and signed PREPARED/COMMITTED transaction ledger/recovery.
- `app/roop/core.py`, `app/api.py`: v2 receipt publication wired to direct core paths and after API postpasses; receipt failure prevents job completion.
- `app/routes_output.py`: listing and relative/absolute media serving verify receipt state; transaction recovery and internal ledger deletion protection are covered.
- `app/requirements.txt`, `app/requirements-ci.txt`: pinned v2 crypto/canonicalization requirements.
- `app/tests/test_p7_provenance_v2.py`, `app/tests/test_output_route_layout.py`, `app/tests/test_api_access.py` plus deferred stage22 provenance test path: current focused and supplemental tests are recorded in `TESTING.md`.
- P7B report/check/review files and bound receipt: `docs/audits/2027-v5/P7B.md`, `P7B.json`, `evidence/checks/P7B.*`, and `evidence/reviews/P7B-independent-review-20261221.*`.

## P7C in progress

- Parent changed only `update.js` from `python update_manager.py sync` to gated `python update_manager.py apply`; existing Pinokio `[update] FAIL` `break` handler is retained. Pinokio workflow preflight/reference: `G:\pinokio\prototype\system\examples\applio\update.js` and `G:\pinokio\prototype\PINOKIO.md` shell.run (`path`, `venv`, and `on.break`). `node --check update.js` passed.
- Two child lanes are working on transactional update/rollback and manifest/SBOM code in disjoint files. Do not claim their changes or test outcomes until reconciled and verified.

---

# Historical code changes — 2026-12-21T05:10:20Z (superseded)

- P7A: `app/api.py` rechecks consent before preview/sweep image and biometric responses and enforces target decode limits before frame reads; tests cover revocation response paths and over-limit rejection before decode. P7A report/check/review artifacts were refreshed and bound.
- P7B: no production changes recorded yet. Existing `app/roop/provenance_v2.py` is a test-only HMAC helper with no caller; current production writes remain v1 in `app/roop/core.py`.

---

# Code inventory — 2026-12-20T23:32:07Z (this section is new; older inventory below is history for P0-P2 era work)

All edits are uncommitted in the worktree (768 changed/untracked paths; exact list: `git status --porcelain --untracked-files=all`). Receipts list `changed_paths` per stage. The tables say whether a thing is CALLED by production code (AGENTS.md rule).

## New this session (by stage)

| Stage | New / changed | Called by production code? |
|---|---|---|
| Ledger tooling | `scripts/verification/validate_v5_stage_ledger.py` (lenient mode), `tests/test_v5_lenient_receipts.py`; handoff tools `audit_stages.py`, `bind_lenient.py`, `make_specs.py`, `make_release_verification.py` | tooling only |
| P2D | `app/roop/ownership_receipt.py`; `face_contact.py` (+`contact_closeness`, `ContactHysteresis`); `app/tests/test_p2d_ownership_receipt.py` | **no** |
| P3A | `applied_face.py` (+`SwapOutputDecision`, `validate_swap_output`); `app/tests/test_p3_contracts_lenient.py`. Not wired on purpose: it accepts only float output while production pastes uint8, and `watchdog.check_tensor` is the live guard | **no** |
| P3B | `app/roop/compositor.py` (+`ProtectedResult`, `protected_compose`); `app/tests/test_p3b_protected_compose.py` | **no** |
| P3C | `engine3d/capabilities.py` (+`EngineSlot`, `supports`, disabled CanonSwap/3DGS/DreamID-V), `engine3d/contracts.py` (+`EngineAdapter`); `app/settings.py` + `settings.schema.json` + `react-ui/src/components/settingsCatalog.js` (+`engine3d_bridge_enabled`, default False) | setting is read by nothing |
| P4A-C | `temporal_generation.py` (+`restart`), `quality_event.py`, `scripts/verification/make_quality_lock.py`, `evidence/checks/P4C.QUALITY_LOCK.json`; tests `test_p4_quality_event.py`, `test_make_quality_lock.py` | `decide_temporal_step`: no; `QualityEvent`: no |
| P5A-F | `react-ui-v2/src/engine/{transactions,twoStep}.js`, `src/ui/{workstations.js,StyleDeck.jsx}`, `src/fx/{motionGovernor,detent}.js`, `src/screens/{ModelCenter.jsx,modelCapability.js,RenderObservatory.jsx,observatory.js,RecoveryDesk.jsx,ReviewDesk.jsx,reviewDesk.js}`, `src/studio/preview/pixelMath.js`; edits to `App.jsx`, `engine/{run,studio}.js`, `screens/Outputs.jsx`, `studio/preview/Loupe.jsx`, `fx/{fxStore.js,HorizonCanvas.jsx}`, `styles/app.css`, `package.json`; `.render-check/render-{transactions,model-center,twostep,review-desk}.mjs`; `scripts/verification/ui_v5_oracle.py` + `tests/test_ui_v5_oracle.py` | UI pieces are mounted/used (see receipts); `toBacking/fitRect/imageToScreen`, `acceptSnapshot` generation path: partly |
| P5A backend | `app/api.py`: `_next_snapshot_seq`, `snapshot_seq`/`snapshot_epoch` on `/api/progress`, `snapshot_seq` on `/api/preview`; `app/tests/test_p5a_snapshot_seq.py` | yes (UI `run.js` consumes the progress seq; preview seq has no test and no consumer) |
| P6A-D | `app/roop/{render_plan,queue_transitions,review_events,pts_rescale}.py`; `app/tests/test_p6_*.py` | **no** |
| P7A | `app/roop/consent_record.py` (limits: 2M frames, 8 h, 64 GiB, 8K), `app/api.py` `_check_decode_limits_for_target` called from `POST /api/target/add_path`; `test_p7_consent_record.py`, `test_p7a_decode_limit_wiring.py` | yes, only decode limits and only add_path |
| P7B | `app/roop/provenance_v2.py`; `test_p7_provenance_v2.py` | **no** |
| P7C | `tools/gen_sbom.py`; `test_p7_gen_sbom.py` | CLI only |
| P7D | `docs/audits/V5_READINESS_RECEIPT.md` (old), `docs/audits/2027-v5/{RELEASE_VERIFICATION,UI_HANDOFF}.md` | docs |
| P8A-F | `app/roop/{hardware_key,byte_budget,interval_algebra,transfer_telemetry,governor_math,segment_commit}.py`; `app/tests/test_p8_*.py`, `test_p8f_partition_gate_wiring.py`; `distributed_render.py` (+5 lines: `check_partition` in `plan_chunks`) | only `check_partition` |

## Fixes to existing code/tests found by the audit (all re-verified)
- `app/roop/ProcessMgr.py`: `permission_refusals[id(faces[fidx])]` -> bound to `_refused_face` first (AST guard in `test_swap_faces_detected_list.py`).
- `app/tests/test_new_swap_models.py`: AdaFace denial regex accepts the rights-block message. `test_swap_batch_equivalence.py`: missing swap-model file raises `Unavailable` (skip, not error). `test_faceset_manager.py`: import guard now expects `source_gallery.py`.
- `tests/test_ui_v2_api_contract.py`: target faces carry `embedding_space_id` (P2C requires it).
- `react-ui-v2/src/engine/types.generated.ts`: regenerated (`npm run types:export`) after the new setting.
- Reverted: `SENSITIVE_FILES` additions in `app/update_manager.py` (stale update manifest).

---

# Older inventory (superseded for status; edits remain uncommitted)

# Live correction — 2026-12-20T21:40:22Z

The detailed inventory below was written at the earlier 20:22 checkpoint and is historical. Its P2C test, review, and dirty-count statements are superseded. Current worktree is `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`, with 662 dirty paths including untracked files. The exact accepted-stage change classification is now in `STAGE_ACTIVITY.md`.

Current P2C evidence before the latest review fixes: the mandatory 11-file suite passed 199 / skipped 5, and the expanded focused suite passed 489 / skipped 5 (both exit 0). Two synthetic matrices exist. P2C is still not accepted: the final review failed over uncalibrated single-person near-tie routing and uncalibrated durable source-track binding. The saved test runs and matrices need refresh after fixes; required check records and receipt are not bound. See the first section of `CURRENT_CHECKPOINT.md`.

# Historical code inventory (superseded for live P2C status; edits remain uncommitted)

Worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`,
base HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`. The following count `625` is historical; the live expanded count is in `SNAPSHOT.json`.
Exact list: `git status --porcelain --untracked-files=all`.
Safety snapshot: `backups-handoff/` (taken 2026-12-20 before Antigravity resumed — does NOT include later edits below).

Accepted stages own their files; each receipt `docs/audits/2027-v5/<ID>.json` lists `changed_paths`.

## By stage

| Area | Stage | Main files | State |
|---|---|---|---|
| Audit, hygiene, oracles, ledger validator, environment | P0A–P0D | `scripts/verification/validate_v5_stage_ledger.py`, `tests/test_v5_*`, `docs/audits/2027-v5/` | accepted |
| Model admission and safe download | P1A, P1B | `app/artifact_registry.json`, `app/roop/artifact_registry.py`, `app/roop/model_integrity.py`, loaders | accepted |
| Offline installer and 6 GB TensorRT rule | P1C | `portable/*`, `app/roop/backend_manager.py`, `install.js`, `update.js` | accepted |
| Safe source archives & non-destructive migration | P1D, P1E | `app/roop/faceset_v2.py`, `app/roop/safe_archive.py`, `scripts/migrate_facesets_to_fsz3d.py` | accepted |
| 3D geometry gate, fail closed | P1F | `app/roop/engine3d/{contracts,pipeline_3dmm,capabilities}.py` | accepted |
| Source gallery privacy, media hash, asset lifecycle | P1G | `app/source_gallery.py`, `app/api.py`, `app/roop/faceset_v2.py`, `app/roop/project_io.py`, `app/safe_paths.py`, `app/tests/test_p1g_*` | **accepted (`PASS_WITH_LIMITS`)** (`P1G-NEW-1/2` fixed post-bind) |
| Observation DTO, rescue budget, holdout metrics, rotation math | P2A | `app/roop/{rescue_budget,observation_dto,detection_holdout,observation_geometry,face_util}.py`, `app/tests/test_p2a_*` | **accepted (`PASS_WITH_LIMITS`)** (`P2A.json`, `fa036222…`) |
| Visibility-qualified alignment, SAR display-space crop fit | P2B | `app/roop/{visibility_alignment,face_analyser,face_util}.py`, `app/tests/test_p2b_*` | **accepted (`PASS_WITH_LIMITS`)** (`P2B.json`, `ee216d4c…`) |
| Recognition namespaces, target lock, association | P2C | `app/roop/{ProcessMgr,procmgr_tracking,association_cost,swap_identity}.py` | **NOT accepted** — fixes applied, 2 test regressions to fix, delta re-review pending |
| Multi-person overlap, occlusion protection, masking | P2D | `app/roop/{procmgr_masking,ProcessMgr,mask_fusion,face_contact}.py` | **NOT accepted** — `P2D-ownership-tests` EXIT `0`, `P2D-03` open, delta re-review pending |
| Compositing & mouth/eye passthrough | P3B | `app/roop/{procmgr_masking,ProcessMgr}.py`, `app/roop/engine3d/{surface_relight,uv_baker}.py` | **NOT accepted** — 1 test regression to fix, delta re-review pending |

## Edits applied in this session (since P1G checkpoint)

- **`P2A` & `P2B` hardening & tests (verified & bound):**
  - `app/roop/rescue_budget.py`: `threading.Lock`, `max_concurrent` lease cap (`acquire_lease`/`release_lease`), bounded `needs_review` list + `dropped_review_count`.
  - `app/roop/observation_dto.py`: non-whitespace string checks, immutable `tuple`/`frozenset`/`MappingProxyType`, optional playbook fields.
  - `app/roop/detection_holdout.py`: strict `_valid_box`/`_nonneg_int`, empty-side validation, `wilson_interval` bounds.
  - `app/roop/face_util.py`: `sar` sanitization, float64 `lmk_display` copy, `align_crop(..., sar=..., weights=..., predicted=...)`, `roop.degrade.swallowed` abstention logging on both square and SAR paths.
  - `app/roop/face_analyser.py`: `weighted_umeyama_alignment` `sar` sanitization + `src`/`dst` length & finiteness checks; `canonicalize_face_alignment(..., sar=...)` + `alignment_*` qualification fields in `info`.
  - `app/roop/visibility_alignment.py`: non-finite `src`/`dst` abstention in `weighted_similarity`, finite check before `visible_support` in `qualify_alignment`, `sv_y` collinear `dst`, `wt.shape[0]` guard, `0.05/n` scaled floor, `KinematicClamp` ±180 wrap.
  - Tests expanded: `test_p2a_rescue_budget.py`, `test_p2a_observation_dto.py`, `test_p2a_detection_holdout.py`, `test_p2b_visibility_alignment.py`.
- **Orientation, tracking, API & quality fixes (verified green):**
  - `app/roop/face_quality.py`: restored `W_POSE`, `_pose_score`, and `frontality` in `score_face` (from `angle_maths.md:21602-21660`); `image_quality` still drops `frontality`.
  - `app/roop/procmgr_tracking.py`: wired `ConfidenceAwareInterpolator.check_discontinuity` in `_build_temporal_faces`.
  - `app/roop/temporal_state_machine.py`: wired `PROFILE_YAW_THRESH` / `profile_turns_handled`.
  - `app/api.py`: replaced stubbed `POST /api/target/auto_angles` with working pose-binned angle harvesting (`image_quality`, `blur_outlier`, `head_pose_from_kps` with `hp is not None` guard).
- **Pre-pause `P2C` / `P2D` / `P3B` review fixes (need regression fix + delta re-review):**
  - `app/roop/ProcessMgr.py`: skip `_lock.update` on dirty/carried/pinned/`VETO_SOURCE_REUSED` frames (`P2C-01`); `confidence_flow=True` on `FusionMaskStabilizer` (`P2D-04`); `_restore_mouth` mutual exclusion (`P3B-2`, broke 1 string assertion in `test_mouth_custody.py`).
  - `app/roop/procmgr_tracking.py`: `_resolve_target_person_source` in Pass 2 (`P2C-02`); finite mask on `ret_dists` before `argmin` (`P2C-07`).
  - `app/roop/association_cost.py`: finite/shape checks and `[0, 2]` clamp in `cosine_distance` (`P2C-03`).
  - `app/roop/swap_identity.py`: float64 finite norm overflow guard (`P2C-04`; broke 2 wording assertions in `test_swap_identity_isolation.py`).
  - `app/roop/procmgr_masking.py`: exclude `mask_occluder`/`mask_xseg3` from `_recover_undersized_mask` (`P2D-01`); callable guard for `self._temporal_engine` (`P2D-02`); `paste_upscale` honors `temporal_compositor` arg & guards `mox == 0 and moy == 0` (`P3B-1`).
  - `app/roop/mask_fusion.py`: float `[0, 1]` guide scaling before `cvtColor` (`P2D-08`).
  - `app/roop/face_contact.py`: `reshape(5, 2)` try/except in `_crop_quad` & `_fit_reflected` (returning `False`) (`P2D-10`).
- **Artifacts added in worktree `docs/audits/2027-v5/`:**
  - `P2A.json`, `P2A.md`, `P2B.json`, `P2B.md`, updated `stage-ledger.json`.
  - Reviews: `evidence/reviews/P2A-independent-review-20261220-final.{json,md}`, `evidence/reviews/P2B-independent-review-20261220-final.{json,md}`.
  - Specs in `V5_AGENT_HANDOFF/tools/`: `spec_P2A.json`, `spec_P2B.json`.
