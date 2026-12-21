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
