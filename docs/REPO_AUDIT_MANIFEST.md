# Roop Ultimate — Full Repository Audit & Remediation Manifest

**Audit Date:** 2026-12-16  
**Audited HEAD:** `019c14d` (`origin/main`: `refactor(swap): erase angle math and stabilization/flicker code, archive in angle_maths.md`)  
**Mode:** Strictly Read-Only Audit (no existing files modified, moved, or deleted; branches untouched beyond `git fetch --all --prune`).

---

## Executive Summary & Critical Findings

1. **Immediate Runtime Regression on `HEAD` (`019c14d`):**
   - `app/roop/procmgr_batch.py:96-104` still imports `_MAX_STAB_WARMUP` and `StreamingStabilizationHistory` from `roop.ProcessMgr`, both of which were deleted in `019c14d`. Any video render entering `ProcessMgr.run_batch_inmem()` will raise `ImportError` immediately.
   - `app/roop/face_bank.py:400` executes `from roop.api_state import new_target_reference_face_id` (module does not exist; `new_target_reference_face_id` lives in `app/target_person_state.py`), and lines `:394, :413` import nonexistent `roop.ui_globals` / `roop.util`.
   - `app/roop/trajectory_cache.py:202` fills `pose` (`yaw, pitch, roll`) with `np.nan` because `head_pose.py` was deleted.
2. **Broken Test Suite (`pytest --collect-only`):**
   - In `ROOP_TEST_LIGHT=1`, `pytest --collect-only -q` aborts with **25 collection errors** (3,815/3,819 collected, exit code 2) due to `test_*.py` files importing deleted modules (`roop.orientation`, `roop.one_euro`, `roop.one_euro_vec`, `roop.face_3d_recon`, `roop.procmgr_stabilization`, `roop.stab_dedup`, `roop.temporal_*`, `roop.geometric_alignment`, `roop.processors.frame.temporal_stabilizer`).
   - Across the entire repo, **90 non-production `.py` files** (tests, probes, tools, scripts) have unresolved AST imports pointing to deleted modules.
3. **Branch Hygiene Risk:**
   - **All 25 non-`main` branches** (across 27 total local/remote refs: 16 local + 11 remote, where `main` and `origin/main` share `019c14d`) still contain **5 to 29** of the 29 deleted angle/stabilization files. Merging any of them into `main` would resurrect erased subsystems.
   - Only **2–3 narrow commits** are genuine `CHERRY-PICK` candidates (`8dd704b` CI UI v2 gates, `0c12bf2` VFR segment join average-fps probe, and optionally `cde7138` ConvTranspose GPU rewrite if asymmetric ConvTranspose CPU fallback persists).
4. **Dead / Shadow Architecture:**
   - The sole authoritative batch/preview render owner is `api.py` / `core.py` -> `ProcessMgr` (`ProcessMgr.py`, `procmgr_batch.py`, `procmgr_tracking.py`, `procmgr_masking.py`, `procmgr_color.py`, `procmgr_merger.py`, `procmgr_tiling.py`, `procmgr_runtime.py`).
   - Multiple parallel "optimized/next-gen" loops (`vectorized_pipeline.py`, `hardware_streamer.py`, `video_io_optimizer.py`, `unified_runtime_scheduler.py`, `inference_optimizer.py`, `optimized_trt_engine.py`, `core/fused_postprocess.py`, `processors/face_swapper.py`, `processors/frame/*` legacy wrappers) have **0 production callers**.

---

## 1. Branch Disposition Table

All 27 local and remote branch refs (16 local + 11 remote, excluding `origin/HEAD -> origin/main`; `main` and `origin/main` share `019c14d`, yielding 26 table rows) audited against `origin/main` (`019c14d`) after `git fetch --all --prune`.

> **29 Deleted Files Guardrail (`019c14d`):**  
> - **15 Pose / Geometry / Angle files:** `app/roop/angle_portfolio.py`, `app/roop/dense_warp.py`, `app/roop/face_3d_recon.py`, `app/roop/face_frontalize.py`, `app/roop/face_matte.py`, `app/roop/geometric_alignment.py`, `app/roop/head_pose.py`, `app/roop/nonfrontal.py`, `app/roop/orientation.py`, `app/roop/pose_quality.py`, `app/roop/pose_source_selector.py`, `app/roop/profile_feather.py`, `app/roop/source_portfolio.py`, `app/roop/stage0_preflight.py`, `app/routes_angle_scan.py`.  
> - **14 Anti-Flicker / Stabilization / Temporal files:** `app/roop/mask_fusion.py`, `app/roop/one_euro.py`, `app/roop/one_euro_vec.py`, `app/roop/processors/frame/temporal_stabilizer.py`, `app/roop/procmgr_stabilization.py`, `app/roop/stab_dedup.py`, `app/roop/temporal_color.py`, `app/roop/temporal_compositing.py`, `app/roop/temporal_identity.py`, `app/roop/temporal_occlusion.py`, `app/roop/temporal_quality.py`, `app/roop/temporal_smoother.py`, `app/roop/temporal_stabilizer.py`, `app/roop/temporal_state_machine.py`.

| Branch (Local / Remote) | Tip SHA | Last Commit Date | Ahead / Behind vs `origin/main` | `git diff --stat origin/main...<branch>` Summary | 29 Deleted Files Present | Disposition | Action / Cherry-Pick SHAs |
|---|---|---|---|---:|---:|---|---|
| `main` (`origin/main`) | `019c14d` | 2026-12-16 14:32 | `0 / 0` | — | **0 / 29** | **KEEP** | Authoritative trunk. Fix `procmgr_batch.py:96-104`, `face_bank.py:400`, broken tests. |
| `perf/pipeline-optimization` | `8dd704b` | 2026-12-15 01:05 | `1 / 2` | `1 file changed, 26 insertions(+)` | **29 / 29** | **CHERRY-PICK** | Cherry-pick **`8dd704b`** (`ci: run the React UI v2 static, build and offline gates` in `.github/workflows/ci.yml`), then delete branch. **DO NOT MERGE** (29/29 deleted files). |
| `segment-vfr-join-fps` | `0c12bf2` | 2026-11-22 01:00 | `59 / 113` | `540 files changed, 514981 insertions(+), 5397 deletions(-)` | **26 / 29** | **CHERRY-PICK** | Cherry-pick **`0c12bf2`** (`fix(segment): probe the average frame rate for join durations` — `app/roop/segment_output.py` on `main` still lacks `avg_frame_rate` probe) + **`cde7138`** (see below) if needed; then tag & delete. **DO NOT MERGE**. |
| `backup/pre-rewind-2026-11-24-8093a54` | `8093a54` | 2026-11-24 21:30 | `80 / 113` | `623 files changed, 523815 insertions(+), 5762 deletions(-)` | **26 / 29** | **CHERRY-PICK** | Pre-rewind superset of `backup/old-local-main-6e04061` & `stage4..6`. Cherry-pick **`0c12bf2`** (VFR join fps) and evaluate **`cde7138`** (`perf(cuda): rewrite asymmetric ConvTranspose` -> `app/roop/onnx_cuda_safe.py`) & **`03fb03a`** (`feat(audit): production readiness hardening, queue shutdown`); `a5a9c20` writer lifecycle fix is already on `main`. Tag & delete after. **DO NOT MERGE**. |
| `roop3d/stage01-isolated` | `9a0f5d5` | 2026-10-30 16:06 | `1 / 113` | `53 files changed, 9387 insertions(+), 158 deletions(-)` | **25 / 29** | **KEEP** (quarantined) | Isolated Stage 01 `roop_3d/` service scaffold (`9a0f5d5`). Keep only if `roop_3d` work continues; **must rebase onto `019c14d` or cherry-pick `9a0f5d5`** before any merge (holds 25/29 deleted files). |
| `origin/perf/pipeline-optimization` | `4404191` | 2026-12-15 01:05 | `0 / 2` | `0` ahead (ancestor of `main`) | **29 / 29** | **TAG_AND_DELETE** | Fully merged into `origin/main` (`4404191` is in `main` log). Stale remote ref holding pre-`019c14d` tree. |
| `origin/perf/sustained-throughput` | `904a5cc` | 2026-12-12 04:31 | `0 / 16` | `0` ahead (ancestor of `main`) | **26 / 29** | **TAG_AND_DELETE** | Fully merged into `origin/main` (`904a5cc` is in `main` log). |
| `perf/sustained-throughput` | `e6f6941` | 2026-10-12 04:36 | `0 / 247` | `0` ahead (ancestor of `main`) | **20 / 29** | **TAG_AND_DELETE** | Fully merged ancestor of `origin/main`. |
| `safe1` | `a7eb4cf` | 2026-10-16 23:19 | `0 / 220` | `0` ahead (ancestor of `main`) | **20 / 29** | **TAG_AND_DELETE** | Fully merged ancestor of `origin/main`. |
| `stage7-speed-measurements` | `599e257` | 2026-12-07 21:05 | `0 / 56` | `0` ahead (ancestor of `main`) | **26 / 29** | **TAG_AND_DELETE** | Fully merged ancestor of `origin/main` (`origin/stage7-speed-measurements` already `: gone`). |
| `origin/claude/gracious-bardeen-29obyc` | `8c10e91` | 2026-09-29 22:03 | `0 / 350` | `0` ahead (ancestor of `main`) | **17 / 29** | **TAG_AND_DELETE** | `8c10e91` is an ancestor of `origin/main`. Duplicate Claude worktree branch. |
| `origin/claude/sharp-thompson-noif69` | `8c10e91` | 2026-09-29 22:03 | `0 / 350` | `0` ahead (ancestor of `main`) | **17 / 29** | **TAG_AND_DELETE** | Identical tip `8c10e91`; ancestor of `origin/main`. |
| `origin/claude/sleepy-wozniak-nanc0r` | `8c10e91` | 2026-09-29 22:03 | `0 / 350` | `0` ahead (ancestor of `main`) | **17 / 29** | **TAG_AND_DELETE** | Identical tip `8c10e91`; ancestor of `origin/main`. |
| `backup/old-local-main-6e04061` | `6e04061` | 2026-11-22 15:45 | `64 / 113` | `556 files changed, 516921 insertions(+), 5454 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Strict ancestor of `backup/pre-rewind-2026-11-24-8093a54`; pre-rewind local main snapshot. **DO NOT MERGE**. |
| `backup/stage7-before-reset-2026-11-24` | `e68d9fe` | 2026-11-24 02:35 | `77 / 113` | `615 files changed, 522793 insertions(+), 5507 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Strict ancestor of `backup/pre-rewind-2026-11-24-8093a54`. **DO NOT MERGE**. |
| `verification-suite-2026-11-17` | `27fb8e1` | 2026-11-19 01:22 | `39 / 113` | `389 files changed, 488102 insertions(+), 3677 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Strict ancestor of `backup/pre-rewind-2026-11-24-8093a54`. **DO NOT MERGE**. |
| `swapper-contract-vram-side` | `7fd6c58` | 2026-11-22 00:37 | `57 / 113` | `536 files changed, 514502 insertions(+), 5390 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Ancestor of `backup/pre-rewind-2026-11-24-8093a54`; `swapper_contract.py` already on `main`. **DO NOT MERGE**. |
| `pose-restorer-lighting-bands` | `0a2d3b7` | 2026-11-22 00:45 | `58 / 113` | `539 files changed, 514892 insertions(+), 5390 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Ancestor of `backup/pre-rewind-2026-11-24-8093a54`; relies on pose yaw/pitch angles erased in `019c14d`. **DO NOT MERGE**. |
| `stage4-mask-coverage-diagnostics` | `a9bd98c` | 2026-11-22 20:22 | `65 / 113` | `560 files changed, 517392 insertions(+), 5454 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Ancestor of `backup/pre-rewind-2026-11-24-8093a54` (diagnostic snapshot). **DO NOT MERGE**. |
| `stage5-identity-measurements` | `f5f76c7` | 2026-11-22 23:30 | `66 / 113` | `561 files changed, 517520 insertions(+), 5454 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Ancestor of `backup/pre-rewind-2026-11-24-8093a54`. **DO NOT MERGE**. |
| `stage6-temporal-stability` | `4609610` | 2026-11-23 01:16 | `67 / 113` | `563 files changed, 517629 insertions(+), 5457 deletions(-)` | **26 / 29** | **TAG_AND_DELETE** | Ancestor of `backup/pre-rewind-2026-11-24-8093a54`; temporal stability erased in `019c14d`. **DO NOT MERGE**. |
| `origin/backup/pre-tensorrt-optimization-20260828` | `1cae1de` | 2026-08-28 01:24 | `157 / 351` | No merge base (pre-reset history) | **5 / 29** | **TAG_AND_DELETE** | Historical 2026-08-28 checkpoint before master reset. **DO NOT MERGE**. |
| `origin/perf-overhaul` | `57d0287` | 2026-09-03 01:42 | `283 / 351` | No merge base (pre-reset history) | **10 / 29** | **TAG_AND_DELETE** | Historical 2026-09-03 UI/perf branch before master reset. **DO NOT MERGE**. |
| `origin/feature/phase1-angle-math` | `2849dd8` | 2026-09-04 01:13 | `316 / 351` | No merge base (pre-reset history) | **10 / 29** | **TAG_AND_DELETE** | Historical 2026-09-04 branch; angle math intentionally erased in `019c14d`. **DO NOT MERGE**. |
| `origin/feature/phase7-identity-matching` | `66d9e6d` | 2026-09-05 05:35 | `351 / 351` | No merge base (pre-reset history) | **11 / 29** | **TAG_AND_DELETE** | Historical 2026-09-05 branch before master reset. **DO NOT MERGE**. |
| `origin/sanitize-personal-data` | `eb162f3` | 2026-09-22 23:08 | `554 / 351` | No merge base (pre-reset history) | **12 / 29** | **TAG_AND_DELETE** | Historical 2026-09-22 branch (`routes_queue.py` / `BatchSwap.jsx` rewritten later on `main`). **DO NOT MERGE**. |

---

## 2. Safe-to-Delete Junk & Orphan Table (with 0-Live-Route / 0-Import Proof)

### 2A. Root & App Junk / Stubs / Deprecated Relics
| Path | Size | AST / Text Reference Proof | Verdict |
|---|---:|---|---|
| `app/--help` | 173,040 B | 0 Python imports; accidentally dumped `FastAPI`/`help()` stdout text file | **SAFE TO DELETE** |
| `app/docs/screenshot.png` | 3,549,458 B | 0 references in `app/`, `react-ui/`, `react-ui-v2/`, `docs/` (only listed in `roop_3d/audit/protected_paths.json:847`) | **SAFE TO DELETE** |
| `angle_maths.md` | 1,371,356 B (26,474 lines) | 0 code/doc references; static archive of the 29 files erased in `019c14d` | **ARCHIVE / MOVE TO EXTERNAL OR `docs/archive/`** (keep only if desired as reference) |
| `app/setup_3drecon.py` | 1,366 B | 0 Python importers; 0 JS/CLI callers; obsolete `use_3d_recon` dependency installer (`roop/face_3d_recon.py` deleted) | **SAFE TO DELETE** |
| `app/legacy_ui_check.py` | 4,548 B | 0 Python importers; **ONLY** invoked by deprecated `start_legacy.js:25` for frozen `app/ui/` | **KEEP ONLY WHILE `start_legacy.js` EXISTS** (delete when `app/ui/` is removed) |

### 2B. Production-Folder Harnesses & Audit Relics (`app/roop/`, `app/roop/benchmark/`)
| Path | Prod Importers | Test / Script Importers | Verdict & Proof |
|---|---:|---:|---|
| `app/roop/benchmark/stage0_harness.py` | **0** | 3 (`scripts/benchmarks/run_stage0_benchmark.py:33`, `tests/test_stage0_benchmark.py:39`, `app/tests/test_exception_visibility.py:88`) | **SAFE TO DELETE / MOVE TO `scripts/benchmarks/`** — 0 live route callers; also broken at `:297` (`from roop.bench import _sync_to_config_yaml` missing) |
| `app/roop/benchmark/quality_metrics.py` | 1 (`stage0_harness.py:67`) | 4 (`test_stage0_benchmark.py`, `test_phase16_final_quality_gate.py`, `test_quality_regression.py`, `tools/benchmark_xseg3.py`) | **MOVE WITH `stage0_harness.py`** — 0 live route/CLI callers |
| `app/roop/benchmark/scenario_assets.py` | 1 (`stage0_harness.py:68`) | 2 (`run_stage0_benchmark.py:34`, `test_stage0_benchmark.py:32`) | **MOVE WITH `stage0_harness.py`** — 0 live route/CLI callers |
| `app/roop/stage17_audit.py` | **0** | 1 (`tests/test_stage17_adversarial_audit.py:29,155`) | **SAFE TO DELETE / MOVE TO `tests/`** — 0 production callers; references deleted `test_routes_angle_scan.py` |
| `app/roop/final_quality_gate.py` | **0** | 2 (`app/tests/phase16_final_quality_gate.py:21`, `app/tests/test_phase16_final_quality_gate.py:7`) | **SAFE TO DELETE / MOVE TO `tests/`** — 0 production callers |
| `app/roop/regression_audit.py` | 1 (`final_quality_gate.py:16`) | 3 (`phase15_regression_audit.py`, `test_phase15_regression_audit.py`, `test_phase16_final_quality_gate.py`) | **SAFE TO DELETE / MOVE TO `tests/`** — 0 live callers (only used by `final_quality_gate.py`) |
| `app/roop/phase11_matrix.py` | 1 (`app/roop/bench.py:2506`) | 1 (`app/tests/test_phase11_inventory.py:9`) | **KEEP WHILE `/api/settings/benchmark_*` EXISTS** — used only by legacy `roop/bench.py:2506,2568` |
| `app/roop/stage2_plan.py` | **2** (`procmgr_tracking.py:98`, `stage_checkpoint.py:174`) | 5 | **KEEP (ACTIVE)** — live Stage 2 prepass planner |
| `app/roop/stage4_settings.py` | **6** (`settings.py:6`, `api.py:4589`, `ProcessMgr.py:1070`, `compositor.py:10`, `mask_engine.py:8`, `regression.py:173`) | 2 | **KEEP (ACTIVE)** — live Stage 4 compositor/color settings schema |
| `app/roop/baseline_probe.py` | **10** (`ProcessMgr.py:24`, `procmgr_batch.py:92`, `procmgr_runtime.py:12`, `face_util.py:26`, `face_detector.py:38`, processors) | 11 | **KEEP (ACTIVE)** — live `ROOP_PROFILE` / session telemetry logger |
| `app/roop/aux_canary.py` | **16** (`face_util.py:202`, `Enhance_CodeFormer.py:114`, `Enhance_GPEN*.py`, `Enhance_RestoreFormerPPlus.py`, `Enhance_UltraMax.py`, `Mask_*.py`) | 11 | **KEEP (ACTIVE)** — live TensorRT startup quality canary |
| `app/roop/swap_canary.py` | **4** (`aux_canary.py:62,290`, `FaceSwapInsightFace.py:19,1236`) | 5 | **KEEP (ACTIVE)** — live swapper TensorRT FP16/mixed canary |

### 2C. Benchmark Dependency Split (`app/roop/bench.py` & `app/roop/benchmark/*`)
- **Live `/api/benchmark/*` (`app/routes_benchmark.py`):** imports `roop.benchmark.ui_dashboard` -> transitively imports **`asset_manager.py`**, **`optimizer.py`**, **`runner.py`**, **`storage.py`**, **`hardware_probe.py`**.
- **Live `/api/autotune/*` (`app/routes_autotune.py`):** imports **`roop.benchmark.autotune`** (`__init__.py` also re-exports the 6 modules above).
- **Live CLI / Regression (`app/run.py:311,368`, `app/roop/core.py:2299,2301`):** imports **`roop.benchmark.regression`** and **`roop.benchmark.ui_dashboard`**.
- **Legacy `/api/settings/benchmark_*` (`app/api.py:1687,1739`):** imports **`app/roop/bench.py`** -> imports **`app/roop/phase11_matrix.py`**.
- **Completely unreferenced by any API route, `run.py`, or `core.py`:** `stage0_harness.py`, `quality_metrics.py`, `scenario_assets.py`.

### 2D. Disabled / Broken `identity_algebra.py` Direction Dials
- `app/roop/identity_algebra.py` itself is **LIVE** (`routes_identity.py:21`, `routes_identity_lab.py:35`, `ProcessMgr.py:1141`, `identity_lab.py:18`) for multi-source SLERP/linear identity blending (`blend_embeddings`, `BlendRecipe`).
- However, **3 of the 4 direction dials** in `app/roop/assets/identity_directions.npz` (14,416 B) are **permanently disabled** by `app/roop/assets/identity_render_validation.json` (4,017 B):
  - `age`: `"writable": false` — *"non-monotone: both signs read OLDER (t=-0.75 +6.3y, t=+0.75 +3.7y) while identity falls 0.64->0.47-0.55"*
  - `gender`: `"writable": false` — *"no signed response of genderage's male score at t=+/-0.4, +/-0.75"*
  - `expression`: `"writable": false` — *"null at the calibrated dial... the swapper takes expression from the target"*
  - `jawline`: `"writable": true` — *"monotone but weak: jaw ratio -0.011..+0.009 over t=-0.75..+0.75 for -0.11..-0.15 identity"*

### 2E. Orphaned Angle / 3D / Stabilization & Commit-Pinned Tests (`app/tests/`, `tests/`, `face_engine/tests/`)

1. **25 Pytest Collection-Breaking Tests (Immediate `ImportError` / `FileNotFoundError` under `pytest --collect-only`):**
   - `app/tests/test_angle_flicker_fix.py` (`roop.orientation`)
   - `app/tests/test_compositing_fallback_visibility.py` (`roop.temporal_compositing`)
   - `app/tests/test_enhancer_stab_release.py` (`roop.one_euro`)
   - `app/tests/test_face_pose_source.py` (`roop.face_3d_recon`)
   - `app/tests/test_kalman_kps_stabilizer.py` (`roop.one_euro`)
   - `app/tests/test_mask_occlusion.py` (`roop.one_euro`)
   - `app/tests/test_masking_pipeline.py` (`roop.processors.frame.temporal_stabilizer`)
   - `app/tests/test_one_euro_vec.py` (`roop.one_euro_vec`)
   - `app/tests/test_oom_guards.py` (`app/roop/procmgr_stabilization.py` missing)
   - `app/tests/test_orientation.py` (`roop.orientation`)
   - `app/tests/test_phase12_pipeline.py` (`app/roop/procmgr_stabilization.py` missing)
   - `app/tests/test_pose_source_selector.py` (`roop.face_3d_recon`)
   - `app/tests/test_stab_block_mult.py` (`roop.procmgr_stabilization`)
   - `app/tests/test_stab_dedup.py` (`roop.stab_dedup`)
   - `app/tests/test_stab_warmup.py` (`roop.one_euro`)
   - `app/tests/test_stage5_hf_residual_band.py` (`roop.temporal_smoother`)
   - `app/tests/test_sustained_throughput_fixes.py` (`roop.temporal_identity`)
   - `app/tests/test_temporal_identity.py` (`roop.temporal_identity`)
   - `app/tests/test_temporal_occlusion.py` (`roop.temporal_occlusion`)
   - `app/tests/test_temporal_parallel_blocks.py` (`roop.one_euro`)
   - `app/tests/test_temporal_quality.py` (`roop.temporal_quality`)
   - `app/tests/test_texture_warmup.py` (`roop.one_euro`)
   - `app/tests/test_zero_phase_smoother.py` (`roop.temporal_smoother`)
   - `tests/test_stage4_geometric_alignment.py` (`roop.geometric_alignment`)
   - `tests/test_stage9_temporal_tracking.py` (`roop.temporal_state_machine`)

2. **Additional `test_*.py` Files with Unresolved Deleted Imports (guarded inside test methods, fail at execution):**
   - `app/tests/test_alignment.py` (`roop.nonfrontal`), `app/tests/test_angle_portfolio.py` (`roop.angle_portfolio`, `roop.pose_quality`), `app/tests/test_angle_scan_api_hooks.py` (`routes_angle_scan`), `app/tests/test_audit_sync_three_stages.py` (`roop.temporal_color`), `app/tests/test_face_frontalize_orientation.py` (`roop.face_3d_recon`, `roop.face_frontalize`), `app/tests/test_face_matte.py` (`roop.face_matte`), `app/tests/test_head_pose.py` (`roop.head_pose`, `roop.pose_source_selector`, `roop.temporal_identity`), `app/tests/test_identity_detail.py` (`roop.temporal_identity`), `app/tests/test_identity_slerp_keyframes.py` (`roop.stage0_preflight`), `app/tests/test_mask_flow_warp.py` (`roop.one_euro`), `app/tests/test_mask_fusion.py` (`roop.mask_fusion`), `app/tests/test_nonfrontal_router.py` (`roop.nonfrontal`), `app/tests/test_occlusion_color_pipeline.py` (`roop.temporal_compositing`), `app/tests/test_pose_quality.py` (`roop.pose_quality`), `app/tests/test_rotated_face_match.py` (`roop.temporal_stabilizer`), `app/tests/test_routes_angle_scan.py` (`routes_angle_scan`), `app/tests/test_shot_boundaries.py` (`roop.one_euro`), `app/tests/test_source_portfolio.py` (`roop.angle_portfolio`, `roop.source_portfolio`), `app/tests/test_stage0_preflight.py` (`roop.stage0_preflight`), `app/tests/test_stage3_dense_warp.py` (`roop.dense_warp`), `app/tests/test_stage3_gil_reductions.py` (`roop.temporal_smoother`), `app/tests/test_stage3_profile_feather.py` (`roop.profile_feather`), `app/tests/test_stage6_atier_controls.py` (`roop.profile_feather`), `app/tests/test_stage8_roi_derotation.py` (`roop.orientation`), `app/tests/test_temporal_color.py` (`roop.temporal_color`), `app/tests/test_temporal_compositing.py` (`roop.temporal_compositing`), `app/tests/test_temporal_smoother.py` (`roop.one_euro`, `roop.temporal_smoother`), `app/tests/test_temporal_smoother_wiring.py` (`roop.one_euro`, `roop.temporal_smoother`), `app/tests/test_trajectory_cache.py` (`roop.head_pose`), `app/tests/test_ultramax_stage4.py` (`roop.face_matte`, `roop.one_euro`), `app/tests/test_upright_recovery.py` (`roop.orientation`), `tests/test_angles.py` (`roop.face_3d_recon`), `tests/test_compositor_realism.py` (`roop.profile_feather`), `tests/test_gpen256_quality_and_bugs.py` (`roop.one_euro`, `roop.temporal_smoother`), `tests/test_stereo_epipolar_disparity.py` (`app.roop.geometric_alignment`), `tests/test_temporal_stabilizer.py` (`roop.one_euro`, `roop.temporal_stabilizer`).

3. **Prompt-Named Orphan Harnesses, Commit-Pinned Scripts, and Data Fixtures (`app/tests/`):**
   - **Safe to Delete (0 live callers, orphaned by `019c14d` or commit-pinned):**
     - `app/tests/ab_stab_blocks_vs_sequential.py`, `app/tests/ab_stab_chunk_mb.py`, `app/tests/ab_stab_dedup.py`, `app/tests/ab_stab_overlap.py`, `app/tests/ab_stab_owner.py`, `app/tests/ab_stabilization_combo.py`
     - `app/tests/ab_pose_routing.py` (imports `roop.source_portfolio`)
     - `app/tests/bench_3d_comparisons.py`, `app/tests/bench_pose_source_selector.py` (imports `roop.face_3d_recon`, `roop.pose_source_selector`), `app/tests/check_pose_routing_render.py` (imports `roop.source_portfolio`)
     - `app/tests/bench_temporal_smoother.py`, `app/tests/bench_temporal_compositing.py`, `app/tests/bench_temporal_quality.py`, `app/tests/bench_temporal_identity_cost.py`
     - `app/tests/diag_align_scale.py`, `app/tests/diag_auto_angles.py`, `app/tests/diag_auto_angles2.py`, `app/tests/diag_auto_angles_one.py`, `app/tests/diag_landmark_jitter.py`, `app/tests/diag_flicker_gate.py`, `app/tests/diag_d11_bisect.py`
     - `app/tests/compare_codeformer_vs_ultramax_8509564.py` (commit-pinned `8509564` one-off)
     - `app/tests/data/synthetic_face_jitter.npz` (21,539 B; used only by broken `test_kalman_kps_stabilizer.py`, `test_one_euro_vec.py`, `test_zero_phase_smoother.py`, and `tools/gen_jitter_fixture.py`)
     - Other non-`test_*` scripts importing deleted modules: `app/tests/bench_identity_detail.py`, `app/tests/bench_mask_occlusion.py`, `app/tests/frontal_roll_video.py`, `app/tests/phase6_pose_quality.py`, `app/tests/phase6_temporal_bench.py`, `app/tests/phase7_occlusion_bench.py`, `app/tests/probe_color_ema.py`, `app/tests/probe_flow_stage16.py`, `app/tests/probe_mask_fusion_stage18.py`, `app/tests/probe_phase14_prepass.py`, `app/tests/probe_stage25_capture.py`, `app/tests/scan_inverted_clips.py`, `app/tests/verify_stage0_identity.py`, `app/tests/verify_three_stage_pipeline.py`, `app/tests/xseg_refine_bench.py`, plus `app/tests/preview_pipeline_smoke.py` (unresolved `ui_browser_acceptance`).
   - **NOT Orphaned (Keep / Fix):**
     - `app/tests/angle_bench.py` — **KEEP**; shared `init_pipeline()` fixture imported by ~100+ active tests/benchmarks (`conftest.py`, `app/roop/benchmark/regression.py`, `pinokio_batch_runner.py`, `tools/*`). Note `:226` passes `stabilize_method`.
     - `app/tests/angle_video.py` — **FIX, DO NOT DELETE**; imported by `app/roop/procmgr_runtime.py`, `two_face_video.py`, and ~25 active bench scripts. Currently broken at `:211` (`from roop import orientation`).
   - **`face_engine/tests/` (27 files):** **0** dangling imports to any of the 29 deleted files.

---

## 3. Dangling Imports & No-Op Config Table (`file:line`)

### 3A. Production Dangling Imports / Broken Symbol Imports
| Severity | `file:line` | Symbol / Reference | Impact |
|---|---|---|---|
| **P0 CRASH** | `app/roop/procmgr_batch.py:97, 102` | `from roop.ProcessMgr import _MAX_STAB_WARMUP, ..., StreamingStabilizationHistory` | **Raises `ImportError` on every `run_batch_inmem()` render** (`ProcessMgr.py` no longer defines either symbol). |
| **P0 CRASH** | `app/roop/face_bank.py:400` | `from roop.api_state import new_target_reference_face_id` | **`ModuleNotFoundError` when `FaceBank.apply_to_globals()` runs** (function lives in `app/target_person_state.py:55`, not `roop.api_state`). |
| **P1 DEAD** | `app/roop/face_bank.py:394, 413` | `from roop import ui_globals`, `from roop import util` | Neither submodule exists under `app/roop/`; `:394` caught/ignored, `:413` swallowed if `ui_globals` were non-None. |
| **P1 CRASH** | `app/roop/benchmark/stage0_harness.py:297` | `from roop.bench import _sync_to_config_yaml` | `ImportError` (`_sync_to_config_yaml` missing from `app/roop/bench.py`). |
| **P2 DATA** | `app/roop/trajectory_cache.py:202` | `poses = np.full((n, 3), np.nan, dtype=np.float32)` | `TrajectoryCache.build()` now emits all-`NaN` head pose arrays after `head_pose` deletion (`:12` docstring still cites `head_pose.py`). |

### 3B. Production & Tool Stale References to the 29 Deleted Modules
- **Production files (comments / stale literals / dead pass-throughs, no top-level `ImportError`):**
  - `app/api.py:4668-4670, 5055` (`temporal_compositing`, `one_euro` default)
  - `app/roop/ProcessMgr.py:4533, 4833` (`roop.stab_dedup` comments), `:1124-1134` (hardcodes `dense_piecewise_warp = False`, `swap_contour_morph = 0.0`, `_temporal_identity = None`, `_temporal_occlusion = None`, `_temporal_compositing = None`, `_temporal_quality = None`)
  - `app/roop/ProcessOptions.py:22, 71-94` (`one_euro`, `use_3d_recon`, `use_source_bank`, `use_frontalization`, `stabilize_*` fields)
  - `app/roop/core.py:1440-1444, 1509-1524, 1544-1546` (`one_euro`, `use_3d_recon`, `use_source_bank`, `use_frontalization`, `stabilize_*`)
  - `app/roop/globals.py:186` (`temporal_compositing = False`)
  - `app/roop/expression_restorer.py:42` (comment referencing `one_euro.OneEuroFilter`)
  - `app/roop/face_contact.py:377, 473, 504, 506` (comments referencing deleted `_upright_remeasure` / `orientation`)
  - `app/roop/face_util.py:1260` (comment referencing deleted 68-pt orientation)
  - `app/roop/occlusion_mask.py:38, 53` (docstring referencing deleted `one_euro.MaskStabilizer`)
  - `app/roop/prepass_policy.py:14, 16, 28, 59-64` (`one_euro`, `one_euro_vec.py`, `temporal_smoother.zero_phase_default` — `filter_kind()` has 0 callers)
  - `app/roop/processors/Mask_RealityUX.py:645, 661`, `app/roop/processors/Mask_XSeg.py:200` (docstrings citing `roop.face_matte`)
  - `app/roop/processors/frame/onnx_swappers.py:399, 436` (comments citing `temporal_stabilizer`)
  - `app/roop/procmgr_masking.py:1145` (comment citing `roop.temporal_smoother.soft_distance_matte`)
  - `app/roop/scene_detector.py:62` (`'temporal_color': False`)
  - `app/roop/temporal_tracker.py:136` (comment citing `orientation.action_for_roll`)
  - `app/routes_trajectory.py:10` (comment citing `head_pose.py`)
  - `app/settings.py:1197, 1318, 1751` (`one_euro`, `temporal_compositing`)
- **Tools / Scripts with Broken Direct Imports (`ImportError`):**
  - `app/tools/stage3_geometry_probe.py:49, 169` (`roop.head_pose`, `roop.dense_warp`)
  - `app/tools/stage3_trt_parity_gate.py:50` (`roop.head_pose`)
  - `scripts/verify_a_tier_swap.py:514` (`roop.head_pose`)
  - `tools/audit_system.py:967, 968` (`roop.angle_portfolio`, `roop.source_portfolio`)
  - `tools/benchmark_alignment_stability.py:48` (`roop.geometric_alignment`)
  - `tools/benchmark_temporal_tracking.py:31` (`roop.temporal_state_machine`)
  - `tools/verify_cut_detector.py:24` (`roop.one_euro`)

### 3C. Dead / No-Op Config Flags (`default_config.yaml`, `settings.py`, `settings.schema.json`, `ProcessOptions.py`, `api.py`, UI)
> Note: `grade_*`, `preserve_*`, `mask_fade_*` keys are **NOT dead** — they are consumed dynamically by `stage4_settings.py` + `mask_engine.py` + `compositor.py`. `specular_highlight_recovery`, `ambient_shadow_match`, `subdermal_warmth_match` ARE read by `procmgr_color.py:149,157,165` via `roop.globals` (only their `ENV_SETTINGS` `ROOP_*` env vars at `settings.py:177-179` have 0 readers).

| Config Key | `default_config.yaml` | `settings.py` | `ProcessOptions.py` | `api.py` / `core.py` | UI (`react-ui` / `react-ui-v2`) | Runtime Defect |
|---|---|---|---|---|---|---|
| `use_3d_recon` | `:165` (`true`) | `:1183, 1655` | `:20, 71` | `api.py:5050, 5885`; `core.py:1366, 1509` | Both UIs (`FaceSwap.jsx:1424,4040`; `fineTuneSpec.js:256`) | **No-op** (`face_3d_recon.py` deleted; 0 readers in `ProcessMgr`) |
| `use_source_bank` | `:168` (`true`) | `:1185, 1657` | `:21, 73` | `api.py:5051, 5887`; `core.py:1367, 1510` | Both UIs (`atier/controls.ts:90`; `fineTuneSpec.js:257`) | **No-op** (`source_portfolio.py` / `angle_portfolio.py` deleted; 0 readers) |
| `use_frontalization`, `frontalization_threshold` | `:166, :39` | `:1187-1188, 1659-1660` | `:21, 75-76` | `api.py:5052-5053, 5888-5889`; `core.py:1368-1369, 1511-1512` | Both UIs (`FaceSwap.jsx:1425,4042`; `fineTuneSpec.js:258-259`) | **No-op** (`face_frontalize.py` deleted; 0 readers) |
| `upright_remeasure` (`ROOP_UPRIGHT_REMEASURE`) | `:162` (`auto`) | `:94, 194, 1536, 1831` | — | `advanced_settings_manager.py:498` | Both UIs (`Settings.jsx:885`; `types.generated.ts:319`) | **No-op** (`face_util._upright_remeasure` erased in `019c14d`; 0 runtime readers) |
| `far_cheek_feather` (`ROOP_FAR_CHEEK_FEATHER`) | — | `:213, 231, 1307, 1745` | — | `api.py:1534` | `react-ui-v2` (`atier/controls.ts:118`; `types.generated.ts:221`) | **No-op** (`roop/profile_feather.py` erased; 0 runtime readers) |
| `dense_piecewise_warp` (`ROOP_DENSE_PIECEWISE_WARP`) | — | `:214, 232, 1309, 1746` | — | — | Both UIs (`defaults.js:52`; `fineTuneSpec.js:263`) | **No-op** (`ProcessMgr.py:1124` hardcodes `self.dense_piecewise_warp = False`) |
| `swap_contour_morph` (`ROOP_SWAP_CONTOUR_MORPH`) | — | `:215, 232, 1310, 1747` | — | — | Both UIs (`defaults.js:53`; `fineTuneSpec.js:264`) | **No-op** (`ProcessMgr.py:1125` hardcodes `self.swap_contour_morph = 0.0`) |
| `stabilize_face`, `stabilize_method`, `stabilize_min_cutoff`, `stabilize_beta` | `:114, 117, 128, 129` | `:1196-1199, 1667-1670` | `:22, 79-82` | `api.py:5055-5056, 5891-5894`; `core.py:1440, 1514-1517` | Both UIs (`fineTuneSpec.js:190-193`) | **No-op** (`one_euro.py` / `procmgr_stabilization.py` deleted; 0 readers in `ProcessMgr`) |
| `stabilize_enhancer`, `stabilize_enhancer_strength` | `:115-116` | `:1200-1201, 1671-1672` | `:23, 84-85` | `api.py:5895-5896`; `core.py:1441, 1518-1519` | Both UIs (`fineTuneSpec.js:195-196`; `presets.js:27`) | **No-op** (`temporal_stabilizer.py` / `one_euro.py` deleted; 0 readers) |
| `stabilize_mask`, `stabilize_mask_strength`, `mask_flow_warp` | `:126-127` | `:1202-1204, 1673-1675` | `:24, 87-88` | `api.py:4900, 5757, 5897-5898`; `core.py:1442, 1520-1521` | Both UIs (`atier/controls.ts:104-107`) | **No-op** (`one_euro.MaskStabilizer` deleted; 0 readers) |
| `stabilize_landmarks`, `stabilize_hf_texture`, `stabilize_hf_texture_weight` | `:118-119, 125` | `:1225, 1229-1230, 1689-1691` | `:25-26, 92-94` | `api.py:5899-5901`; `core.py:1443-1444, 1522-1524, 1544-1546` | — | **No-op** (`temporal_smoother.py` / `one_euro_vec.py` deleted; `_batch_stabilize_*` unread) |
| `hf_flow_backend`, `hf_flow_vram`, `hf_flow_weights`, `hf_flow_cycle_sigma`, `hf_flow_bilateral_sigma` | `:120-124` | `:183-187, 1231-1235, 1692-1696` | — | `project_checkpoint.py:293` (`hf_flow_vram` only) | `react-ui-v2` (`types.generated.ts`) | **No-op** (`ROOP_HF_FLOW_*` have 0 readers outside `settings.py`) |
| `temporal_compositing`, `_strength`, `_mask_alpha`, `_cache_size`, `_detail_weight`, `_color_strength`, `_max_feather` (7 keys) | `:137-143` | `:1318-1324, 1751-1757` | — | `api.py:4665-4677` (`globals.py:186`) | `react-ui-v2` (`types.generated.ts:227-232`) | **No-op** (`temporal_compositing.py` deleted; `ProcessMgr.py:802,1133` hardcodes `None`) |
| `temporal_quality_control`, `_logging`, `_history`, `_cache_size` (4 keys) | `:146-149` | `:1326-1329, 1758-1761` | — | `api.py:4691-4698` | `react-ui-v2` (`types.generated.ts:234`) | **No-op** (`temporal_quality.py` deleted; `ProcessMgr.py:1134` hardcodes `None`) |
| `prepass_landmark_filter` (`ROOP_PREPASS_FILTER`) | — | `:95, 172, 229, 1502, 1822` | — | — | `react-ui`, `react-ui-v2` | **No-op** (`prepass_policy.filter_kind()` has 0 callers in `procmgr_tracking.py`) |
| `perf_stab_chunk_mb`, `perf_stab_streaming` (`ROOP_STAB_CHUNK_MB`, `ROOP_STAB_STREAMING`) | — | `:151-152` (`ENV_SETTINGS` only) | — | — | — | **Orphaned env mapping** (`procmgr_stabilization.py` deleted; 0 runtime readers) |
| `boundary_illumination_strength` | `:8` (`0`) | `:1243, 1699` | — | `api.py:4912, 5769` | Both UIs (`FaceSwap.jsx:1512,3701`; `fineTuneSpec.js:99`) | **No-op** (0 readers in `app/roop/` or `app/core/`) |
| `vfx_multi_pass`, `vfx_export_matte`, `vfx_export_crops` | — | `:1267-1269, 1717-1719` | — | `globals.py:327-329` | Both UIs (`defaults.js:279`; `fineTuneSpec.js:7`) | **No-op** (0 readers anywhere in engine/API) |
| `default_det_size` | `:18` (`true`) | `:1129, 1613` | — | `api.py:4884, 5705` | Both UIs (`FaceSwap.jsx`, `types.generated.ts`) | **No-op at runtime** (only seeds `face_detector_size` if missing in YAML; `api.py` sets global read by nobody) |
| `output_show_video` | `:76` (`true`) | `:107, 1111, 1603` | — | `project_checkpoint.py:292` | `react-ui` (`Settings.jsx:755`), `react-ui-v2` | **No-op in React UI** (only read by deprecated `app/ui/tabs/settings_tab.py:53`) |
| `launch_browser` | `:46` (`false`) | `:1123, 1609` | — | — | `react-ui-v2` (`types.generated.ts`) | **No-op in React UI** (only read by deprecated `app/ui/main.py:539`) |
| `stereo_mode` | — | `:1270, 1716` | — | — | `react-ui-v2` (`types.generated.ts`) | **No-op in `app/`** (only used inside `face_engine/`) |
| `_threads_auto`, `_threads_basis` | `:1-2` | `:999-1002, 1586-1587` | — | — | — | Present in `default_config.yaml`, intentionally omitted from `settings.schema.json` (internal provenance) |
| `ROOP_SPECULAR_HIGHLIGHT_RECOVERY`, `ROOP_AMBIENT_SHADOW_MATCH`, `ROOP_SUBDERMAL_WARMTH_MATCH` | — | `:177-179` (`ENV_SETTINGS`) | — | — | — | Env vars in `ENV_SETTINGS` have 0 readers (`procmgr_color.py:149,157,165` reads `roop.globals.*`, not `os.environ`) |

---

## 4. Authoritative Owner vs Deprecated Shadow Subsystem Table

**Live Call Graph Summary:**
- **React Backend:** `app/run.py` -> `app/api.py` (`uvicorn`) ->
  - `/api/swap` (`_run_swap`, `api.py:5519`) & `/api/queue/*` (`routes_queue.py` -> `_run_swap`) -> `roop.core.batch_process_regular()` -> `ProcessMgr` (`run_batch_inmem` / `run_batch`) -> `procmgr_batch.py`, `procmgr_tracking.py`, `procmgr_masking.py`, `procmgr_color.py`, `procmgr_merger.py`, `procmgr_tiling.py`, `procmgr_runtime.py` + `post_swap.py`
  - `/api/preview` (`api.py:5027, 5301`) -> `roop.core.live_swap()` -> `ProcessMgr.process_frame()`
  - `/api/livecam/*` (`routes_livecam.py`) -> `roop.virtualcam` -> `roop.live_mode.LiveFrameProcessor` -> `roop.core.live_swap()` -> `ProcessMgr.process_frame()`
- **Separate Sibling Product (`face_engine/`):** powers `web_ui/` (`face_engine/server/api.py`). Only 4 narrow bridges touch `app/`: `retinaface_gpu_engine.py`, `provenance.py`, `restore_ultra_optimizer.py:581`, and `routes_model_catalog.py:7`.

| Subsystem | Authoritative Owner (Live Call Path) | Active Helpers / Plugins | Dead / Shadow / Duplicate Modules (0 Live App Callers) |
|---|---|---|---|
| **Frame Loops & Orchestration** | `app/roop/ProcessMgr.py` + `app/roop/procmgr_batch.py` + `app/roop/procmgr_runtime.py` + `app/roop/procmgr_merger.py` + `app/post_swap.py` | `app/roop/procmgr_tiling.py`, `app/roop/live_mode.py`, `app/roop/virtualcam.py` | **Shadow/Dead:** `app/roop/vectorized_pipeline.py` (0 prod importers), `app/roop/pipeline_concurrency.py` (only read passively by `api/enhancer_routes.py:426`), `app/roop/pipeline_manager.py` (only imported in `Enhance_UltraMax.py:1594` & `procmgr_masking.py:776`, not a frame loop).<br>**Standalone/Opt-in CLIs:** `app/roop/process_manager.py` (used only by `pinokio_batch_runner.py:44`), `app/roop/distributed_render.py` (0 prod importers; invoked only by `scripts/verify_a_tier_swap.py:846` / CLI), `app/roop/optimized_processor.py` (only `ZeroCopyBufferPool` is live in `Enhance_GPENRealistic`/`Enhance_RestoreFormerPPlus`; `GpuFaceSwapProcessor`/`MemoryStreamingProcessor` have 0 prod callers). |
| **Swappers** | `app/roop/processors/FaceSwapInsightFace.py` (loaded by `ProcessMgr.py:670` for `faceswap`) | `app/roop/processors/frame/model_registry.py`, `app/roop/processors/frame/dfm_swapper.py`, `app/roop/swapper_contract.py` | **Shadow/Dead in `app/`:** `app/roop/processors/face_swapper.py` (0 prod importers), `app/roop/processors/frame/onnx_swappers.py` (0 prod importers), `app/roop/processors/frame/swapper_base.py` (0 prod importers), `app/roop/processors/frame/inference_engine.py` (0 prod importers), `app/roop/processors/frame/face_swapper.py` (only `clear_temporal_state` imported by `scene_detector.py:68`).<br>**Sibling package:** `face_engine/processors/swapper.py` (belongs to `face_engine/`, not `app/`). |
| **Enhancers** | `ProcessMgr.py:680-692` -> `Enhance_UltraMax.py`, `Enhance_GPEN.py`, `Enhance_GPEN256Pro.py`, `Enhance_GPENRealistic.py`, `Enhance_GPENUltimate.py`, `Enhance_CodeFormer.py`, `Enhance_GFPGAN.py`, `Enhance_DMDNet.py`, `Enhance_RestoreFormerPPlus.py`, `Enhance_RestoreUltra.py`, `Enhance_KEEP.py`, `Enhance_TileDiffusion.py` | `app/roop/processors/enhance_common.py`, `app/roop/adaptive_enhancer.py` (`evaluate_face_frame` + dynamic loader), `app/roop/processors/ultramax_cuda_slot.py`, `app/roop/processors/graph_tune.py` | **Shadow/Dead in `app/`:** `app/roop/processors/face_enhancer.py` (0 prod importers), `app/roop/processors/frame/face_enhancer.py` (0 prod importers), `app/roop/processors/AdaptiveEnhancer.py` (0 prod importers; not in `ProcessMgr` map), `app/roop/processors/Enhance_GPEN256.py` (does not exist on disk).<br>**Sibling package:** `face_engine/processors/enhancer.py`, `face_engine/enhancers/*`. |
| **Masking & Compositing** | `app/roop/procmgr_masking.py` + `app/roop/linear_blend.py` + `app/roop/mask_engine.py` + `app/roop/compositor.py` (Stage 4) + `ProcessMgr.py:671-679` (`Mask_RealityUX.py`, `Mask_XSeg.py`, `Mask_XSeg3.py`, `Mask_Occluder.py`, `Mask_FaceParser.py`, `Mask_FastSAM.py`, `Mask_MobileSAM.py`, `Mask_SAM2.py`, `Mask_Clip2Seg.py`) | `app/roop/occlusion_mask.py` (`inject_occlusion_engine`), `app/roop/enhancers/occlusion_governor.py` (used by `Mask_RealityUX.py:17`, `pipeline_manager.py:19`) | **Shadow/Dead/Opt-in:** `app/roop/processors/frame/mask_engine.py` (0 prod importers), `app/core/fused_postprocess.py` (0 prod importers), `app/roop/compositing_engine.py` (off by default behind `ROOP_COMPOSITING_ENGINE=0` at `procmgr_masking.py:937`), `app/roop/processors/Frame_Masking.py` (is `removebg` frame background masker at `ProcessMgr.py:695`, NOT face masking). Note `Mask_XSeg.py` is 256×256 classic XSeg (also called by `Mask_RealityUX.py:11`), whereas `Mask_XSeg3.py` is FaceFusion 3.2 XSeg3. |
| **Color & HDR** | `app/roop/procmgr_color.py` (swap & post-enhance color) + `app/roop/color_engine.py` (Stage 4 `camera_match`) + `app/roop/color_grade.py` (LUTs/grade) + `app/roop/source_color.py` + `app/roop/hdr_pipeline.py` (with `hdr_color.py`) | `app/roop/light_harmonizer.py` (`ProcessMgr.py:5117`) | **Shadow/Dead:** `app/roop/processors/frame/color_matcher.py` (0 prod importers). |
| **TRT, Schedulers & VRAM** | `app/roop/backend_manager.py` + `app/roop/strict_session.py` + `app/roop/precision_policy.py` + `app/roop/session_pool.py` + `app/roop/trt_quant.py` (`trt_graph_surgery.py`, `trt_native_runner.py`) + `app/roop/runtime_optimizer.py` + `app/roop/runtime_scheduler.py` (`UnifiedRuntimeScheduler`) + `app/roop/vram_governor.py` (uses `vram_ram_manager.py:638`) | `app/core/trt_precision_surgeon.py` (`aux_canary.py:482`, `runtime_state.py:376`, `face_engine`), `app/roop/trt_bound_session.py` (opt-in `Mask_XSeg.py:54`) | **Shadow/Dead:** `app/roop/unified_runtime_scheduler.py` (0 prod importers; Stage 15 duplicate of `runtime_scheduler.py`), `app/roop/inference_optimizer.py` (0 prod importers), `app/roop/optimized_trt_engine.py` (0 prod importers outside dead `vectorized_pipeline.py:56`), `app/roop/trt_engine.py` (only imported by dead `face_swapper.py` & `face_enhancer.py`), `app/roop/trt_session_builder.py` (only dead `inference_engine.py` / `trt_engine.py` & `verify_trt_fps.py`). |
| **Video I/O & Tracking** | `app/roop/capturer.py` + `app/roop/video_stream.py` (`open_video_capture`, `NVHardwareVideoWriter`) + `app/roop/video_io_hw.py` + `app/roop/nvdec_reader.py` + `app/roop/segment_writer.py` (`SegmentedVideoWriter`) + `app/roop/ffmpeg_writer.py` (`FFMPEG_VideoWriter`) + `app/roop/procmgr_tracking.py` + `app/roop/temporal_tracker.py` + `app/roop/tracker.py` | `app/roop/StreamWriter.py` (`virtualcam` / `ProcessMgr.py:457` OBS virtualcam) | **Shadow/Dead:** `app/roop/video_io_optimizer.py` (0 prod importers), `app/roop/hardware_streamer.py` (0 prod importers outside dead `vectorized_pipeline.py:48`). |

---

## 5. Hot-Path Math & GPU-Sync Defect List (`file:line`)

1. **Unmasked Crop Color Statistics (Live Hot Path):**
   - `app/roop/procmgr_color.py:401-418` (`_color_transfer_rct`): `cv2.meanStdDev(source)` / `cv2.meanStdDev(target)` compute LAB mean/std over the **entire unmasked square crop** (contaminating skin tone with hair, background, collars, and occluders).
   - `app/roop/procmgr_color.py:495-553` (`_color_transfer_lct`, the default `color_transfer_mode: lct`): `s_lab.reshape(-1, 3)[::16]` (`:524`) and `t_sub_bgr` (`:525-526`) compute covariance & means over the entire unmasked crop.
   - `app/roop/procmgr_color.py:555-578` (`_color_transfer_mkl`) and `:580-641` (`_color_transfer_idt`): both reshape the full unmasked crop (`source.astype(np.float32).reshape(-1, 3)`). *(Note: only opt-in `_apply_target_conditioned_appearance` at `:436-445` uses `_soft_mask > 0.35`, and it defaults `False`.)*
   - `app/roop/procmgr_merger.py:312, 322-335` (`apply_clarity` chroma mean `A.mean(), B.mean()`, `apply_hist_match` `_hist_match_lut`): operate over full unmasked crops.

2. **Double / Triple Warp-Back (Swap -> Enhancer Template -> Swap Crop -> Frame Paste):**
   - `app/roop/ProcessMgr.py:4873-4915` & `:4991-5002`: when `enhancer_align` is on or a restorer sets `force_align = True` (`Enhance_GPENUltimate.py`, `Enhance_RestoreUltra.py`), `_src_crop` is warped from swap template to FFHQ space (`_sw = cv2.warpAffine(_src_crop, _A, ...)` at `:4898`), blended with warped plate context, enhanced, warped **back** to swap-crop space (`enhanced_frame = cv2.warpAffine(enhanced_frame, _B, ...)` at `:4998`), and then warped a **third time** into the target frame in `app/roop/procmgr_masking.py:865` (`roi_paste = cv2.warpAffine(_wb_src, roi_IM, ...)`).

3. **sRGB uint8 Alpha Blending & Truncating `.astype(np.uint8)` Casts (Dark Fringing at Edges):**
   - `app/roop/ProcessMgr.py:4910-4912`: `enh_input = (_sw.astype(np.float32) * _cov + _ctx.astype(np.float32) * (1.0 - _cov)).astype(np.uint8)` (live `enhancer_align` / `force_align` join; sRGB linear mix + truncating cast).
   - `app/roop/procmgr_masking.py:888-890` & `:910-912`: `cv2.addWeighted(roi_paste.astype(np.uint8), self.options.blend_ratio, roi_fake, 1.0 - self.options.blend_ratio, 0)` (live `blend_ratio < 1.0` path blends in sRGB uint8).
   - `app/roop/procmgr_masking.py:1968`: `blended = (color_corrected_mouth * mask + roi * (1 - mask)).astype(np.uint8)` (live `apply_mouth_area` paste).
   - `app/roop/eyelid_preserver.py:192, 222`, `app/roop/oral_cavity.py:352`, `app/roop/light_harmonizer.py:393`, `app/roop/processors/Lipsync_Wav2Lip.py:275`: all blend in sRGB float and truncate with `.astype(np.uint8)` instead of `linear_blend.blend`.
   - *(Shadow/dead files also carry sRGB uint8 blends: `app/roop/processors/frame/face_swapper.py:433, 518, 1142`, `app/roop/processors/frame/swapper_base.py:329-330`.)*

4. **Per-Face Device-Wide `torch.cuda.synchronize()` & `.cpu().numpy()` Stalls:**
   - `app/roop/processors/enhance_common.py:200, 222, 224` (`ort_cuda_output_to_torch`): executes a **device-wide `torch.cuda.synchronize()`** before `lib.cudaMemcpy` on every GPU-zero-copy restorer call (`Enhance_GPENRealistic`, `Enhance_RestoreFormerPPlus`, `FixedIOSlot`), serializing all CUDA streams across all worker threads; `:229` calls `.to(torch.uint8).cpu().numpy()`.
   - `app/roop/processors/graph_tune.py:417`: fallback device-wide `torch.cuda.synchronize()` inside `FixedIOSlot.run_device`.
   - `app/roop/processors/Enhance_GPEN256Pro.py:514, 535`, `app/roop/processors/Enhance_GPENRealistic.py:405`, `app/roop/processors/Enhance_RestoreFormerPPlus.py:241`, `app/roop/processors/Enhance_UltraMax.py:1581`: synchronous per-face `.cpu().numpy()` download required because `procmgr_masking.py` composites on host NumPy.
   - `app/roop/processors/Mask_FaceParser.py:233`, `app/roop/processors/Mask_SAM2.py:263`, `app/roop/processors/Mask_Clip2Seg.py:79`, `app/roop/retinaface_gpu_engine.py:235-236`: per-face `.cpu().numpy()` host transfers.

5. **Surviving Hard Yaw Cutoffs & Angle/Euler Math:**
   - **Hard yaw cutoffs:**
     - `app/roop/tracker.py:861, 872`: `symmetry_inpaint_landmarks(..., max_yaw: float = 55.0)` — hard cutoff refusing landmark symmetry inpainting past `|yaw| > 55.0°`.
     - `app/roop/adaptive_detector.py:51, 89`: `profile_yaw_threshold: float = 45.0` (`ROOP_ADAPTIVE_PROFILE_YAW_THRESH`).
   - **Euler / Rodrigues math:** `app/roop/vr_util.py:35-36` (`cv2.Rodrigues` for VR equirectangular spherical view extraction only; face Euler averaging was erased in `019c14d`).
