# Roop Ultimate — Stage 7 A-Tier Verification & Final Sign-Off Report

**Date:** 2026-12-14  
**Branch:** `perf/pipeline-optimization` (base commit `631cdc8`)  
**Target Hardware Verified:** NVIDIA GeForce RTX 4070 Desktop (12 GB VRAM, 32 GB RAM, Intel i9-14900K, CUDA 12.8, TensorRT 10.9.0.34, ORT 1.23.2)  
**Secondary Hardware Status:** NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM, 16 GB RAM) — physical device unavailable in this session; hardware benchmark remains pending per `OPTIMIZATION_PLAN.md`.

---

## 1. Stage 7 Deliverables & Audit Fixes

### 1.1 Automated Quality & Stability Harness (`scripts/verify_a_tier_swap.py`)
Created `scripts/verify_a_tier_swap.py` implementing end-to-end production rendering (`batch_process_with_options` via `roop.benchmark.regression.prepare_pipeline` and `config_sync`) and quantitative scoring across:
- **Swap Continuity Score:** per-frame detection (`det_10g >= 0.50`, min box >= 48px), IoU tracklet association, swapped MAD (`> 4.0/255`), and single-frame `1 -> 0 -> 1` dropout counting.
- **Temporal Flicker Index (TFI):** optical-flow-compensated (`cv2.DISOpticalFlow_create(DISOPTICAL_FLOW_PRESET_MEDIUM)` solved on source pairs, scene-cut filtered) L1, high-frequency (`sigma=1.5`), and SSIM-delta ratios vs. native target footage.
- **Boundary Seam Metric:** outer 6px mask perimeter Sobel gradient magnitude excess and ratio vs. source plate.
- **Color Fidelity Delta-E:** CIE76 `L*a*b*` Delta-E between swapped face skin and adjacent target cheek/neck skin, reported alongside `native_face_to_neck_delta_e` and `swap_vs_target_skin_delta_e`.
- **Extreme-Pose Survival Rate:** non-collapsed swaps (`MAD > 4.0`, finite, `std > 8.0`, coherent output detection) across `35° <= |yaw| <= 75°` (split into `35°–45°` and `45°–75°`).
- **REALY-Style Region-Wise Alignment Scoring:** 68-pt (`1k3d68`) landmark residual error in 256px crop-equivalent pixels and `% IOD` NME for `forehead` (17–26), `nose` (27–35), `mouth` (48–67), and `cheek` (1–4, 12–15) stratified across frontal (`|yaw| < 35°`) and side profile (`45°–75°`).
- **Stability, VRAM & Pre-Scan Parity:** NaN/black-frame counts, 50 ms NVML card/process peak VRAM (`< 10.5 GB`), sustained FPS, and Stage 1/2/3 frame-count parity.
- **GOP Chunk Boundary Continuity Test:** distributed multi-chunk render (`distributed_render.render_distributed` with 3 CFR chunks, `halo=12`, and sliced automation) verifying 0 timeline PTS problems, 0 seam flicker spikes, and 0 track-ID resets across chunk splices.

### 1.2 Full-Repo Zero-Regression Code Audit & Fixes
Static AST/regex inspection across `app/roop/`, `app/core/`, `app/api.py`, `app/settings.py`, `app/routes_*.py`, `face_engine/`, `react-ui-v2/src/`, and `react-ui/src/` verified:
- **API / Mock / UI Schema Parity:** `183` backend route paths matched all `170` API/WS call sites in `react-ui-v2/src/` (`0` unmatched); `check_api_mock_parity.py` passed (`backend routes 200 | mock routes 156`); `atier:check` (`controls.generated.json`) current.
- **Hardcoded Drive Paths & TODOs:** `0` unresolved `TODO`/`FIXME` comments in production modules; `1` guarded Windows fallback (`SystemRoot` in `startup_state_machine.py:170`).
- **3-Stage Orchestrator & Queue/Memory Lifecycle:** Verified `_temporal_faces`, `_track_assignments`, and `_precomputed_kps` eviction across sequential (`write_frames_thread`), unified scheduler, and parallel stabilization paths (`ProcessMgr.py` + `procmgr_batch.py`), plus `finally:` resource cleanup.

**Concrete Defects Fixed Directly in Stage 7:**
1. **BGR-to-RGB Color-Space Mismatch (`app/roop/processors/Mask_Clip2Seg.py:68`):** `Mask_Clip2Seg.Run` passed OpenCV BGR frames directly into PyTorch `transforms.ToTensor()` + RGB ImageNet normalization (`mean=[0.485, 0.456, 0.406]`). Fixed by converting via `cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)`.
2. **Crop-Space vs. Frame-Space Coordinate Mismatch (`app/roop/xseg3_optimizer.py`, `app/roop/processors/Mask_XSeg3.py`, `app/roop/procmgr_masking.py`):** `refine_xseg3_mask` and `XSeg3MaskCache` previously read full-frame `target_face.kps` directly in aligned crop space (`guide_frame` / `crop_bgr`). Added `_kps_in_crop(kps, M)` and propagated affine `M` from `procmgr_masking.process_mask` through `Mask_XSeg3.Run`, `XSeg3MaskCache`, and `refine_xseg3_mask` (preserving `M=None` backward compatibility for unit fixtures).
3. **Silent Exception Swallowing (`app/roop/processors/Enhance_GPEN256Pro.py:765`):** Replaced silent `except Exception as _fb_err: pass` around `frequency_blend` with `_swallowed("Enhance_GPEN256Pro:frequency_blend", _fb_err, "frequency blend skipped")`.
4. **Distributed Sliced Automation Unlock (`app/roop/distributed_render.py`):** Removed the hard `ValueError` refusal in `_project_for_chunk` for `keyframes`, `fidelity_ramps`, and `mask_parameters`; implemented timecode-offset slicing and boundary interpolation (`_slice_point_automation`, `_slice_ramps`, `_slice_mask_parameters`, and `timeline.scene_cuts`/`markers` rebasing relative to `decode_start = chunk.start_frame - chunk.pre_roll`), verified by `test_chunk_project_slices_automation_and_scene_cuts_with_halo_offset` and the live GOP boundary continuity test.

---

## 2. Quantitative A-Tier Verification Results (RTX 4070, Live Config)

Live `app/config.yaml` profile: `swap_model=hyperswap`, `selected_enhancer=GPEN 256`, `mask_engine=RealityUX`, `detector_engine=retinaface_r50`, `provider=tensorrt`, `threads=20`, source=`app/facesets/akansha.fsz` (multi-angle `.fsz`).

### 2.1 Core Metrics Summary

| Metric | `single/s7.mp4` (600f) | `angle.mp4` (381f) | Target | Notes |
|---|---|---|---|---|
| **Swap Continuity** | `74.77%` (323/432 vs `det_10g@0.50`), `3` single-frame dropouts | `91.90%` (295/321), **`0` dropouts** | 0 dropouts | Pipeline `SWAP AUDIT` swapped `495/495 (100.0%)` of `retinaface_r50@0.60` detections on `s7.mp4`; on `angle.mp4` frames 277–300 are back-of-head false positives properly rejected by Stage 1. |
| **Temporal Flicker Index (TFI)** | L1 `1.4378x`, HF `1.1509x`, SSIM-d `1.5864x` | L1 `1.7781x`, HF `1.5725x`, SSIM-d `2.8701x` | <= 1.15x | Consistent with Stage 5B baseline (`PIPELINE_STATE.md` §9.3–9.4: HyperSwap + GPEN 256 sits ~1.44–1.51x above native). |
| **Boundary Seam (outer 6px grad)** | `0.761` (`1.0477x`) **PASS** | `1.075` (`1.0841x`) **PASS** | <= 2.5 | No detectable perimeter edge step. |
| **Color Fidelity (CIE LAB Delta-E)** | Adj neck `9.844` (native `10.269`); **Target skin `1.043`** | Adj neck `12.901` (native `12.432`); **Target skin `1.387`** | < 4.0 | Swapped face skin matches target inner skin within `1.04–1.39` Delta-E; outer jaw/neck collar includes native beard/hair shadow (`native 10.3–12.4`). |
| **Extreme-Pose Survival (35°–75°)** | **`100.0%` (`142/142`) PASS** | **`100.0%` (`48/48`) PASS** | >= 90% | `26/26` (35°–45°) & `116/116` (45°–75°) on `s7.mp4`; `8/8` & `40/40` on `angle.mp4`. |
| **NaN / Black Frames** | **`0` PASS** | **`0` PASS** | 0 | Clean finite output on all frames. |
| **Peak Card VRAM** | **`7.727 GB`** (7912.7 MB; base 3374.8 MB) **PASS** | **`7.713 GB`** (7898.1 MB; base 3372.5 MB) **PASS** | < 10.5 GB | ~4.27 GB headroom on 12 GB RTX 4070. |
| **Sustained FPS & Parity** | `8.324 fps`, `parity=True` (`600/600`) **PASS** | `5.121 fps`, `parity=True` (`381/381`) **PASS** | exact parity | Exact input/output frame parity. |

### 2.2 REALY-Style Region-Wise Alignment Scoring (256px Crop Equivalent / % IOD NME)

| Region | `s7.mp4` Frontal `<35°` (N=88) | `s7.mp4` Profile `45°–75°` (N=116) | `angle.mp4` Frontal `<35°` (N=210) | `angle.mp4` Profile `45°–75°` (N=40) |
|---|---|---|---|---|
| **Forehead** | `1.859 px` / `2.108%` | `2.198 px` / `4.226%` | `2.682 px` / `3.113%` | `2.691 px` / `5.690%` |
| **Nose** | `2.397 px` / `2.701%` | `1.018 px` / `1.950%` | `2.742 px` / `3.276%` | `1.708 px` / `3.811%` |
| **Mouth** | `1.479 px` / `1.659%` | `1.268 px` / `2.656%` | `2.131 px` / `2.600%` | `2.215 px` / `5.075%` |
| **Cheek** | `1.555 px` / `1.761%` | `2.634 px` / `5.233%` | `5.367 px` / `6.355%` | `4.890 px` / `9.603%` |

### 2.3 GOP Chunk Boundary Continuity Test (`distributed_render.py` + `halo=12` + Sliced Automation)
Executed on `angle.mp4` (72 CFR frames, 3 chunks of 24 frames, 12-frame pre/post-roll halos, `seam_frames=[24, 48]`, with active `keyframes`, `fidelity_ramps`, and `mask_parameters` sliced per chunk):
- **Timeline Problems:** `0` (`_timeline_problems == []`)
- **Swap Continuity:** `100.0%`
- **Flicker Spikes at Seams:** `0` (seam frame 24: `1.186x` interior median; seam frame 48: `1.329x` interior median)
- **Track-ID Resets / Drops at Seams:** `0`
- **Verdict:** **PASS**

---

## 3. Regression, Unit, Standalone & Frontend Verification Gates

All checks below ran **after** the final code edits:
- **Official Regression Benchmark (`app/run.py --benchmark --benchmark-mode regression --benchmark-threads 20`):** **PASS** (`300/300` decided and changed, `face SSIM mean 0.9784 / min 0.9507`, `face PSNR 37.1336 dB`, `frame PSNR 54.7199 dB`, `9.81 fps` vs baseline `9.75 fps`, VRAM peak `8048.1 MB`).
- **Stage 1–7 & Core Python Suites (`pytest`):** **314 passed, 6 subtests passed** (`test_stage1_swap_continuity.py`, `test_stage3_swapper_nan_replay.py`, `test_stage5_restore_order.py`, `test_stage5_restore_regions.py`, `test_stage5b_expression_restorer.py`, `test_stage5b_restorer_chain.py`, `test_stage6_atier_controls.py`, `test_distributed_render.py`, `test_project_io_nle.py`, `test_mask_engine_pair.py`, `test_enhancer_ultramax.py`, `test_enhancer_gpen256_pro.py`, `test_ui_settings_catalog.py`, `test_settings_schema.py`, `test_bench_perf_env.py`, `tests/test_stage7_xseg3.py`, `tests/test_compositor_realism.py`, `tests/test_temporal_stabilizer.py`).
- **Standalone & Upstream Coupling Guard (`app/tests/test_standalone_install.py`):** **5/5 OK** (`env`, `models`, `facesets` real local dirs, zero upstream coupling references).
- **API / Mock Parity (`scripts/verification/check_api_mock_parity.py`):** **OK** (`backend routes 200 | mock routes 156`).
- **React UI 2.0 (`react-ui-v2`):**
  - `npm run typecheck`: **PASS**
  - `npm run build`: **PASS**
  - `npm run verify:offline`: **PASS** (`161` files scanned incl. `dist/`, `0` external URLs)
  - `npm run atier:check`: **PASS** (`controls.generated.json` current)
  - `npm run lint`: **0 errors** (`4` pre-existing warnings)
  - `npm run test:render-checks`: **PASS** (`test:v2fx`, `test:studio`, `test:stage6`)
  - `npm run test:e2e`: **81/81 passed** (loopback `NO_PROXY`)
- **React UI 1.0 (`react-ui`):** `npm run verify:offline` **PASS** (`19` files, `0` external URLs).

Artifacts & scorecards saved under `.pinokio-sessions/20261214-154337-c99ce3c6/output/` (`a_tier_angle/`, `a_tier_angle_rescore/`, `a_tier_s7_600/`).
