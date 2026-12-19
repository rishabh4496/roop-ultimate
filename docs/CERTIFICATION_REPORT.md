# Stage 8B Certification Report

**Status:** RTX 4070 (12 GB primary) certification checks and automated test suites are recorded below. Physical RTX 3060 Laptop (6 GB secondary tier) hardware was not attached during this session; its physical throughput and VRAM cells remain **Open**, while the simulated 6 GiB guided-trimap fallback was verified via `test_stage6_matting_and_glasses.py` and `Mask_HairMatte.select_matting_backend`.

- **Base commit / branch:** `70928bed` (`feat(stage8a): enforce default-on realism parity, 3 presets, clean UI, overlays & telemetry`) -> `chore/stage8b-certification`
- **Audit base:** `019c14d5^` (see [`REPO_AUDIT_MANIFEST.md`](REPO_AUDIT_MANIFEST.md))

---

## 1. Numerical, Lifecycle & CUDA/TensorRT Audit

| Stage | Audited modules | Findings, fixes & verification |
| --- | --- | --- |
| 1 | `swapper_contract`, `ProcessMgr`, `procmgr_color`, `appearance_conditioning`, `procmgr_merger`, `procmgr_masking`, HDR I/O | Verified single inverse-warp composition (`< 0.05 px` vs reference), linear-light blend with BT.1886/HDR10 non-double-encode round-trip, and masked crop statistics insensitive to plate background (`test_stage1_core_math.py`). |
| 2 | `geometry/face_geometry`, `geometry/tddfa3d_trt`, `face_util`, `aux_canary`, `precision_policy`, `trt_shape_profile` | Invalid regressor rows (`0.0`/`NaN`/`Inf`), degenerate bboxes, empty frames, and invalid checkpoint quaternions reject cleanly and fall back without poisoning healthy batch faces; `core.release_resources()` releases the shared 3DMM TRT singleton (`test_stage2_geometry_and_roll.py`). |
| 3 | `visibility_alignment`, `face_contact`, `face_overlap`, `eyelid_preserver`, `oral_cavity`, `mouth_custody`, `Lipsync_Wav2Lip`, `identity_manager` | Added `math.isfinite` guards in `identity_manager.py` (`cosine_similarity`, `bbox_iou`, `generalized_iou`) returning `0.0` on non-finite inputs, and finite matrix guards in `visibility_alignment.py` (`weighted_similarity`). Deterministic tests cover occlusion alignment, pre-recognition overlap separation, smooth yaw decay, and Lipsync precedence (`test_stage3_occlusion_overlap_restores.py`). |
| 4 | `trajectory_cache`, `stage_cache`, `stage_checkpoint`, `flow_backend`, `compositor`, `live_mode`, `live_preview`, `virtualcam`, `scene_detector`, `core.py` | Fixed `core.live_swap()` leaving process-global `roop.globals.is_preview = True` after returning, which previously leaked `pool_size() == 1` into subsequent non-preview calls and test modules; wrapped `live_swap` in `try ... finally` restoring prior `is_preview`. Zero-phase smooth, cut resets, causal Live Mode, Single Image bypass, and checkpoint resume verified (`test_stage4_temporal_zero_ghost.py`, `test_e2e_3stage_pipeline.py`). |
| 5 | `hdr_color`, `hdr_pipeline`, `light_harmonizer`, `compositor`, `grain_match`, `motion_blur`, `mouth_dynamics` | Linear FP32 shadow ratio, unclipped above-white HDR speculars, neck/ear undertone, corneal catchlights, MTF defocus, and ISO grain verified in `test_stage5_photometric_lens.py`. Stage 5 runs host-side on NumPy (`0 ms` GPU per face). |
| 6 | `Mask_HairMatte`, `Mask_FaceParser`, `Mask_RealityUX`, `eyeglass_preserver`, `vram_governor` | Added empty/`< 8 px` input guard in `eyeglass_preserver.py::detect_eyeglass_geometry`. `Mask_HairMatte.py` keeps the guided filter on device, clears temporal track state on corrupt neural alpha, and auto-selects `guided_trimap` under simulated 6 GiB `ROOP_VRAM_GB=6` (`test_stage6_matting_and_glasses.py`). |
| 7 | `faceset_v2`, `identity_manager`, `identity_algebra`, `tile_diffusion`, `Enhance_UltraMax` | Damaged packed quaternions/views are rejected before vMF/SLERP blending, single-reference FaceSets bypass blending, and `ultra_diffusion_refiner` stays unloaded when off (`test_stage7_multiview_and_ultra.py`). |
| 8A / API / UI | `render_policy`, `settings.py`, `api.py`, `preview_diagnostics`, `stage_telemetry`, `stage_profiler`, `terminal_dashboard`, `react-ui`, `react-ui-v2` | Fixed `NameError: render_policy` in `app/api.py` (`/api/meta`, `/api/presets` -> `_render_policy`), passed `mode="matte"` when `diagnostics=true` with `debug_overlay_mode == "off"`, removed legacy `stabilize_enhancer_strength` from `react-ui-v2/src/engine/presets.js`, updated stale Stage 8A-superseded test checks (`test_fresh_install_tensorrt.py`, `tests/test_ui_v2_api_contract.py`), and updated `regression.py` + `angle_bench.py` `getattr` reads for deleted `stabilize_*`/`use_source_bank`/`frontalization_threshold` settings. |

### CUDA / TensorRT Stream & Sync Audit

- Switched `app/roop/processors/Enhance_GPENRealistic.py` and `app/roop/processors/Enhance_RestoreFormerPPlus.py` from `iob.run_device(...)` (which incurred device-wide `torch.cuda.synchronize()` via `ort_cuda_output_to_torch`) to non-blocking per-stream `iob.run_device_streamed(...)`.
- Remaining explicit device sync sites are confined to multi-GPU / non-device-0 `graph_tune.py` (`device != 0` or missing `cudart` fallback), host compositor download boundaries (`Mask_HairMatte.py`, CPU NumPy `compositor.py`), and startup/canary checks.
- `GpuEventTimer` (`rt_prof` & `cin_prof` with `ROOP_PROFILE=1 ROOP_PROFILE_DETAIL=1 ROOP_PROFILE_DETAIL_SYNC=0`) recorded `pending=0`, `dropped=0`, `errors=0` over 600 frames. `GpuEventTimer` times work on the PyTorch CUDA stream; internal ORT/TRT execution streams are reflected in Stage 3 wall/worker times unless captured with an external profiler (`nsys`).

---

## 2. Throughput, Latency & VRAM Certification

Workload: `G:\pinokio\roop-keep\double\d4.mp4` (`1280x720`, `30.0 FPS`, `13,305` total frames), source faceset `ashna`, `--provider tensorrt`, `--threads 20`, first `600` frames (`10,001` frames for sustained leak run) via `app/tools/certify_presets.py`. Counterbalanced ABBA order: `rt_a` -> `cin_a` -> `cin_b` -> `rt_b` plus two `installed` null controls (`null_1`, `null_2`) and two profiled arms (`rt_prof`, `cin_prof`).

### Preset Comparison Table

| Device and preset | Stage 1 ms/frame | Stage 2 ms/frame | Stage 3 ms/frame (Stage 3 FPS) | Sustained end-to-end FPS | 50,000-frame projection | Peak dedicated VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 · Real-Time / High-FPS TRT (`rt_a` / `rt_b`) | 8.81 / 9.14 (`5.29s` / `5.49s`) | 16.21 / 16.42 (`53.37` / `52.69` S2 FPS) | 86.70 / 86.62 (`11.53` / `11.54` FPS) | **8.90 / 8.84** (mean **8.87 FPS**) | **93.6 / 94.3 min** (`1.56 / 1.57 h`) | **5.353 / 5.353 GB** (`< 11.2 GB`) |
| RTX 4070 · Cinematic Video (`cin_a` / `cin_b`) | 5.34 / 10.45 (`3.20s` / `6.27s`) | 16.57 / 17.28 (`52.20` / `50.05` S2 FPS) | 314.71 / 338.96 (`3.18` / `2.95` FPS) | **2.96 / 2.72** (mean **2.84 FPS**) | **281.5 / 306.4 min** (`4.69 / 5.11 h`) | **5.679 / 9.816 GB** (`< 11.2 GB`) |
| RTX 4070 · Null Control (`installed`, `null_1` / `null_2`) | 8.90 / 8.98 (`5.34s` / `5.39s`) | 16.24 / 16.46 (`53.27` / `52.55` S2 FPS) | 174.92 / 175.28 (`5.72` / `5.71` FPS) | **4.98 / 4.96** (mean **4.97 FPS**) | **167.3 / 168.0 min** (`2.79 / 2.80 h`) | **6.734 / 6.734 GB** |
| RTX 4070 · Sustained 10,001 frames (`realtime_trt`, `sustained_10k`) | 0.97 (`9.68s`) | 18.85 (`52.62` S2 FPS) | 150.58 (`6.64 FPS`, `19,218/19,218` faces, `12.8 faces/s`) | **5.87 FPS** (`1707.59s` wall) | **142.0 min** (`2.37 h` at `1.92 faces/frame` density) | **5.355 GB** (flat across 10k frames) |
| RTX 3060 Laptop · Real-Time preset (CUDA tier) | Open | Open | Open | Open | Open | Open (simulated 6 GiB `guided_trimap` verified) |
| RTX 3060 Laptop · Cinematic Video (CUDA tier) | Open | Open | Open | Open | Open | Open (simulated 6 GiB `guided_trimap` verified) |

Notes:
- Swap completeness: `rt_a` and `rt_b` swapped `698/698` faces (`100.0%`); `cin_a`, `cin_b`, `null_1`, and `null_2` swapped `696/696` faces (`100.0%`); `sustained_10k` swapped `19,218/19,218` faces (`100.0%`).
- `sustained_10k` processes `1.92 faces/frame` over frames `0..10000` vs `1.16 faces/frame` on frames `0..599`, so face throughput stays flat (`12.8 faces/s` vs `13.4 faces/s`) while per-frame FPS scales with face count. Dedicated VRAM stayed flat at `5.355 GB` peak (`1180.0 MB` system GPU usage post-cleanup), and process RSS ranged `2.77–10.04 GB` during execution and returned to `9.28 GB` on run cleanup (`4.42 GiB` in `after_render` post-finalize) with zero upward drift.

### Detailed Per-Stage `GpuEventTimer` Breakdown (`ROOP_PROFILE_DETAIL=1 ROOP_PROFILE_DETAIL_SYNC=0`)

Units are mean ms per operation across 600 frames (`pending=0, dropped=0, errors=0` in both arms):

| Operation | `rt_prof` (`realtime_trt`) avg ms | `rt_prof` samples | `cin_prof` (`cinematic_video`) avg ms | `cin_prof` samples | Stage |
| --- | ---: | ---: | ---: | ---: | --- |
| `track_decode` | 0.582 | 520 | 0.655 | 520 | Stage 2 |
| `detection` | 33.794 | 519 | 34.801 | 519 | Stage 2 |
| `track_detect` | 34.563 | 519 | 35.659 | 519 | Stage 2 |
| `track_wait` | 11.742 | 516 | 11.482 | 516 | Stage 2 |
| `track_consume` | 1.691 | 516 | 1.921 | 516 | Stage 2 |
| `decode` | 2.292 | 601 | 2.305 | 601 | Stage 3 |
| `alignment` | 2.251 | 698 | 1.901 | 696 | Stage 3 |
| `crop_flow` | 1.741 | 688 | 1.757 | 681 | Stage 3 |
| `lighting` | 1.315 | 698 | — | — | Stage 3 |
| `swap` | 16.332 | 698 | 26.998 | 696 | Stage 3 |
| `mask` | 6.946 | 1396 | 8.166 | 1392 | Stage 3 |
| `enhance` | — | — | 71.702 | 405 | Stage 3 |
| `enhance_bypass` | — | — | 0.687 | 291 | Stage 3 |
| `mask_flow_lock` | 0.878 | 688 | 0.769 | 681 | Stage 3 |
| `stage4_mask` | — | — | 3.429 | 696 | Stage 3 |
| `detail_carry` | — | — | 28.139 | 681 | Stage 3 |
| `detail_transfer` | — | — | 15.435 | 696 | Stage 3 |
| `stage4_color` | — | — | 65.294 | 696 | Stage 3 |
| `stage4_camera` | — | — | 24.378 | 696 | Stage 3 |
| `stage4_composite` | — | — | 7.163 | 696 | Stage 3 |
| `blend` | 23.952 | 698 | 138.378 | 696 | Stage 3 |
| `encode` | 1.498 | 600 | 1.561 | 600 | Stage 3 |
| `frame_total` | **91.085** | 600 | **344.495** | 600 | Stage 3 |
| `encode_finalize` | 601.714 | 1 | 793.826 | 1 | Stage 4 |

---

## 3. Acceptance, Regression & Build Gates

| Gate | Command & Observed Result |
| --- | --- |
| Stage 1–8B Certification Suite | `app/env/Scripts/python.exe -m pytest app/tests/test_stage1_core_math.py ... app/tests/test_e2e_3stage_pipeline.py -v`: **118 passed, 37 subtests passed, 4 warnings** (`119.99s`). Includes GPU VFR cancel+resume with audio sync, causal Live Mode smoke, and Single Image bypass smoke. |
| CI Light Pytest Profile | `ROOP_TEST_LIGHT=1 app/env/Scripts/python.exe -m pytest app/tests tests -m "not gpu" -q`: **2,608 passed, 956 skipped, 186 deselected, 790 subtests passed, 2 warnings** (`154.00s`). |
| Full Repository Pytest Suite | `app/env/Scripts/python.exe -m pytest app/tests tests -q`: **7,201 passed, 1 failed, 23 skipped, 4 deselected, 16 xfailed, 1,026 subtests passed, 21 warnings** (`2406.20s` / `40m06s`). Single failure: `app/tests/test_stage5_photometric_lens.py::test_stage5_cost_per_face_is_measured_on_the_cpu_compositor` measured `88.20 ms < 60.0` under bulk-suite CPU/EcoQoS pressure after ~25 min of prior tests (passes reliably at `25.30 ms` in standalone/Stage 1–8B runs). |
| `face_engine` Non-GPU Suite | `app/env/Scripts/python.exe -m pytest face_engine/tests -m "not gpu" -q`: **108 passed, 161 deselected, 5 warnings** (`14.99s`). GPU suite not run (`face_engine` compiled engines require per-GPU offline compile). |
| Regression Benchmark (`run.py`) | `app/env/Scripts/python.exe app/run.py --benchmark --benchmark-mode regression --benchmark-frames 600 --benchmark-threads 20`: **PASS** (`6.86 FPS`, `87.53s`, `600/600` = `100.0%` decided & swapped, peak VRAM `7606.2 MB`, baseline recorded). |
| API / Mock Parity Check | `app/env/Scripts/python.exe scripts/verification/check_api_mock_parity.py`: **`[parity] OK`** (`200` backend routes / `164` mock routes / `61` backend frame keys). |
| `react-ui` Lint & Build | `npm run lint`: **0 errors, 5 pre-existing warnings**; `npm run build`: **`vite build` succeeded (`738ms`)** (`>500 kB` chunk warning noted). |
| `react-ui-v2` Lint, Typecheck & Build | `npm run lint`: **0 warnings, 0 errors**; `npm run typecheck`: **exit 0**; `npm run build`: **`vite build` succeeded (`531ms`)**. |
| Physical RTX 3060 6 GB Tier | **Open** (hardware not attached locally). Simulated 6 GiB auto-fallback to `guided_trimap` verified. |

---

## 4. Before vs After Repository Delta

- **Stage 0–8B Code & File Reduction (`019c14d5^..HEAD`):** `448 files changed, 8,355 insertions(+), 71,450 deletions(-)`, including **`186` deleted paths**.
- **Branch Audit:** `32` local and remote branch refs inspected (`git branch -a`). None of the 29 removed legacy angle/stabilization modules remain on `chore/stage8b-certification`; historical feature/archive branches remain intact with no destructive history rewrites.

---

## 5. Default-On Feature Confirmation Checklist

- [x] **Stage 1–2 Geometry & Roll:** `use_3dmm_geometry=True`, `auto_roll_recovery="auto"`, `profile_silhouette_clamp=True`.
- [x] **Stage 3 Occlusion, Overlap & Restores:** `occlusion_weighted_alignment=True`, `pre_recognition_overlap_isolation="auto"`, `pose_gated_far_eye_damping=True`, `pose_gated_anatomical_restores=True`.
- [x] **Stage 4 Temporal Zero-Ghost:** `temporal_trajectory_smooth=True`, `temporal_flow_mask_lock=True`, `temporal_hf_detail_carry=True`.
- [x] **Stage 5 Photometric & Lens:** `hdr_cast_shadow_transfer=True`, `skin_undertone_continuity=True`, `corneal_catchlight_transfer=True`, `inner_mouth_dental_preserve=True`, `expression_micro_wrinkles=True`, `camera_lens_grain_match=True`.
- [x] **Stage 6–8A Matting, Glasses, Multi-View & Presets:** `hair_strand_matting="auto"`, `eyeglass_preservation="auto"`, `multiview_identity_blending="auto"`, fresh-install active preset `cinematic_video`, opt-in defaults OFF (`ultra_diffusion_refiner=False`, `debug_overlay_mode="off"`).
- [ ] **Dual-GPU Hardware Sign-off:** RTX 4070 certified; physical RTX 3060 Laptop 6 GB pass remains pending hardware access.
