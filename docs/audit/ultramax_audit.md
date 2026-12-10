# UltraMax Face Enhancer — Technical Audit Report

- **Repository:** `G:\pinokio\api\roop-ultimate` (commit `f19b3a2`)
- **Hardware Under Test:** NVIDIA GeForce RTX 4070 (`12,281 MiB` VRAM, CC `8.9`, CUDA `12.8`, driver `621.40`, TensorRT `10.9.0.34`, ONNX Runtime `1.23.2`, PyTorch `2.7.0+cu128`, 32 logical threads, 31.7 GiB system RAM)
- **Audit Scope & Constraint:** Read-only code trace, test verification, and reproducible GPU benchmarking. No application source files were edited.
- **Executive Reality Check:** Despite UI labels in `QualityProfilesModal.jsx:43` and `PresetStudioModal.jsx:33` describing UltraMax as *"GPEN-512 + CodeFormer texture residual"*, the live processor (`app/roop/processors/Enhance_UltraMax.py`) executes **`CodeFormer/codeformer.fp16.onnx` (`512x512`) directly** (via `codeformer_w32.py`). On TensorRT (desktop default), **`ROOP_ULTRAMAX_TRT_RING` defaults to `'0'`**, which unconditionally disables `_run_cuda_postprocess()` and forces every face onto the **compatibility host path** — making `UltraMax` **30.8% slower per face** than `Codeformer (fp16)` (`37.99 ± 1.30 ms/face` vs `29.04 ± 1.43 ms/face`) while suffering from a ~31 px eye-mask alignment mismatch, double temporal smoothing, double `LCT` color transfer, and LAB chrominance compression in `ProcessMgr`.

---

## A. End-to-End File Paths & Line Ranges (All Stages)

### 1. Contracts, Policies & Configuration
| Component | File & Line Range | Role |
|---|---|---|
| Agent rules & dual-GPU profiles | `AGENTS.md`, `CLAUDE.md:1-9`, `GEMINI.md:1-9` | Binding rules for RTX 4070 (12 GB) & RTX 3060 Laptop (6 GB); `AGENTS.md` is single source of truth |
| Execution & precision contracts | `CUDA_EXECUTION_POLICY.md:1-258`, `PRECISION_POLICY.md:1-245` | Stream/graph/ZeroCopy rules; CodeFormer FP16 batch band `1x3x512x512` & canary (`SSIM >= 0.96, cosine >= 0.995`) |
| Baselines, plan & build rules | `PERFORMANCE_BASELINE.md:1-261`, `OPTIMIZATION_PLAN.md:1-717`, `docs/development/CONTRIBUTING.md:1-114` | Locked numbers, open 3060 gate, `pytest` runner & generated schema contract |
| Machine default config | `app/default_config.yaml:1-167` | Defaults `selected_enhancer: Restore Ultra`, `enhancer_align: false`, `stabilize_enhancer: true (0.6)`, `stabilize_hf_texture: true (0.15)` |
| Live desktop config | `app/config.yaml:1-250` | `selected_enhancer: UltraMax`, `swap_model: hyperswap`, `mask_engine: RealityUX`, `auto_bypass_restorer_native_swap: true`, `enhancer_align: false`, `codeformer_fidelity: 0.55`, `ultramax_swap_lowband: true`, `ultramax_detail_weight: 0.75`, `enable_xseg_occlusion: true`, `color_transfer_mode: lct`, `color_match_after_enhance: true`, `stabilize_enhancer: true (1)`, `stabilize_hf_texture: true (0.2)`, `merger_clarity: 1`, `merger_sharpen: 1`, `merger_match_sharpness: true (0.7)`, `merger_grain_match: 0.2`, `merger_hist_match: 0.3`, `subsample_upscale: 256px`, `provider: tensorrt`, `trt_precision: mixed`, `max_threads: 20` |
| Model registry | `app/roop/enhancer_inventory.py:28`, `face_engine/models/zoo.py` (`codeformer_fp16`) | Maps `UltraMax` -> `CodeFormer/codeformer.fp16.onnx` |

### 2. Upstream Extraction, Swapper Execution & Pre-Enhancer Color
| Stage | File & Line Range | Exact Behavior |
|---|---|---|
| Face crop extraction & alignment | `app/roop/face_util.py:2804-2840, 3532-3555`; `app/roop/face_analyser.py:680-780` (`canonicalize_face_alignment`) | `WARP_TEMPLATES` (`arcface_112_v1`, `arcface_112_v2`, `mtcnn_512`, `ffhq_512`). `swap_template_points()` picks `% 128` offset for `128/256/512` `arcface`. Warps plate crop using `cv2.warpAffine(..., flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)` |
| Pixel boost / swap tiling | `app/roop/ProcessMgr.py:5926-5932, 6507-6643` | Default `subsample_size = 256`; `hyperswap`/`realswap` run at `model_output_size = 256` (`1` tile), `inswapper` runs at `128` (`4` tiles -> `explode_pixel_boost` at `6628`). Supports `Run` (`FaceSwapInsightFace.py:2412-2480`), `RunBatch` (`2527`), `RunBatchMulti` (`2545`) |
| Swapper inference (`hyperswap` / `realswap`) | `app/roop/processors/FaceSwapInsightFace.py:2412-2480` | Runs primary ONNX via `self._infer` (`session.run()`). For `realswap`, runs `hififace` secondary & composites eyelid annulus (`_mix_outputs` at `2479`) |
| Pre-enhancer color transfer | `app/roop/ProcessMgr.py:6662-6670`; `app/roop/procmgr_color.py:320-600` | Runs `apply_color_transfer(fake_frame, aligned_img)` BEFORE UltraMax (`mode: lct` in `app/config.yaml`) |
| Enhancer alignment gate (`_realign`) | `app/roop/ProcessMgr.py:6860-6912`; `Enhance_UltraMax.py:306` | `UltraMax` sets `model_template = 'ffhq_512'` (`306`) and does NOT set `force_align = True`. With `enhancer_align: false`, `_realign` (`6868-6869`) evaluates to **`False`**, so UltraMax receives a **256x256 swap-template crop** rather than an `ffhq_512` crop |
| Smart restorer bypass gate | `app/roop/ProcessMgr.py:6931-6944`; `app/roop/smart_restorer_bypass.py:106-178` | When `auto_bypass_restorer_native_swap: true` and `swap_model` in `('hyperswap', 'alpha', 'realswap')` and `face_bbox_height <= 320.0`, UltraMax is skipped and `apply_dog_unsharp_mask` (`44-105`) runs instead |

### 3. UltraMax Initialization, Network Execution & IOBinding
| Stage | File & Line Range | Exact Behavior |
|---|---|---|
| Pool & thread policy | `Enhance_UltraMax.py:248-289`; `ProcessMgr.py:6927-6946` | `_POOL_SINGLE_CONTEXT_BELOW_GB = 15.5` caps `SessionPool` to **1 context** on both RTX 4070 (12 GB) & RTX 3060 (6 GB). `self_excluding = True` waives `_gpu_guard`'s global lock because a `SessionPool(size=1)` exists |
| Model rewrite (`float64` -> `float32` scalar `w`) | `app/roop/processors/codeformer_w32.py:1-104`; `Enhance_UltraMax.py:487-510` | Rewrites `w` input from `double` to `float32` so TRT/CUDA graphs accept dynamic `codeformer_fidelity` without engine rebuild |
| Precision, TRT cache, cuDNN & canary | `Enhance_UltraMax.py:512-545`; `app/roop/precision_policy.py:123-125, 181-182, 563-660`; `app/roop/aux_canary.py:640-710` | Resolves `'ultramax'` -> `'codeformer_fp16'` (`mixed` on TRT); builds ORT session at `ORT_ENABLE_EXTENDED`; runs `aux_canary.guard('codeformer.fp16', ...)` (`SSIM >= 0.96, cosine >= 0.995`) |
| CUDA Graph planning & `FixedIOSlot` | `Enhance_UltraMax.py:546-565`; `app/roop/processors/graph_tune.py:196, 339-376, 514-520` | `graph_tune.plan_for(..., name='ultramax', size=512)` enables CUDA Graph capture on RTX 4070 (`'ultramax'` is NOT in `DEFAULT_OFF` at `graph_tune.py:520`). Replaces `(sess, iob)` with `(sess, FixedIOSlot)` |
| Resize & Preprocessing | `Enhance_UltraMax.py:566-567, 1054-1065, 1182-1209` | Upscales 256x256 input to `512x512` via **`cv2.INTER_CUBIC`** (`1183`). Host path uses prebuilt `self._lut` to gather `BGR uint8 HWC -> RGB NCHW` in **`[-1.0, 1.0]`** (`in_dtype` = `float16` or `float32`). CUDA path scales `(permute(2,0,1).flip(0) / 127.5) - 1.0`. Fidelity `w` is read from `roop.globals.codeformer_fidelity` (`float32` when rewritten by `codeformer_w32`) |
| ORT Inference paths | `Enhance_UltraMax.py:1040-1112, 1214-1248`; `app/roop/optimized_processor.py:995-1350` | **CUDA path (`_run_cuda_postprocess`):** Blocked on TensorRT unless `ROOP_ULTRAMAX_TRT_RING=1` (`1049-1051`). Otherwise runs `FixedIOSlot.run_device` (`1070`), `ZeroCopyBufferPool` (`1078-1085`), or raw `iob.bind_input`/`bind_output` (`1097-1112`) with ORT-owned output copied via `ort_cuda_output_to_torch` (`enhance_common.py:156`). **Host path (`Run`):** Runs `FixedIOSlot.run(x)` (`1215-1217`) with H2D+D2H inside `FixedIOSlot`, or plain CPU-bound ORT `iob.bind_cpu_input` + `copy_outputs_to_cpu()` (`1223-1242`) |

### 4. Intra-UltraMax Post-Processing & Stage 7 Hook
| Stage | File & Line Range | Exact Behavior |
|---|---|---|
| NaN / Inf & collapse guards | `Enhance_UltraMax.py:1124-1131, 1249-1273`; `enhance_common.py:288-355` | Checks `torch.isfinite(restored).all()` / `np.isfinite(hwc.sum())`; clamps `[-1, 1]`, rescales to `[0, 255]`, rejects collapsed flat outputs via `looks_collapsed` |
| Swapper chroma retention | `Enhance_UltraMax.py:1132-1134, 1278-1287`; `enhance_common.py:232-249, 300-314` | `chroma = 0.0` default (`ROOP_ULTRAMAX_CHROMA`): discards CodeFormer's chroma and copies `src512` chrominance (`Y_restored + (src512 - Y_src)`) |
| Structure sharpen | `Enhance_UltraMax.py:365-398, 1135-1138, 1294-1299` | Unsharp mask on full 512 crop: `restored + 0.18 * (restored - blur(restored, 0.8))` (applied on GPU in CUDA path, or quantized `uint8` on CPU before GPU upload in Host path!) |
| Low-band swap recombination | `Enhance_UltraMax.py:401-437, 1139-1145, 1312-1318, 1329-1340`; `app/roop/enhance_blend.py:1-135` | Keeps swap low-band `blur(src512, 2.0)` and adds `ultramax_detail_weight * (restored - blur(restored, 2.0))` (`weight = 0.75` default) |
| Eye protection (`_protect_swapped_eyes`) | `Enhance_UltraMax.py:659-691, 722-876, 1150, 1321, 1343` | Replaces eye ellipses in `restored` with sharpened `src512` (`_PROTECT_EYE_SHARPEN`), then blends corneal core (`core_mix`) back toward gradient-aligned (`agreement > 0.35`) `restored` + `core_sharp` (`0.55` gain) |
| Asymmetric eye rebalance | `Enhance_UltraMax.py:694-719, 878-985, 1151, 1322, 1344` | Computes 3x3 Laplacian score per eye ellipse; if `max > 1.25 * min` (`_EYE_BALANCE_TRIGGER`), unsharp-lifts weaker eye (`_EYE_BALANCE_MAX`, `sigma=0.75`) |
| Stage 7 Mouth Dynamics & XSeg Occlusion Hook | `Enhance_UltraMax.py:1190-1202, 1348-1359`; `app/roop/pipeline_manager.py:41-93`; `app/roop/enhancers/anatomical_engine.py:38-108`; `mouth_dynamics.py:21-348`; `occlusion_governor.py:76-260` | Calls `PipelineManager.process_enhancer_crop(res_frame, orig_crop, target_face)` -> `MouthDynamicsEngine` (maps frame 68-pt inner-lip coords via `target_face._aligned_M`, gates on MAR >= 0.15) -> if `enable_xseg_occlusion`, runs `OcclusionGovernor.predict_xseg_occlusion_mask` (`xseg.onnx`) + erodes/feathers occluders back from `aligned_img` |
| Output resize back | `Enhance_UltraMax.py:1152-1165, 1360`; `enhance_common.py:45-64` | Returns `(restored, scale_factor=2)` when input was `256x256` and output is `512x512` (does NOT downsample to 256 when `input_size < 512`) |

### 5. Downstream Compositing, Stabilization, Masking & Threading
| Stage | File & Line Range | Exact Behavior |
|---|---|---|
| Dark-skin protection & profile far-eye damp | `ProcessMgr.py:6981-7006`; `app/roop/appearance_conditioning.py:79-86, 218-234` | `protect_restorer_output()` & `damp_far_eye()` |
| Temporal crop smoothing (Whole-crop One-Euro) | `ProcessMgr.py:6705-6708, 7022-7024`; `app/roop/one_euro.py:581-740` (`EnhancerStabilizer`) | Runs pre-mask (`ROOP_ENH_STAB_PREMASK=1` default) with `stabilize_enhancer_strength=1` (`alpha` floor `0.15`, refreshed to `0.5` every 30 frames) |
| Temporal HF optical-flow texture carry | `ProcessMgr.py:7039-7046`; `app/roop/temporal_smoother.py:821-1200` (`HighFrequencyFlowStabilizer`) | Warps previous frame's HF band (`sigma=1.0`) via 64x64 DIS flow + bilateral filter and blends with weight `0.2` (`stabilize_hf_texture_weight`) |
| Post-enhance Color Match & Merger post-ops | `ProcessMgr.py:7097-7166`; `app/roop/procmgr_merger.py:106-517` | Runs `detail_transfer` (if >0), **`color_match_after_enhance` (2nd LCT pass against `INTER_AREA` resized `aligned_img`)**, `light_harmonizer` (if True), then `apply_merger_post` (`plate_sharpness_gate`, `apply_hist_match`, `apply_clarity`, `apply_sharpen`, `apply_motion_blur`, `apply_grain_match`, `apply_degrade`) |
| Mask fusion (XSeg / RealityUX / SAM2) + Paint/Erase brush | `ProcessMgr.py:6712-6750, 7168-7275`; `procmgr_masking.py:1772-1820`; `Mask_RealityUX.py:155-245`; `Mask_XSeg.py:181-196`; `Mask_SAM2.py:277-302` | Dense masks compute `img_mask` (`0` = swap, `1` = keep plate), apply `MaskStabilizer` / `mask_flow_warp`, and composite `enhanced_frame` (`512`) via `_composite_mask`. Manual paint/erase brush (`self.face_masks`) blends `exclude`/`include` over `enhanced_frame` at `7179-7275` (`INTER_LINEAR` for mask, `INTER_CUBIC` for `aligned_img` 256->512) |
| Final paste-back to full target frame | `app/roop/procmgr_masking.py:761-850` (`paste_upscale`) | Warps `512x512` `upsk_face` into bounded frame ROI (`ROOP_BLEND_ROI_WARP=1`) via `cv2.warpAffine(..., flags=_paste_interp())` (`INTER_CUBIC` default), blends `blend_ratio`, rim lighting match, and composites under `img_matte` |
| Multi-worker threading & `ROOP_STAB_STREAMING` | `app/roop/procmgr_batch.py:321, 900-1200`; `app/roop/procmgr_stabilization.py:1-471`; `app/roop/runtime_scheduler.py:300` | Default desktop uses `use_parallel_stab` (`ROOP_STAB_PARALLEL=1`, `ROOP_STAB_STREAMING=0`): 10 workers x 24f blocks (`wu=6`). Note `procmgr_stabilization._DEDUP_ENHANCERS` explicitly excludes `'ultramax'`. Setting `ROOP_STAB_STREAMING=1` routes to `RuntimeScheduler` frame-mode with **1 CUDA inference owner** (`_inference_workers = 1` at `procmgr_batch.py:1164`) |

---

## B. Confirmed Bugs & Hazards

### B1. Default TensorRT Flag Disables CUDA Post-Process (`ROOP_ULTRAMAX_TRT_RING=0`) — Silently Defeating CUDA Graph IOBinding Gain
- **Location:** `app/roop/processors/Enhance_UltraMax.py:314-315, 1043-1051, 1063-1070` vs `app/roop/processors/graph_tune.py:514-520`.
- **Mechanism:** On TensorRT (desktop default), `graph_tune` enables CUDA graph capture for `'ultramax'` (`[UltraMax] CUDA graph ON`). However, `_run_cuda_postprocess()` checks:
  ```python
  if uses_tensorrt and not (ring is not None and self._trt_ring_enabled()):
      self._cuda_iob_available = False
      return None
  ```
  Because `_trt_ring_enabled()` defaults `ROOP_ULTRAMAX_TRT_RING` to `'0'`, **the very first face latches `_cuda_iob_available = False`**, bypassing `FixedIOSlot.run_device()` and all pure-GPU post-ops. `Run()` drops to the compatibility host path (`1207-1360`), where it runs `FixedIOSlot.run(x)` (full CPU->GPU->CPU transfer), runs CPU `luma_only_recolour` + `_structure_sharpen`, and then **re-uploads both `restored` and `src512` to CUDA (`1310-1311`)** for `_lowband_blend_gpu` & eye protection and downloads to CPU again (`1323`).
- **Measured Impact:** `+14.13 ms/face` penalty (`69.60 ms` with default `TRT_RING=0` vs `55.47 ms` with `TRT_RING=1`, Section E2), and **`UltraMax` runs 30.8% slower than `Codeformer (fp16)`**.

### B2. Eye Protection & Rebalance Mask ~31 px Misalignment When `enhancer_align=false`
- **Location:** `Enhance_UltraMax.py:306, 666, 701, 918`, `app/default_config.yaml:22`, `app/config.yaml:33`, `ProcessMgr.py:6846-6869`, `app/roop/processors/Enhance_CodeFormer.py:48-55`.
- **Mechanism:** `_eye_masks_cpu()`, `_rebalance_masks_cpu()`, and `_rebalance_eye_detail_gpu()` compute eye coordinates using `swap_template_points(512, 'ffhq_512')`. However, `Enhance_UltraMax` does NOT set `force_align = True`, and both `default_config.yaml` and `config.yaml` ship `enhancer_align: false`. Thus `ProcessMgr.py:6868` sets `_realign = False`, handing UltraMax an `arcface` (for `hyperswap`/`inswapper`) or `arcface_112_v2` (for `realswap`) crop where **the face is ~17% larger and eyes sit ~31 px higher** than `ffhq_512`.
- **Consequence:** `_protect_swapped_eyes` and `_rebalance_eye_detail` draw their hardcoded ellipses ~31 px too low on the crop — missing upper lashes/lids and applying unsharp/rebalance blending onto lower orbital cheeks/under-eye skin, producing asymmetric/localized eye-box artifacts.

### B3. Per-Face Synchronous GPU Stalls (`.item()`, `torch.cuda.synchronize()`, Stream 0)
- **Locations & Mechanisms:**
  1. `_rebalance_eye_detail_gpu` (`Enhance_UltraMax.py:935`): calls `vals.mean().item()` inside a 2-eye loop on **every face**, forcing 2 synchronous PyTorch CUDA-to-host stalls per face.
  2. `_run_cuda_postprocess` (`1124, 1129`): calls `.all().item()` and `.item()` twice per face for finite/collapse checks before post-ops.
  3. Manual CUDA IOBinding path (`1098-1112`) & `FixedIOSlot.run_device` (`graph_tune.py:339-376`): calls `torch.cuda.current_stream().synchronize()`, `iob.synchronize_outputs()`, and `ort_cuda_output_to_torch()` (which invokes `torch.cuda.synchronize()` + `cudaMemcpy` + `cudaStreamSynchronize(0)` in `enhance_common.py:156-225`), stalling Stream 0 across worker threads.

### B4. CUDA Stream & Device Hardcoding Hazards in `_run_cuda_postprocess`
- **Locations:** `Enhance_UltraMax.py:1048, 1054-1057, 1078-1085, 1105-1109`.
- **Hazards:**
  1. **Multi-GPU device hardcoding:** `get_zero_copy_pool(0)`, `.to('cuda')`, `bind_input(..., 'cuda', 0)`, and `slot.run(..., 0)` hardcode CUDA device `0`, ignoring `roop.globals.cuda_device_id`.
  2. **Scalar `fidelity` cross-stream race under `ring.lease`:** At `1054-1057`, `source` and scalar `fidelity` tensors are allocated on `torch.cuda.current_stream()` **outside** `with ring.lease(...)` (`1078`). Inside `ring.lease`, PyTorch switches to `ring.worker_stream()` (`optimized_processor.py:1242`) without recording an event from the caller stream for `fidelity`'s async H2D copy.

### B5. Multi-Worker Mutation Hazard on `target_face.aligned_img` / `_aligned_M` & Stage 7 XSeg Double Work
- **Location:** `ProcessMgr.py:6948-6960`; `Enhance_UltraMax.py:1192-1199, 1350-1357`; `app/roop/enhancers/occlusion_governor.py:147-219`; `app/roop/enhancers/mouth_dynamics.py:48-130, 341-344`.
- **Hazards:**
  1. `ProcessMgr.py:6951-6960` mutates `target_face.aligned_img` and `target_face._aligned_M` in-place during `p.Run`, then resets both to `None`. Any path that shares a `Face` dict/object across concurrent workers or skips cleanup risks cross-face `aligned_img` / `_aligned_M` aliasing.
  2. With `app/config.yaml`'s `enable_xseg_occlusion: true`, Stage 7 (`PipelineManager.process_enhancer_crop`) executes a **second XSeg (`xseg.onnx`) TRT inference inside UltraMax** (`+340 MiB` VRAM for `mask:xseg:governor`, `+~31.6 ms/face` when enabled in isolated probes) even though `Mask_RealityUX` / `Mask_XSeg` runs immediately downstream in `ProcessMgr`.
  3. **`compute_mar` 106-point blind spot (`mouth_dynamics.py:48-130`):** `compute_mar` returns `0.0` (bypassing Stage 7 mouth restoration) whenever a face carries 106-point landmarks instead of `landmark_3d_68` (intentional contract documented in `test_stage7_mouth_occlusion_governor.py:test_mar_106_point_landmarks_is_unknown_not_invented`, but means 106-only faces skip inner-mouth protection).
  4. **256->512 upsampling in Stage 7 (`occlusion_governor.py:244-245`, `mouth_dynamics.py:341-344`):** `target_face.aligned_img` is 256x256 while `res_frame` is 512x512, so Stage 7 upsamples `original_crop` and mouth/occlusion masks from 256->512 using `INTER_LINEAR`/`INTER_CUBIC`, blurring edges where Stage 7 composites back original teeth/occluders.

### B6. Disconnected REST/UI Endpoints & Stale Diagnostics
- **Locations:** `app/roop/api/enhancer_routes.py:49-265, 420-571`, `react-ui/src/components/EnhancerSettings.tsx:50-244`, `react-ui-v2/src/screens/Tuning.jsx:13-14`, `app/tests/diag_ultramax_cost_and_colour.py:76`, `app/tests/bench_ultramax_vs_codeformer.py:34-39`.
- **Mechanisms:**
  1. `/api/enhancer/ultramax/settings` tries to write `roop_globals.ultramax_skin_strength` and `roop_globals.ultramax_blend_ratio` (`enhancer_routes.py:260-263`) — **neither attribute exists in `roop.globals` or `Enhance_UltraMax`**.
  2. `/api/enhancer/ultramax/compile` runs `_compile_engine_task` which only `asyncio.sleep()`s (`0.3 + 0.5 + 0.3` s) and fabricates `models/trt_cache/ultramax_{precision}_{provider}.plan` (`459`) without compiling anything (`Tuning.jsx:13-14` explicitly warns about this).
  3. `tests/test_ultramax_e2e.py:231-263` validates image quality & telemetry against `simulate_ultramax_enhancement()` (a synthetic OpenCV mock) and the fake `enhancer_routes.py` state rather than executing `Enhance_UltraMax.Run()`.
  4. `app/tests/diag_ultramax_cost_and_colour.py:76` crashes with `AttributeError: 'FixedIOSlot' object has no attribute 'bind_cpu_input'` when CUDA graphs are enabled, and `app/tests/bench_ultramax_vs_codeformer.py:39` crashes (`TypeError: 'NoneType'`) on the local 206-frame `s1.mp4` (`frame 300 > 206`).

### B7. Silent CPU / Bypass Traps
1. **`auto_bypass_restorer_native_swap: true` (`app/config.yaml:6`, `ProcessMgr.py:6937`):** Silently skips UltraMax on every face `<= 320 px` tall (`hyperswap`/`realswap`) and substitutes `apply_dog_unsharp_mask` (`44-105`), which explains why `720p` clips like `d1.mp4` (`267 px` face height) never reach UltraMax unless disabled or zoomed (`s7.mp4` = `517 px` DOES run UltraMax).
2. **`batchMatrix.js:18` fallback:** `DEFAULT_ENHANCER = 'Restoreformer++'` can silently leak into batch matrix rows if `settings.selected_enhancer` is empty.
3. **`virtualcam.py:81`:** Live camera mode forcibly overrides `selected_enhancer = "None"`, so UltraMax never runs in Live Mode.

---

## C. Root Causes of Waxy / Plastic Output & Missing Micro-Texture

The "waxy / plastic" appearance observed with `app/config.yaml` is **not caused by a single step**; it is the cumulative result of **six stacked low-pass / smoothing / attenuation stages** across UltraMax and `ProcessMgr`:

1. **Double / Triple Geometric Resampling Blur (`256 -> 512 -> Frame`):**
   - Plate crop enters swapper at `subsample_upscale: 256px` (`INTER_CUBIC` in `face_analyser.py`). `hyperswap_1a_256` emits a `256x256` swap crop (already lacking true `512px` skin pores).
   - `Enhance_UltraMax.Run()` (`1183`) bicubically upscales `256 -> 512` (`INTER_CUBIC`) before feeding `codeformer.fp16.onnx`.
   - `procmgr_masking.py:812-814` (`paste_upscale`) warps the `512x512` result back into the frame ROI with `_paste_interp()` (`INTER_CUBIC`).
   - Additionally, `ROOP_BLEND_ROI_WARP` / manual mask (`ProcessMgr.py:7197, 7245, 7266`) and SAM2/RealityUX resize masks with `INTER_LINEAR`.

2. **UltraMax Low-Band Replacement Attenuates High-Frequency Pore Detail by 25% (`ultramax_detail_weight = 0.75`):**
   - CodeFormer (`codeformer.fp16.onnx` at `codeformer_fidelity = 0.55`) already outputs smooth VQ-GAN quantized facial skin.
   - `luma_only_recolour` (`1134`/`1279`) discards CodeFormer chroma and copies `src512` (the blurred 256->512 swap) chroma.
   - `_lowband_blend_gpu` / `frequency_blend` (`1141`/`1333`) then discards CodeFormer's low-band illumination/tone (`sigma=2.0`) and keeps only **`0.75 * (restored - blur(restored, 2.0))`** added onto **`blur(src512, 2.0)`**. Any 1–2 px dermal pores inside `blur(restored, 2.0)` are discarded and replaced by the blurry 256->512 swap low band, while high-frequency detail is attenuated by 25%.

3. **Double Temporal Smoothing Stack (`EnhancerStabilizer` + `HighFrequencyFlowStabilizer`):**
   - **`EnhancerStabilizer` (`app/config.yaml:183-184`, `stabilize_enhancer: true, stabilize_enhancer_strength: 1`):** Blends the **entire enhanced crop** temporally with `base_cutoff = 0.02` (`alpha` down to `0.15`), averaging sub-threshold skin pore variations across ~6 frames (confirmed in our 600-frame live render: `464 blends, crop motion backed off 419 (90.3%), structure released on 437 (94.2%)`).
   - **`HighFrequencyFlowStabilizer` (`app/config.yaml:185-186`, `stabilize_hf_texture: true, stabilize_hf_texture_weight: 0.2`):** Runs immediately after (`ProcessMgr.py:7039-7046`), warping & blending the remaining `sigma=1.0` HF band across 3 frames using 64x64 DIS optical flow (`cv2.INTER_LINEAR` warp + bilateral filter).
   - Together, **temporally varying micro-texture is flattened twice** while macro illumination stays crisp — the textbook signature of waxy CG skin.

4. **Global Chroma Flattening (`merger_clarity: 1`) + Double `LCT` Color Transfer:**
   - `ProcessMgr.py:6666` applies `apply_color_transfer(..., mode='lct')` before UltraMax; **`color_match_after_enhance: true` (`ProcessMgr.py:7119-7130`) runs `lct` a second time after UltraMax** against an `INTER_AREA`-resized `aligned_img` + `target_conditioned_appearance` (`0.50` scaling).
   - `apply_merger_post` (`procmgr_merger.py:208-320`) then runs `apply_clarity` with `merger_clarity: 1`, which compresses LAB `A/B` chrominance toward mean via **`tanh((chan - mean) / 16) * 14.5`** — globally desaturating/flattening natural skin-tone micro-variation (blush/capillary mottling).

5. **Aggressive / Misaligned Eye Region Overwrite (`_protect_swapped_eyes`):**
   - `_protect_swapped_eyes` (`741-795`, `797-876`) overwrites the eye ellipses with `src_sharp` (sharpened 256->512 `hyperswap` pixels) and only admits UltraMax detail where `gradient_agreement > 0.35`, modulated by `colour_agreement = exp(-|restored-source|.mean()/28.0)`.
   - Combined with Bug B2 (~31 px `ffhq_512` vs `arcface` vertical offset), **lower orbital skin/cheeks are replaced with blurry sharpened 256px swap pixels** rather than 512px skin detail, while upper eyelids miss protection.

6. **Plate Sharpness Gate + `detail_transfer_strength = 0.0`:**
   - In `app/config.yaml`, `detail_transfer_strength` is `0.0` (`ProcessMgr.py:7097`) and `identity_detail_strength` is `0.0` (`7316`), so neither real plate micro-pores nor V2 consensus texture is injected back; meanwhile `merger_match_sharpness: true` (`headroom=0.7`) caps `apply_sharpen` (`1.0`) and `apply_clarity` (`1`) to `0.7x` of the plate's HF energy (`procmgr_merger.py:153-173`).

---

## D. TensorRT Engine Caching, Entry Points & Install/Update Contract Audit

### D1. TensorRT Engine Caching Behavior (`codeformer.fp16.onnx`)
- **Base Parent Namespace (`app/roop/core.py:361-474`):** Constructed from GPU/CUDA/TRT/ORT versions + global `trt_precision` (`mixed`), `_lnfp32_seq_heur` (LayerNorm FP32 fallback + sequential build + build heuristics), and hashed `builder_config` (`workspace_bytes`, `partition_iterations`, `builder_optimization_level=3`, `cuda_graph`, `auxiliary_streams`). Result observed on RTX 4070:
  `mixed_NVIDIA_GeForce_RTX_4070_sm0809_cuda12.8_drv621.40_trt10.9.0.34_ort1.23.2_lnfp32_seq_heur_b3_a-1_g0_c40b4a7d8494df527`
- **Shape Profile Suffix (`app/roop/trt_shape_profile.py:355-425`):** Because `codeformer_w32` keeps `x` static `1x3x512x512` and dynamic/scalar `w`, UltraMax & `codeformer_fp16` resolve the exact same batch band `(1,1,1)` (`_sp` suffix `_spx1x3x512x512x1x3x512x512` -> **shared engine cache directory between `UltraMax` and `Codeformer (fp16)`**, confirmed in `test_graph_tune.py::test_both_enhancers_resolve_to_one_engine_cache`!).
- **FP16 vs FP32 Invalidation (`app/roop/precision_policy.py:181-182, 230-247, 474, 590, 656`):**
  - `canonical_model_key('ultramax', ...)` maps to `'codeformer_fp16'` (`mixed` & `fp16` safe; `PRECISION_OVERRIDES` has NO override for `codeformer.fp16`, `BUILD_OVERRIDES` overrides `codeformerv0.1` to level 5 but leaves `codeformer.fp16` at global level 3).
  - Switching `trt_precision` (`fp32` vs `mixed` vs `fp16`) changes `cache_namespace` AND `_force_fp32()` appends `_{safe_tag}_fp32` to isolate FP32 caches.
  - Switching `ROOP_TRT_BUILD_HEURISTICS`, `builder_opt`, `auxiliary_streams`, `cuda_graph`, or workspace bytes changes `builder_config` hash and creates a new directory cleanly without overwriting old engines (`core.py:455-469`).
  - **Canary Eviction (`app/roop/aux_canary.py:649-702`):** `_chain_alias` hashes `(model_digest, graph_name, engine_hashes, chain_options, spec, runtime_stamp)` into `.roop/` canary store; any changed `.engine`/`.onnx`/TRT option invalidates `cached_pass` and triggers a live canary re-check (`aux_canary.guard('codeformer.fp16')`) and downgrade to FP32/CUDA if cosine `< 0.995` or SSIM `< 0.96`.

### D2. Entry Point Inventory (How Every Surface Invokes UltraMax)
| Entry Point | File & Lines | Invokes UltraMax? | Notes |
|---|---|---|---|
| **Studio Single-Frame Preview** | `app/api.py:5038-5360` -> `roop/core.py:1297-1325` (`live_swap`) | **Yes** (unless `solo_stage` in `('detect','mask','swap','gaze_mouth')`) | Uses `get_processing_plugins(mask_engine, swap_model=swap_model)` (`core.py:960, 1030`), sets `roop_globals.is_preview = True`, serialized by `_preview_request_lock` & `_target_context_lock` |
| **Video Render (React UI)** | `app/api.py:5646-5810` (`POST /api/swap`, `_run_swap`) -> `roop/core.py:1437` -> `ProcessMgr.run_batch_inmem` | **Yes** | Passes `get_processing_plugins` with `ROOP_STAB_PARALLEL=1`, 10–20 workers, full stabilizer chain |
| **Live Mode (Webcam / VirtualCam)** | `app/routes_livecam.py:85-103` -> `app/roop/virtualcam.py:71-111` | **NO (Deliberately bypassed)** | `virtualcam.py:81` forces `roop.globals.selected_enhancer = "None"` before calling `get_processing_plugins` |
| **Batch Matrix & Recipe Matrix** | `react-ui/src/components/BatchSwap.jsx:464-470, 658, 1869-1905`; `faceswap/batchMatrix.js:18, 43, 123, 269-306`; `app/routes_queue.py:424-437` (`POST /api/queue/add_batch`) -> `_run_swap` | **Yes** (via `settings.selected_enhancer` or per-row override) | Notice `batchMatrix.js:18` falls back to `DEFAULT_ENHANCER = 'Restoreformer++'` if `settings.selected_enhancer` is falsy; Strategy 4 (`stageCartesian`, `stageSequential`) uses `createJobPayload` which inherits `base.selected_enhancer` (`UltraMax` from `defaults.js:40`) |
| **CLI Distributed Render** | `app/roop/distributed_render.py:1-100` -> spawns `run.py --project --render` children | **Yes** | Enforces `LEAN_POOL_ENV` (`ROOP_TRT_POOL=1`) per worker; shares parent project config (`UltraMax`) & cache namespace |
| **Legacy Gradio UI (`start_legacy.js`)** | `start_legacy.js:1-60`; `app/ui/tabs/faceswap_tab.py:247, 411-419, 893-993` | **Partial / Frozen** | Dropdown at `faceswap_tab.py:247` does **not** list `"UltraMax"`, though `value=roop.globals.CFG.selected_enhancer` passes through if set in `config.yaml` (`legacy_ui_check.py` gates launch) |
| **Dead UltraMax Routes** | `app/roop/api/enhancer_routes.py:260-263, 459, 476-571`; `react-ui/src/components/EnhancerSettings.tsx` | **No-op / Mock** | Writes nonexistent `roop.globals.ultramax_*`; `/compile` only sleeps and fakes a `.plan` path |

### D3. Update Contract, Standalone Install & Reference Baselines
- **`docs/development/UPDATE_CONTRACT.md:1-182`:** `tools/gen_update_manifest.py` binds Schema 2 `update_manifest.json` (`tracked_file_hashes`) to `SENSITIVE_FILES` (`app/provision_runtime.py`, React `package.json`/lockfiles, hardware profiles `rtx4070_12gb`/`rtx3060_laptop_6gb`, CC `8.9`/`8.6`, `segmented-video-v1`). Later stages modifying dependencies, React manifests, or sensitive files must keep `gen_update_manifest.py --check` (`test_update_manifest_head.py`) and `.githooks/pre-commit` passing. (`update.js` currently uses `update_manager.py sync`).
- **`app/tests/test_standalone_install.py:1-215`:** Enforces that `app/env`, `app/models`, `app/facesets` are real local directories (not NTFS junctions/symlinks), gitignored, `activate` matches `app/env`, and zero tracked code references upstream (`NEEDLES` check) outside `ALLOWED`.
- **`benchmarks/baselines/`:** Contains 12 Stage 0–9 baseline artifacts (`benchmark_results.json`, `benchmark_stage0_results.json`, `benchmark_stage0_summary.csv`, `benchmark_stage2_lifecycle.json`–`benchmark_stage9_temporal_tracking.json`, `trace_frame_analysis.json`). Note `benchmark_stage6_restore_ultra.json` records `FAST`/`BALANCED`/`QUALITY`/`ULTRA` Restore Ultra profiles (`38.94 ms` FP32 vs `25.31 ms` mixed inference, `72.05 ms` total latency) and `benchmark_stage8_compositing.json` shows Stage 8 LAB/OkLab compositing at `116.41 ms/face` at `512x512` (the cost basis for keeping `ROOP_ULTRAMAX` lean). Do not overwrite `benchmarks/baselines/` until replacement changes are accepted.

---

## E. Baseline Tests & Measured Metrics (RTX 4070 Live Runs)

All tests and benchmarks below were executed cleanly against unmodified repository code on **NVIDIA GeForce RTX 4070 (12,281 MiB)** using `app\env\Scripts\python.exe`.

### E1. Existing Automated Test Suite Results
| Command | Scope | Result | Caveat |
|---|---|---|---|
| `app\env\Scripts\python.exe -m pytest app/tests/test_enhancer_ultramax.py app/tests/test_enhancer_names.py app/tests/test_enhancer_guards.py app/tests/test_enhancer_output_guard.py app/tests/test_enhancer_pool.py app/tests/test_codeformer_w32.py app/tests/test_smart_restorer_bypass.py app/tests/test_enhance_common_gpu.py tests/test_stage7_ultramax_hook.py tests/test_stage7_mouth_occlusion_governor.py -v` | Core UltraMax unit logic, pool sizing, `codeformer_w32`, Stage 7 hook & guards | **137 passed** (0 failed, 0 skipped) in `11.99s` | UltraMax ORT sessions are mocked in unit tests |
| `app\env\Scripts\python.exe -m pytest tests/test_ultramax_e2e.py app/tests/test_graph_tune.py app/tests/test_aux_canary.py app/tests/test_merger_postops.py -v` | CUDA graph tune, aux canary, merger postops, `test_ultramax_e2e` | **183 passed** (8 subtests, 0 failed, 0 skipped) in `18.93s` | `tests/test_ultramax_e2e.py` uses synthetic `simulate_ultramax_enhancement`, not `Enhance_UltraMax` |
| `app\env\Scripts\python.exe -m pytest app/tests/test_standalone_install.py app/tests/test_update_manifest_head.py app/tests/test_aux_canary.py app/tests/test_smart_restorer_bypass.py -q` | Standalone install, update manifest (`HEAD`), canary, smart bypass | **98 passed** (14 subtests, 0 failed, 0 skipped) in `33.87s` | — |

### E2. Isolated Network & Per-Face Latency + VRAM Measurements

1. **Pure Network Latency (`tools/bench_enhancer_graph.py --provider tensorrt --only ultramax,codeformer_fp16`):**
   - `codeformer_fp16` (`TensorrtExecutionProvider`): `plain_ms = 21.922 ms`, `graph_ms = 20.408 ms` (`+6.91%` gain), `max_abs_diff = 0.0`, `finite = true`.
   - `ultramax` (`TensorrtExecutionProvider`): `plain_ms = 23.010 ms`, `graph_ms = 21.555 ms` (`+6.32%` gain), `max_abs_diff = 0.0`, `finite = true`.

2. **Isolated Full `Enhance_UltraMax.Run()` vs `Enhance_CodeFormer.Run()` (`$env:PROF_CLIP='G:\pinokio\roop-keep\single\s7.mp4'; app\env\Scripts\python.exe app\tests\bench_ultramax_vs_codeformer.py`, `enable_xseg_occlusion` off / `sync_config=False`, 5 rounds x 40 iters):**
   - `Codeformer (fp16)` (`TensorrtExecutionProvider`): **`29.04 ± 1.43 ms/face`**
   - `UltraMax` (default `ROOP_ULTRAMAX_TRT_RING=0`, compatibility host path): **`37.99 ± 1.30 ms/face`** (**0.764x / `-30.8%` wall vs `Codeformer (fp16)`**)
   - Without `_structure_sharpen` (`ROOP_ULTRAMAX_TEXTURE=0`): `32.41 ms/face` (`_structure_sharpen` CPU cost = **`5.58 ms/face`**).
   - Process VRAM (`nvidia-smi`): `1876 MiB` baseline after `angle_bench.init_pipeline` + `codeformer_fp16` -> `2098 MiB` (`+222 MiB` UltraMax 1st context) -> `2350 MiB` peak during bench.

3. **Live-Config (`sync_config=True`, `enable_xseg_occlusion: true`) `ROOP_ULTRAMAX_TRT_RING=0` vs `1` Probe on `s7.mp4` (`256x256` crop -> `512x512`, 50 timed calls after 10 warmup):**
   - **Default (`ROOP_ULTRAMAX_TRT_RING=0`):** **`69.60 ms/face`** (`_cuda_iob_available = False`, `graphed = True`, compatibility host path, PyTorch peak CUDA allocation `48.5 MiB`, system VRAM `3709 MiB` vs `2226 MiB` base — includes `xseg:governor` `+340 MiB` session).
   - **Ring Enabled (`ROOP_ULTRAMAX_TRT_RING=1`):** **`55.47 ms/face`** (`_cuda_iob_available = True`, `graphed = True`, CUDA tensor post-process via `FixedIOSlot.run_device`, PyTorch peak CUDA allocation `51.5 MiB`, system VRAM `3699 MiB`) -> **14.13 ms/face (`20.3%`) faster** with negligible (`+3.0 MiB`) PyTorch peak diff.

### E3. End-to-End 600-Frame Production Video Render Benchmark
- **Command:**
  `app\env\Scripts\python.exe app\run.py --benchmark --benchmark-mode regression --benchmark-frames 600 --benchmark-clip "G:\pinokio\roop-keep\single\s7.mp4" --benchmark-source "G:\pinokio\roop-keep\faceset-v1-backup-2026-09-03\harjot.png" --benchmark-threads 20`
- **Active Config (`app/config.yaml` synced):** `swap_model=hyperswap`, `selected_enhancer=UltraMax`, `mask_engine=RealityUX`, `provider=tensorrt`, `trt_precision=mixed`, `enhancer_align=false`, `auto_bypass_restorer_native_swap=true` (`s7.mp4` face height = `517 px > 320 px`, so zero faces were bypassed).
- **Measured End-to-End Metrics (RTX 4070, 600 frames `1280x720` @ 30 fps):**
  - **Raw Decode / Encode:** `432.2 fps` decode / `1463.7 fps` (`hevc_nvenc`) encode
  - **Main Processing Stage (`[Pipeline]`):** `21.6 s` = **`27.82 fps`** (`0.65 faces/frame`, **`18.2 faces/s`**)
  - **End-to-End Render (`batch_process_with_options`, incl. Pre-Pass):** **`13.43 fps`** (`wall = 44.68 s`, `frame p50 = 282.8 ms`, `p99 = 465.4 ms`, output p99 interval `57.0 ms`)
  - **Peak VRAM (NVML 50 ms polling):** **`9,226.3 MB`** (`before render: 3,565.7 MB`; GPU util mean `65.4%`, peak `100.0%`)
  - **Per-Stage Breakdown (`StageClock`):**
    - `decode`: `600` calls, `0.915 s` (`1.525 ms/call`)
    - `detect`: `600` calls, `23.440 s` (`39.066 ms/call`)
    - `swap`: `483` calls, `27.372 s` (`56.671 ms/call`)
    - `mask`: `966` calls, `25.414 s` (`26.308 ms/call`)
    - `enhance` (**UltraMax**): **`483` calls**, `53.220 s` busy (summed across 10 workers), **`110.187 ms/call`** (`9.08 per-thread fps`)
    - `encode`: `600` calls, `1.645 s` (`2.742 ms/call`)
  - **Proof of Execution:** `[UltraMax] 483 faces restored (codeformer.fp16, compatibility host path, swapper chrominance); swap low band + 0.75 x restorer detail on 483`; `[Stabilize] enhancer stabiliser: 464 blends, crop motion backed off 419 (90.3%), structure released on 437 (94.2%)`; swap decided `392/600 (65.3%)`, face-region changed `371/394 (94.2%)`.

---

## F. Stage 2 — Functional, Numerical, Synchronisation & Threading Fixes (2026-12-10)

Scope as briefed: fix every UltraMax bug this audit identified, without speed work or new visual effects. Restore Ultra, GPEN Realistic, GPEN 256 Pro and every other enhancer are untouched: their code paths, `enhance_common.luma_only_recolour(_tensor)` and `FixedIOSlot.run_device` are unchanged. Run on the same RTX 4070, same clip, same config, same command as E3.

### F1. What was fixed, where, and the test that pins it

| Audit item | Defect | Fix | Where | Pinned by |
|---|---|---|---|---|
| **B1** TRT never took the GPU route | A graphed TensorRT session was refused the device route along with the external-binding routes. The first face latched the host path, and the output went GPU→CPU→GPU→CPU. | A **graphed** session takes the device route. Its `FixedIOSlot` owns every buffer and binds no Torch pointer, so the striping/deadlock that caused the gate cannot occur. It is fed device-to-device on the slot's own non-blocking stream (`FixedIOSlot.run_device_streamed`, new). Ungraphed TRT external binding stays opt-in (`ROOP_ULTRAMAX_TRT_RING=1`). The log now says `CUDA tensor post-process, graphed device route`. | `Enhance_UltraMax._run_cuda_postprocess_on_stream`, `graph_tune.FixedIOSlot.run_device_streamed` | `TensorRTGraphedSessionTakesTheDeviceRoute`, `FixedSlotDeviceRouteUnderManyWorkers` |
| B1, host route | When the device route is unavailable, the host route post-processed on the CPU, uploaded both crops for low band + eyes, then downloaded again. | With CUDA, the host route runs the **same** GPU chain: one upload of the network output (fp16) and the crop, one download. Without CUDA it is pure CPU (no upload at all). | `Enhance_UltraMax.Run` | `NonCudaPathNeverTouchesCuda` |
| **B2** eye masks ~31 px low | Masks were drawn at FFHQ-512 template eyes on an arcface / arcface_112_v2 crop. | Masks are placed from **this face's landmarks**: `kps` through the crop's own `_aligned_M`, ×512/input. They are sized by the crop's similarity scale over the FFHQ fit's scale (whole-face scale, so a yawed face's foreshortened eye gap cannot shrink them). Validated (scale 0.5–2, centres within the crop ±25%), else the template. Built from cached pre-blurred patches placed by integer translation, so CPU and GPU read identical masks. Template-path masks are unchanged (max 1e-5). | `_face_geometry`, `_eye_masks_cpu/gpu`, `_rebalance_masks_cpu/gpu` | `EyeMasksFollowTheFace` (arcface crop, FFHQ crop, 7 invalid inputs, ~75° yaw, crop-border eyes, CPU/GPU parity) |
| **B3** per-face host syncs | `.item()` ×2 in rebalance, boolean indexing `lap[sel]`, `.item()` ×3 on finite/collapse, device-wide `torch.cuda.synchronize()` in the output copy. | The post chain carries finite/collapse flags as device tensors, read once after the final download. Rebalance scoring is masked sums + `argmin` + `torch.where` on device. The graphed route syncs only its own streams. The chain runs clean under `torch.cuda.set_sync_debug_mode('error')`. | `_post_gpu`, `_finish_gpu`, `_rebalance_eye_detail_gpu` | `GpuPostProcessHasNoHostSync` |
| B3, legacy stream | Every worker's post-process shared the legacy default stream, so one face's download waited for 19 other workers' kernels. | Each worker thread gets its **own non-blocking stream** (same pattern as `Mask_FaceParser`). The single per-face host wait covers only that face. `ROOP_ULTRAMAX_WORKER_STREAM=0` = old behaviour. | `_worker_stream` | `EachWorkerPostProcessesOnItsOwnStream` |
| **B4** device 0 hard-coded; fidelity outside the lease | `get_zero_copy_pool(0)`, `.to('cuda')`, `bind_input(...,0)`. The fidelity tensor was made on the caller's stream before `ring.lease` switched streams. | Device index from the session's `device_id` (fallback `roop.globals.cuda_device_id`) everywhere. Fidelity is made inside the lease. | `_device_index`, `_torch_device`, ring branch | `test_the_ring_is_asked_for_this_processors_device` |
| **B5.1** shared Face mutated | `target_face.aligned_img` / `_aligned_M` were written on the shared Face and reset after `Run()`. An exception skipped the reset, and a Face reachable from two workers could read the other's crop. | The enhancer gets a **private shallow view** carrying both. The shared Face is never written. | `ProcessMgr._face_view_for_enhancer` | `ProcessMgrStampsTheMatrix` (rewritten: behavioural) |
| B5.2–B5.4 | Stage 7 XSeg double work; 106-point MAR blind spot; 256→512 upsampling in Stage 7 | **Not changed.** These are configuration or documented contracts, or correct by design: Stage 7 maps landmarks through `_aligned_M` and resizes masks consistently. Changing them is speed / feature work, out of this brief. | — | — |
| **B6.1** settings writes to nonexistent globals | — | The writes were `hasattr`-guarded, so they never ran. Removed, with a comment saying the two values have no runtime consumer. | `enhancer_routes.update_settings` | — |
| **B6.2** fake compile | Slept ~1.1 s and reported "Engine compilation successful" with an invented `.plan` path. | Reports truthfully that nothing is compiled here (the engine is built and cached by ORT on first use). Same status shape. | `enhancer_routes._compile_engine_task` | `tests/test_ultramax_e2e.py` (unchanged, passes) |
| B6.3 | `test_ultramax_e2e` image metrics use a synthetic mock | **Not changed**; the real `Run()` is now covered by `tests/test_ultramax_stage2_fixes.py`. | — | — |
| **B6.4** stale diagnostics crashed | `diag_ultramax_cost_and_colour.py` called `bind_cpu_input` on a `FixedIOSlot`. `bench_ultramax_vs_codeformer.py` read frame 300 of a 206-frame clip. | The diag feeds a graphed slot through `run()`. The bench reads the middle frame of a short clip and fails loudly if none. | `app/tests/diag_*`, `bench_*` | — |
| B7 | Bypass for small faces, batch-matrix default, Live Mode forcing None | **Not changed**: configuration, not bugs. Noted for the operator. | — | — |

### F2. Numerical and colour-space fixes (found while fixing B1–B5)

| Defect | Effect | Fix | Pinned by |
|---|---|---|---|
| NaN reached the blurs: `torch.clamp` keeps NaN, so one overflowed value spread into its neighbours before the guard rejected the face. The host route's `uint8(NaN) = 0` painted black. | Black specks / black face on FP16 overflow | `nan_to_num` first, a device flag rejects the face, and the unenhanced crop is returned | `NonFiniteAndRangeSafety` (NaN, ±Inf, flat) |
| No clamp after the bicubic upsample for crops > 512 | `.to(uint8)` wraps 256→0: black speckle on bright edges | Clamp then round before the cast | `test_upsample_to_a_larger_crop_saturates_instead_of_wrapping` |
| Fidelity read raw from globals | NaN / string / out of range went to the network | `_fidelity()`: finite, clamped to [0, 1], default 0.5 | `test_fidelity_is_sanitised` |
| Luminance transfer clipped per channel | On speculars and deep shadows one channel saturates first, so the pixel misses its luminance and its **hue bends** | Gamut-safe: target luminance + source chroma × the largest k ≤ 1 that stays in range. Identical (<1e-3) wherever nothing clips; exact luminance and unchanged hue direction where it does. UltraMax only; the shared helper still serves GPEN. | `LuminanceTransferIsGamutSafe` |
| Truncating casts after the sharpen and the rebalance (`astype(uint8)` floors) | −0.5 level bias on every lifted pixel | `np.rint` before the cast | CPU path tests |
| GPU rebalance scored with the 4-neighbour Laplacian; CPU uses `cv2.Laplacian(ksize=3)` = `[[2,0,2],[0,-8,0],[2,0,2]]` | The two paths could disagree on whether, and how hard, to lift an eye | One kernel, OpenCV's | `RebalanceScoresMatchOpenCV` |
| Gaussian taps were built by device kernels on one worker's stream and read from a shared cache by others | Cross-stream read of unfinished taps (latent once streams are per worker) | Built on the host and uploaded (complete on return); now equal to `cv2.getGaussianKernel` bit for bit (were 1 ulp off) | parity tests |
| Cached device masks shared across streams | Eviction could free memory another stream still reads | Each entry has a build event the reader waits on, plus `record_stream` on every hit | `test_cached_masks_are_complete_when_another_stream_reads_them` |
| `new_tensor(...)` kernel uploads per face | A blocking H2D copy (stream sync) inside the eye operators on every face | Uploaded once per device | — |

**sRGB vs linear (the brief's question).** Every composite mixed **sRGB code values** and **truncated**: the matte paste (`paste_upscale`), the XSeg / RealityUX / SAM 2 crop composite (`_composite_mask`), and the paint / erase brush (4 sites). Mixing code values is gamma darkening: black/white at α 0.5 gives 128 where linear light gives 188, and skin 180 over hair 60 gives 120 against 137. The truncation took a further 0.5 level off the same band. Together they produce the dark fringe at occluder edges. All sites now go through `roop/linear_blend.py`:

- The blend is done in **gamma 2.0** and rounded. It is exact at α 0 and 1 for every pair of code values (exhaustive test).
- Its mean error against exact sRGB-linear is 1.9 levels (max 8–10); the old mix was 12.4 off (max 60–73). Black/white at 0.5 gives 180; skin/hair gives 134.
- The exact sRGB curve was built first and rejected as a measured speed cost (F4).
- `ROOP_LINEAR_BLEND=0` restores the sRGB mix (still rounded), for A/B only.

**Guards kept.**

- **TRT engine cache keys:** no session option, provider option, precision or engine-cache path changed. The only provider-related change is the runtime route gate (`not graphed`), so no stale `.engine` can be loaded.
- **Non-CUDA paths** (DirectML / ROCm / MPS / CPU): the CPU chain never imports or touches CUDA (asserted with `_post_gpu` patched to raise).
- **CUDA tests** carry `pytest.mark.gpu` and skip without a device.

### F3. Tests

- New: `tests/test_ultramax_stage2_fixes.py`, **37 tests**. They cover:
  - IOBinding validity on a real ORT CUDA session: 8 threads on 1 slot and on a 2-slot pool, 40 calls each, every result checked against its own input;
  - no host sync;
  - NaN / Inf / flat / bicubic wrap;
  - highlight / shadow gamut;
  - eye geometry including ~75° yaw and border eyes;
  - CPU/GPU parity;
  - Laplacian kernel;
  - linear-blend exactness;
  - device index;
  - per-worker streams;
  - cross-stream cache;
  - the non-CUDA path.
- Updated for the new contracts:
  - `tests/test_stage7_ultramax_hook.py`: the source-text pin of the mutate-then-reset became a behavioural test of the view;
  - `app/tests/test_mask_reuse.py`: it pinned the truncating sRGB composite;
  - `app/tests/test_7_boost_fixes.py::test_fix5`: it mocks `current_stream`, so it opts out of the worker stream.
- UltraMax-related set (E1's two commands + the new file + `test_mask_reuse`): **372 passed, 0 failed**.
- Full suite: see F5.

### F4. Speed — counterbalanced, same session, same command as E3

Command: E3's, unchanged (`app\env\Scripts\python.exe app\run.py --benchmark --benchmark-mode regression --benchmark-frames 600 --benchmark-clip "G:\pinokio\roop-keep\single\s7.mp4" --benchmark-source "G:\pinokio\roop-keep\faceset-v1-backup-2026-09-03\harjot.png" --benchmark-threads 20`). Arm A = HEAD `f19b3a2` source files copied in; the fix arms are the working tree at that point. Every run: 600/600 frames, swap decided 391/600, changed 370/394, 481 faces enhanced. Every fix arm logs `CUDA tensor post-process, graphed device route` on all 481 faces; every A arm logs `compatibility host path`. Logs are in `.pinokio-sessions/20261210-133941-669b92a2/output/bench_*.log`.

| Set (order run) | Fix version | Fix e2e fps | HEAD e2e fps | e2e ratio | Fix pipeline fps | HEAD pipeline fps | pipeline ratio |
|---|---|---|---|---|---|---|---|
| 1: A1 B1 · A2\* B2 B3 A3 | B: GPU post chain on the shared default stream, exact sRGB-linear blend | 12.90, 13.29, 12.81 | 13.65, 13.28 | **96.5%** | 27.09, 27.93, 26.20 | 29.57, 28.13 | 93.8% |
| 2: A4 C1 C2 A5 | C: + per-worker streams | 13.69, 13.36 | 13.75, 13.79 | 98.2% | 28.49, 26.83 | 29.46, 28.79 | 95.0% |
| 3: A6 D1 D2 A7 A8 D3 | D: + gamma-2.0 blend | 13.04, 13.24, 13.28 | 13.11, 13.43, 13.18 | 99.6% | 27.55, 26.99, 28.07 | 28.20, 28.38, 27.71 | 98.0% |
| 4: E1 A9 A10 E2 | E: + fewer full-image blend passes | 13.37, 12.93 | 13.71, 13.40 | 97.0% | 28.15, 27.42 | 29.68, 28.87 | 94.9% |
| **3 + 4 pooled** (5 v 5) | D/E | **13.17** | **13.37** | **98.6%** | **27.64** | **28.57** | **96.7%** |
| vs E3's Stage 1 baseline | D/E | 13.17 | 13.43 | **98.1%** | 27.64 | 27.82 | **99.3%** |

\* A2 overlapped a pytest run and is excluded. Faces/s moves with pipeline fps (0.65 faces/frame in every run): pooled 17.97 vs 18.58.

**Verdict on the 98% gate:**
- End to end, the gate is **met**, but narrowly: 98.6% of same-session HEAD and 98.1% of the Stage 1 baseline.
- The `[Pipeline]` (Stage 3) clock is **96.7%** of same-session HEAD. That is short of 98% against HEAD, although it is 99.3% of the Stage 1 baseline.
- The HEAD arms alone span 13.11–13.79 fps (5%), so a 1–3% cost is at the edge of what this rig resolves. It reads as a small real cost, not as zero.

**Where the remaining cost is (measured, not inferred).**
- The GPU post chain costs **1.7 ms of GPU time per face but 7.5 ms of host dispatch** (227 kernels at ~30 µs each, most of it with the GIL held; `torch.profiler` + wall clock, 512² crop). It was 8.4 ms with 267 kernels before the last trim.
- Stage 3 is GIL-bound (py-spy 88%, 2026-12-08). So that host time is taken from the other workers: in the fix arms the **swap and mask network calls themselves** run 2–4 ms slower per call (swap 52.7–57.2 vs 49.4–53.6 ms; mask 27.0–28.4 vs 24.7–27.0), while `enhance` itself is level (95.6–105.9 vs 97.9–106.9 ms).
- Most of the 7.5 ms is the eye operators (protect 4.3 ms, rebalance 1.4 ms), which HEAD **also** ran on the GPU. The added part is the colour transfer (0.5 ms after the trim), the sharpen (0.3) and the guard flags (0.5).
- The CPU work this removed (colour transfer, a 5.6 ms sharpen, two uploads and a download) was GIL-free, so it never cost the other workers anything.
- The next lever is fusing the eye operators: a CUDA graph per worker or a fused kernel. That is speed work, out of this brief.

**Not measured:** the final trim (8.4 → 7.5 ms host dispatch per face, fewer colour-transfer ops, cached landmark canvases) and the release-time cache drop. Their counterbalanced set (F1 A11 A12 F2 F3 A13) was stopped by the host during F1 because the system was low on memory, and it was not re-run. Both changes only remove work.

**Negative results (kept, with numbers):**
1. *The GPU post chain on the legacy default stream* (set 1): −3.5% e2e. Every face's download drained 19 other workers' queued kernels. Fixed by per-worker streams (set 2).
2. *Exact sRGB-curve linear blend*: 9.4 ms on a 512² composite against the old sRGB mix's 4.0 ms; +1.0 ms per mask call and +1.6 ms per paste in the render. Replaced by gamma 2.0: 3.7 ms single-threaded (old 4.9 in the same run); 1.35 vs 1.31 ms amortised at 20 threads. The float paste is now 1.37 vs 1.18 ms at 20 threads.
3. *Not caching landmark-placed mask canvases* (assumed rare repeats): wrong. The crop is aligned on the same landmarks, so the integer eye centres repeat. Caching them takes mask building from 1.3 ms to 0.08 ms of host dispatch per face.

### F5. Quality and full suite

**Output.**
- Against the stored golden, `face_ssim_mean` falls **0.9707 → 0.9641** (HEAD arms 0.9706–0.9707; fix arms 0.9641 in every run). That is now a FAIL against the 0.97 threshold.
- `face_ssim_min` 0.8778 → 0.8759: the FAIL below 0.90 was already there at HEAD.
- Face PSNR 40.4 → 38.6 dB; frame PSNR 45.1 → 44.1 dB.

The change is localised (`output/diff_A1_B1/`, `output/diff_A10_E2/`: mean-|Δ| heat map, worst frames, eye zooms):
- It is a horizontal band at the eye line, plus a faint broad face-wide difference from the colour transfer and blend rounding.
- On frontal frames the fix keeps the swap's own lash line and lid crease, where HEAD showed CodeFormer's soft lid. This is the eye protection landing on the eyes (B2) instead of 31 px below them.
- No seam, halo, speckle or NaN: 4 pixels that are black in the fix and not in HEAD, over 600 frames; 0 `non-finite` / `collapsed` messages in any fix run.

**The golden was recorded with the misplaced masks.** It was **not** updated (`--benchmark-update-baseline` is the operator's call).

**Full suite** (`app/env/Scripts/python.exe -m pytest`, 43 min): **8413 passed, 16 failed**, 33 skipped, 12 xfailed. Every failure was re-run against the HEAD source files:
- **13 fail identically at HEAD**, so they are pre-existing:
  - 5 × `face_engine/tests/test_launcher.py`
  - `face_engine/tests/test_stage3_gpu.py::test_batched_swap_equals_one_face_at_a_time`
  - `test_api_access`
  - `test_batcher_mask_exclusion`
  - `test_nonfrontal_router::test_processmgr_builds_and_resets_it`
  - `test_process_mgr_layout`
  - 3 × `test_temporal_smoother_wiring`

  Several of the ProcessMgr ones read `run_batch_inmem`'s source text, which 9c83d85 split.
- **1 was this change, and is fixed:** `test_release_signoff_vfr_color_cancel::...swap_batches_in_flight...` measured 40.7 MB still allocated after a stop (bound 16). The class-level GPU caches outlived `release_resources()`; `Release` now drops them (`test_release_frees_the_class_level_device_caches`). All `CooperativeCancel` tests pass.
- **2 fail only in the full run and pass alone with the fix:**
  - `test_aux_canary::test_a_changed_model_is_a_miss` (`WinError 145`, temp directory not empty on cleanup);
  - `test_hardware_portability::...not_one_worker_per_1_5gb` (the tier is derived from live free memory: 3 instead of 20 under suite load).

  Neither touches code this change modified.

**Zero NaNs / artifacts:** 0 in the renders (above), and NaN / ±Inf / FP16-saturation inputs are tested on both paths.

### F6. Open
- Fuse the eye operators (the remaining 5.7 ms of host dispatch per face) and re-measure. That is the only lever left on the ~2% pipeline cost.
- Re-run the stopped F set on the final code.
- Update the golden after reviewing `output/diff_*`.
- Not run: the RTX 3060 (CUDA EP, external-binding route), DirectML / ROCm / MPS hardware (the CPU chain is unit-tested only), `ROOP_STAB_STREAMING=1` end to end (the device route is per-call and per-thread, so it has no state that streaming mode could share).
