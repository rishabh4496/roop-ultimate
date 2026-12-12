# Roop Ultimate — Refactoring & Upgrade Pipeline State

**Current Gate:** `Stage 0 = COMPLETE` (Read-Only Forensic Audit, Baseline & Architecture Freeze)  
**Active Constraint:** Zero application source edits permitted during Stage 0. All findings below reflect directly inspected source files prior to Stage 1–7 execution.

---

## 1. Stage Gate Tracker

| Stage | Scope | Status | Verification Gate |
|---|---|---|---|
| **Stage 0** | Exhaustive Codebase Forensic Audit, Reference Architecture Extraction, Data Contracts & Existing-Feature Addendum | **COMPLETE** | `docs/SWAP_FORENSIC_AUDIT.md`, `docs/A_TIER_ARCHITECTURE_SPEC.md`, `docs/PIPELINE_STATE.md` |
| **Stage 1** | Detection Rescue Fixes, `lm68_lazy` Cadence & Per-Frame TRT / Mask / Enhancer Fallback Resilience | **PENDING** | `pytest -m "not gpu"` + regression swap-rate check (`d1/d4` 600 frames) |
| **Stage 2** | Persistent Tracking, Async `TemporalFaceTracker` Lead Sync, Track-Veto Double-Jeopardy Fix, VFR Seek Alignment & Landmark Smoothing (`lm68` + `autorotate`) | **PENDING** | 600-frame counterbalanced A/B + jitter/dropout audit (`test_performance_regression.py`) |
| **Stage 3** | Swapper Contract, `.dfm` ONNX Adapter (`ModelRegistry`) & MediaPipe+Delaunay Profile Piecewise Warp (`\|yaw\| >= 42°`) | **PENDING** | `swap_canary` SSIM >= 0.98 + 45–90° yaw silhouette fidelity test |
| **Stage 4** | Unified `MaskBundle`, `xseg3_optimizer` Affine Mapping, BiSeNet/Occlusion/Clip2Seg Fixes & `MaskStabilizer` Single-Pass Keying | **PENDING** | Occlusion/hair/glasses mask IoU & 0 double-filter verification |
| **Stage 5** | Restorer Bypass Consistency, `UltraMaxCudaSlot` Finite Ordering Fix, Dual-Restorer Clarity Path, LivePortrait Post-Hook & HiFace Static/Dynamic Wrinkles | **PENDING** | FP16 collapse canary (`PSNR > 48 dB`, `Cosine > 0.9995`) + expression/wrinkle retention A/B |
| **Stage 6** | Skin-Masked Color (`MKL/LCT/RCT`), Relighting & Multiband Compositing, Seeded Grain & Optical-Flow Motion Blur, `temporal_compositing`/`temporal_quality` Fixes | **PENDING** | Pixel determinism noise floor <= `0.7142/255` mean, zero 64x64 matte smear |
| **Stage 7** | Distributed GOP 12-Frame Pre-Roll/Post-Roll Overlap Halos, Sliced Automation Unlock & React UI 2.0 Parity / Offline Bundle Guard | **PENDING** | Multi-GPU chunk boundary seam invariance test + UI 2.0 `verify:offline` + `test_standalone_install.py` |

---

## 2. File Modification Inventory (Stages 1–7)

> Every file below is scoped for Stages 1–7 only; none have been modified during Stage 0. Companion binding policy docs (`PRECISION_POLICY.md`, `CUDA_EXECUTION_POLICY.md`, `OPTIMIZATION_PLAN.md`, `PERFORMANCE_BASELINE.md`) must be updated in the same commit whenever any Stage alters model precision, execution providers, or baseline measurements.

| Stage | Target Files to Modify / Add | Summary of Planned Change |
|---|---|---|
| **Stage 1** | `app/roop/face_util.py`, `app/roop/yoloface.py`, `app/roop/retinaface.py`, `app/roop/face_detector.py`, `app/roop/gpu_recovery.py`, `app/roop/processors/Mask_XSeg.py`, `app/roop/processors/Mask_XSeg3.py`, `app/roop/processors/Mask_RealityUX.py`, `app/roop/ProcessMgr.py` | Honor `det_size=320` on `_rescue_downscaled`; trigger pyramid/padded/downscaled rescues when `initial_dets` is empty; tighten `LM68_PROBE` from `12` to `4`; add non-fatal per-frame TRT -> CUDA/ORT session rebuild fallback to masks/enhancers/detectors instead of silent `fallback_frame` unswapped writes. |
| **Stage 2** | `app/roop/procmgr_tracking.py`, `app/roop/temporal_tracker.py`, `app/roop/temporal_state_machine.py`, `app/roop/ProcessMgr.py`, `app/roop/selected_routing.py`, `app/roop/face_contact.py`, `app/roop/tracker.py`, `app/roop/range_seek.py`, `app/roop/procmgr_runtime.py` | Sync `TemporalFaceTracker.plan`/`update` shapes & reservations across worker lead; enforce `track_veto >= acquire + margin` & restore `all_input` track-ID sorting; preserve `_adaface_embedding` & `landmark_3d_68` in `ConfidenceAwareInterpolator` & smoothers; fix `autorotate` dense landmark re-extraction & `applied_rotation_action` checks; align Stage 3 readers with `RangeSeeker` on VFR streams; wire `faceset_manager.py` into `ProcessMgr`. |
| **Stage 3** | `app/roop/processors/FaceSwapInsightFace.py`, `app/roop/processors/frame/model_registry.py`, `app/roop/processors/frame/dfm_swapper.py` *(new)*, `app/roop/face_analyser.py`, `app/roop/face_util.py`, `app/roop/geometric_alignment.py`, `app/roop/processors/frame/face_swapper.py` | Clean-room ONNX `.dfm` model loader + `MaskBundle` mask extraction; conditional MediaPipe 468/478-pt + canonical-topology Delaunay piecewise warp fallback for `\|yaw\| >= 42°`; fix legacy `ARCFACE_DST_128` coordinates in dormant `face_swapper.py`. |
| **Stage 4** | `app/roop/pipeline_contracts.py` *(new)*, `app/roop/xseg3_optimizer.py`, `app/roop/processors/Mask_XSeg3.py`, `app/roop/processors/Mask_RealityUX.py`, `app/roop/processors/Mask_Clip2Seg.py`, `app/roop/processors/Mask_FastSAM.py`, `app/roop/processors/Mask_MobileSAM.py`, `app/roop/procmgr_masking.py`, `app/roop/ProcessMgr.py`, `app/roop/enhancers/mouth_dynamics.py`, `app/roop/globals.py` | Introduce `MaskBundle`; warp `target_face.kps` through `affine_M` in `xseg3_optimizer` & `Mask_XSeg3`; decouple BiSeNet accessory gate on missed XSeg regions and fix BGR->RGB in `Mask_Clip2Seg`; add landmark prompts for FastSAM/MobileSAM; remove duplicate `MaskStabilizer.apply` call; default `mask_edge_mode='distance'` & `mask_flow_warp=True`; rotate `apply_eyes_area` ellipses by roll & blend in linear float light; support 106-pt MAR in `compute_mar`. |
| **Stage 5** | `app/roop/processors/ultramax_cuda_slot.py`, `app/roop/processors/Enhance_UltraMax.py`, `app/roop/processors/Enhance_RestoreUltra.py`, `app/roop/processors/Enhance_GFPGAN.py`, `app/roop/processors/Enhance_GPEN.py`, `app/roop/processors/Enhance_GPENRealistic.py`, `app/roop/processors/Enhance_GPEN256Pro.py`, `app/roop/processors/Expression_LivePortrait.py`, `app/roop/smart_restorer_bypass.py`, `app/roop/identity_detail.py`, `app/roop/procmgr_color.py`, `app/roop/processors/ultramax_realism.py` | Move `nan_to_num` *after* `_post_gpu` finite check (preventing silent grey FP16 output); enforce uniform `should_bypass_restorer` across all enhancers & prevent `RestoreUltra` clarity double-run on bypassed crops; add `identity_plus_micro_clarity` dual-restorer mode + HiFace landmark-guided dynamic/static wrinkle preservation before LivePortrait hook. |
| **Stage 6** | `app/roop/procmgr_color.py`, `app/roop/light_harmonizer.py`, `app/roop/procmgr_merger.py`, `app/roop/grain_match.py`, `app/roop/motion_blur.py`, `app/roop/temporal_compositing.py`, `app/roop/temporal_quality.py`, `app/roop/ProcessMgr.py`, `app/settings.py`, `tools/gen_settings.py` | Mask RCT/LCT/MKL covariances over non-occluded skin pixels; fix `temporal_compositing` aligned crop sizing (stop 64x64 full-frame smearing) & remove `0.65` transparency multiplier; fix `temporal_quality` reading `output` luma & handle `rerun_alignment`; wire optical-flow motion blur & post-paste correlated seeded film grain; regenerate `settings.schema.json` & `settingsCatalog.js` if settings change. |
| **Stage 7** | `app/roop/distributed_render.py`, `app/roop/procmgr_batch.py`, `app/api.py`, `app/roop/timeline_tracks.py`, `react-ui-v2/src/preview/Toolbar.jsx`, `react-ui-v2/src/preview/Stage.jsx`, `react-ui-v2/src/preview/Loupe.jsx`, `react-ui-v2/src/studio/Overlays.jsx`, `react-ui-v2/src/studio/Tools.jsx`, `react-ui-v2/src/studio/Timeline.jsx`, `react-ui-v2/package.json`, `react-ui-v2/scripts/verify-offline-bundle.mjs` *(new)* | Implement 12-frame pre-roll/post-roll IDR overlap halos & global frame-offset `keyframes`/`fidelity_ramps`/`mask_parameters` evaluation in `distributed_render.py`; close React UI 2.0 feature parity gaps (blend/diff/heatmap compare modes, rotated wipe angle, 3.5x split loupe, feathered undoable mask brush, chapter markers); add `verify:offline` check matching React UI 1.0. |

---

## 3. ADDENDUM TO STAGE 0 — Comprehensive Existing-Feature & Architecture Audit

### 3.1 Existing Feature Inventory & React UI 1.0 vs. React UI 2.0 Parity Check

To prevent duplication of already-built features in Stages 1–7, every listed subsystem was audited directly in code:

1. **Full-Bleed Canvas, Compare Tools, Loupe & Mask Brush:**
   - **React UI 1.0 (`react-ui/src/components/faceswap/`):** *Feature-complete reference implementation exists.*
     - `InteractivePreview.jsx:118-123` + `PreviewCanvas.jsx:76, 237-257`: supports `slider` (vertical, horizontal, 0–360° `wipeAngle`), `blend` (alpha opacity slider), `quad`, `diff` (composite difference), and `heatmap` (`drawAmplifiedHeatmap` with `diffGain` 1–10 and `'turbo'|'inferno'` colormap).
     - `InteractivePreview.jsx:163-165, 2158-2191`: circular `180x180` Loupe defaulting to `3.5x` (`3.5 -> 5.0 -> 8.0`) with `loupeSplit=true` (`ORIG` left / `SWAP` right).
     - `InteractivePreview.jsx:173-176, 538-590` + `maskBrush.js:17-50` + `maskStrokes.js:27-78`: feathered paint/erase canvas mask brush (`brushSize` 8–120, `brushFeather` 0–1, radial gradients) with full stroke replay and undo/redo history channel (`STROKES_CHANNEL`).
   - **React UI 2.0 (`react-ui-v2/src/studio/` & `preview/` & `screens/b/`):** *Partial parity only — gaps identified for Stage 7:*
     - `studio/Viewport.jsx:52-55, 80-437` + `styles/preview.css`: full-bleed viewport with pan/zoom.
     - `preview/Toolbar.jsx:13-20` + `preview/Stage.jsx:28-86`: modes `'swap'`, `'original'`, `'compare'`, `'quad'`, `'reference'`, `'grid'`; `WipeHandle` supports vertical/horizontal `'v'|'h'` only (**missing** standalone `'blend'` alpha slider, standalone `'diff'`/`'heatmap'` modes, and 360° `wipeAngle` — difference currently lives only inside `QuadView` `preview/Panes.jsx:27-32`).
     - `preview/Loupe.jsx:8-13`: hardcoded `CELLS=15, ZOOM=8` RGB pixel inspector (**missing** `3.5x` split before/after loupe).
     - `studio/Overlays.jsx:31-108` + `studio/Tools.jsx:38-60`: `MaskCanvas` + `MaskTab` support hard-edged `Paint`/`Erase` (`4..160`), **missing** radial feather slider and stroke-history replay/undo (`maskStrokes.js`).

2. **Timeline Chapter Markers:**
   - **React UI 1.0 (`react-ui/src/components/faceswap/Timeline.jsx:53, 394-419, 784-787`):** client-side chapter markers persisted to `localStorage` (`'roop_markers_' + key`), shortcut `M` (`toggleMarker`), jump, filmstrip rendering (up to 400 in view), and clear.
   - **React UI 2.0 (`react-ui-v2/src/studio/Timeline.jsx:29-326`):** has filmstrip, in/out trim handles, scene cuts (`tracks.scene_cuts`), tool lanes (`Scenes`, `Curves`, `Pins`), face presence lanes, `AudioLanes`, and EDL/OTIO exports — **missing interactive chapter markers**.
   - **Backend (`app/roop/timeline_tracks.py:86-305`, `app/roop/nle_interchange.py:45-593`):** tracks face presence intervals, reuse frames, PCM envelopes, scene cuts, CMX 3600 EDL, OTIO JSON, and FCPXML `<marker value="Scene Cut"/>` (`:125`), with **no project chapter-marker storage or API routes**.

3. **`.fsz` Faceset Manager:**
   - `app/roop/FaceSet.py:8-393` & `app/roop/faceset_v2.py:34-1422`: implements V2 `.fsz` ZIP archive (`metadata.json` + root `{i}.png` + per-member sha256), 9 yaw bins, `3x3` yaw/pitch matrix (`(-25, 25)` / `(-15, 15)`), quality/Laplacian (`100.0`)/identity-cosine (`0.60`) outlier rejection, `slerp_vectors`, top-3 inverse-distance pose matching, and `migrate_legacy_fsz`.
   - `app/roop/faceset_manager.py:1-289`: implements cached (`_CACHE_SIZE = 16`) read-only loader `describe_faceset` and `load_and_validate_faceset`, **but `:24-25` explicitly notes `"Nothing here has a render consumer yet"`**.
   - `app/routes_faceset.py:222-369`: full CRUD + sidecar `.png` thumbnail endpoints (`/api/faceset/library*`). Both UI 1.0 (`FacesetLibrary.jsx`) and UI 2.0 (`Library.jsx`, `FacesetDrawer.jsx`, client-side ZIP `facesetFile.js`) expose library management.

4. **GOP-Aligned Distributed Multi-GPU Render:**
   - `app/roop/distributed_render.py:53-641`: probes packet hashes via `ffprobe`, enforces strict CFR and IDR keyframe start boundaries, slices losslessly (`copy_slice` verifying `_first_nal_is_idr`), distributes worker subprocesses across GPU UUIDs (`CUDA_VISIBLE_DEVICES`), verifies chunk stream signatures, losslessly concatenates (`-f concat -c copy`), restores audio, and stamps synthetic metadata.
   - **Critical Gaps Found:** `_project_for_chunk` (`:372-415`) uses zero overlap (`frame_start = 0, frame_end = chunk.frames` — reset stabilizers/tracks at every chunk seam) and explicitly rejects `keyframes`, `fidelity_ramps`, and `mask_parameters` (`:393-395`). Intra-process block warmups (`procmgr_stabilization.py`, `procmgr_batch.py`) only cover contiguous blocks *inside* a single process, not across distributed workers.
   - Complementary multi-segment/memory modules verified present: `segment_writer.py`, `segment_output.py`, `segment_heap.py`, `vram_governor.py`, `vram_ram_manager.py`, `unified_runtime_scheduler.py`.

5. **React UI 2.0 100% Offline Asset Policy:**
   - Verified compliant in source today: `react-ui-v2/src/main.jsx:3-5` bundles `@fontsource-variable/geist` and `@fontsource-variable/jetbrains-mono` locally (`5.3.0`); `react-ui-v2/index.html:1-17` contains zero external links; full `https?://` grep across `react-ui-v2/src/` matches only an inline `data:image/svg+xml` namespace (`react-ui-v2/src/styles/app.css:72`).
   - **Gap:** Unlike `react-ui/package.json:15-16` (`verify:offline` -> `scripts/verify-offline-bundle.mjs`), `react-ui-v2/package.json` **lacks a `verify:offline` CI build guard** to enforce the zero-CDN invariant going forward.

6. **`app/tests/test_standalone_install.py` & `TestNoUpstreamCoupling`:**
   - `TestStandaloneInstall` (`app/tests/test_standalone_install.py:49-148`) verifies `LOCAL_DIRS = ('env', 'models', 'facesets')` are real local directories (no symlinks or Windows `0x400` NTFS reparse junctions), `sys.prefix` & `activate.bat` `VIRTUAL_ENV` match `app/env`, and `git check-ignore -q app/<dir>` returns `0`.
   - `TestNoUpstreamCoupling` (`:150-212`) scans all git-tracked source/markdown files for forbidden legacy upstream identifiers — all future code and documentation (including Stages 1–7 and `.dfm` / clean-room adapters) must remain 100% clean of those identifiers.

---

### 3.2 Cross-Reference Index to Required Stage 0 Sub-Audits

| Addendum Requirement | Authoritative Location | Verdict Summary |
|---|---|---|
| **Per-Frame TensorRT Execution Error Handling** | `docs/SWAP_FORENSIC_AUDIT.md §4` | Asymmetric: `FaceSwapInsightFace._infer` does one-shot `batch=1` `_rebuild_without_trt()`, `Expression_LivePortrait` returns `None`; masks/detectors/enhancers have no per-frame TRT rebuild; `gpu_recovery.run_frame` retries OOM only, causing `ProcessMgr.process_videoframes` to silently emit unswapped `fallback_frame`. |
| **Local `roop_3d` & In-Repo 3D/Pose Modules** | `docs/A_TIER_ARCHITECTURE_SPEC.md §1.1` | `roop_3d/` holds audit files + empty `models/__init__.py` only; reusable 3D/pose modules live in `app/roop/` (`face_3d_recon.py`, `pose_source_selector.py`, `FaceSet.py`, `faceset_v2.py`, `faceset_manager.py`, `stage0_preflight.py`, `face_util.py`). |
| **Clean-Room Spec #1: LivePortrait + Dual Restorer** | `docs/A_TIER_ARCHITECTURE_SPEC.md §3.1` | Sequential structural restorer + GPU high-pass clarity refinement (~1.08x cost vs failed 3.1x Dual-Stream), unified bypass enforcement, fixed `nan_to_num` ordering, post-stabilizer LivePortrait hook. |
| **Clean-Room Spec #2: HiFace Wrinkle Preservation** | `docs/A_TIER_ARCHITECTURE_SPEC.md §3.2` | Tri-band Y-channel split fusing crop-landmark `W_expr_zones` mid-band dynamic creases separately from V2 `.fsz` static dermal residuals. |
| **Clean-Room Spec #3: MediaPipe + Delaunay Piecewise Warp** | `docs/A_TIER_ARCHITECTURE_SPEC.md §3.3` | Conditional profile activation (`\|yaw\| >= 42°`) inside crop ROI using offline 468/478-pt mesh + fixed canonical triangle topology + perimeter border anchors. |
| **Clean-Room Spec #4: `.dfm` Model Loading** | `docs/A_TIER_ARCHITECTURE_SPEC.md §3.4` | Clean-room ONNX inference adapter probing `in_face`/`morph_value`/`out_celeb_face*mask` tensors, registered in `ModelRegistry`, exporting native masks to `MaskBundle`, verified by `swap_canary`. |
| **Clean-Room Spec #5: Distributed GOP 12-Frame Overlap Halos** | `docs/A_TIER_ARCHITECTURE_SPEC.md §3.5` | IDR-aligned `>=12` frame pre-roll warm-up + `<=12` frame post-roll tail in `distributed_render.py`, keeping lossless IDR `-c:v copy` concat while eliminating cold-start seam pops and unlocking timecode-offset automation. |
